#include "uuv/evaluator.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <map>
#include <mutex>
#include <stdexcept>

namespace uuv {

// ---------------------------------------------------------------- features

void belief_features(const FactoredBelief& b, std::vector<float>& out) {
    const Model& m = b.model();
    const int nc = m.num_cells, L = m.L;
    out.assign((size_t)kFeatureChannels * nc, 0.0f);
    const auto& cells = b.cell_marginals();
    const auto& pos = b.pos_marginal();
    const double logL = std::log((double)L);
    double lmax = 0;
    for (int l = 0; l < L; ++l) lmax = std::max(lmax, m.lambda(l));
    for (int k = 0; k < nc; ++k) {
        double hz = 0;
        for (int l = 0; l < L; ++l) {
            out[(size_t)l * nc + k] = (float)cells[k * L + l];
            hz += m.lambda(l) * cells[k * L + l];
        }
        out[(size_t)3 * nc + k] = (float)(b.cell_entropy(k) / logL);
        out[(size_t)4 * nc + k] = (float)pos[k];
        out[(size_t)5 * nc + k] = (float)(lmax > 0 ? hz / lmax : 0.0);
        out[(size_t)6 * nc + k] = 1.0f;
    }
}

// ---------------------------------------------------------------- value net

namespace {

template <class T>
void read(std::ifstream& f, T& v) {
    f.read(reinterpret_cast<char*>(&v), sizeof(T));
    if (!f) throw std::runtime_error("value net file truncated");
}

ValueNet::Layer read_layer(std::ifstream& f, int expect_cin) {
    ValueNet::Layer L;
    int32_t cin, cout, k, dil, relu;
    read(f, cin);
    read(f, cout);
    read(f, k);
    read(f, dil);
    read(f, relu);
    if (cin != expect_cin || k % 2 == 0 || dil < 1 || cout < 1) throw std::runtime_error("bad layer shape in value net");
    L.cin = cin;
    L.cout = cout;
    L.k = k;
    L.dil = dil;
    L.relu = relu != 0;
    L.w.resize((size_t)cout * cin * k * k);
    L.b.resize(cout);
    f.read(reinterpret_cast<char*>(L.w.data()), L.w.size() * sizeof(float));
    f.read(reinterpret_cast<char*>(L.b.data()), L.b.size() * sizeof(float));
    if (!f) throw std::runtime_error("value net file truncated");
    return L;
}

// "same"-padded dilated convolution, channel-major n x n maps. Output
// channels are processed in blocks of 4 so each input row is loaded once per
// block (plain C++, auto-vectorised over the row; portable to MSVC).
void conv(const ValueNet::Layer& L, const float* in, int n, std::vector<float>& out) {
    const int nc = n * n;
    out.resize((size_t)L.cout * nc);
    const int half = L.dil * (L.k - 1) / 2;
    const size_t wstride = (size_t)L.cin * L.k * L.k;  // weights per output channel
    int oc = 0;
    for (; oc + 4 <= L.cout; oc += 4) {
        float* o0 = &out[(size_t)oc * nc];
        float* o1 = o0 + nc;
        float* o2 = o1 + nc;
        float* o3 = o2 + nc;
        std::fill(o0, o0 + nc, L.b[oc]);
        std::fill(o1, o1 + nc, L.b[oc + 1]);
        std::fill(o2, o2 + nc, L.b[oc + 2]);
        std::fill(o3, o3 + nc, L.b[oc + 3]);
        for (int ic = 0; ic < L.cin; ++ic) {
            const float* src = in + (size_t)ic * nc;
            for (int ky = 0; ky < L.k; ++ky) {
                const int dy = ky * L.dil - half;
                const int y0 = std::max(0, -dy), y1 = std::min(n, n - dy);
                for (int kx = 0; kx < L.k; ++kx) {
                    const int dx = kx * L.dil - half;
                    const int x0 = std::max(0, -dx), x1 = std::min(n, n - dx);
                    if (x0 >= x1 || y0 >= y1) continue;
                    const size_t wi = ((size_t)ic * L.k + ky) * L.k + kx;
                    const float w0 = L.w[(size_t)oc * wstride + wi], w1 = L.w[(size_t)(oc + 1) * wstride + wi];
                    const float w2 = L.w[(size_t)(oc + 2) * wstride + wi], w3 = L.w[(size_t)(oc + 3) * wstride + wi];
                    for (int y = y0; y < y1; ++y) {
                        const float* srow = src + (y + dy) * n + dx;
                        float* r0 = o0 + y * n;
                        float* r1 = o1 + y * n;
                        float* r2 = o2 + y * n;
                        float* r3 = o3 + y * n;
                        for (int xx = x0; xx < x1; ++xx) {
                            const float v = srow[xx];
                            r0[xx] += w0 * v;
                            r1[xx] += w1 * v;
                            r2[xx] += w2 * v;
                            r3[xx] += w3 * v;
                        }
                    }
                }
            }
        }
    }
    for (; oc < L.cout; ++oc) {
        float* o = &out[(size_t)oc * nc];
        std::fill(o, o + nc, L.b[oc]);
        for (int ic = 0; ic < L.cin; ++ic) {
            const float* src = in + (size_t)ic * nc;
            for (int ky = 0; ky < L.k; ++ky) {
                const int dy = ky * L.dil - half;
                const int y0 = std::max(0, -dy), y1 = std::min(n, n - dy);
                for (int kx = 0; kx < L.k; ++kx) {
                    const int dx = kx * L.dil - half;
                    const int x0 = std::max(0, -dx), x1 = std::min(n, n - dx);
                    if (x0 >= x1) continue;
                    const float w = L.w[(size_t)oc * wstride + ((size_t)ic * L.k + ky) * L.k + kx];
                    for (int y = y0; y < y1; ++y) {
                        float* orow = o + y * n;
                        const float* srow = src + (y + dy) * n + dx;
                        for (int xx = x0; xx < x1; ++xx) orow[xx] += w * srow[xx];
                    }
                }
            }
        }
    }
    if (L.relu)
        for (float& v : out) v = v > 0 ? v : 0;
}

inline double softplus(double x) { return x > 20 ? x : std::log1p(std::exp(x)); }

}  // namespace

std::shared_ptr<ValueNet> ValueNet::load(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open value net file: " + path);
    char magic[4];
    f.read(magic, 4);
    if (!f || std::memcmp(magic, "UUVN", 4) != 0) throw std::runtime_error("not a UUVN value net file: " + path);
    int32_t version, in_ch;
    read(f, version);
    read(f, in_ch);
    if (in_ch != kFeatureChannels) throw std::runtime_error("value net expects a different feature set");
    auto net = std::make_shared<ValueNet>();
    if (version == 1) {  // one stack, one output
        int32_t nl;
        read(f, nl);
        Head h;
        read(f, h.scale);
        read(f, h.bias);
        int prev = in_ch;
        for (int i = 0; i < nl; ++i) {
            h.layers.push_back(read_layer(f, prev));
            prev = h.layers.back().cout;
        }
        if (prev != 1) throw std::runtime_error("value net must end in a single channel");
        net->heads_.push_back(std::move(h));
        return net;
    }
    if (version != 2) throw std::runtime_error("unsupported value net version");
    int32_t nt, nh;
    read(f, nt);
    int prev = in_ch;
    for (int i = 0; i < nt; ++i) {
        net->trunk_.push_back(read_layer(f, prev));
        prev = net->trunk_.back().cout;
    }
    read(f, nh);
    if (nh < 1 || nh > 2) throw std::runtime_error("value net must have 1 or 2 heads");
    for (int hi = 0; hi < nh; ++hi) {
        Head h;
        int32_t transform, nl;
        read(f, transform);
        read(f, h.scale);
        read(f, h.bias);
        read(f, nl);
        h.transform = transform;
        int hp = prev;
        for (int i = 0; i < nl; ++i) {
            h.layers.push_back(read_layer(f, hp));
            hp = h.layers.back().cout;
        }
        if (hp != 1) throw std::runtime_error("value net head must end in a single channel");
        net->heads_.push_back(std::move(h));
    }
    return net;
}

void ValueNet::forward_heads(const float* x, int n, double* out) const {
    const int nc = n * n;
    thread_local std::vector<float> a, bbuf, ha, hb;
    const float* in = x;
    for (size_t li = 0; li < trunk_.size(); ++li) {
        std::vector<float>& o = (li % 2 == 0) ? a : bbuf;
        conv(trunk_[li], in, n, o);
        in = o.data();
    }
    for (size_t hi = 0; hi < heads_.size(); ++hi) {
        const Head& h = heads_[hi];
        const float* hin = in;
        for (size_t li = 0; li < h.layers.size(); ++li) {
            std::vector<float>& o = (li % 2 == 0) ? ha : hb;
            conv(h.layers[li], hin, n, o);
            hin = o.data();
        }
        double s = 0;
        if (h.transform == 1)
            for (int i = 0; i < nc; ++i) s += softplus(hin[i]);
        else
            for (int i = 0; i < nc; ++i) s += hin[i];  // sum pooling over cells
        out[hi] = h.scale * s + h.bias;
    }
}

double ValueNet::forward(const float* x, int n) const {
    double out[2] = {0, 0};
    forward_heads(x, n, out);
    return out[0];
}

void ValueNet::values(const FactoredBelief& b, double* vr, double* vc) const {
    thread_local std::vector<float> feat;
    belief_features(b, feat);
    double out[2] = {0, 0};
    forward_heads(feat.data(), b.model().n, out);
    *vr = out[0];
    *vc = heads_.size() >= 2 ? out[1] : 0.0;
}

double ValueNet::value(const FactoredBelief& b) const {
    double vr, vc;
    values(b, &vr, &vc);
    return vr + b.model().cfg().strike_mine * vc;
}

// ---------------------------------------------------------------- factory

std::shared_ptr<const Evaluator> make_evaluator(const Model& m) {
    const Config& c = m.cfg();
    if (c.eval == "none" || c.eval.empty()) return nullptr;
    if (c.eval == "net") {
        if (c.value_net.empty()) throw std::invalid_argument("eval=net needs value_net=<path>");
        static std::mutex mu;
        static std::map<std::string, std::shared_ptr<ValueNet>> cache;
        std::lock_guard<std::mutex> lk(mu);
        auto it = cache.find(c.value_net);
        if (it != cache.end()) return it->second;
        auto net = ValueNet::load(c.value_net);
        cache[c.value_net] = net;
        return net;
    }
    throw std::invalid_argument("unknown eval: " + c.eval + " (none | net)");
}

}  // namespace uuv
