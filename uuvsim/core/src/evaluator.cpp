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

// ---------------------------------------------------------------- heuristic

// Each uncertain cell OUTSIDE the current sensor range is worth its remaining
// uncertainty, collected once the sensor reaches it, d - r steps away from the
// estimated position. Cells already in range are left to the stage cost (else
// the leaf credits them "for free" and collecting them now looks worthless).
// Summing over all cells overcounts (the UUV is in one place at a time);
// heur_scale absorbs that.
double HeuristicEvaluator::value(const FactoredBelief& b) const {
    const Config& c = m_.cfg();
    const int est = b.map_position();
    const int ei = m_.row(est), ej = m_.col(est);
    // beta^d for d = 0..2n
    thread_local std::vector<double> disc;
    if ((int)disc.size() < 2 * m_.n + 1 || disc[1] != c.beta) {
        disc.assign(2 * m_.n + 1, 1.0);
        for (size_t d = 1; d < disc.size(); ++d) disc[d] = disc[d - 1] * c.beta;
    }
    const auto& cells = b.cell_marginals();
    double v = 0;
    for (int k = 0; k < m_.num_cells; ++k) {
        double u;
        if (c.info == InfoMeasure::Rao) {
            double s = 0;
            for (int l = 0; l < m_.L; ++l) s += cells[k * m_.L + l] * cells[k * m_.L + l];
            u = 1.0 - s;
        } else {
            u = b.cell_entropy(k);
        }
        if (u <= 1e-9) continue;
        const int d = std::max(std::abs(m_.row(k) - ei), std::abs(m_.col(k) - ej));
        if (d <= m_.r) continue;
        v += u * disc[d - m_.r];
    }
    return -c.lambda_exp * c.heur_scale * v;
}

// ---------------------------------------------------------------- value net

namespace {

template <class T>
void read(std::ifstream& f, T& v) {
    f.read(reinterpret_cast<char*>(&v), sizeof(T));
    if (!f) throw std::runtime_error("value net file truncated");
}

}  // namespace

std::shared_ptr<ValueNet> ValueNet::load(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open value net file: " + path);
    char magic[4];
    f.read(magic, 4);
    if (!f || std::memcmp(magic, "UUVN", 4) != 0) throw std::runtime_error("not a UUVN value net file: " + path);
    int32_t version, in_ch, nl;
    read(f, version);
    if (version != 1) throw std::runtime_error("unsupported value net version");
    read(f, in_ch);
    if (in_ch != kFeatureChannels) throw std::runtime_error("value net expects a different feature set");
    read(f, nl);
    auto net = std::make_shared<ValueNet>();
    read(f, net->out_scale_);
    read(f, net->out_bias_);
    int prev = in_ch;
    for (int i = 0; i < nl; ++i) {
        Layer L;
        int32_t cin, cout, k, dil, relu;
        read(f, cin);
        read(f, cout);
        read(f, k);
        read(f, dil);
        read(f, relu);
        if (cin != prev || k % 2 == 0 || dil < 1) throw std::runtime_error("bad layer shape in value net");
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
        prev = cout;
        net->layers_.push_back(std::move(L));
    }
    if (prev != 1) throw std::runtime_error("value net must end in a single channel");
    return net;
}

double ValueNet::forward(const float* x, int n) const {
    const int nc = n * n;
    thread_local std::vector<float> a, bbuf;
    const float* in = x;
    for (size_t li = 0; li < layers_.size(); ++li) {
        const Layer& L = layers_[li];
        std::vector<float>& out = (li % 2 == 0) ? a : bbuf;
        out.assign((size_t)L.cout * nc, 0.0f);
        const int half = L.dil * (L.k - 1) / 2;
        for (int oc = 0; oc < L.cout; ++oc) {
            float* o = &out[(size_t)oc * nc];
            std::fill(o, o + nc, L.b[oc]);
            for (int ic = 0; ic < L.cin; ++ic) {
                const float* src = in + (size_t)ic * nc;
                for (int ky = 0; ky < L.k; ++ky) {
                    const int dy = ky * L.dil - half;
                    const int y0 = std::max(0, -dy), y1 = std::min(n, n - dy);
                    for (int kx = 0; kx < L.k; ++kx) {
                        const int dx = kx * L.dil - half;
                        const float w = L.w[(((size_t)oc * L.cin + ic) * L.k + ky) * L.k + kx];
                        if (w == 0.0f) continue;
                        const int x0 = std::max(0, -dx), x1 = std::min(n, n - dx);
                        for (int y = y0; y < y1; ++y) {
                            float* orow = o + y * n;
                            const float* srow = src + (y + dy) * n + dx;
                            for (int xx = x0; xx < x1; ++xx) orow[xx] += w * srow[xx];
                        }
                    }
                }
            }
            if (L.relu)
                for (int i = 0; i < nc; ++i) o[i] = o[i] > 0 ? o[i] : 0;
        }
        in = out.data();
    }
    double s = 0;
    for (int i = 0; i < nc; ++i) s += in[i];  // sum pooling over cells
    return out_scale_ * s + out_bias_;
}

double ValueNet::value(const FactoredBelief& b) const {
    thread_local std::vector<float> feat;
    belief_features(b, feat);
    return forward(feat.data(), b.model().n);
}

// ---------------------------------------------------------------- factory

std::shared_ptr<const Evaluator> make_evaluator(const Model& m) {
    const Config& c = m.cfg();
    if (c.eval == "none" || c.eval.empty()) return nullptr;
    if (c.eval == "heuristic") return std::make_shared<HeuristicEvaluator>(m);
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
    throw std::invalid_argument("unknown eval: " + c.eval + " (none | heuristic | net)");
}

}  // namespace uuv
