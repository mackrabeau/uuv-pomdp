#include "uuv/belief.hpp"
#include "uuv/magnetometer.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace uuv {

namespace {

constexpr double kPrune = 1e-14;  // position mass below this is dropped

inline double xlogx(double p) { return p > 0.0 ? p * std::log(p) : 0.0; }

inline double cell_H(const double* b, int L) {
    double h = 0;
    for (int l = 0; l < L; ++l) h -= xlogx(b[l]);
    return h;
}

// binary entropy of P(mine): uncertainty about mine vs not-mine only
inline double cell_HM(const double* b, int L) {
    if (L < 2) return 0.0;
    const double p = std::min(1.0, std::max(0.0, b[1]));
    return -xlogx(p) - xlogx(1.0 - p);
}

inline double cell_G(const double* b, int L) {
    double s = 0;
    for (int l = 0; l < L; ++l) s += b[l] * b[l];
    return 1.0 - s;
}

// Per-thread scratch so tree search does not allocate on every update.
// Invariant: pred/D are all-zero and tmark all-false between uses.
struct Scratch {
    std::vector<double> pred, w, D;
    std::vector<int> supp, touched;
    std::vector<char> tmark;
    std::vector<double> local;       // label probabilities per magnetometer kernel slot
    std::vector<MagPosterior> mag;   // per candidate position
    void ensure(int nc, int L) {
        if ((int)pred.size() < nc) pred.resize(nc, 0.0);
        if ((int)tmark.size() < nc) tmark.resize(nc, 0);
        if ((int)D.size() < nc * L) D.resize(nc * L, 0.0);
    }
};

Scratch& scratch(int nc, int L) {
    thread_local Scratch s;
    s.ensure(nc, L);
    return s;
}

// Bayes update of one cell's label distribution with reading rv at offset o
inline bool cell_posterior(const Model& m, int o, int rv, const double* b, double* out) {
    double s = 0;
    for (int l = 0; l < m.L; ++l) {
        out[l] = m.rho(o, l, rv) * b[l];
        s += out[l];
    }
    if (s <= 0) return false;
    for (int l = 0; l < m.L; ++l) out[l] /= s;
    return true;
}

// label probabilities under the magnetometer's kernel at position q, from the
// map `cells` (cell `ocell` replaced by `ob`), after the sonar reading y if given
const double* mag_cells(const Model& m, int q, const double* cells, const Obs* y, int ocell, const double* ob) {
    const int L = m.L;
    auto& buf = scratch(m.num_cells, L).local;
    buf.resize((size_t)m.mag_slots() * L + 1);
    for (const auto& f : m.mag_footprint(q)) {
        const double* b = f.cell == ocell ? ob : &cells[f.cell * L];
        std::copy(b, b + L, &buf[f.slot * L]);
    }
    if (!y || !m.mag_slots()) return buf.data();
    double post[8];
    for (const auto& fe : m.footprint(q, y->sensor)) {
        const int rv = y->y[fe.off], slot = m.mag_slot(fe.off);
        if (rv < 0 || slot < 0) continue;
        if (cell_posterior(m, fe.off, rv, &buf[slot * L], post)) std::copy(post, post + L, &buf[slot * L]);
    }
    return buf.data();
}

// running mean and variance of a mixture of Gaussians
struct Mix {
    double w = 0, a = 0, b = 0;
    void add(double v, const MagDrift& d) { w += v, a += v * d.mean, b += v * (d.mean * d.mean + d.var); }
    MagDrift get() const {
        if (w <= 0) return {};
        const double mu = a / w;
        return {mu, std::max(0.0, b / w - mu * mu)};
    }
};

}  // namespace

// ======================================================================
// shared helpers
// ======================================================================

void Belief::particles(std::vector<std::pair<int, double>>& out) const {
    out.clear();
    const auto& p = pos_marginal();
    for (int k = 0; k < (int)p.size(); ++k)
        if (p[k] > 0) out.emplace_back(k, p[k]);
}

double shannon_pos(const std::vector<double>& pos) {
    double h = 0;
    for (double p : pos) h -= xlogx(p);
    return h;
}

double shannon_cells(const std::vector<double>& cells, int L) {
    double h = 0;
    for (size_t k = 0; k < cells.size(); k += L) h += cell_H(&cells[k], L);
    return h;
}

double mine_cells(const std::vector<double>& cells, int L) {
    double h = 0;
    for (size_t k = 0; k < cells.size(); k += L) h += cell_HM(&cells[k], L);
    return h;
}

double rao_cells(const std::vector<double>& cells, int L) {
    double g = 0;
    for (size_t k = 0; k < cells.size(); k += L) g += cell_G(&cells[k], L);
    return g;
}

double info_measure(const std::vector<double>& pos, const std::vector<double>& cells, int L, InfoMeasure im) {
    // matches legacy costs.py: H_fact = H(pos) + sum_k H(cell k); Rao on map cells only
    if (im == InfoMeasure::Rao) return rao_cells(cells, L);
    if (im == InfoMeasure::Mine) return shannon_pos(pos) + mine_cells(cells, L);
    return shannon_pos(pos) + shannon_cells(cells, L);
}

double cell_clear(const Model& m, int k, const double* b) {
    if (!m.in_area(k) || m.L < 2) return 0.0;
    const double pm = b[1];
    if (pm >= m.cfg().declare_p) return 0.0;  // declared mine: handled
    return std::log(std::max(1e-300, 1.0 - pm));
}

double log_clear(const Model& m, const std::vector<double>& cells) {
    double s = 0;
    for (int k : m.area_cells()) s += cell_clear(m, k, &cells[k * m.L]);
    return s;
}

double objective_potential(const Model& m, const std::vector<double>& pos, const std::vector<double>& cells) {
    const Config& c = m.cfg();
    double v = c.lambda_exp * info_measure(pos, cells, m.L, c.info);
    if (m.mission()) v -= c.lambda_clear * log_clear(m, cells);
    return v;
}

double Belief::expect_next(const Model& m, int a, const CellFn& f) const {
    const auto& pos = pos_marginal();
    const auto& cells = cell_marginals();
    double v = 0;
    for (int p = 0; p < m.num_cells; ++p) {
        if (pos[p] <= 0) continue;
        for (const auto& t : m.trans(p, a)) v += pos[p] * t.prob * f(t.pos, cells.data());
    }
    return v;
}

void Belief::sample_map(Rng& rng, std::vector<int8_t>& out) const {
    const auto& cells = cell_marginals();
    const int nc = (int)pos_marginal().size(), L = (int)cells.size() / nc;
    out.resize(nc);
    for (int k = 0; k < nc; ++k) out[k] = (int8_t)rng.categorical(&cells[(size_t)k * L], L);
}

int Belief::sample_state(Rng& rng, std::vector<int8_t>& map) const {
    sample_map(rng, map);
    const auto& pos = pos_marginal();
    return rng.categorical(pos.data(), (int)pos.size());
}

double safety_cost_joint(const Model& m, const Belief& b, int a) {
    return b.expect_next(m, a, [&](int q, const double* cells) { return m.hazard(q, cells); }) + m.effort(a);
}

double strike_prob(const Model& m, const Belief& b, int a) {
    return m.cfg().mine_trigger * b.expect_next(m, a, [&](int q, const double* cells) { return cells[q * m.L + 1]; });
}

std::unique_ptr<Belief> make_belief(const std::string& kind, const Model& m, int p0) {
    if (kind == "exact") return std::make_unique<ExactBelief>(m, p0);
    if (kind == "factored") return std::make_unique<FactoredBelief>(m, p0);
    if (kind == "rbpf") return std::make_unique<RBPFBelief>(m, p0, m.cfg().particles);
    throw std::invalid_argument("unknown belief kind: " + kind + " (exact | factored | rbpf)");
}

// ======================================================================
// FactoredBelief
// ======================================================================

FactoredBelief::FactoredBelief(const Model& m, int p0) : m_(&m) {
    pos_.assign(m.num_cells, 0.0);
    pos_[p0] = 1.0;
    cells_.resize(m.num_cells * m.L);
    for (int k = 0; k < m.num_cells; ++k)
        for (int l = 0; l < m.L; ++l) cells_[k * m.L + l] = m.cell_prior(k)[l];
    init_caches();
}

FactoredBelief::FactoredBelief(const Model& m, const std::vector<double>& pos, const std::vector<double>& cells)
    : m_(&m), pos_(pos), cells_(cells) {
    if ((int)pos_.size() != m.num_cells || (int)cells_.size() != m.num_cells * m.L)
        throw std::invalid_argument("FactoredBelief: marginal sizes do not match model");
    double s = 0;
    for (auto& p : pos_) {
        if (p < kPrune) p = 0;
        s += p;
    }
    for (auto& p : pos_) p /= s;
    init_caches();
}

void FactoredBelief::init_caches() {
    const int L = m_->L;
    H_.resize(m_->num_cells);
    M_.resize(m_->num_cells);
    G_.resize(m_->num_cells);
    C_.resize(m_->num_cells);
    sumH_ = sumM_ = sumG_ = sumC_ = 0;
    for (int k = 0; k < m_->num_cells; ++k) {
        H_[k] = cell_H(&cells_[k * L], L);
        M_[k] = cell_HM(&cells_[k * L], L);
        G_[k] = cell_G(&cells_[k * L], L);
        C_[k] = cell_clear(*m_, k, &cells_[k * L]);
        sumH_ += H_[k];
        sumM_ += M_[k];
        sumG_ += G_[k];
        sumC_ += C_[k];
    }
    support_.clear();
    for (int k = 0; k < m_->num_cells; ++k)
        if (pos_[k] > 0) support_.push_back(k);
}

double FactoredBelief::info(InfoMeasure im) const {
    if (im == InfoMeasure::Rao) return sumG_;
    double h = 0;
    for (int p : support_) h -= xlogx(pos_[p]);
    return h + (im == InfoMeasure::Mine ? sumM_ : sumH_);
}

double FactoredBelief::potential() const {
    const Config& c = m_->cfg();
    double v = c.lambda_exp * info(c.info);
    if (m_->mission()) v -= c.lambda_clear * sumC_;
    return v;
}

int FactoredBelief::map_position() const {
    int best = support_.empty() ? 0 : support_[0];
    for (int p : support_)
        if (pos_[p] > pos_[best]) best = p;
    return best;
}

void FactoredBelief::particles(std::vector<std::pair<int, double>>& out) const {
    out.clear();
    for (int p : support_) out.emplace_back(p, pos_[p]);
}

double FactoredBelief::safety(int a) const {
    const Model& m = *m_;
    double c = 0;
    for (int p : support_) {
        for (const auto& t : m.trans(p, a)) c += pos_[p] * t.prob * m.hazard(t.pos, cells_.data());
    }
    return c + m.effort(a);
}

double FactoredBelief::likelihood(int q, const Obs& y, bool ignore_mask, const MagDrift& d, MagPosterior* mag) const {
    const Model& m = *m_;
    if (y.pos_hint >= 0 && q != y.pos_hint) return 0.0;
    if (!ignore_mask && m.mask(q, y.sensor) != y.mask) return 0.0;
    double lik = m.pos_likelihood(q, y);
    for (const auto& fe : m.footprint(q, y.sensor)) {
        const int rv = y.y[fe.off];
        if (rv < 0) continue;
        const double* b = &cells_[fe.cell * m.L];
        double s = 0;
        for (int l = 0; l < m.L; ++l) s += m.rho(fe.off, l, rv) * b[l];
        lik *= s;
    }
    if (mag && lik > 0) {
        mag_eval(m, q, y.mag, mag_cells(m, q, cells_.data(), &y, -1, nullptr), d, std::min(2, m.cfg().mag_exact), *mag);
        lik *= mag->lik;
    }
    return lik;
}

void FactoredBelief::update(int a, const Obs& y, Rng&) {
    const Model& m = *m_;
    const int L = m.L;
    Scratch& S = scratch(m.num_cells, L);

    // predict: P(p') = sum_p T(p'|p,a) pi(p); with blocking an attempt into
    // c moves there w.p. 1 - b_c(obj), else stays at p (assumed-density:
    // the transition's evidence about cell c is not used to update b_c)
    S.supp.clear();
    auto add = [&](int q, double v) {
        if (v <= 0) return;
        if (S.pred[q] == 0.0) S.supp.push_back(q);
        S.pred[q] += v;
    };
    for (int p : support_) {
        const double pp = pos_[p];
        for (const auto& t : m.trans(p, a)) {
            if (m.blocks() && t.pos != p) {
                const double po = cells_[t.pos * L + Model::kObject];
                add(t.pos, pp * t.prob * (1.0 - po));
                add(p, pp * t.prob * po);
            } else {
                add(t.pos, pp * t.prob);
            }
        }
    }

    // weight by the predictive likelihood of y at each candidate position
    const int ns = (int)S.supp.size();
    S.w.resize(ns);
    const bool has_mag = m.mag_obs() && !std::isnan(y.mag);
    if (m.mag_obs()) drift_ = m.predict_drift(drift_);
    if (has_mag && (int)S.mag.size() < ns) S.mag.resize(ns);
    auto weigh = [&](bool ignore) {
        double Z = 0;
        for (int i = 0; i < ns; ++i) {
            const int q = S.supp[i];
            S.w[i] = S.pred[q] * likelihood(q, y, ignore, drift_, has_mag ? &S.mag[i] : nullptr);
            Z += S.w[i];
        }
        return Z;
    };
    double Z = weigh(false);
    bool use_obs = true;
    if (Z <= 0) {
        // y is impossible under every hypothesis (boundary pattern mismatch):
        // fall back to ignoring the clipping pattern
        ++fallbacks_;
        Z = weigh(true);
        if (Z <= 0) {
            use_obs = false;
            Z = 0;
            for (int i = 0; i < ns; ++i) Z += (S.w[i] = S.pred[S.supp[i]]);
        }
    }

    // cells: b'_k = sum_p w_p b_k^(p) = b_k + sum_p w_p (b_k^(p) - b_k)
    S.touched.clear();
    if (use_obs) {
        double post[8];
        for (int i = 0; i < ns; ++i) {
            const double wq = S.w[i] / Z;
            if (wq < kPrune) continue;
            for (const auto& fe : m.footprint(S.supp[i], y.sensor)) {
                const int rv = y.y[fe.off];
                if (rv < 0) continue;
                const double* b = &cells_[fe.cell * L];
                if (!cell_posterior(m, fe.off, rv, b, post)) continue;
                if (!S.tmark[fe.cell]) {
                    S.tmark[fe.cell] = 1;
                    S.touched.push_back(fe.cell);
                }
                double* D = &S.D[fe.cell * L];
                for (int l = 0; l < L; ++l) D[l] += wq * (post[l] - b[l]);
            }
            if (!has_mag) continue;
            // the magnetometer moves the cell on from its value after the sonar
            const MagPosterior& mp = S.mag[i];
            const double* before = mag_cells(m, S.supp[i], cells_.data(), &y, -1, nullptr);
            for (int j = 0; j < mp.count; ++j) {
                if (!S.tmark[mp.cell[j]]) {
                    S.tmark[mp.cell[j]] = 1;
                    S.touched.push_back(mp.cell[j]);
                }
                for (int l = 0; l < L; ++l)
                    S.D[mp.cell[j] * L + l] += wq * (mp.post[j][l] - before[mp.slot[j] * L + l]);
            }
        }
    }
    for (int k : S.touched) {
        double* b = &cells_[k * L];
        double* D = &S.D[k * L];
        double s = 0;
        for (int l = 0; l < L; ++l) {
            b[l] = std::max(0.0, b[l] + D[l]);
            s += b[l];
            D[l] = 0.0;
        }
        for (int l = 0; l < L; ++l) b[l] /= s;
        sumH_ -= H_[k];
        sumM_ -= M_[k];
        sumG_ -= G_[k];
        sumC_ -= C_[k];
        H_[k] = cell_H(b, L);
        M_[k] = cell_HM(b, L);
        G_[k] = cell_G(b, L);
        C_[k] = cell_clear(m, k, b);
        sumH_ += H_[k];
        sumM_ += M_[k];
        sumG_ += G_[k];
        sumC_ += C_[k];
        S.tmark[k] = 0;
    }

    if (has_mag && use_obs) {
        Mix d;
        for (int i = 0; i < ns; ++i)
            if (S.w[i] > 0) d.add(S.w[i], S.mag[i].drift);
        drift_ = d.get();
    }

    // new position marginal
    for (int p : support_) pos_[p] = 0.0;
    support_.clear();
    double s = 0;
    for (int i = 0; i < ns; ++i) {
        const int q = S.supp[i];
        S.pred[q] = 0.0;
        const double wq = S.w[i] / Z;
        if (wq < kPrune) continue;
        pos_[q] = wq;
        s += wq;
        support_.push_back(q);
    }
    for (int p : support_) pos_[p] /= s;
}

Obs FactoredBelief::sample_observation(int a, Rng& rng) const {
    const Model& m = *m_;
    // p ~ pi^pos, p' ~ T(.|p,a), cell labels ~ marginals, readings ~ rho
    double u = rng.uniform();
    int p = support_.back();
    for (int q : support_) {
        u -= pos_[q];
        if (u < 0) {
            p = q;
            break;
        }
    }
    int p2 = m.sample_next(p, a, rng);
    if (m.blocks() && p2 != p && rng.uniform() < cells_[p2 * m.L + Model::kObject]) p2 = p;  // blocked
    Obs o;
    o.y.assign(m.obs_len, -1);
    o.sensor = m.sensor_of(a);
    o.mask = m.mask(p2, o.sensor);
    if (m.cfg().known_position) o.pos_hint = p2;
    thread_local std::vector<int> labels;  // per magnetometer slot, -1 = not drawn
    labels.assign(m.mag_slots(), -1);
    for (const auto& fe : m.footprint(p2, o.sensor)) {
        const int l = rng.categorical(&cells_[fe.cell * m.L], m.L);
        if (m.mag_slots() && m.mag_slot(fe.off) >= 0) labels[m.mag_slot(fe.off)] = l;
        o.y[fe.off] = (int8_t)rng.categorical(m.rho_row(fe.off, l), m.L);
    }
    for (int off : m.outside(p2, o.sensor)) o.y[off] = (int8_t)rng.categorical(m.outside_obs_dist(off), m.L);
    if (m.depth_obs()) o.depth = m.sample_depth(p2, rng);
    if (m.mag_obs()) {
        const MagDrift d = m.predict_drift(drift_);
        o.mag = m.mag_map(p2) + d.mean;
        double var = m.cfg().mag_sigma * m.cfg().mag_sigma + m.mag_map_var(p2) + d.var;
        for (const auto& f : m.mag_footprint(p2)) {
            // the label the sonar reading was drawn from where it saw the cell
            const int l = labels[f.slot] >= 0 ? labels[f.slot] : rng.categorical(&cells_[f.cell * m.L], m.L);
            if (l == 0) continue;
            const double mu = m.mag_mean(l) * f.g;
            o.mag += mu;
            var += m.mag_m2(l) * f.e2 - mu * mu;
        }
        o.mag += std::sqrt(var) * rng.normal();
    }
    return o;
}

// ======================================================================
// ExactBelief
// ======================================================================

long long ExactBelief::state_count(const Model& m) {
    long long maps = 1;
    for (int k = 0; k < m.num_cells; ++k) {
        maps *= m.L;
        if (maps > (1LL << 40)) return -1;
    }
    return maps * m.num_cells;
}

ExactBelief::ExactBelief(const Model& m, int p0) : m_(&m) {
    const long long states = state_count(m);
    if (states < 0 || states > 50'000'000)
        throw std::invalid_argument("ExactBelief: state space too large (L^(n^2) * n^2 > 5e7); use n <= 3");
    const int nc = m.num_cells;
    num_maps_ = int(states / nc);
    maps_.resize((size_t)num_maps_ * nc);
    for (int id = 0; id < num_maps_; ++id) {
        int v = id;
        for (int k = nc - 1; k >= 0; --k) {
            maps_[(size_t)id * nc + k] = int8_t(v % m.L);
            v /= m.L;
        }
    }
    B_.assign((size_t)num_maps_ * nc, 0.0);
    for (int id = 0; id < num_maps_; ++id) {
        double pr = 1.0;
        for (int k = 0; k < nc; ++k) pr *= m.cell_prior(k)[maps_[(size_t)id * nc + k]];
        B_[(size_t)id * nc + p0] = pr;
    }
    if (m.mag_obs()) D_.assign(B_.size(), {});
    marginals();
}

void ExactBelief::update(int a, const Obs& y, Rng&) {
    const Model& m = *m_;
    const int nc = m.num_cells;
    std::vector<double> P(B_.size(), 0.0);
    std::vector<Mix> mix(D_.size());
    for (int id = 0; id < num_maps_; ++id) {
        const double* b = &B_[(size_t)id * nc];
        double* pr = &P[(size_t)id * nc];
        const int8_t* M = &maps_[(size_t)id * nc];
        for (int p = 0; p < nc; ++p) {
            if (b[p] == 0.0) continue;
            for (const auto& t : m.trans(p, a)) {
                const bool blocked = m.blocks() && t.pos != p && M[t.pos] == Model::kObject;
                const int q = blocked ? p : t.pos;
                pr[q] += b[p] * t.prob;
                if (!mix.empty()) mix[(size_t)id * nc + q].add(b[p] * t.prob, D_[(size_t)id * nc + p]);
            }
        }
    }
    const bool has_mag = m.mag_obs() && !std::isnan(y.mag);
    for (size_t s = 0; s < mix.size(); ++s) D_[s] = m.predict_drift(mix[s].get());
    // the reading given the whole map: one Gaussian, plus the outlier term
    std::vector<double> onehot((size_t)m.mag_slots() * m.L + 1);
    auto mag_state = [&](int id, int p, MagPosterior& mp) {
        std::fill(onehot.begin(), onehot.end(), 0.0);
        for (const auto& f : m.mag_footprint(p)) onehot[f.slot * m.L + maps_[(size_t)id * nc + f.cell]] = 1.0;
        mag_eval(m, p, y.mag, onehot.data(), D_[(size_t)id * nc + p], 0, mp);
    };
    auto weigh = [&](bool ignore, std::vector<double>& out) {
        double Z = 0;
        for (int p = 0; p < nc; ++p) {
            const bool ok = (y.pos_hint < 0 || p == y.pos_hint) && (ignore || m.mask(p, y.sensor) == y.mask);
            const double out_lik = ok ? m.pos_likelihood(p, y) : 0.0;
            for (int id = 0; id < num_maps_; ++id) {
                double& v = out[(size_t)id * nc + p];
                const double prior_v = P[(size_t)id * nc + p];
                if (!ok || prior_v == 0.0) {
                    v = 0.0;
                    continue;
                }
                double lik = out_lik;
                const int8_t* M = &maps_[(size_t)id * nc];
                for (const auto& fe : m.footprint(p, y.sensor)) {
                    const int rv = y.y[fe.off];
                    if (rv < 0) continue;
                    lik *= m.rho(fe.off, M[fe.cell], rv);
                }
                if (has_mag) {
                    MagPosterior mp;
                    mag_state(id, p, mp);
                    lik *= mp.lik;
                }
                v = prior_v * lik;
                Z += v;
            }
        }
        return Z;
    };
    std::vector<double> post(B_.size());
    double Z = weigh(false, post);
    bool use_obs = true;
    if (Z <= 0) {
        ++fallbacks_;
        Z = weigh(true, post);
        if (Z <= 0) {
            use_obs = false;
            post = P;
            Z = 0;
            for (double v : post) Z += v;
        }
    }
    for (auto& v : post) v /= Z;
    B_.swap(post);
    if (has_mag && use_obs)
        for (size_t s = 0; s < B_.size(); ++s) {
            if (B_[s] <= 0) continue;
            MagPosterior mp;
            mag_state(int(s / nc), int(s % nc), mp);
            D_[s] = mp.drift;
        }
    marginals();
}

MagDrift ExactBelief::mag_drift() const {
    Mix d;
    for (size_t s = 0; s < D_.size(); ++s) d.add(B_[s], D_[s]);
    return d.get();
}

double ExactBelief::expect_next(const Model& m, int a, const CellFn& f) const {
    // per map: one-hot cells, so f sees that map exactly
    const int nc = m.num_cells, L = m.L;
    std::vector<double> onehot((size_t)nc * L);
    double v = 0;
    for (int id = 0; id < num_maps_; ++id) {
        const double* b = &B_[(size_t)id * nc];
        bool any = false;
        for (int p = 0; p < nc && !any; ++p) any = b[p] > 0;
        if (!any) continue;
        std::fill(onehot.begin(), onehot.end(), 0.0);
        const int8_t* M = &maps_[(size_t)id * nc];
        for (int k = 0; k < nc; ++k) onehot[(size_t)k * L + M[k]] = 1.0;
        for (int p = 0; p < nc; ++p) {
            if (b[p] <= 0) continue;
            for (const auto& t : m.trans(p, a)) v += b[p] * t.prob * f(t.pos, onehot.data());
        }
    }
    return v;
}

int ExactBelief::sample_state(Rng& rng, std::vector<int8_t>& map) const {
    const int nc = m_->num_cells;
    const int s = rng.categorical(B_.data(), (int)B_.size());  // map * nc + position
    const int id = s / nc;
    map.assign(maps_.begin() + (size_t)id * nc, maps_.begin() + (size_t)(id + 1) * nc);
    return s % nc;
}

void ExactBelief::marginals() {
    const Model& m = *m_;
    const int nc = m.num_cells;
    pos_.assign(nc, 0.0);
    cells_.assign(nc * m.L, 0.0);
    for (int id = 0; id < num_maps_; ++id) {
        double mass = 0;
        for (int p = 0; p < nc; ++p) {
            const double v = B_[(size_t)id * nc + p];
            pos_[p] += v;
            mass += v;
        }
        if (mass == 0) continue;
        const int8_t* M = &maps_[(size_t)id * nc];
        for (int k = 0; k < nc; ++k) cells_[k * m.L + M[k]] += mass;
    }
}

// ======================================================================
// RBPFBelief
// ======================================================================

RBPFBelief::RBPFBelief(const Model& m, int p0, int K) : m_(&m), K_(K) {
    pos_.assign(K, p0);
    w_.assign(K, 1.0 / K);
    const int stride = m.num_cells * m.L;
    maps_.resize((size_t)K * stride);
    drift_.assign(K, {});
    for (int i = 0; i < K; ++i)
        for (int k = 0; k < m.num_cells; ++k)
            for (int l = 0; l < m.L; ++l) maps_[(size_t)i * stride + k * m.L + l] = m.cell_prior(k)[l];
}

double RBPFBelief::likelihood(int i, int q, const Obs& y, bool ignore_mask, int ocell, const double* ob) const {
    const Model& m = *m_;
    if (y.pos_hint >= 0 && q != y.pos_hint) return 0.0;
    if (!ignore_mask && m.mask(q, y.sensor) != y.mask) return 0.0;
    const double* map = &maps_[(size_t)i * m.num_cells * m.L];
    double lik = m.pos_likelihood(q, y);
    for (const auto& fe : m.footprint(q, y.sensor)) {
        const int rv = y.y[fe.off];
        if (rv < 0) continue;
        const double* b = (fe.cell == ocell) ? ob : &map[fe.cell * m.L];
        double s = 0;
        for (int l = 0; l < m.L; ++l) s += m.rho(fe.off, l, rv) * b[l];
        lik *= s;
    }
    if (m.mag_obs() && !std::isnan(y.mag) && lik > 0) {
        MagPosterior mp;
        mag_eval(m, q, y.mag, mag_cells(m, q, map, &y, ocell, ob), drift_[i], m.cfg().mag_exact, mp);
        lik *= mp.lik;
    }
    return lik;
}

void RBPFBelief::update(int a, const Obs& y, Rng& rng) {
    const Model& m = *m_;
    const int L = m.L;
    const int stride = m.num_cells * L;
    // up to 9 attempted cells, each split into "moved" / "blocked by object"
    constexpr int C = 2 * Model::num_actions;
    const bool has_mag = m.mag_obs() && !std::isnan(y.mag);
    if (m.mag_obs())
        for (auto& d : drift_) d = m.predict_drift(d);

    // Candidate outcomes per particle: (next position, attempted cell c,
    // blocked?). Sampling the attempted cell keeps the map Rao-Blackwellized:
    // given the path AND the attempts, cells are independent; a blocked or
    // free move is evidence about the single cell c.
    std::vector<int> cpos((size_t)K_ * C), ccell((size_t)K_ * C);
    std::vector<char> cblk((size_t)K_ * C);
    std::vector<double> cq((size_t)K_ * C, 0.0), s(K_);
    std::vector<int> cn(K_);
    auto build = [&](int i, bool use_lik, bool ignore) {
        const int p = pos_[i];
        const double* map = &maps_[(size_t)i * stride];
        int n = 0;
        s[i] = 0;
        double cond[8];
        auto push = [&](int q, int cell, bool blk, double prior) {
            if (prior <= 0) return;
            const size_t j = (size_t)i * C + n++;
            cpos[j] = q;
            ccell[j] = cell;
            cblk[j] = blk;
            double lik;
            if (!use_lik) {
                lik = (y.pos_hint < 0 || q == y.pos_hint) ? 1.0 : 0.0;
            } else if (cell >= 0) {
                // y is scored on the map CONDITIONED on this outcome:
                // blocked => cell is an object, moved => cell is not one
                const double* b = &map[cell * L];
                double z = 0;
                for (int l = 0; l < L; ++l) {
                    cond[l] = blk ? (l == Model::kObject ? 1.0 : 0.0) : (l == Model::kObject ? 0.0 : b[l]);
                    z += cond[l];
                }
                for (int l = 0; l < L; ++l) cond[l] /= z;
                lik = likelihood(i, q, y, ignore, cell, cond);
            } else {
                lik = likelihood(i, q, y, ignore);
            }
            cq[j] = prior * lik;
            s[i] += cq[j];
        };
        for (const auto& t : m.trans(p, a)) {
            if (m.blocks() && t.pos != p) {
                const double po = map[t.pos * L + Model::kObject];
                push(t.pos, t.pos, false, t.prob * (1.0 - po));
                push(p, t.pos, true, t.prob * po);
            } else {
                push(t.pos, -1, false, t.prob);
            }
        }
        cn[i] = n;
    };
    auto propose = [&](bool ignore) {
        double tot = 0;
        for (int i = 0; i < K_; ++i) {
            build(i, true, ignore);
            tot += w_[i] * s[i];
        }
        return tot;
    };
    bool use_obs = true;
    if (propose(false) <= 0) {
        ++fallbacks_;
        if (propose(true) <= 0) {
            use_obs = false;
            for (int i = 0; i < K_; ++i) {
                build(i, false, false);
                if (s[i] <= 0 && y.pos_hint >= 0) {  // hint unreachable: snap to it
                    cpos[(size_t)i * C] = y.pos_hint;
                    ccell[(size_t)i * C] = -1;
                    cq[(size_t)i * C] = 1.0;
                    cn[i] = std::max(cn[i], 1);
                }
                s[i] = 1.0;
            }
        }
    }

    // phase 2: sample an outcome, reweight by P(y | path, maps), update maps
    double W = 0;
    double post[8];
    for (int i = 0; i < K_; ++i) {
        const size_t j = (size_t)i * C + rng.categorical(&cq[(size_t)i * C], cn[i]);
        const int q = cpos[j];
        pos_[i] = q;
        w_[i] *= s[i];
        W += w_[i];
        double* map = &maps_[(size_t)i * stride];
        if (ccell[j] >= 0) {  // transition evidence about the attempted cell
            double* b = &map[ccell[j] * L];
            if (cblk[j]) {
                for (int l = 0; l < L; ++l) b[l] = (l == Model::kObject) ? 1.0 : 0.0;
            } else {
                b[Model::kObject] = 0.0;
                double z = 0;
                for (int l = 0; l < L; ++l) z += b[l];
                if (z > 0)
                    for (int l = 0; l < L; ++l) b[l] /= z;
            }
        }
        if (!use_obs) continue;
        for (const auto& fe : m.footprint(q, y.sensor)) {
            const int rv = y.y[fe.off];
            if (rv < 0) continue;
            double* b = &map[fe.cell * L];
            if (cell_posterior(m, fe.off, rv, b, post))
                for (int l = 0; l < L; ++l) b[l] = post[l];
        }
        if (!has_mag) continue;
        MagPosterior mp;  // on the map after the sonar
        mag_eval(m, q, y.mag, mag_cells(m, q, map, nullptr, -1, nullptr), drift_[i], m.cfg().mag_exact, mp);
        for (int j = 0; j < mp.count; ++j) std::copy(mp.post[j], mp.post[j] + L, &map[mp.cell[j] * L]);
        drift_[i] = mp.drift;
    }
    if (W <= 0) {
        for (auto& v : w_) v = 1.0 / K_;
    } else {
        for (auto& v : w_) v /= W;
    }

    // systematic resampling when the effective sample size collapses
    if (ess() < m.cfg().resample_threshold * K_) {
        ++resamples_;
        std::vector<int> npos(K_);
        std::vector<double> nmaps(maps_.size());
        std::vector<MagDrift> ndrift(K_);
        const double step = 1.0 / K_;
        double u = rng.uniform() * step, cum = w_[0];
        int j = 0;
        for (int i = 0; i < K_; ++i) {
            while (u > cum && j < K_ - 1) cum += w_[++j];
            npos[i] = pos_[j];
            ndrift[i] = drift_[j];
            std::copy(maps_.begin() + (size_t)j * stride, maps_.begin() + (size_t)(j + 1) * stride,
                      nmaps.begin() + (size_t)i * stride);
            u += step;
        }
        pos_.swap(npos);
        maps_.swap(nmaps);
        drift_.swap(ndrift);
        std::fill(w_.begin(), w_.end(), step);
    }
    dirty_ = true;
}

double RBPFBelief::expect_next(const Model& m, int a, const CellFn& f) const {
    // per particle, with that particle's own map (keeps position-map coupling)
    const size_t stride = (size_t)m.num_cells * m.L;
    double v = 0;
    for (int i = 0; i < K_; ++i) {
        if (w_[i] <= 0) continue;
        const double* map = &maps_[(size_t)i * stride];
        for (const auto& t : m.trans(pos_[i], a)) v += w_[i] * t.prob * f(t.pos, map);
    }
    return v;
}

int RBPFBelief::sample_state(Rng& rng, std::vector<int8_t>& map) const {
    const int nc = m_->num_cells, L = m_->L;
    const int i = rng.categorical(w_.data(), K_);
    const double* cells = &maps_[(size_t)i * nc * L];
    map.resize(nc);
    for (int k = 0; k < nc; ++k) map[k] = (int8_t)rng.categorical(&cells[(size_t)k * L], L);
    return pos_[i];
}

MagDrift RBPFBelief::mag_drift() const {
    Mix d;
    for (int i = 0; i < K_; ++i) d.add(w_[i], drift_[i]);
    return d.get();
}

double RBPFBelief::ess() const {
    double s = 0;
    for (double v : w_) s += v * v;
    return s > 0 ? 1.0 / s : 0.0;
}

void RBPFBelief::compute_marginals() const {
    if (!dirty_) return;
    const Model& m = *m_;
    const int stride = m.num_cells * m.L;
    mpos_.assign(m.num_cells, 0.0);
    mcells_.assign(stride, 0.0);
    for (int i = 0; i < K_; ++i) {
        mpos_[pos_[i]] += w_[i];
        const double* map = &maps_[(size_t)i * stride];
        for (int j = 0; j < stride; ++j) mcells_[j] += w_[i] * map[j];
    }
    dirty_ = false;
}

const std::vector<double>& RBPFBelief::pos_marginal() const {
    compute_marginals();
    return mpos_;
}

const std::vector<double>& RBPFBelief::cell_marginals() const {
    compute_marginals();
    return mcells_;
}

void RBPFBelief::particles(std::vector<std::pair<int, double>>& out) const {
    out.clear();
    for (int i = 0; i < K_; ++i) out.emplace_back(pos_[i], w_[i]);
}

}  // namespace uuv
