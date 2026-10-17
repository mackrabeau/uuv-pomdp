#include "uuv/policy.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <deque>
#include <limits>
#include <queue>
#include <stdexcept>
#include <thread>

namespace uuv {

namespace {

inline int sgn(int v) { return (v > 0) - (v < 0); }

// argmin with random tie-breaking among near-equal values
int argmin_ties(const double* q, int n, Rng& rng) {
    double best = std::numeric_limits<double>::infinity();
    for (int i = 0; i < n; ++i) best = std::min(best, q[i]);
    const double tol = 1e-9 * (1.0 + std::abs(best));
    int pick = -1, seen = 0;
    for (int i = 0; i < n; ++i) {
        if (q[i] <= best + tol && rng.below(++seen) == 0) pick = i;
    }
    return pick;
}

// ----------------------------------------------------------------------

class RandomPolicy final : public Policy {
public:
    explicit RandomPolicy(const Model& m) : m_(m) {}
    int act(const Belief& b, Rng& rng) override {
        if (m_.cfg().shield_delta <= 0) return rng.below(m_.active_actions());
        const RootSafety rs = root_safety(m_, b, to_factored(m_, b));
        int ok[Model::num_actions], n = 0;
        for (int a = 0; a < Model::num_actions; ++a)
            if (rs.allowed[a]) ok[n++] = a;
        return ok[rng.below(n)];
    }
    const char* name() const override { return "random"; }

private:
    const Model& m_;
};

// ----------------------------------------------------------------------

}  // namespace

std::vector<int> lane_waypoints(const Model& m, int r0, int r1, int c0, int c1) {
    // boustrophedon lanes 2r apart (neighbouring swaths just overlap); a band
    // no taller than one swath gets a single lane through its middle row
    std::vector<int> rows, wps;
    const int h = r1 - r0 + 1;
    if (h <= 2 * m.r + 1) {
        rows.push_back(r0 + (h - 1) / 2);
    } else {
        const int spacing = std::max(1, 2 * m.r);
        for (int i = r0 + std::min(m.r, h - 1);; i += spacing) {
            rows.push_back(std::min(i, r1));
            if (i + m.r >= r1) break;
        }
    }
    for (size_t li = 0; li < rows.size(); ++li) {
        const int a = (li % 2 == 0) ? c0 : c1;
        const int b = c0 + c1 - a;
        wps.push_back(m.cell(rows[li], a));
        wps.push_back(m.cell(rows[li], b));
    }
    return wps;
}

namespace {

class LawnmowerPolicy final : public Policy {
public:
    // whole grid; in a mission only the clearance area, then home once cleared
    explicit LawnmowerPolicy(const Model& m) : m_(m) {
        wps_ = m.mission() ? lane_waypoints(m, m.area_r0(), m.area_r1(), m.area_c0(), m.area_c1())
                           : lane_waypoints(m, 0, m.n - 1, 0, m.n - 1);
    }
    // Follows the lanes along safe paths: the next waypoint's cost-to-go
    // field routes around likely mines; a blocked or unreachable waypoint is
    // skipped. Among shield-allowed actions it takes the one that lowers the
    // cost-to-go most ("stay" only if nothing better is allowed), so it can
    // no longer park in front of a mine on its lane.
    int act(const Belief& b, Rng&) override {
        const auto& pos = b.pos_marginal();
        const auto& cells = b.cell_marginals();
        const int est = int(std::max_element(pos.begin(), pos.end()) - pos.begin());
        const FactoredBelief fb = to_factored(m_, b);
        const RootSafety rs = root_safety(m_, b, fb);
        constexpr double inf = std::numeric_limits<double>::infinity();
        if (m_.mission() && fb.log_clear() >= std::log(m_.cfg().clear_target)) {
            // area cleared: return home along the safe path
            if (m_.in_home(est)) return m_.stay_action();
            int home = -1;
            double hd = inf;
            for (int h : m_.home_cells()) {
                const double d = std::max(std::abs(m_.row(h) - m_.row(est)), std::abs(m_.col(h) - m_.col(est)));
                if (d < hd) hd = d, home = h;
            }
            const std::vector<double> d = safe_distance_field(m_, cells, home);
            int best = -1;
            for (int a = 0; a < Model::num_actions; ++a) {
                if (!rs.allowed[a] || d[m_.tau(est, a)] == inf) continue;
                if (best < 0 || d[m_.tau(est, a)] < d[m_.tau(est, best)]) best = a;
            }
            if (best >= 0) return best;
        }
        for (size_t tries = 0; tries < wps_.size(); ++tries) {
            if (est == wps_[idx_]) {
                idx_ = (idx_ + 1) % wps_.size();
                continue;
            }
            const std::vector<double> d = safe_distance_field(m_, cells, wps_[idx_]);
            if (d[est] == inf) {  // waypoint blocked or cut off: skip it
                idx_ = (idx_ + 1) % wps_.size();
                continue;
            }
            const int straight = step_toward(m_, est, wps_[idx_]);
            int best = -1;
            for (int a = 0; a < Model::num_actions; ++a) {
                if (!rs.allowed[a]) continue;
                const double da = d[m_.tau(est, a)];
                if (best < 0) {
                    best = a;
                    continue;
                }
                const double db = d[m_.tau(est, best)];
                if (da < db - 1e-9) {
                    best = a;
                } else if (da < db + 1e-9 && best != straight) {  // tie: the lane's straight step, else lower risk
                    if (a == straight || rs.pstrike[a] < rs.pstrike[best]) best = a;
                }
            }
            if (best >= 0) return best;
            break;
        }
        // nothing reachable: least risky action
        int best = 0;
        for (int a = 1; a < m_.active_actions(); ++a)
            if (rs.pstrike[a] < rs.pstrike[best]) best = a;
        return best;
    }
    const char* name() const override { return "lawnmower"; }
    void reset() override { idx_ = 0; }

private:
    const Model& m_;
    std::vector<int> wps_;
    size_t idx_ = 0;
};

// ----------------------------------------------------------------------
// Destination planner: options = single moves + "go home" + area targets +
// frontiers, each scored by rollouts over a common window (paper.md P13).

namespace {

double cell_entropy_of(const double* b, int L) {
    double h = 0;
    for (int l = 0; l < L; ++l)
        if (b[l] > 0) h -= b[l] * std::log(b[l]);
    return h;
}

int chebyshev(const Model& m, int a, int b) {
    return std::max(std::abs(m.row(a) - m.row(b)), std::abs(m.col(a) - m.col(b)));
}

}  // namespace

class DestinationPolicy final : public Policy {
public:
    explicit DestinationPolicy(const Model& m) : m_(m) {
        for (double q : m.prior())
            if (q > 0) h0_ -= q * std::log(q);
        if (m.mission() && !m.area_cells().empty()) {
            deficit_ = -std::log(m.cfg().clear_target) / (double)m.area_cells().size();
            sweep_ = lane_waypoints(m, m.area_r0(), m.area_r1(), m.area_c0(), m.area_c1());
        }
    }
    void reset() override { sweep_idx_ = 0; }

    int act(const Belief& b, Rng& rng) override {
        const Config& c = m_.cfg();
        constexpr int A = Model::num_actions;
        constexpr double inf = std::numeric_limits<double>::infinity();
        const FactoredBelief fb = to_factored(m_, b);
        const RootSafety rs = root_safety(m_, b, fb);
        const int est = fb.map_position();
        const auto& cells = fb.cell_marginals();
        const int L = m_.L;

        struct Cand {
            int first = -1;                         // first action
            std::vector<int> targets;               // waypoints in order (empty: a single move)
            std::vector<std::vector<double>> fields;  // safe cost-to-go to each waypoint
        };
        std::vector<Cand> cands;
        for (int a = 0; a < m_.active_actions(); ++a) cands.push_back({a, {}, {}});

        auto first_step = [&](const std::vector<double>& d) {
            int best = -1;
            for (int a = 0; a < A; ++a) {
                if (!rs.allowed[a]) continue;
                const double v = d[m_.tau(est, a)];
                if (v == inf) continue;
                if (best < 0 || v < d[m_.tau(est, best)]) best = a;
            }
            return best;
        };
        auto add_route = [&](const std::vector<int>& route) {
            Cand cd;
            for (int t : route) {
                if (t < 0 || (cd.targets.empty() && t == est)) continue;
                std::vector<double> f = safe_distance_field(m_, cells, t);
                if (f[est] == inf && cd.targets.empty()) continue;  // skip unreachable leading waypoints
                cd.targets.push_back(t);
                cd.fields.push_back(std::move(f));
            }
            if (cd.targets.empty()) return;
            cd.first = first_step(cd.fields[0]);
            if (cd.first >= 0) cands.push_back(std::move(cd));
        };
        auto add_target = [&](int t) { add_route({t}); };
        // nearest cells (by Chebyshev distance) satisfying pred, spaced >= r apart
        auto spread = [&](const std::vector<int>& pool, int k) {
            std::vector<int> sorted = pool, out;
            std::sort(sorted.begin(), sorted.end(),
                      [&](int x, int y) { return chebyshev(m_, est, x) < chebyshev(m_, est, y); });
            for (int x : sorted) {
                if ((int)out.size() >= k) break;
                bool far = true;
                for (int o : out) far &= chebyshev(m_, x, o) >= m_.r;
                if (far) out.push_back(x);
            }
            return out;
        };

        if (m_.mission()) {
            int home = -1;
            for (int h : m_.home_cells())
                if (home < 0 || chebyshev(m_, est, h) < chebyshev(m_, est, home)) home = h;
            if (!m_.in_home(est)) add_target(home);
            std::vector<int> todo;
            for (int k : m_.area_cells())
                if (uncleared(&cells[k * L])) todo.push_back(k);
            for (int t : spread(todo, c.dest_area_targets)) add_target(t);
            // sweep option: the area's lanes from the current lane end on
            // (progress kept across steps; restarts after a full pass)
            if (!todo.empty() && !sweep_.empty()) {
                if (sweep_idx_ < sweep_.size() && est == sweep_[sweep_idx_]) ++sweep_idx_;
                if (sweep_idx_ >= sweep_.size()) sweep_idx_ = 0;
                add_route(std::vector<int>(sweep_.begin() + sweep_idx_, sweep_.end()));
            }
        }
        if (c.dest_frontier_targets > 0) {
            std::vector<int> fr;
            for (int k = 0; k < m_.num_cells; ++k)
                if (!m_.in_area(k) && cell_entropy_of(&cells[k * L], L) >= 0.5 * h0_) fr.push_back(k);
            for (int t : spread(fr, c.dest_frontier_targets)) add_target(t);
        }

        // score every candidate with common random numbers
        const uint64_t seed = rng.next();
        const double I0 = fb.potential();
        int best = -1;
        double bestq = inf;
        for (size_t ci = 0; ci < cands.size(); ++ci) {
            const Cand& cd = cands[ci];
            if (!rs.allowed[cd.first]) continue;
            double acc = 0;
            for (int s = 0; s < c.dest_samples; ++s) {
                Rng r(hash_seed(seed, s));
                acc += rollout(fb, I0, cd.first, cd.targets, cd.fields, rs.safe[cd.first], r);
            }
            const double q = acc / c.dest_samples;
            if (q < bestq) bestq = q, best = (int)ci;
        }
        last_target_ = best >= 0 && !cands[best].targets.empty() ? cands[best].targets[0] : -1;
        if (best >= 0) return cands[best].first;
        int a0 = 0;  // nothing allowed scored: least risky
        for (int a = 1; a < m_.active_actions(); ++a)
            if (rs.pstrike[a] < rs.pstrike[a0]) a0 = a;
        return a0;
    }
    const char* name() const override { return "dest"; }

private:
    bool uncleared(const double* b) const {
        if (deficit_ <= 0) return false;
        const double pm = b[1];
        return pm < m_.cfg().declare_p && -std::log(std::max(1e-300, 1.0 - pm)) > deficit_;
    }

    // default behaviour inside rollouts: go home once cleared; else head for
    // the nearest area cell still to clear; else the nearest unexplored cell
    int base_action(const FactoredBelief& b) const {
        const int est = b.map_position();
        const auto& cells = b.cell_marginals();
        const int L = m_.L;
        int target = -1, bd = std::numeric_limits<int>::max();
        auto consider = [&](int k) {
            const int d = chebyshev(m_, est, k);
            if (d > 0 && d < bd) bd = d, target = k;
        };
        if (m_.mission()) {
            if (b.log_clear() >= std::log(m_.cfg().clear_target)) {
                if (m_.in_home(est)) return m_.stay_action();
                for (int h : m_.home_cells()) consider(h);
                return step_toward(m_, est, target);
            }
            for (int k : m_.area_cells())
                if (uncleared(&cells[k * L])) consider(k);
            if (target >= 0) return step_toward(m_, est, target);
        }
        for (int k = 0; k < m_.num_cells; ++k)
            if (cell_entropy_of(&cells[k * L], L) >= 0.5 * h0_) consider(k);
        return target >= 0 ? step_toward(m_, est, target) : m_.stay_action();
    }

    double rollout(FactoredBelief b, double I, int first, const std::vector<int>& targets,
                   const std::vector<std::vector<double>>& fields, double first_safe, Rng& r) const {
        const Config& c = m_.cfg();
        double total = 0, disc = 1;
        size_t k = 0;  // current waypoint; k == targets.size(): default behaviour
        for (int step = 0; step < c.dest_horizon; ++step) {
            int a = -1;
            if (step == 0) {
                a = first;
            } else {
                const int est = b.map_position();
                while (k < targets.size() && est == targets[k]) ++k;
                if (k < targets.size()) {
                    const std::vector<double>& field = fields[k];
                    a = m_.stay_action();
                    double bd = field[est];
                    for (int x = 0; x < Model::num_actions; ++x) {
                        const double v = field[m_.tau(est, x)];
                        if (v < bd) bd = v, a = x;
                    }
                    if (a == m_.stay_action()) k = targets.size(), a = -1;  // stuck: give up the route
                }
                if (a < 0) a = base_action(b);
            }
            const double cs = step == 0 ? first_safe : b.safety(a);
            const Obs y = b.sample_observation(a, r);
            b.update(a, y, r);
            const double I2 = b.potential();
            total += disc * (cs + (I2 - I));
            I = I2;
            if (mission_done(b)) {
                total -= disc * c.mission_reward;
                break;
            }
            disc *= c.beta;
        }
        return total;
    }

    const Model& m_;
    double h0_ = 0, deficit_ = 0;
    int last_target_ = -1;
    std::vector<int> sweep_;
    size_t sweep_idx_ = 0;
};

// ----------------------------------------------------------------------

class RecedingHorizonPolicy final : public Policy {
public:
    RecedingHorizonPolicy(const Model& m, int depth, const char* nm)
        : m_(m), depth_(depth), name_(nm), eval_(make_evaluator(m)) {}

    int act(const Belief& b, Rng& rng) override {
        const Config& c = m_.cfg();
        const FactoredBelief fb = to_factored(m_, b);
        const RootSafety rs = root_safety(m_, b, fb);
        const uint64_t seed = rng.next();
        int best = 0;
        if (c.rh_time_ms <= 0 || depth_ == 1) {
            value(fb, depth_, seed, &best, rng, true, false, &rs);
            return best;
        }
        // iterative deepening: go one ply deeper while the predicted cost of
        // the next depth (last depth x observed branching) fits the budget
        using clk = std::chrono::steady_clock;
        const auto t0 = clk::now();
        double prev_ms = 0;
        for (int d = 1; d <= 8; ++d) {
            const auto t1 = clk::now();
            int a = 0;
            value(fb, d, seed, &a, rng, true, false, &rs);
            best = a;
            const double el = std::chrono::duration<double, std::milli>(clk::now() - t1).count();
            const double total = std::chrono::duration<double, std::milli>(clk::now() - t0).count();
            const double branch = prev_ms > 0 ? el / prev_ms : double(Model::num_actions * c.rh_samples);
            prev_ms = std::max(el, 1e-3);
            if (total + el * branch > c.rh_time_ms) break;
        }
        return best;
    }
    const char* name() const override { return name_; }

private:
    // V_d(pi) = min_u [ c_safe(pi,u) + mean_s( lambda (I(pi_s) - I(pi)) + beta V_{d-1}(pi_s) ) ]
    // with pi_s = F(pi, y_s, u), y_s ~ G(.|pi,u), and V_0 = leaf evaluator.
    // Sample seeds are shared across actions (common random numbers).
    //  * actions with identical outcomes (clipped at a wall) are searched once
    //  * below the root, clearly unsafe actions can be pruned (rh_prune)
    //  * a leaf whose position belief is still "noisy" is extended one ply
    //    (quiescence, rh_quiesce)
    //  * at the root, the safety cost comes from the joint belief and actions
    //    outside the shield are excluded (RootSafety)
    double value(const FactoredBelief& b, int d, uint64_t seed, int* best_a, Rng& tie, bool root,
                 bool extended, const RootSafety* rs = nullptr) const {
        const Config& c = m_.cfg();
        constexpr int A = Model::num_actions;
        const double Ib = b.potential();

        int rep[A];
        for (int a = 0; a < A; ++a) {
            rep[a] = a;
            for (int a2 = 0; a2 < a && rep[a] == a; ++a2) {
                if (rep[a2] != a2) continue;
                bool same = m_.sensor_of(a) == m_.sensor_of(a2);
                if (same)
                for (int p : b.support())
                    if (m_.tau(p, a) != m_.tau(p, a2)) {
                        same = false;
                        break;
                    }
                if (same) rep[a] = a2;
            }
        }
        double safe[A], q[A];
        double min_safe = std::numeric_limits<double>::infinity();
        for (int a = 0; a < A; ++a)
            if (rep[a] == a) min_safe = std::min(min_safe, safe[a] = (rs ? rs->safe[a] : b.safety(a)));

        for (int a = 0; a < A; ++a) {
            if (rep[a] != a) continue;
            if (rs && !rs->allowed[a]) {
                q[a] = std::numeric_limits<double>::infinity();
                continue;
            }
            if (!root && c.rh_prune > 0 && safe[a] > min_safe + c.rh_prune) {
                q[a] = std::numeric_limits<double>::infinity();
                continue;
            }
            double acc = 0;
            for (int s = 0; s < c.rh_samples; ++s) {
                Rng r(hash_seed(seed, s));
                const Obs y = b.sample_observation(a, r);
                FactoredBelief nb = b;
                nb.update(a, y, r);
                double v = nb.potential() - Ib;
                const uint64_t child = hash_seed(seed, 7919 + s);
                if (mission_done(nb))  // returned home with the area cleared: episode ends
                    v -= c.mission_reward;
                else if (d > 1)
                    v += c.beta * value(nb, d - 1, child, nullptr, tie, false, extended);
                else if (c.rh_quiesce > 0 && !extended && nb.pos_entropy() > c.rh_quiesce)
                    v += c.beta * value(nb, 1, child, nullptr, tie, false, true);
                else if (eval_)
                    v += c.beta * eval_->value(nb);
                acc += v;
            }
            q[a] = safe[a] + acc / c.rh_samples;
        }
        for (int a = 0; a < A; ++a) q[a] = m_.action_enabled(a) ? q[rep[a]] : std::numeric_limits<double>::infinity();
        if (root)
            for (int a = 0; a < A; ++a) {
                last_q_[a] = q[a];
                last_safe_[a] = safe[rep[a]];
            }
        const int a = argmin_ties(q, A, tie);
        if (best_a) *best_a = a;
        return q[a];
    }

    const Model& m_;
    int depth_;
    const char* name_;
    std::shared_ptr<const Evaluator> eval_;
    mutable double last_q_[Model::num_actions] = {}, last_safe_[Model::num_actions] = {};

public:
    bool last_scores(double* q, double* safe) const override {
        for (int a = 0; a < Model::num_actions; ++a) q[a] = last_q_[a], safe[a] = last_safe_[a];
        return true;
    }
};

// ----------------------------------------------------------------------

struct RC {
    double r = 0, c = 0;
};

// Immediate (R, C) costs of action a at a factored belief: C = P(mine at the
// reached cell), R = the rest of the safety cost (+ info term added by caller)
inline RC immediate(const Model& m, const FactoredBelief& b, int a) {
    RC x;
    x.c = strike_prob(m, b, a);
    x.r = b.safety(a) - m.cfg().strike_mine * x.c;
    return x;
}

class MctsTree {
public:
    MctsTree(const Model& m, FactoredBelief root, std::shared_ptr<const Evaluator> ev, const RootSafety* rs,
             double lambda, double c_hat)
        : m_(m), c_(m.cfg()), eval_(std::move(ev)), rs_(rs), lambda_(lambda), c_hat_(c_hat) {
        const double I = root.potential();
        nodes_.emplace_back(std::move(root), I);
    }

    void run(int sims, Rng& rng) {
        for (int s = 0; s < sims; ++s) {
            simulate(0, c_.mcts_depth, rng);
            if (c_.mcts_cc) update_lambda(s + 1);
        }
    }

    double lambda() const { return lambda_; }
    double weight() const { return c_.mcts_cc ? lambda_ : c_.strike_mine; }

    void root_stats(int* N, double* QR, double* QC) const {
        for (int a = 0; a < Model::num_actions; ++a) {
            N[a] = nodes_[0].act[a].N;
            QR[a] = nodes_[0].act[a].QR;
            QC[a] = nodes_[0].act[a].QC;
        }
    }

    void root_children(RootInfo& ri) const {
        const BNode& r = nodes_[0];
        const int C = kFeatureChannels, nc = m_.num_cells;
        ri.child_feat.assign((size_t)Model::num_actions * C * nc, 0.0f);
        std::vector<float> f;
        for (int a = 0; a < Model::num_actions; ++a) {
            const ANode& an = r.act[a];
            ri.cR[a] = an.cR;
            ri.cC[a] = an.cC;
            ri.has_child[a] = !an.kids.empty();
            if (an.kids.empty()) continue;
            ri.child_cR[a] = an.cR + an.kcost[0];
            belief_features(nodes_[an.kids[0]].b, f);
            std::copy(f.begin(), f.end(), ri.child_feat.begin() + (size_t)a * C * nc);
        }
    }

private:
    struct ANode {
        int N = 0;
        double QR = 0, QC = 0;  // running means of discounted (R, C) cost-to-go
        double cR = 0, cC = 0;  // immediate costs (R without the info term)
        bool init = false;
        std::vector<int> kids;      // child belief nodes (sampled observations)
        std::vector<double> kcost;  // Phi(child) - Phi(parent)
    };
    struct BNode {
        BNode(FactoredBelief&& fb, double I) : b(std::move(fb)), I(I) {}
        FactoredBelief b;
        double I;
        int N = 0;
        ANode act[Model::num_actions];
    };

    bool ok(int a, bool root) const { return m_.action_enabled(a) && (!root || !rs_ || rs_->allowed[a]); }
    double scal(const ANode& an) const { return an.QR + weight() * an.QC; }

    // greedy root action on the scalarised value (kappa = 0), shield-allowed
    int greedy_root() const {
        int best = -1;
        for (int a = 0; a < Model::num_actions; ++a) {
            const ANode& an = nodes_[0].act[a];
            if (!ok(a, true) || an.N == 0) continue;
            if (best < 0 || scal(an) < scal(nodes_[0].act[best])) best = a;
        }
        return best;
    }

    void update_lambda(int n) {
        const int a = greedy_root();
        if (a < 0) return;
        const double alpha = c_.cc_alpha / std::pow((double)n, 0.6);
        lambda_ = std::clamp(lambda_ + alpha * (nodes_[0].act[a].QC - c_hat_), 0.0, c_.cc_lambda_max);
    }

    int select(BNode& nd, Rng& rng, bool root) const {
        int unvisited[Model::num_actions], nu = 0;
        for (int a = 0; a < Model::num_actions; ++a)
            if (ok(a, root) && nd.act[a].N == 0) unvisited[nu++] = a;
        if (nu > 0) return unvisited[rng.below(nu)];
        double lo = std::numeric_limits<double>::infinity(), hi = -lo;
        for (int a = 0; a < Model::num_actions; ++a) {
            if (!ok(a, root)) continue;
            lo = std::min(lo, scal(nd.act[a]));
            hi = std::max(hi, scal(nd.act[a]));
        }
        const double scale = c_.ucb_c * std::max(hi - lo, 1e-6);
        const double logN = std::log((double)nd.N);
        double score[Model::num_actions];
        for (int a = 0; a < Model::num_actions; ++a)
            score[a] = ok(a, root) ? scal(nd.act[a]) - scale * std::sqrt(logN / nd.act[a].N)
                                   : std::numeric_limits<double>::infinity();
        return argmin_ties(score, Model::num_actions, rng);
    }

    RC leaf(const FactoredBelief& b) const {
        RC v;
        if (eval_) eval_->values(b, &v.r, &v.c);
        return v;
    }

    RC rollout(FactoredBelief b, double I, int depth, Rng& rng) const {
        RC total;
        double disc = 1;
        for (int d = 0; d < depth; ++d) {
            const int a = frontier_action(b, c_.rollout_eps, rng);
            const RC im = immediate(m_, b, a);
            const Obs y = b.sample_observation(a, rng);
            b.update(a, y, rng);
            const double I2 = b.potential();
            total.r += disc * (im.r + (I2 - I));
            total.c += disc * im.c;
            I = I2;
            disc *= c_.beta;
        }
        const RC v = leaf(b);  // beta^depth V(leaf)
        total.r += disc * v.r;
        total.c += disc * v.c;
        return total;
    }

    RC simulate(int idx, int depth, Rng& rng) {
        if (depth == 0) return leaf(nodes_[idx].b);
        BNode& nd = nodes_[idx];  // deque: references survive emplace_back
        const int a = select(nd, rng, idx == 0);
        ANode& an = nd.act[a];
        if (!an.init) {
            if (idx == 0 && rs_) {  // joint-belief safety at the root
                an.cC = rs_->pstrike[a];
                an.cR = rs_->safe[a] - c_.strike_mine * an.cC;
            } else {
                const RC im = immediate(m_, nd.b, a);
                an.cR = im.r;
                an.cC = im.c;
            }
            an.init = true;
        }
        RC fut;
        double kc;
        if ((double)an.kids.size() < c_.pw_k * std::pow(an.N + 1.0, c_.pw_alpha)) {
            const Obs y = nd.b.sample_observation(a, rng);
            FactoredBelief nb = nd.b;
            nb.update(a, y, rng);
            const double I2 = nb.potential();
            kc = I2 - nd.I;
            nodes_.emplace_back(std::move(nb), I2);
            const int kid = (int)nodes_.size() - 1;
            an.kids.push_back(kid);
            an.kcost.push_back(kc);
            const int rd = std::min(depth - 1, c_.rollout_depth);
            fut = rollout(nodes_[kid].b, I2, rd, rng);
        } else {
            const int j = rng.below((int)an.kids.size());
            kc = an.kcost[j];
            fut = simulate(an.kids[j], depth - 1, rng);
        }
        RC total;
        total.r = an.cR + kc + c_.beta * fut.r;
        total.c = an.cC + c_.beta * fut.c;
        nd.N += 1;
        an.N += 1;
        an.QR += (total.r - an.QR) / an.N;
        an.QC += (total.c - an.QC) / an.N;
        return total;
    }

    const Model& m_;
    const Config& c_;
    std::shared_ptr<const Evaluator> eval_;
    const RootSafety* rs_;
    double lambda_, c_hat_;
    std::deque<BNode> nodes_;
};

class MctsPolicy final : public Policy {
public:
    explicit MctsPolicy(const Model& m)
        : m_(m), eval_(make_evaluator(m)), lambda_(m.cfg().cc_lambda0), c_hat_(m.cfg().cc_budget) {
        if (m.cfg().mcts_cc && eval_ && !eval_->has_cost_head())
            throw std::invalid_argument("mcts_cc needs a two-head value net (or eval=none)");
    }

    int act(const Belief& b, Rng& rng) override {
        const Config& c = m_.cfg();
        constexpr int A = Model::num_actions;
        const FactoredBelief root = to_factored(m_, b);
        const RootSafety rs = root_safety(m_, b, root);
        const int T = std::max(1, std::min(c.threads, c.mcts_sims));
        std::vector<int> N(T * A);
        std::vector<double> QR(T * A), QC(T * A), lam(T);
        std::vector<uint64_t> seeds(T);
        for (auto& s : seeds) s = rng.next();
        RootInfo info;
        auto work = [&](int t) {
            const int sims = c.mcts_sims / T + (t < c.mcts_sims % T ? 1 : 0);
            Rng r(seeds[t]);
            MctsTree tree(m_, root, eval_, &rs, lambda_, c_hat_);
            tree.run(sims, r);
            tree.root_stats(&N[t * A], &QR[t * A], &QC[t * A]);
            lam[t] = tree.lambda();
            if (t == 0 && c.record_root) tree.root_children(info);
        };
        if (T == 1) {
            work(0);
        } else {
            std::vector<std::thread> pool;
            for (int t = 0; t < T; ++t) pool.emplace_back(work, t);
            for (auto& th : pool) th.join();
        }
        // root parallelisation: pool visit counts and visit-weighted means
        double sN[A] = {}, sR[A] = {}, sC[A] = {};
        for (int t = 0; t < T; ++t)
            for (int a = 0; a < A; ++a) {
                sN[a] += N[t * A + a];
                sR[a] += N[t * A + a] * QR[t * A + a];
                sC[a] += N[t * A + a] * QC[t * A + a];
            }
        if (c.mcts_cc) {
            double l = 0;
            for (double v : lam) l += v;
            lambda_ = l / T;
        }
        const double w = c.mcts_cc ? lambda_ : c.strike_mine;
        auto q = [&](int a) { return (sR[a] + w * sC[a]) / std::max(1.0, sN[a]); };
        int best = -1;
        for (int a = 0; a < A; ++a) {
            if (!rs.allowed[a]) continue;
            if (best < 0) {
                best = a;
                continue;
            }
            if (c.mcts_cc) {
                // CC-POMCP: greedy on the scalarised value (deterministic policy)
                if (sN[a] > 0 && (sN[best] == 0 || q(a) < q(best))) best = a;
            } else if (sN[a] > sN[best] || (sN[a] == sN[best] && q(a) < q(best))) {
                best = a;
            }
        }
        if (c.mcts_cc)  // admissible cost for the next step (Lee et al. Alg. 1)
            c_hat_ = std::max(0.0, (c_hat_ - rs.pstrike[best]) / c.beta);
        if (c.record_root) {
            info.chosen = best;
            info.lambda = w;
            for (int a = 0; a < A; ++a) {
                info.N[a] = (int)sN[a];
                info.QR[a] = sR[a] / std::max(1.0, sN[a]);
                info.QC[a] = sC[a] / std::max(1.0, sN[a]);
            }
            info_ = std::move(info);
        }
        return best;
    }
    void reset() override {
        lambda_ = m_.cfg().cc_lambda0;
        c_hat_ = m_.cfg().cc_budget;
        info_ = RootInfo{};
    }
    const char* name() const override { return m_.cfg().mcts_cc ? "ccmcts" : "mcts"; }
    double cc_lambda() const override { return m_.cfg().mcts_cc ? lambda_ : 0.0; }
    double cc_hat() const override { return m_.cfg().mcts_cc ? c_hat_ : 0.0; }
    const RootInfo* root_info() const override { return m_.cfg().record_root ? &info_ : nullptr; }

private:
    const Model& m_;
    std::shared_ptr<const Evaluator> eval_;
    double lambda_, c_hat_;
    RootInfo info_;
};

}  // namespace

// ----------------------------------------------------------------------

bool mission_done(const FactoredBelief& b) {
    const Model& m = b.model();
    if (!m.mission()) return false;
    return m.in_home(b.map_position()) && b.log_clear() >= std::log(m.cfg().clear_target);
}

RootSafety root_safety(const Model& m, const Belief& b, const FactoredBelief& fb) {
    const Config& c = m.cfg();
    const bool joint = c.safety_eval == "exact_root";
    RootSafety rs;
    double pmin = std::numeric_limits<double>::infinity();
    for (int a = 0; a < Model::num_actions; ++a) {
        rs.safe[a] = joint ? safety_cost_joint(m, b, a) : fb.safety(a);
        rs.pstrike[a] = strike_prob(m, joint ? b : static_cast<const Belief&>(fb), a);
        if (m.action_enabled(a)) pmin = std::min(pmin, rs.pstrike[a]);
    }
    bool any = false;
    for (int a = 0; a < Model::num_actions; ++a) {
        rs.allowed[a] = m.action_enabled(a) && (c.shield_delta <= 0 || rs.pstrike[a] <= c.shield_delta);
        any |= rs.allowed[a];
    }
    if (!any)  // nothing meets the bound: allow only the least risky action(s)
        for (int a = 0; a < Model::num_actions; ++a)
            rs.allowed[a] = m.action_enabled(a) && rs.pstrike[a] <= pmin + 1e-12;
    return rs;
}

FactoredBelief to_factored(const Model& m, const Belief& b) {
    if (auto f = dynamic_cast<const FactoredBelief*>(&b)) return *f;
    return FactoredBelief(m, b.pos_marginal(), b.cell_marginals());
}

std::vector<double> safe_distance_field(const Model& m, const std::vector<double>& cells, int target) {
    const Config& c = m.cfg();
    const int nc = m.num_cells, L = m.L;
    constexpr double inf = std::numeric_limits<double>::infinity();
    auto hazard = [&](int k) {
        double hz = L > 1 ? cells[k * L + 1] : 0.0;
        if (c.objects_block && L > 2) hz += cells[k * L + 2];
        return hz;
    };
    // risk counts only above the prior's baseline: every unscanned route
    // carries that baseline, and the sensor scans cells before they are entered
    const auto& q = m.prior();
    double h0 = L > 1 ? q[1] : 0.0;
    if (c.objects_block && L > 2) h0 += q[2];
    // slip-aware entry risk: intending to enter k lands on k w.p. 1 - slip,
    // else on a neighbour of k (paper eq. 4), so a cell next to a likely mine
    // costs more too. Only real mine evidence (P >= path_block) blocks; the
    // shield checks each executed step (unscanned cells are scanned first).
    std::vector<double> h(nc);
    for (int k = 0; k < nc; ++k) h[k] = hazard(k);
    std::vector<double> enter(nc), d(nc, inf);
    for (int k = 0; k < nc; ++k) {
        double nb = 0;
        int cnt = 0;
        const int i = m.row(k), j = m.col(k);
        for (int di = -1; di <= 1; ++di)
            for (int dj = -1; dj <= 1; ++dj) {
                const int ii = i + di, jj = j + dj;
                if ((di || dj) && ii >= 0 && jj >= 0 && ii < m.n && jj < m.n) nb += h[m.cell(ii, jj)], ++cnt;
            }
        const double risk = (1.0 - c.slip) * h[k] + (cnt ? c.slip * nb / cnt : 0.0);
        const bool blocked = h[k] >= c.path_block;
        enter[k] = blocked ? inf : 1.0 + c.path_risk_weight * std::max(0.0, risk - h0);
    }
    if (enter[target] == inf) return d;
    // reverse Dijkstra: d(k) = cost of the cells entered on the way to target
    using QE = std::pair<double, int>;
    std::priority_queue<QE, std::vector<QE>, std::greater<QE>> pq;
    d[target] = 0.0;
    pq.push({0.0, target});
    while (!pq.empty()) {
        const auto [dk, k] = pq.top();
        pq.pop();
        if (dk > d[k]) continue;
        const int i = m.row(k), j = m.col(k);
        for (int di = -1; di <= 1; ++di)
            for (int dj = -1; dj <= 1; ++dj) {
                if (!di && !dj) continue;
                const int ii = i + di, jj = j + dj;
                if (ii < 0 || jj < 0 || ii >= m.n || jj >= m.n) continue;
                const int q = m.cell(ii, jj);
                const double nd = dk + enter[k];  // q -> k enters k
                if (enter[k] == inf || nd >= d[q]) continue;
                d[q] = nd;
                pq.push({nd, q});
            }
    }
    return d;
}

int step_toward(const Model& m, int from, int to) {
    const int di = sgn(m.row(to) - m.row(from));
    const int dj = sgn(m.col(to) - m.col(from));
    return m.action_index(di, dj);
}

int frontier_action(const FactoredBelief& b, double eps, Rng& rng) {
    if (rng.uniform() < eps) return rng.below(b.model().active_actions());
    const Model& m = b.model();
    const int est = b.map_position();
    // "unexplored" = entropy at least half the prior's. (Was 0.5 log L, which
    // equals this only for the uniform prior; under a sparse prior every
    // cell fell below it and the rollouts became random walks.)
    double h0 = 0;
    for (double q : m.prior())
        if (q > 0) h0 -= q * std::log(q);
    const double thresh = 0.5 * h0;
    int best = -1, bestd = std::numeric_limits<int>::max(), seen = 0;
    const int ei = m.row(est), ej = m.col(est);
    for (int k = 0; k < m.num_cells; ++k) {
        if (b.cell_entropy(k) < thresh) continue;
        const int d = std::max(std::abs(m.row(k) - ei), std::abs(m.col(k) - ej));
        if (d == 0) continue;
        if (d < bestd) {
            bestd = d;
            best = k;
            seen = 1;
        } else if (d == bestd && rng.below(++seen) == 0) {
            best = k;
        }
    }
    if (best < 0) return rng.below(m.active_actions());
    // among the moves that get closer to the target, take the safest
    int pick = step_toward(m, est, best);
    double pick_c = b.safety(pick);
    const int ti = m.row(best), tj = m.col(best);
    for (int a = 0; a < Model::num_actions; ++a) {
        const int q = m.tau(est, a);
        const int d = std::max(std::abs(m.row(q) - ti), std::abs(m.col(q) - tj));
        if (d >= bestd || a == pick) continue;
        const double ca = b.safety(a);
        if (ca < pick_c) {
            pick = a;
            pick_c = ca;
        }
    }
    return pick;
}

std::vector<std::string> policy_kinds() { return {"random", "lawnmower", "greedy", "rh", "mcts", "dest"}; }

std::unique_ptr<Policy> make_policy(const std::string& kind, const Model& m) {
    if (kind == "random") return std::make_unique<RandomPolicy>(m);
    if (kind == "lawnmower") return std::make_unique<LawnmowerPolicy>(m);
    if (kind == "greedy") return std::make_unique<RecedingHorizonPolicy>(m, 1, "greedy");
    if (kind == "rh") return std::make_unique<RecedingHorizonPolicy>(m, m.cfg().rh_depth, "rh");
    if (kind == "mcts") return std::make_unique<MctsPolicy>(m);
    if (kind == "dest") return std::make_unique<DestinationPolicy>(m);
    throw std::invalid_argument("unknown policy: " + kind + " (random | lawnmower | greedy | rh | mcts | dest)");
}

}  // namespace uuv
