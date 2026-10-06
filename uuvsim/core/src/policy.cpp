#include "uuv/policy.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <deque>
#include <limits>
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

// Shield for baselines without their own lookahead: keep the intended action
// if allowed, else the allowed action whose intended cell is closest to the
// intended one (ties: lower strike probability).
int shield_action(const Model& m, const RootSafety& rs, int est, int intended) {
    if (rs.allowed[intended]) return intended;
    const int ti = m.row(m.tau(est, intended)), tj = m.col(m.tau(est, intended));
    int best = -1;
    for (int a = 0; a < Model::num_actions; ++a) {
        if (!rs.allowed[a]) continue;
        if (best < 0) {
            best = a;
            continue;
        }
        auto dist = [&](int x) {
            const int q = m.tau(est, x);
            return std::max(std::abs(m.row(q) - ti), std::abs(m.col(q) - tj));
        };
        if (dist(a) < dist(best) || (dist(a) == dist(best) && rs.pstrike[a] < rs.pstrike[best])) best = a;
    }
    return best;
}

class RandomPolicy final : public Policy {
public:
    explicit RandomPolicy(const Model& m) : m_(m) {}
    int act(const Belief& b, Rng& rng) override {
        if (m_.cfg().shield_delta <= 0) return rng.below(Model::num_actions);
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

class LawnmowerPolicy final : public Policy {
public:
    explicit LawnmowerPolicy(const Model& m) : m_(m) {
        // lanes 2r apart so neighbouring sensor swaths just overlap
        const int spacing = std::max(1, 2 * m.r);
        std::vector<int> rows;
        for (int i = std::min(m.r, m.n - 1);; i += spacing) {
            rows.push_back(std::min(i, m.n - 1));
            if (i + m.r >= m.n - 1) break;
        }
        for (size_t li = 0; li < rows.size(); ++li) {
            const int a = (li % 2 == 0) ? 0 : m.n - 1;
            const int b = m.n - 1 - a;
            wps_.push_back(m.cell(rows[li], a));
            wps_.push_back(m.cell(rows[li], b));
        }
    }
    int act(const Belief& b, Rng&) override {
        const auto& pos = b.pos_marginal();
        const int est = int(std::max_element(pos.begin(), pos.end()) - pos.begin());
        if (est == wps_[idx_]) idx_ = (idx_ + 1) % wps_.size();
        const int a = step_toward(m_, est, wps_[idx_]);
        if (m_.cfg().shield_delta <= 0) return a;
        return shield_action(m_, root_safety(m_, b, to_factored(m_, b)), est, a);
    }
    const char* name() const override { return "lawnmower"; }
    void reset() override { idx_ = 0; }

private:
    const Model& m_;
    std::vector<int> wps_;
    size_t idx_ = 0;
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
        const double Ib = b.info(c.info);

        int rep[A];
        for (int a = 0; a < A; ++a) {
            rep[a] = a;
            for (int a2 = 0; a2 < a && rep[a] == a; ++a2) {
                if (rep[a2] != a2) continue;
                bool same = true;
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
                double v = c.lambda_exp * (nb.info(c.info) - Ib);
                const uint64_t child = hash_seed(seed, 7919 + s);
                if (d > 1)
                    v += c.beta * value(nb, d - 1, child, nullptr, tie, false, extended);
                else if (c.rh_quiesce > 0 && !extended && nb.pos_entropy() > c.rh_quiesce)
                    v += c.beta * value(nb, 1, child, nullptr, tie, false, true);
                else if (eval_)
                    v += c.beta * eval_->value(nb);
                acc += v;
            }
            q[a] = safe[a] + acc / c.rh_samples;
        }
        for (int a = 0; a < A; ++a) q[a] = q[rep[a]];
        const int a = argmin_ties(q, A, tie);
        if (best_a) *best_a = a;
        return q[a];
    }

    const Model& m_;
    int depth_;
    const char* name_;
    std::shared_ptr<const Evaluator> eval_;
};

// ----------------------------------------------------------------------

class MctsTree {
public:
    MctsTree(const Model& m, FactoredBelief root, std::shared_ptr<const Evaluator> ev, const RootSafety* rs)
        : m_(m), c_(m.cfg()), eval_(std::move(ev)), rs_(rs) {
        const double I = root.info(c_.info);
        nodes_.emplace_back(std::move(root), I);
    }

    void run(int sims, Rng& rng) {
        for (int s = 0; s < sims; ++s) simulate(0, c_.mcts_depth, rng);
    }

    void root_stats(double* N, double* Q) const {
        for (int a = 0; a < Model::num_actions; ++a) {
            N[a] = nodes_[0].act[a].N;
            Q[a] = nodes_[0].act[a].Q;
        }
    }

private:
    struct ANode {
        int N = 0;
        double Q = 0;        // running mean of discounted cost-to-go
        double csafe = 0;
        bool init = false;
        std::vector<int> kids;      // child belief nodes (sampled observations)
        std::vector<double> kcost;  // lambda * (I(child) - I(parent))
    };
    struct BNode {
        BNode(FactoredBelief&& fb, double I) : b(std::move(fb)), I(I) {}
        FactoredBelief b;
        double I;
        int N = 0;
        ANode act[Model::num_actions];
    };

    // at the root (idx 0) only shield-allowed actions are considered
    int select(BNode& nd, Rng& rng, bool root) const {
        auto ok = [&](int a) { return !root || !rs_ || rs_->allowed[a]; };
        int unvisited[Model::num_actions], nu = 0;
        for (int a = 0; a < Model::num_actions; ++a)
            if (ok(a) && nd.act[a].N == 0) unvisited[nu++] = a;
        if (nu > 0) return unvisited[rng.below(nu)];
        double lo = std::numeric_limits<double>::infinity(), hi = -lo;
        for (int a = 0; a < Model::num_actions; ++a) {
            if (!ok(a)) continue;
            lo = std::min(lo, nd.act[a].Q);
            hi = std::max(hi, nd.act[a].Q);
        }
        const double scale = c_.ucb_c * std::max(hi - lo, 1e-6);
        const double logN = std::log((double)nd.N);
        double score[Model::num_actions];
        for (int a = 0; a < Model::num_actions; ++a)
            score[a] = ok(a) ? nd.act[a].Q - scale * std::sqrt(logN / nd.act[a].N)
                             : std::numeric_limits<double>::infinity();
        return argmin_ties(score, Model::num_actions, rng);
    }

    double rollout(FactoredBelief b, double I, int depth, Rng& rng) const {
        double total = 0, disc = 1;
        for (int d = 0; d < depth; ++d) {
            const int a = frontier_action(b, c_.rollout_eps, rng);
            double cost = b.safety(a);
            const Obs y = b.sample_observation(a, rng);
            b.update(a, y, rng);
            const double I2 = b.info(c_.info);
            cost += c_.lambda_exp * (I2 - I);
            I = I2;
            total += disc * cost;
            disc *= c_.beta;
        }
        if (eval_) total += disc * eval_->value(b);  // beta^depth V(leaf)
        return total;
    }

    double simulate(int idx, int depth, Rng& rng) {
        if (depth == 0) return eval_ ? eval_->value(nodes_[idx].b) : 0.0;
        BNode& nd = nodes_[idx];  // deque: references survive emplace_back
        const int a = select(nd, rng, idx == 0);
        ANode& an = nd.act[a];
        if (!an.init) {
            an.csafe = (idx == 0 && rs_) ? rs_->safe[a] : nd.b.safety(a);
            an.init = true;
        }
        double total;
        if ((double)an.kids.size() < c_.pw_k * std::pow(an.N + 1.0, c_.pw_alpha)) {
            const Obs y = nd.b.sample_observation(a, rng);
            FactoredBelief nb = nd.b;
            nb.update(a, y, rng);
            const double I2 = nb.info(c_.info);
            const double kc = c_.lambda_exp * (I2 - nd.I);
            nodes_.emplace_back(std::move(nb), I2);
            const int kid = (int)nodes_.size() - 1;
            an.kids.push_back(kid);
            an.kcost.push_back(kc);
            const int rd = std::min(depth - 1, c_.rollout_depth);
            total = an.csafe + kc + c_.beta * rollout(nodes_[kid].b, I2, rd, rng);
        } else {
            const int j = rng.below((int)an.kids.size());
            total = an.csafe + an.kcost[j] + c_.beta * simulate(an.kids[j], depth - 1, rng);
        }
        nd.N += 1;
        an.N += 1;
        an.Q += (total - an.Q) / an.N;
        return total;
    }

    const Model& m_;
    const Config& c_;
    std::shared_ptr<const Evaluator> eval_;
    const RootSafety* rs_;
    std::deque<BNode> nodes_;
};

class MctsPolicy final : public Policy {
public:
    explicit MctsPolicy(const Model& m) : m_(m), eval_(make_evaluator(m)) {}

    int act(const Belief& b, Rng& rng) override {
        const Config& c = m_.cfg();
        const FactoredBelief root = to_factored(m_, b);
        const RootSafety rs = root_safety(m_, b, root);
        const int T = std::max(1, std::min(c.threads, c.mcts_sims));
        std::vector<double> N(T * Model::num_actions), Q(T * Model::num_actions);
        std::vector<uint64_t> seeds(T);
        for (auto& s : seeds) s = rng.next();
        auto work = [&](int t) {
            const int sims = c.mcts_sims / T + (t < c.mcts_sims % T ? 1 : 0);
            Rng r(seeds[t]);
            MctsTree tree(m_, root, eval_, &rs);
            tree.run(sims, r);
            tree.root_stats(&N[t * Model::num_actions], &Q[t * Model::num_actions]);
        };
        if (T == 1) {
            work(0);
        } else {
            std::vector<std::thread> pool;
            for (int t = 0; t < T; ++t) pool.emplace_back(work, t);
            for (auto& th : pool) th.join();
        }
        // root parallelisation: pool visit counts, visit-weighted mean costs
        double sN[Model::num_actions] = {}, sQ[Model::num_actions] = {};
        for (int t = 0; t < T; ++t)
            for (int a = 0; a < Model::num_actions; ++a) {
                sN[a] += N[t * Model::num_actions + a];
                sQ[a] += N[t * Model::num_actions + a] * Q[t * Model::num_actions + a];
            }
        int best = -1;
        for (int a = 0; a < Model::num_actions; ++a) {
            if (!rs.allowed[a]) continue;
            if (best < 0) {
                best = a;
                continue;
            }
            if (sN[a] > sN[best] || (sN[a] == sN[best] && sQ[a] / std::max(1.0, sN[a]) < sQ[best] / std::max(1.0, sN[best])))
                best = a;
        }
        return best;
    }
    const char* name() const override { return "mcts"; }

private:
    const Model& m_;
    std::shared_ptr<const Evaluator> eval_;
};

}  // namespace

// ----------------------------------------------------------------------

RootSafety root_safety(const Model& m, const Belief& b, const FactoredBelief& fb) {
    const Config& c = m.cfg();
    const bool joint = c.safety_eval == "exact_root";
    RootSafety rs;
    double pmin = std::numeric_limits<double>::infinity();
    for (int a = 0; a < Model::num_actions; ++a) {
        rs.safe[a] = joint ? safety_cost_joint(m, b, a) : fb.safety(a);
        rs.pstrike[a] = strike_prob(m, joint ? b : static_cast<const Belief&>(fb), a);
        pmin = std::min(pmin, rs.pstrike[a]);
    }
    bool any = false;
    for (int a = 0; a < Model::num_actions; ++a) {
        rs.allowed[a] = c.shield_delta <= 0 || rs.pstrike[a] <= c.shield_delta;
        any |= rs.allowed[a];
    }
    if (!any)  // nothing meets the bound: allow only the least risky action(s)
        for (int a = 0; a < Model::num_actions; ++a) rs.allowed[a] = rs.pstrike[a] <= pmin + 1e-12;
    return rs;
}

FactoredBelief to_factored(const Model& m, const Belief& b) {
    if (auto f = dynamic_cast<const FactoredBelief*>(&b)) return *f;
    return FactoredBelief(m, b.pos_marginal(), b.cell_marginals());
}

int step_toward(const Model& m, int from, int to) {
    const int di = sgn(m.row(to) - m.row(from));
    const int dj = sgn(m.col(to) - m.col(from));
    return m.action_index(di, dj);
}

int frontier_action(const FactoredBelief& b, double eps, Rng& rng) {
    if (rng.uniform() < eps) return rng.below(Model::num_actions);
    const Model& m = b.model();
    const int est = b.map_position();
    const double thresh = 0.5 * std::log((double)m.L);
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
    if (best < 0) return rng.below(Model::num_actions);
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

std::vector<std::string> policy_kinds() { return {"random", "lawnmower", "greedy", "rh", "mcts"}; }

std::unique_ptr<Policy> make_policy(const std::string& kind, const Model& m) {
    if (kind == "random") return std::make_unique<RandomPolicy>(m);
    if (kind == "lawnmower") return std::make_unique<LawnmowerPolicy>(m);
    if (kind == "greedy") return std::make_unique<RecedingHorizonPolicy>(m, 1, "greedy");
    if (kind == "rh") return std::make_unique<RecedingHorizonPolicy>(m, m.cfg().rh_depth, "rh");
    if (kind == "mcts") return std::make_unique<MctsPolicy>(m);
    throw std::invalid_argument("unknown policy: " + kind + " (random | lawnmower | greedy | rh | mcts)");
}

}  // namespace uuv
