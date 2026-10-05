#include "uuv/policy.hpp"

#include <algorithm>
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

class RandomPolicy final : public Policy {
public:
    int act(const Belief&, Rng& rng) override { return rng.below(Model::num_actions); }
    const char* name() const override { return "random"; }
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
        return step_toward(m_, est, wps_[idx_]);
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
    RecedingHorizonPolicy(const Model& m, int depth, const char* nm) : m_(m), depth_(depth), name_(nm) {}

    int act(const Belief& b, Rng& rng) override {
        const FactoredBelief fb = to_factored(m_, b);
        int best = 0;
        value(fb, depth_, rng.next(), &best, rng);
        return best;
    }
    const char* name() const override { return name_; }

private:
    // V_d(pi) = min_u [ c_safe(pi,u) + mean_s( lambda (I(pi_s) - I(pi)) + beta V_{d-1}(pi_s) ) ]
    // with pi_s = F(pi, y_s, u), y_s ~ G(.|pi,u). Sample seeds are shared
    // across actions (common random numbers) to sharpen comparisons.
    double value(const FactoredBelief& b, int d, uint64_t seed, int* best_a, Rng& tie) const {
        const Config& c = m_.cfg();
        const double Ib = b.info(c.info);
        double q[Model::num_actions];
        for (int a = 0; a < Model::num_actions; ++a) {
            double acc = 0;
            for (int s = 0; s < c.rh_samples; ++s) {
                Rng r(hash_seed(seed, s));
                const Obs y = b.sample_observation(a, r);
                FactoredBelief nb = b;
                nb.update(a, y, r);
                double v = c.lambda_exp * (nb.info(c.info) - Ib);
                if (d > 1) v += c.beta * value(nb, d - 1, hash_seed(seed, 7919 + s), nullptr, tie);
                acc += v;
            }
            q[a] = b.safety(a) + acc / c.rh_samples;
        }
        const int a = argmin_ties(q, Model::num_actions, tie);
        if (best_a) *best_a = a;
        return q[a];
    }

    const Model& m_;
    int depth_;
    const char* name_;
};

// ----------------------------------------------------------------------

class MctsTree {
public:
    MctsTree(const Model& m, FactoredBelief root) : m_(m), c_(m.cfg()) {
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

    int select(BNode& nd, Rng& rng) const {
        int unvisited[Model::num_actions], nu = 0;
        for (int a = 0; a < Model::num_actions; ++a)
            if (nd.act[a].N == 0) unvisited[nu++] = a;
        if (nu > 0) return unvisited[rng.below(nu)];
        double lo = std::numeric_limits<double>::infinity(), hi = -lo;
        for (const auto& an : nd.act) {
            lo = std::min(lo, an.Q);
            hi = std::max(hi, an.Q);
        }
        const double scale = c_.ucb_c * std::max(hi - lo, 1e-6);
        const double logN = std::log((double)nd.N);
        double score[Model::num_actions];
        for (int a = 0; a < Model::num_actions; ++a)
            score[a] = nd.act[a].Q - scale * std::sqrt(logN / nd.act[a].N);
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
        return total;
    }

    double simulate(int idx, int depth, Rng& rng) {
        if (depth == 0) return 0.0;
        BNode& nd = nodes_[idx];  // deque: references survive emplace_back
        const int a = select(nd, rng);
        ANode& an = nd.act[a];
        if (!an.init) {
            an.csafe = nd.b.safety(a);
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
    std::deque<BNode> nodes_;
};

class MctsPolicy final : public Policy {
public:
    explicit MctsPolicy(const Model& m) : m_(m) {}

    int act(const Belief& b, Rng& rng) override {
        const Config& c = m_.cfg();
        const FactoredBelief root = to_factored(m_, b);
        const int T = std::max(1, std::min(c.threads, c.mcts_sims));
        std::vector<double> N(T * Model::num_actions), Q(T * Model::num_actions);
        std::vector<uint64_t> seeds(T);
        for (auto& s : seeds) s = rng.next();
        auto work = [&](int t) {
            const int sims = c.mcts_sims / T + (t < c.mcts_sims % T ? 1 : 0);
            Rng r(seeds[t]);
            MctsTree tree(m_, root);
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
        int best = 0;
        for (int a = 1; a < Model::num_actions; ++a) {
            if (sN[a] > sN[best] || (sN[a] == sN[best] && sQ[a] / std::max(1.0, sN[a]) < sQ[best] / std::max(1.0, sN[best])))
                best = a;
        }
        return best;
    }
    const char* name() const override { return "mcts"; }

private:
    const Model& m_;
};

}  // namespace

// ----------------------------------------------------------------------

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
    if (kind == "random") return std::make_unique<RandomPolicy>();
    if (kind == "lawnmower") return std::make_unique<LawnmowerPolicy>(m);
    if (kind == "greedy") return std::make_unique<RecedingHorizonPolicy>(m, 1, "greedy");
    if (kind == "rh") return std::make_unique<RecedingHorizonPolicy>(m, m.cfg().rh_depth, "rh");
    if (kind == "mcts") return std::make_unique<MctsPolicy>(m);
    throw std::invalid_argument("unknown policy: " + kind + " (random | lawnmower | greedy | rh | mcts)");
}

}  // namespace uuv
