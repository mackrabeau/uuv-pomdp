// Monte Carlo tree search over factored beliefs (POMCP-style, with
// progressive widening over sampled observations). Each simulation returns
// a pair of discounted costs (R, C): C = strike probabilities, R = the rest
// (safety without the strike term + potential differences). Plain MCTS
// scalarises them as R + strike_mine * C; CC-POMCP (mcts_cc, Lee et al.
// 2018) instead adapts the weight lambda so that C stays within cc_budget.
// Root parallelisation: c.threads independent trees, statistics pooled.

#include <deque>
#include <stdexcept>
#include <thread>

#include "planner_util.hpp"

namespace uuv {

namespace {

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

std::unique_ptr<Policy> make_mcts_policy(const Model& m) { return std::make_unique<MctsPolicy>(m); }

}  // namespace uuv
