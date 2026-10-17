// Receding-horizon planner ("rh", and "greedy" = depth 1).
//
//   V_d(pi) = min_u [ c(pi,u) + mean_s( Phi(pi_s) - Phi(pi) + beta V_{d-1}(pi_s) ) ]
//
// with pi_s = F(pi, y_s, u), y_s ~ G(.|pi,u) (rh_samples samples), V_0 = the
// leaf evaluator (0 without a value net), Phi = the belief potential
// (information + clearance terms). Sample seeds are shared across actions
// (common random numbers). Actions with identical outcomes (e.g. clipped at a
// wall) are searched once. At the root the safety cost comes from the joint
// belief and actions outside the shield are excluded (RootSafety).

#include "planner_util.hpp"

namespace uuv {

namespace {

class RecedingHorizonPolicy final : public Policy {
public:
    RecedingHorizonPolicy(const Model& m, int depth, const char* nm)
        : m_(m), depth_(depth), name_(nm), eval_(make_evaluator(m)) {}

    int act(const Belief& b, Rng& rng) override {
        const FactoredBelief fb = to_factored(m_, b);
        const RootSafety rs = root_safety(m_, b, fb);
        int best = 0;
        value(fb, depth_, rng.next(), &best, rng, &rs);
        return best;
    }
    const char* name() const override { return name_; }
    bool last_scores(double* q, double* safe) const override {
        for (int a = 0; a < Model::num_actions; ++a) q[a] = last_q_[a], safe[a] = last_safe_[a];
        return true;
    }

private:
    // rs != nullptr marks the root
    double value(const FactoredBelief& b, int d, uint64_t seed, int* best_a, Rng& tie,
                 const RootSafety* rs = nullptr) const {
        const Config& c = m_.cfg();
        constexpr int A = Model::num_actions;
        constexpr double inf = std::numeric_limits<double>::infinity();
        const double Ib = b.potential();

        // rep[a]: first action with the same sensor and the same intended
        // cell from every possible position (a duplicate is searched once)
        int rep[A];
        for (int a = 0; a < A; ++a) {
            rep[a] = a;
            for (int a2 = 0; a2 < a && rep[a] == a; ++a2) {
                if (rep[a2] != a2 || m_.sensor_of(a) != m_.sensor_of(a2)) continue;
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
        for (int a = 0; a < A; ++a) {
            if (rep[a] != a) continue;
            safe[a] = rs ? rs->safe[a] : b.safety(a);
            if (rs && !rs->allowed[a]) {
                q[a] = inf;
                continue;
            }
            double acc = 0;
            for (int s = 0; s < c.rh_samples; ++s) {
                Rng r(hash_seed(seed, s));
                const Obs y = b.sample_observation(a, r);
                FactoredBelief nb = b;
                nb.update(a, y, r);
                double v = nb.potential() - Ib;
                if (mission_done(nb))  // back home with the area cleared: episode ends
                    v -= c.mission_reward;
                else if (d > 1)
                    v += c.beta * value(nb, d - 1, hash_seed(seed, 7919 + s), nullptr, tie);
                else if (eval_)
                    v += c.beta * eval_->value(nb);
                acc += v;
            }
            q[a] = safe[a] + acc / c.rh_samples;
        }
        for (int a = 0; a < A; ++a) q[a] = m_.action_enabled(a) ? q[rep[a]] : inf;
        if (rs)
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
    // root scores of the last decision (diagnostics: Episode.last_scores)
    mutable double last_q_[Model::num_actions] = {}, last_safe_[Model::num_actions] = {};
};

}  // namespace

std::unique_ptr<Policy> make_rh_policy(const Model& m, int depth, const char* name) {
    return std::make_unique<RecedingHorizonPolicy>(m, depth, name);
}

}  // namespace uuv
