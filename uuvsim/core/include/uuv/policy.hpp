#pragma once
// Policies gamma: belief -> action.
//
//   random     uniform over the 9 actions
//   lawnmower  boustrophedon sweep, steered by the MAP position estimate
//   greedy     receding horizon with depth 1 (one-step lookahead)
//   rh         receding horizon / sparse sampling: exhaustive over actions to
//              depth d, observations sampled from G(.|pi,u) (paper eq. 26
//              truncated at depth d)
//   mcts       Monte Carlo tree search in belief space (PFT-DPW style):
//              UCB over actions, progressive widening over sampled
//              observations, frontier-seeking rollouts. Online: it only
//              plans from the current belief, nothing is precomputed.
//
// All lookahead planners plan on the factored projection of the current
// belief (position marginal x cell marginals), using the paper's stage cost
// c(pi,u) = lambda_exp * (I(pi') - I(pi)) + c_safe(pi,u).

#include <memory>
#include <string>
#include <vector>

#include "uuv/belief.hpp"
#include "uuv/evaluator.hpp"

namespace uuv {

class Policy {
public:
    virtual ~Policy() = default;
    virtual int act(const Belief& b, Rng& rng) = 0;
    virtual const char* name() const = 0;
    virtual void reset() {}
};

// kind: "random" | "lawnmower" | "greedy" | "rh" | "mcts"
std::unique_ptr<Policy> make_policy(const std::string& kind, const Model& m);

std::vector<std::string> policy_kinds();

// ---- building blocks shared by planners (exposed for tests) ----

FactoredBelief to_factored(const Model& m, const Belief& b);

// move one step from `from` toward `to` (8-connected)
int step_toward(const Model& m, int from, int to);

// Root-level safety for the action actually executed: safety cost and
// P(strike) per action, evaluated on the joint belief when
// cfg.safety_eval == "exact_root" (else on marginals), plus the shield's
// allowed set (cfg.shield_delta > 0).
struct RootSafety {
    double safe[Model::num_actions];
    double pstrike[Model::num_actions];
    bool allowed[Model::num_actions];
};
RootSafety root_safety(const Model& m, const Belief& b, const FactoredBelief& fb);

// rollout heuristic: head for the nearest uncertain cell
int frontier_action(const FactoredBelief& b, double eps, Rng& rng);

}  // namespace uuv
