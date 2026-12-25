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

#include <limits>
#include <memory>
#include <string>
#include <vector>

#include "uuv/belief.hpp"
#include "uuv/evaluator.hpp"

namespace uuv {

// Root statistics of the last MCTS decision (cfg.record_root): per action
// the visit count, Q_R / Q_C estimates, immediate costs, and the features of
// one sampled child belief. Training data for the value net's ranking loss.
struct RootInfo {
    int chosen = -1;
    double lambda = 0;
    int N[Model::num_actions] = {};
    double QR[Model::num_actions] = {}, QC[Model::num_actions] = {}, cR[Model::num_actions] = {}, cC[Model::num_actions] = {};
    bool has_child[Model::num_actions] = {};
    double child_cR[Model::num_actions] = {};      // immediate R cost of that sampled child (cR + info term)
    std::vector<float> child_feat;  // num_actions x C x n x n
};

// Safe path planner: cost-to-go to `target` from every cell over the belief
// map (cell marginals, n^2 x L), 8-connected, entering cell k costs
// 1 + path_risk_weight * P(hazard at k); cells with P(hazard) >= path_block
// are impassable (infinite). Hazard = mine, plus object when objects block.
// block_risk (default off): cells whose slip-weighted mine-strike risk on
// entry, from already mapped cells, exceeds it are impassable too (pass the
// shield bound so routes avoid steps the shield would refuse).
std::vector<double> safe_distance_field(const Model& m, const std::vector<double>& cells, int target,
                                        double block_risk = std::numeric_limits<double>::infinity());
// boustrophedon lane-end waypoints covering rows r0..r1, columns c0..c1
std::vector<int> lane_waypoints(const Model& m, int r0, int r1, int c0, int c1);

class Policy {
public:
    virtual ~Policy() = default;
    virtual int act(const Belief& b, Rng& rng) = 0;
    virtual const char* name() const = 0;
    // CC-POMCP state (0 for other policies)
    virtual double cc_lambda() const { return 0.0; }
    virtual double cc_hat() const { return 0.0; }
    virtual const RootInfo* root_info() const { return nullptr; }
    // per-action root scores of the last decision (rh only; diagnostics):
    // q = safety + mean(info cost + beta * future), safe = safety part
    virtual bool last_scores(double* /*q*/, double* /*safe*/) const { return false; }
    // dest / abstract (diagnostics): kind of the winning candidate of the last decision,
    // dest: 0 single action, 1 go home, 2 area target, 3 sweep, 4 frontier, 5 check a contact;
    // abstract: 1 go home, 5 go region, 6 relocalize, 7 scan (stay), 8 inspect, 9 clear region; -1 otherwise
    virtual int last_choice() const { return -1; }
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
// planning-side mission end: MAP position in home and the area cleared
bool mission_done(const FactoredBelief& b);

// rollout heuristic: head for the nearest uncertain cell
int frontier_action(const FactoredBelief& b, double eps, Rng& rng);

}  // namespace uuv
