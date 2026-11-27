#pragma once
// Internal helpers shared by the planners (not part of the public API).
// One file per planner: baselines.cpp (random, lawnmower),
// receding_horizon.cpp (greedy, rh), mcts.cpp, destination.cpp; shared
// public helpers and the factory live in policy.cpp.

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <memory>
#include <vector>

#include "uuv/policy.hpp"

namespace uuv {

// argmin with random tie-breaking among near-equal values
inline int argmin_ties(const double* q, int n, Rng& rng) {
    double best = std::numeric_limits<double>::infinity();
    for (int i = 0; i < n; ++i) best = std::min(best, q[i]);
    const double tol = 1e-9 * (1.0 + std::abs(best));
    int pick = -1, seen = 0;
    for (int i = 0; i < n; ++i)
        if (q[i] <= best + tol && rng.below(++seen) == 0) pick = i;
    return pick;
}

// grid distance with diagonal moves (number of steps between two cells)
inline int chebyshev(const Model& m, int a, int b) {
    return std::max(std::abs(m.row(a) - m.row(b)), std::abs(m.col(a) - m.col(b)));
}

// Shannon entropy of the agent's prior, per cell. A cell counts as
// "unexplored" while its entropy is at least half of this.
inline double prior_entropy(const Model& m) {
    double h = 0;
    for (double q : m.prior())
        if (q > 0) h -= q * std::log(q);
    return h;
}

// the cell of `cells` closest to `from` (first one on ties); -1 if empty
inline int nearest_cell(const Model& m, int from, const std::vector<int>& cells) {
    int best = -1;
    for (int k : cells)
        if (best < 0 || chebyshev(m, from, k) < chebyshev(m, from, best)) best = k;
    return best;
}

// clearance mission: P(no undeclared mine in the area) has reached the target
inline bool area_cleared(const FactoredBelief& b) {
    return b.log_clear() >= std::log(b.model().cfg().clear_target);
}

// the enabled action with the lowest strike probability (fallback when no
// planned action is available)
inline int least_risky(const Model& m, const RootSafety& rs) {
    int best = 0;
    for (int a = 1; a < m.active_actions(); ++a)
        if (rs.pstrike[a] < rs.pstrike[best]) best = a;
    return best;
}

std::unique_ptr<Policy> make_random_policy(const Model& m);
std::unique_ptr<Policy> make_lawnmower_policy(const Model& m);
std::unique_ptr<Policy> make_rh_policy(const Model& m, int depth, const char* name);
std::unique_ptr<Policy> make_mcts_policy(const Model& m);
std::unique_ptr<Policy> make_dest_policy(const Model& m);
std::unique_ptr<Policy> make_base_policy(const Model& m, bool safe);
std::unique_ptr<Policy> make_abstract_policy(const Model& m);

}  // namespace uuv
