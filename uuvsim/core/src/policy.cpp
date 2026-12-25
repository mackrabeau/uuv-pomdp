// Shared planner helpers (root safety / shield, safe paths, lanes, the
// frontier heuristic) and the policy factory. The planners themselves live in
// baselines.cpp, receding_horizon.cpp, mcts.cpp and destination.cpp.

#include <queue>
#include <stdexcept>

#include "planner_util.hpp"

namespace uuv {

namespace {
inline int sgn(int v) { return (v > 0) - (v < 0); }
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

bool mission_done(const FactoredBelief& b) {
    const Model& m = b.model();
    if (!m.mission()) return false;
    return m.in_home(b.map_position()) && area_cleared(b);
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
    FactoredBelief f(m, b.pos_marginal(), b.cell_marginals());
    f.set_mag_drift(b.mag_drift());
    return f;
}

std::vector<double> safe_distance_field(const Model& m, const std::vector<double>& cells, int target, double block_risk) {
    const Config& c = m.cfg();
    const int nc = m.num_cells, L = m.L;
    constexpr double inf = std::numeric_limits<double>::infinity();
    auto hazard = [&](int k) {
        double hz = L > 1 ? c.mine_trigger * cells[k * L + 1] : 0.0;
        if (c.objects_block && L > 2) hz += cells[k * L + 2];
        return hz;
    };
    // risk counts only above the prior's baseline: every unscanned route
    // carries that baseline, and the sensor scans cells before they are entered
    const auto& q = m.prior();
    double h0 = L > 1 ? c.mine_trigger * q[1] : 0.0;
    if (c.objects_block && L > 2) h0 += q[2];
    // slip-aware entry risk: intending to enter k lands on k w.p. 1 - slip,
    // else on a neighbour of k (paper eq. 4), so a cell next to a likely mine
    // costs more too. Only real mine evidence (P >= path_block) blocks; the
    // shield checks each executed step (unscanned cells are scanned first).
    std::vector<double> h(nc);
    for (int k = 0; k < nc; ++k) h[k] = hazard(k);
    // shield-aware blocking (block_risk finite): P(mine) of cells already
    // mapped (top label >= 0.8); unmapped cells count 0, they are scanned
    // before they are entered
    const bool shield_aware = block_risk < inf && L > 1;
    std::vector<double> pk;
    if (shield_aware) {
        pk.assign(nc, 0.0);
        for (int k = 0; k < nc; ++k) {
            double mx = 0;
            for (int l = 0; l < L; ++l) mx = std::max(mx, cells[k * L + l]);
            if (mx >= 0.8) pk[k] = c.mine_trigger * cells[k * L + 1];
        }
    }
    std::vector<double> enter(nc), d(nc, inf);
    for (int k = 0; k < nc; ++k) {
        double nb = 0, nbk = 0;
        int cnt = 0;
        const int i = m.row(k), j = m.col(k);
        for (int di = -1; di <= 1; ++di)
            for (int dj = -1; dj <= 1; ++dj) {
                const int ii = i + di, jj = j + dj;
                if ((di || dj) && ii >= 0 && jj >= 0 && ii < m.n && jj < m.n) {
                    nb += h[m.cell(ii, jj)], ++cnt;
                    if (shield_aware) nbk += pk[m.cell(ii, jj)];
                }
            }
        const double risk = (1.0 - c.slip) * h[k] + (cnt ? c.slip * nb / cnt : 0.0);
        bool blocked = h[k] >= c.path_block;
        // (the target itself is exempt: the field is also used from the current cell)
        if (shield_aware && k != target && (1.0 - c.slip) * pk[k] + (cnt ? c.slip * nbk / cnt : 0.0) > block_risk)
            blocked = true;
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
    // "unexplored" = entropy at least half the prior's (0.5 log L would only
    // fit the uniform prior: under a sparse prior no cell would qualify)
    const double thresh = 0.5 * prior_entropy(m);
    int best = -1, bestd = std::numeric_limits<int>::max(), seen = 0;
    for (int k = 0; k < m.num_cells; ++k) {
        if (b.cell_entropy(k) < thresh) continue;
        const int d = chebyshev(m, k, est);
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
    for (int a = 0; a < Model::num_actions; ++a) {
        if (a == pick || chebyshev(m, m.tau(est, a), best) >= bestd) continue;
        const double ca = b.safety(a);
        if (ca < pick_c) {
            pick = a;
            pick_c = ca;
        }
    }
    return pick;
}

std::vector<std::string> policy_kinds() { return {"random", "lawnmower", "greedy", "rh", "mcts", "dest", "base", "base_safe", "abstract"}; }

std::unique_ptr<Policy> make_policy(const std::string& kind, const Model& m) {
    if (kind == "random") return make_random_policy(m);
    if (kind == "lawnmower") return make_lawnmower_policy(m);
    if (kind == "greedy") return make_rh_policy(m, 1, "greedy");
    if (kind == "rh") return make_rh_policy(m, m.cfg().rh_depth, "rh");
    if (kind == "mcts") return make_mcts_policy(m);
    if (kind == "dest") return make_dest_policy(m);
    if (kind == "base") return make_base_policy(m, false);
    if (kind == "base_safe") return make_base_policy(m, true);
    if (kind == "abstract") return make_abstract_policy(m);
    throw std::invalid_argument("unknown policy: " + kind + " (random | lawnmower | greedy | rh | mcts | dest | base | base_safe | abstract)");
}

}  // namespace uuv
