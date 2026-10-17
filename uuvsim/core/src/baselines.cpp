// Baseline policies: random (shielded) and lawnmower (boustrophedon sweep).

#include "planner_util.hpp"

namespace uuv {

namespace {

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

// Sweeps lanes 2r apart: the whole grid, or in a mission only the clearance
// area and then home once it is cleared. Moves along safe paths: the next
// waypoint's cost-to-go field routes around likely mines, and a blocked or
// unreachable waypoint is skipped. Among shield-allowed actions it takes the
// one that lowers the cost-to-go most ("stay" only if nothing better is
// allowed), so it never parks in front of a mine on its lane.
class LawnmowerPolicy final : public Policy {
public:
    explicit LawnmowerPolicy(const Model& m) : m_(m) {
        wps_ = m.mission() ? lane_waypoints(m, m.area_r0(), m.area_r1(), m.area_c0(), m.area_c1())
                           : lane_waypoints(m, 0, m.n - 1, 0, m.n - 1);
    }

    int act(const Belief& b, Rng&) override {
        const FactoredBelief fb = to_factored(m_, b);
        const RootSafety rs = root_safety(m_, b, fb);
        const auto& cells = fb.cell_marginals();
        const int est = fb.map_position();
        constexpr double inf = std::numeric_limits<double>::infinity();

        if (m_.mission() && area_cleared(fb)) {  // go home along the safe path
            if (m_.in_home(est)) return m_.stay_action();
            const std::vector<double> d = safe_distance_field(m_, cells, nearest_cell(m_, est, m_.home_cells()));
            int best = -1;
            for (int a = 0; a < Model::num_actions; ++a) {
                if (!rs.allowed[a] || d[m_.tau(est, a)] == inf) continue;
                if (best < 0 || d[m_.tau(est, a)] < d[m_.tau(est, best)]) best = a;
            }
            if (best >= 0) return best;
        }

        for (size_t tries = 0; tries < wps_.size(); ++tries) {
            if (est == wps_[idx_]) {  // waypoint reached
                idx_ = (idx_ + 1) % wps_.size();
                continue;
            }
            const std::vector<double> d = safe_distance_field(m_, cells, wps_[idx_]);
            if (d[est] == inf) {  // waypoint blocked or cut off: skip it
                idx_ = (idx_ + 1) % wps_.size();
                continue;
            }
            // lowest cost-to-go; ties go to the lane's straight step, else lower risk
            const int straight = step_toward(m_, est, wps_[idx_]);
            int best = -1;
            for (int a = 0; a < Model::num_actions; ++a) {
                if (!rs.allowed[a]) continue;
                if (best < 0) {
                    best = a;
                    continue;
                }
                const double da = d[m_.tau(est, a)], db = d[m_.tau(est, best)];
                if (da < db - 1e-9)
                    best = a;
                else if (da < db + 1e-9 && best != straight && (a == straight || rs.pstrike[a] < rs.pstrike[best]))
                    best = a;
            }
            if (best >= 0) return best;
            break;
        }
        return least_risky(m_, rs);  // nothing reachable
    }
    const char* name() const override { return "lawnmower"; }
    void reset() override { idx_ = 0; }

private:
    const Model& m_;
    std::vector<int> wps_;
    size_t idx_ = 0;
};

}  // namespace

std::unique_ptr<Policy> make_random_policy(const Model& m) { return std::make_unique<RandomPolicy>(m); }
std::unique_ptr<Policy> make_lawnmower_policy(const Model& m) { return std::make_unique<LawnmowerPolicy>(m); }

}  // namespace uuv
