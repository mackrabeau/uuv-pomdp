// Destination planner ("dest", paper.md P13). Candidate options:
//   * every single action,
//   * in a mission: go home, the nearest area cells still to clear (spread
//     >= r apart), and the area's sweep lanes from the current lane on,
//   * frontiers: the nearest unexplored cells outside the area.
// Each option is scored by rollouts over a common window of dest_horizon
// steps (common random numbers across options): follow the option's
// waypoints along safe paths, then the default behaviour (base_action).
// The first action of the cheapest option is executed; replanned every step.
// dest_base (ablation): the rollout default after the waypoints, 0 base_action
// (default), 1 stay, 2 a uniformly random move.
// Policy "base" (ablation): executes base_action itself every step (shield
// filtered, least_risky fallback): the base policy of the rollout algorithm.
// Policy "base_safe": the same targets, but walked along the safe path
// (safe_distance_field, shield filtered) instead of the straight-line step.

#include <algorithm>

#include "planner_util.hpp"

namespace uuv {

namespace {

class DestinationPolicy final : public Policy {
public:
    DestinationPolicy(const Model& m, int base_only) : m_(m), h0_(prior_entropy(m)), base_only_(base_only) {
        if (m.mission() && !m.area_cells().empty()) {
            deficit_ = -std::log(m.cfg().clear_target) / (double)m.area_cells().size();
            sweep_ = lane_waypoints(m, m.area_r0(), m.area_r1(), m.area_c0(), m.area_c1());
        }
    }
    void reset() override { sweep_idx_ = 0; }

    int act(const Belief& b, Rng& rng) override {
        const Config& c = m_.cfg();
        constexpr double inf = std::numeric_limits<double>::infinity();
        const FactoredBelief fb = to_factored(m_, b);
        const RootSafety rs = root_safety(m_, b, fb);
        const int est = fb.map_position();
        const auto& cells = fb.cell_marginals();
        if (base_only_) {  // the base policy alone
            int tgt = -1;
            int a = base_action(fb, &tgt);
            last_choice_ = 0;
            if (base_only_ == 2 && tgt >= 0) {  // base_safe: down the safe path to the same target
                const std::vector<double> f = safe_distance_field(m_, cells, tgt);
                int bestf = -1;
                for (int x = 0; x < Model::num_actions; ++x)
                    if (rs.allowed[x] && f[m_.tau(est, x)] < f[est] && (bestf < 0 || f[m_.tau(est, x)] < f[m_.tau(est, bestf)]))
                        bestf = x;
                if (bestf >= 0) return bestf;
            }
            if (rs.allowed[a]) return a;
            last_choice_ = -1;
            return least_risky(m_, rs);
        }

        struct Cand {
            int first = -1;                           // first action
            std::vector<int> targets;                 // waypoints in order (empty: a single move)
            std::vector<std::vector<double>> fields;  // safe cost-to-go to each waypoint
            int kind = 0;                             // see Policy::last_choice
        };
        std::vector<Cand> cands;
        for (int a = 0; a < m_.active_actions(); ++a) cands.push_back({a, {}, {}});

        // a route of waypoints; the first step is the allowed action that
        // lowers the cost-to-go to the first waypoint most
        auto add_route = [&](const std::vector<int>& route, int kind) {
            Cand cd;
            cd.kind = kind;
            for (int t : route) {
                if (t < 0 || (cd.targets.empty() && t == est)) continue;
                std::vector<double> f = safe_distance_field(m_, cells, t);
                if (f[est] == inf && cd.targets.empty()) continue;  // skip unreachable leading waypoints
                cd.targets.push_back(t);
                cd.fields.push_back(std::move(f));
            }
            if (cd.targets.empty()) return;
            const std::vector<double>& d = cd.fields[0];
            for (int a = 0; a < Model::num_actions; ++a) {
                if (!rs.allowed[a] || d[m_.tau(est, a)] == inf) continue;
                if (cd.first < 0 || d[m_.tau(est, a)] < d[m_.tau(est, cd.first)]) cd.first = a;
            }
            if (cd.first >= 0) cands.push_back(std::move(cd));
        };
        // up to k cells of pool, nearest first, spaced >= r apart
        auto spread = [&](const std::vector<int>& pool, int k) {
            std::vector<int> sorted = pool, out;
            const auto nearer = [&](int x, int y) { return chebyshev(m_, est, x) < chebyshev(m_, est, y); };
            // boundary = "unknown": stable ties (row-major order) so the choice does
            // not depend on far cells in the pool, i.e. on the window size. Other
            // boundaries keep std::sort, so existing results stay bit-identical.
            if (m_.unknown_boundary())
                std::stable_sort(sorted.begin(), sorted.end(), nearer);
            else
                std::sort(sorted.begin(), sorted.end(), nearer);
            for (int x : sorted) {
                if ((int)out.size() >= k) break;
                bool far = true;
                for (int o : out) far &= chebyshev(m_, x, o) >= m_.r;
                if (far) out.push_back(x);
            }
            return out;
        };

        if (m_.mission()) {
            if (!m_.in_home(est)) add_route({nearest_cell(m_, est, m_.home_cells())}, 1);
            std::vector<int> todo;
            for (int k : m_.area_cells())
                if (uncleared(fb, k)) todo.push_back(k);
            for (int t : spread(todo, c.dest_area_targets)) add_route({t}, 2);
            // sweep option: the area's lanes from the current lane end on
            // (progress kept across steps; restarts after a full pass)
            if (c.dest_sweep && !todo.empty() && !sweep_.empty()) {
                if (sweep_idx_ < sweep_.size() && est == sweep_[sweep_idx_]) ++sweep_idx_;
                if (sweep_idx_ >= sweep_.size()) sweep_idx_ = 0;
                add_route(std::vector<int>(sweep_.begin() + sweep_idx_, sweep_.end()), 3);
            }
        }
        if (c.dest_frontier_targets > 0) {
            std::vector<int> fr;
            for (int k = 0; k < m_.num_cells; ++k)
                if (!m_.in_area(k) && fb.cell_entropy(k) >= 0.5 * h0_) fr.push_back(k);
            for (int t : spread(fr, c.dest_frontier_targets)) add_route({t}, 4);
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
        last_choice_ = best >= 0 ? cands[best].kind : -1;
        return best >= 0 ? cands[best].first : least_risky(m_, rs);
    }
    const char* name() const override { return base_only_ == 2 ? "base_safe" : base_only_ ? "base" : "dest"; }
    int last_choice() const override { return last_choice_; }

private:
    // an area cell still to clear: not declared a mine, and its share of the
    // clearance target (-log P_clear budget per cell) not yet reached
    bool uncleared(const FactoredBelief& b, int k) const {
        if (deficit_ <= 0) return false;
        const double pm = b.cell_marginals()[k * m_.L + 1];
        return pm < m_.cfg().declare_p && -std::log(std::max(1e-300, 1.0 - pm)) > deficit_;
    }

    // default behaviour inside rollouts: go home once cleared; else head for
    // the nearest area cell still to clear; else the nearest unexplored cell
    int base_action(const FactoredBelief& b, int* tgt = nullptr) const {
        const int est = b.map_position();
        int target = -1, bd = std::numeric_limits<int>::max();
        auto consider = [&](int k) {  // nearest cell other than est
            const int d = chebyshev(m_, est, k);
            if (d > 0 && d < bd) bd = d, target = k;
            if (tgt) *tgt = target;
        };
        if (m_.mission()) {
            if (area_cleared(b)) {
                if (m_.in_home(est)) return m_.stay_action();
                for (int h : m_.home_cells()) consider(h);
                return step_toward(m_, est, target);
            }
            for (int k : m_.area_cells())
                if (uncleared(b, k)) consider(k);
            if (target >= 0) return step_toward(m_, est, target);
        }
        for (int k = 0; k < m_.num_cells; ++k)
            if (b.cell_entropy(k) >= 0.5 * h0_) consider(k);
        return target >= 0 ? step_toward(m_, est, target) : m_.stay_action();
    }

    // discounted cost of one rollout: first action, then the waypoints (down
    // their cost-to-go fields), then base_action until the window ends or the
    // mission is done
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
                if (a < 0) a = c.dest_base == 0   ? base_action(b)
                               : c.dest_base == 1 ? m_.stay_action()
                                                  : (int)r.below(Model::num_actions - 1);  // a move (not inspect)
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
    double h0_;           // prior entropy per cell ("unexplored" threshold = h0_ / 2)
    double deficit_ = 0;  // per-cell share of -log(clear_target)
    std::vector<int> sweep_;
    size_t sweep_idx_ = 0;
    int last_choice_ = -1;
    int base_only_ = 0;  // 1 base, 2 base_safe
};

}  // namespace

std::unique_ptr<Policy> make_dest_policy(const Model& m) { return std::make_unique<DestinationPolicy>(m, 0); }
std::unique_ptr<Policy> make_base_policy(const Model& m, bool safe) {
    return std::make_unique<DestinationPolicy>(m, safe ? 2 : 1);
}

}  // namespace uuv
