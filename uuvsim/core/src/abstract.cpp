// Abstract (macro-action) planner ("abstract").
// Plans over macro-actions instead of primitive moves, with no hand-coded
// sweep or default policy:
//   Go(j)       follow the safe path to region j's best sensing point (the
//               reachable cell whose sensor footprint covers the most
//               uncertainty and uncleared area); Go(own region) = scan here
//   Clear(j)    the same, aiming only at area cells still to clear (offered
//               for every region that has some; Go is ranked by total
//               uncertainty, which favours unexplored water over a few
//               stubborn area cells)
//   GoHome      safe path to the nearest home cell (mission); terminal in the
//               simulations (going home ends the mission: no later cost;
//               arriving with the area not cleared forfeits mission_reward)
//   Relocalize  go where the position gets pinned down: within sensor range
//               of a confidently mapped mine / object, or home (abs_reloc)
//   Scan        stay one step (sonar)
//   Inspect     walk next to the nearest area cell that the sonar has looked
//               at but not cleared, then inspect once (cfg.inspect)
//   InspectCluster (abs_inspect_cluster, default off): the same, but keeps
//               going: after each inspect it retargets to the nearest
//               seen-but-uncleared area cell of the same region, until none
//               is left (cleared or declared) or abs_macro_len steps
// Relocalize is offered only when H_pos > abs_reloc_hpos (0: always).
// Regions are abs_region x abs_region blocks; the root offers Go for the
// abs_regions_k regions with the most sensing value per distance.
// abs_commit: a chosen travel macro runs to its end before the next search
// (PUMA, He, Brunskill & Roy 2010); replanning every step dithers between
// macros.
// Search: open-loop MCTS (UCB over the root's fixed macro list at every node
// of a tree over macro sequences, depth abs_depth). Each simulation runs the
// macros on a copy of the factored belief with sampled observations, so the
// macro effects come from the real filter. Simulations run on abs_scenarios
// determinized worlds (position + map drawn from the belief, DESPOT-style),
// and every root macro is evaluated on each of them with the same noise
// (common random numbers): without this, the clearance term's swings when a
// simulated mine shows up drown the differences between macros. Cost = the stage cost (safety +
// effort + potential difference, -mission_reward on mission end), discounted
// per primitive step (semi-MDP). Replans every step and executes the first
// primitive action of the most visited root macro.

#include <algorithm>

#include "planner_util.hpp"

namespace uuv {

namespace {

enum Kind { GO = 0, HOME = 1, RELOC = 2, SCAN = 3, INSPECT = 4, CLEAR = 5, ICLUSTER = 6 };
constexpr int kChoice[] = {5, 1, 6, 7, 8, 9, 10};  // Policy::last_choice codes
constexpr double kInf = std::numeric_limits<double>::infinity();

struct Scenario {
    std::vector<int8_t> map;
    int pos = 0;
    MagTruth mag;
};

struct Macro {
    int kind;
    int region = -1;  // GO / CLEAR / ICLUSTER
};

// where a macro goes, decided on a belief: the target cell and the safe
// cost-to-go field to it (empty field: no travel, act in place)
struct Plan {
    bool ok = false;     // macro applicable on this belief
    int target = -1;
    bool inspect = false;  // inspect on arrival
    std::vector<double> field;
};

class AbstractPolicy final : public Policy {
public:
    explicit AbstractPolicy(const Model& m) : m_(m), h0_(prior_entropy(m)) {
        const int s = std::max(1, m.cfg().abs_region);
        nr_ = (m.n + s - 1) / s;
        regions_.resize(nr_ * nr_);
        reg_of_.resize(m.num_cells);
        for (int k = 0; k < m.num_cells; ++k) {
            reg_of_[k] = (m.row(k) / s) * nr_ + m.col(k) / s;
            regions_[reg_of_[k]].push_back(k);
        }
        if (m.cfg().abs_shield_paths && m.cfg().shield_delta > 0) block_risk_ = m.cfg().shield_delta;
        if (m.mission() && !m.area_cells().empty())
            deficit_ = -std::log(m.cfg().clear_target) / (double)m.area_cells().size();
        const auto& q = m.prior();
        haz0_ = m.L > 1 ? q[1] : 0.0;
        if (m.cfg().objects_block && m.L > 2) haz0_ += q[2];
    }

    int act(const Belief& b, Rng& rng) override {
        const Config& c = m_.cfg();
        const FactoredBelief fb = to_factored(m_, b);
        const RootSafety rs = root_safety(m_, b, fb);
        const int est = fb.map_position();

        // committed macro (abs_commit): keep following it until it ends
        if (commit_.active) {
            const int a = continue_commit(fb, rs, est);
            if (a >= 0) return a;
            commit_.active = false;
        }

        // root macro list (fixed for this decision, so the open-loop tree is
        // consistent across simulations)
        macros_.clear();
        if (m_.mission()) macros_.push_back({HOME});
        if (c.abs_reloc && (c.abs_reloc_hpos <= 0 || shannon_pos(fb.pos_marginal()) > c.abs_reloc_hpos))
            macros_.push_back({RELOC});
        macros_.push_back({SCAN});
        if (c.inspect) macros_.push_back({INSPECT});
        if (c.inspect && c.abs_inspect_cluster) {
            const int cell = inspect_cell(fb, est, -1);
            if (cell >= 0) macros_.push_back({ICLUSTER, reg_of_[cell]});
        }
        {
            const std::vector<double> v = sense_value(fb);
            const std::vector<double> reach = field_to(fb, est);
            std::vector<std::pair<double, int>> ranked;
            for (int j = 0; j < (int)regions_.size(); ++j) {
                double tot = 0;
                for (int k : regions_[j]) tot += v[k];
                if (tot < 0.5) continue;  // nothing left to learn there
                const int sp = sensing_point(fb, v, j, reach);
                if (sp < 0) continue;  // no reachable cell sees it
                const double d = chebyshev(m_, est, sp) / (2.0 * m_.r + 1.0);
                ranked.push_back({-tot / (1.0 + d), j});
            }
            std::sort(ranked.begin(), ranked.end());
            for (int i = 0; i < (int)ranked.size() && i < c.abs_regions_k; ++i)
                macros_.push_back({GO, ranked[i].second});
            // Clear(j) for every region that still holds area cells to clear
            for (int j = 0; j < (int)regions_.size(); ++j) {
                bool any = false;
                for (int k : regions_[j]) any |= m_.in_area(k) && uncleared(fb, k);
                if (any) macros_.push_back({CLEAR, j});
            }
        }

        // root plans and first actions (shield-filtered)
        const int A = (int)macros_.size();
        root_plan_.assign(A, Plan{});
        root_first_.assign(A, -1);
        for (int i = 0; i < A; ++i) {
            root_plan_[i] = plan(fb, macros_[i]);
            if (!root_plan_[i].ok) continue;
            int a = first_action(fb, root_plan_[i]);
            if (!rs.allowed[a]) a = allowed_step(est, root_plan_[i], rs);
            root_first_[i] = a;
        }

        // scenarios (DESPOT-style determinization): a true position and a
        // full map drawn from the belief. Every root macro is evaluated on
        // every scenario with the same noise stream (common random numbers),
        // so differences between macros are not swamped by where the mines
        // happen to be.
        const uint64_t seed = rng.next();
        const int S = c.abs_scenarios;
        std::vector<Scenario> scen(S);
        for (int s = 0; s < S; ++s) {
            Rng r(hash_seed(seed, 1000003ULL + s));
            scen[s] = sample_scenario(fb, r);
        }
        std::vector<int> avail;
        for (int i = 0; i < A; ++i)
            if (root_first_[i] >= 0) avail.push_back(i);

        // open-loop MCTS over macro sequences: first a round robin (each
        // root macro once per scenario), then UCB at the root as well
        nodes_.clear();
        nodes_.emplace_back(A);
        const double I0 = fb.potential();
        const int nA = (int)avail.size();
        const int sims = nA ? std::max(c.abs_sims, S * nA) : 0;
        for (int k = 0; k < sims; ++k) {
            const bool rr = k < S * nA;
            const int s = rr ? k / nA : k % S;
            Rng r(hash_seed(seed, (uint64_t)s));
            simulate(fb, I0, rs, scen[s], rr ? avail[k % nA] : -1, r);
        }
        const Node& root = nodes_[0];
        int best = -1;
        for (int i : avail)
            if (root.N[i] > 0 && (best < 0 || root.Q[i] < root.Q[best])) best = i;
        last_choice_ = best >= 0 ? kChoice[macros_[best].kind] : -1;
        if (best < 0) return least_risky(m_, rs);
        const Plan& bp = root_plan_[best];
        const bool travel = bp.ok && !bp.field.empty();
        const bool cluster = macros_[best].kind == ICLUSTER;
        commit_.active = c.abs_commit && (travel || cluster);
        commit_.target = bp.target;
        commit_.inspect = bp.inspect;
        commit_.cluster = cluster;
        commit_.region = macros_[best].region;
        commit_.steps = 1;
        commit_.max_len = macros_[best].kind == HOME ? home_len() : c.abs_macro_len;
        commit_.choice = last_choice_;
        return root_first_[best];
    }
    void reset() override { commit_.active = false; }
    const char* name() const override { return "abstract"; }
    int last_choice() const override { return last_choice_; }

private:
    struct Node {
        explicit Node(int A) : N(A, 0), Q(A, 0.0), child(A, -1) {}
        std::vector<int> N;
        std::vector<double> Q;
        std::vector<int> child;
        int total = 0;
        double qmin = kInf, qmax = -kInf;
    };

    double hazard(const std::vector<double>& cells, int k) const {
        double hz = m_.L > 1 ? cells[k * m_.L + 1] : 0.0;
        if (m_.cfg().objects_block && m_.L > 2) hz += cells[k * m_.L + 2];
        return hz;
    }
    // no hazard evidence above the prior at k: a cell a macro may aim for
    bool standable(const std::vector<double>& cells, int k) const {
        return hazard(cells, k) <= haz0_ + 0.05 && hazard(cells, k) < m_.cfg().path_block;
    }
    // an area cell still to clear (same rule as dest)
    bool uncleared(const FactoredBelief& b, int k) const {
        if (deficit_ <= 0) return false;
        const double pm = b.cell_marginals()[k * m_.L + 1];
        return pm < m_.cfg().declare_p && -std::log(std::max(1e-300, 1.0 - pm)) > deficit_;
    }
    // value of sensing cell k: remaining entropy (in prior units) plus one
    // per area cell still to clear. clear_only (Clear macro): the area cells
    // to clear, entropy only as a tie-break
    std::vector<double> sense_value(const FactoredBelief& b, bool clear_only = false) const {
        std::vector<double> v(m_.num_cells);
        const double we = clear_only ? 0.01 : 1.0;
        for (int k = 0; k < m_.num_cells; ++k)
            v[k] = (h0_ > 0 ? we * b.cell_entropy(k) / h0_ : 0.0) + (m_.in_area(k) && uncleared(b, k) ? 1.0 : 0.0);
        return v;
    }
    // GoHome is not capped at abs_macro_len: it runs until home
    int home_len() const { return 4 * m_.n; }

    // safe cost-to-go field to `target` (shield-aware when the shield is on)
    std::vector<double> field_to(const FactoredBelief& b, int target) const {
        return safe_distance_field(m_, b.cell_marginals(), target, block_risk_);
    }
    // the reachable (finite `reach`, the field to the current position)
    // standable cell of region j whose footprint covers the most sensing
    // value (ties: nearer). If no cell of region j qualifies, cells up to r
    // outside it are tried, scoring only region j's cells. -1 if none.
    int sensing_point(const FactoredBelief& b, const std::vector<double>& v, int j,
                      const std::vector<double>& reach) const {
        const auto& cells = b.cell_marginals();
        const int s = std::max(1, m_.cfg().abs_region), R = m_.r;
        const int r0 = (j / nr_) * s, c0 = (j % nr_) * s;
        for (int ring = 0; ring <= 1; ++ring) {
            const int e = ring ? R : 0;
            int best = -1;
            double bv = 1e-9;
            for (int i = std::max(0, r0 - e); i <= std::min(m_.n - 1, r0 + s - 1 + e); ++i)
                for (int jj = std::max(0, c0 - e); jj <= std::min(m_.n - 1, c0 + s - 1 + e); ++jj) {
                    const int x = m_.cell(i, jj);
                    if (reach[x] == kInf || !standable(cells, x)) continue;
                    double val = 0;
                    for (int a = std::max(0, i - R); a <= std::min(m_.n - 1, i + R); ++a)
                        for (int bb = std::max(0, jj - R); bb <= std::min(m_.n - 1, jj + R); ++bb) {
                            const int k = m_.cell(a, bb);
                            if (!ring || reg_of_[k] == j) val += v[k];
                        }
                    if (val > bv + 1e-9 || (best >= 0 && val > bv - 1e-9 && reach[x] < reach[best])) bv = val, best = x;
                }
            if (best >= 0) return best;
        }
        return -1;
    }
    // Relocalize target: nearest standable cell at Chebyshev distance
    // min(2, r) from a confidently mapped mine / object, or the nearest home
    // cell (known clear, in the corner) if that is closer
    int reloc_target(const FactoredBelief& b, int est) const {
        const auto& cells = b.cell_marginals();
        const int ring = std::min(2, m_.r);
        int best = m_.mission() ? nearest_cell(m_, est, m_.home_cells()) : -1;
        int bd = best >= 0 ? chebyshev(m_, est, best) : std::numeric_limits<int>::max();
        for (int l = 0; l < m_.num_cells; ++l) {
            if (cells[l * m_.L] > 0.1) continue;  // not a confident landmark
            const int i0 = m_.row(l), j0 = m_.col(l);
            for (int i = std::max(0, i0 - ring); i <= std::min(m_.n - 1, i0 + ring); ++i)
                for (int j = std::max(0, j0 - ring); j <= std::min(m_.n - 1, j0 + ring); ++j) {
                    const int x = m_.cell(i, j);
                    if (chebyshev(m_, x, l) != ring || !standable(cells, x)) continue;
                    const int d = chebyshev(m_, est, x);
                    if (d < bd) bd = d, best = x;
                }
        }
        return best;
    }
    // Inspect target: next to (within id_radius of) the nearest area cell
    // the sonar has looked at (entropy below half the prior's) but that is
    // still uncleared and not declared
    // the nearest such cell (region >= 0: only in that region); -1 if none
    int inspect_cell(const FactoredBelief& b, int est, int region) const {
        int cell = -1;
        for (int k : m_.area_cells())
            if ((region < 0 || reg_of_[k] == region) && uncleared(b, k) && b.cell_entropy(k) < 0.5 * h0_ &&
                (cell < 0 || chebyshev(m_, est, k) < chebyshev(m_, est, cell)))
                cell = k;
        return cell;
    }
    Plan inspect_plan(const FactoredBelief& b, int est, int region = -1) const {
        Plan p;
        const auto& cells = b.cell_marginals();
        const int rad = std::max(1, m_.cfg().id_radius);
        const int cell = inspect_cell(b, est, region);
        if (cell < 0) return p;
        p.inspect = true;
        p.ok = true;
        if (chebyshev(m_, est, cell) <= rad && standable(cells, est)) {
            p.target = est;
            return p;
        }
        int best = -1;
        for (int x = 0; x < m_.num_cells; ++x)
            if (x != cell && chebyshev(m_, x, cell) <= rad && standable(cells, x) &&
                (best < 0 || chebyshev(m_, est, x) < chebyshev(m_, est, best)))
                best = x;
        if (best < 0) return Plan{};
        p.target = best;
        return p;
    }

    Plan plan(const FactoredBelief& b, const Macro& mc) const {
        const int est = b.map_position();
        Plan p;
        switch (mc.kind) {
            case SCAN:
                p.ok = true;
                p.target = est;
                return p;
            case INSPECT:
                p = inspect_plan(b, est);
                break;
            case ICLUSTER:
                p = inspect_plan(b, est, mc.region);
                break;
            case HOME:
                p.ok = true;
                p.target = nearest_cell(m_, est, m_.home_cells());
                break;
            case RELOC:
                p.target = reloc_target(b, est);
                p.ok = p.target >= 0;
                break;
            case GO:
            case CLEAR:
                p.target = sensing_point(b, sense_value(b, mc.kind == CLEAR), mc.region, field_to(b, est));
                p.ok = p.target >= 0;
                break;
        }
        if (!p.ok || p.target == est) return p;
        p.field = field_to(b, p.target);
        if (p.field[est] == kInf) p.ok = false;
        return p;
    }

    // the action a plan takes from the belief's MAP position
    int first_action(const FactoredBelief& b, const Plan& p) const {
        const int est = b.map_position();
        if (p.field.empty() || est == p.target)
            return p.inspect ? Model::num_actions - 1 : m_.stay_action();
        int a = m_.stay_action();
        double bd = p.field[est];
        for (int x = 0; x < Model::num_actions; ++x) {
            const double v = p.field[m_.tau(est, x)];
            if (v < bd) bd = v, a = x;
        }
        return a;
    }
    // shield fallback: the allowed action that lowers the plan's cost-to-go most
    int allowed_step(int est, const Plan& p, const RootSafety& rs) const {
        if (p.field.empty()) return -1;
        int a = -1;
        for (int x = 0; x < Model::num_actions; ++x) {
            if (!rs.allowed[x] || p.field[m_.tau(est, x)] == kInf) continue;
            if (a < 0 || p.field[m_.tau(est, x)] < p.field[m_.tau(est, a)]) a = x;
        }
        return a;
    }

    // next action of the committed macro, or -1 when it has ended (arrived
    // and inspected if it inspects, length cap, stuck, or shield-blocked)
    int continue_commit(const FactoredBelief& b, const RootSafety& rs, int est) {
        if (commit_.steps >= commit_.max_len) return -1;
        int a = -1;
        if (commit_.cluster) {  // retarget every step (the nearest cell of the region still to inspect)
            const Plan p = plan(b, {ICLUSTER, commit_.region});
            if (!p.ok) return -1;  // region done
            a = first_action(b, p);
            if (a == m_.stay_action()) return -1;
            if (!rs.allowed[a]) a = allowed_step(est, p, rs);
        } else if (est == commit_.target) {
            if (!commit_.inspect) return -1;
            a = Model::num_actions - 1;
            commit_.max_len = 0;  // inspect once, then replan
        } else {
            Plan p;
            p.ok = true;
            p.target = commit_.target;
            p.field = field_to(b, p.target);
            if (p.field[est] == kInf) return -1;
            a = first_action(b, p);
            if (a == m_.stay_action()) return -1;
            if (!rs.allowed[a]) a = allowed_step(est, p, rs);
        }
        if (a < 0 || !rs.allowed[a]) return -1;
        ++commit_.steps;
        last_choice_ = commit_.choice;
        return a;
    }

    // run one macro on b; returns its discounted cost (discount 1 at its
    // start), the number of primitive steps, and whether the mission ended.
    // forced_first >= 0: the root's (shield-filtered) first action and its
    // joint-belief safety cost.
    double run_macro(FactoredBelief& b, Scenario& w, double& I, const Macro& mc, const Plan* given, int forced_first,
                     double forced_safe, Rng& r, int& steps, bool& done) const {
        const Config& c = m_.cfg();
        if (mc.kind == ICLUSTER) return run_cluster(b, w, I, mc, given, forced_first, forced_safe, r, steps, done);
        Plan local;
        if (!given) local = plan(b, mc);
        const Plan& p = given ? *given : local;
        const bool travel = p.ok && !p.field.empty();
        const int max_len = !travel ? 1 : mc.kind == HOME ? home_len() : c.abs_macro_len;
        double total = 0, disc = 1;
        steps = 0;
        done = false;
        while (steps < max_len) {
            int a;
            if (steps == 0 && forced_first >= 0) {
                a = forced_first;
            } else if (!p.ok) {
                a = m_.stay_action();  // macro not applicable here: one scan step
            } else {
                const int est = b.map_position();
                if (travel && est != p.target) {
                    a = first_action(b, p);
                    if (a == m_.stay_action()) {  // stuck on the field
                        if (steps > 0) break;
                    }
                } else if (steps > 0 && travel) {
                    if (!p.inspect) break;  // arrived
                    a = Model::num_actions - 1;
                } else {
                    a = p.inspect ? Model::num_actions - 1 : m_.stay_action();
                }
            }
            const double cs = (steps == 0 && forced_first >= 0) ? forced_safe : b.safety(a);
            // the scenario's true system moves and is observed
            const int attempt = m_.sample_next(w.pos, a, r);
            if (!(m_.blocks() && attempt != w.pos && w.map[attempt] == Model::kObject)) w.pos = attempt;
            if (m_.mag_obs()) w.mag.drift = m_.sample_drift(w.mag.drift, r);
            const Obs y = m_.sample_observation(w.map, w.pos, r, m_.sensor_of(a), 0, &w.mag);
            b.update(a, y, r);
            const double I2 = b.potential();
            total += disc * (cs + (I2 - I));
            I = I2;
            ++steps;
            if (mission_done(b)) {
                total -= disc * c.mission_reward;
                done = true;
                break;
            }
            disc *= c.beta;
            if (p.inspect && a == Model::num_actions - 1) break;  // inspected: macro over
        }
        return total;
    }

    // InspectCluster in a simulation: walk to the plan target, inspect, then
    // retarget (nearest seen-but-uncleared area cell of the region) until
    // none is left or abs_macro_len steps
    double run_cluster(FactoredBelief& b, Scenario& w, double& I, const Macro& mc, const Plan* given, int forced_first,
                       double forced_safe, Rng& r, int& steps, bool& done) const {
        const Config& c = m_.cfg();
        const int inspect_a = Model::num_actions - 1;
        Plan p = given ? *given : plan(b, mc);
        double total = 0, disc = 1;
        steps = 0;
        done = false;
        while (steps < c.abs_macro_len) {
            int a;
            if (steps == 0 && forced_first >= 0) {
                a = forced_first;
            } else if (!p.ok) {
                if (steps > 0) break;  // region done
                a = m_.stay_action();
            } else {
                const int est = b.map_position();
                if (p.field.empty() || est == p.target) {
                    a = inspect_a;
                } else {
                    a = first_action(b, p);
                    if (a == m_.stay_action() && steps > 0) break;  // stuck on the field
                }
            }
            const double cs = (steps == 0 && forced_first >= 0) ? forced_safe : b.safety(a);
            const int attempt = m_.sample_next(w.pos, a, r);
            if (!(m_.blocks() && attempt != w.pos && w.map[attempt] == Model::kObject)) w.pos = attempt;
            if (m_.mag_obs()) w.mag.drift = m_.sample_drift(w.mag.drift, r);
            const Obs y = m_.sample_observation(w.map, w.pos, r, m_.sensor_of(a), 0, &w.mag);
            b.update(a, y, r);
            const double I2 = b.potential();
            total += disc * (cs + (I2 - I));
            I = I2;
            ++steps;
            if (mission_done(b)) {
                total -= disc * c.mission_reward;
                done = true;
                break;
            }
            disc *= c.beta;
            if (a == inspect_a) p = plan(b, mc);  // retarget after each inspect
        }
        return total;
    }

    // a true position ~ position marginal and a map ~ cell marginals
    Scenario sample_scenario(const FactoredBelief& b, Rng& r) const {
        Scenario w;
        const auto& pos = b.pos_marginal();
        const auto& cells = b.cell_marginals();
        w.pos = b.support().back();
        double u = r.uniform();
        for (int q : b.support())
            if ((u -= pos[q]) < 0) {
                w.pos = q;
                break;
            }
        w.map.resize(m_.num_cells);
        for (int k = 0; k < m_.num_cells; ++k) w.map[k] = (int8_t)r.categorical(&cells[k * m_.L], m_.L);
        if (m_.mag_obs()) {
            const MagDrift d = b.mag_drift();
            w.mag.drift = d.mean + std::sqrt(d.var) * r.normal();
            w.mag.moments = m_.sample_moments(w.map, r);
            w.mag.background = m_.mag_background();
        }
        return w;
    }

    // one simulation on scenario `scen`; root_pick >= 0 forces the root macro
    void simulate(const FactoredBelief& root_b, double I0, const RootSafety& rs, const Scenario& scen, int root_pick,
                  Rng& r) {
        const Config& c = m_.cfg();
        const int A = (int)macros_.size();
        FactoredBelief b = root_b;
        Scenario w = scen;
        double I = I0, total = 0, disc = 1;
        struct Visit {
            int node, a;
            double total_before, disc_before;
        };
        std::vector<Visit> path;
        int node = 0;
        for (int d = 0; d < c.abs_depth; ++d) {
            // UCB (costs: lower is better); untried macros first
            int pick = d == 0 ? root_pick : -1;
            if (pick < 0) {
                const Node& nd = nodes_[node];
                double bestv = kInf;
                const double range = std::max(1.0, nd.qmax - nd.qmin);
                for (int i = 0; i < A; ++i) {
                    if (d == 0 && root_first_[i] < 0) continue;
                    if (nd.N[i] == 0) {
                        pick = i;
                        break;
                    }
                    const double v = nd.Q[i] - c.abs_ucb_c * range * std::sqrt(std::log((double)nd.total) / nd.N[i]);
                    if (v < bestv) bestv = v, pick = i;
                }
            }
            if (pick < 0) break;
            path.push_back({node, pick, total, disc});
            int steps = 0;
            bool done = false;
            const double cm = d == 0 ? run_macro(b, w, I, macros_[pick], &root_plan_[pick], root_first_[pick],
                                                 rs.safe[root_first_[pick]], r, steps, done)
                                     : run_macro(b, w, I, macros_[pick], nullptr, -1, 0.0, r, steps, done);
            total += disc * cm;
            disc *= std::pow(c.beta, steps);
            // GoHome ends the mission in the simulation: no further macros,
            // no further cost. Arriving cleared paid -mission_reward; going
            // home otherwise forfeits it (+mission_reward), so quitting early
            // is not free (with shaping, termination needs a failure cost)
            if (macros_[pick].kind == HOME) {
                if (!done) total += disc * c.mission_reward;
                break;
            }
            if (done || d + 1 == c.abs_depth) break;
            if (nodes_[node].child[pick] < 0) {
                nodes_[node].child[pick] = (int)nodes_.size();
                nodes_.emplace_back(A);
            }
            node = nodes_[node].child[pick];
        }
        for (const Visit& v : path) {
            const double g = (total - v.total_before) / v.disc_before;  // cost-to-go from that node
            Node& nd = nodes_[v.node];
            nd.total += 1;
            nd.N[v.a] += 1;
            nd.Q[v.a] += (g - nd.Q[v.a]) / nd.N[v.a];
            nd.qmin = std::min(nd.qmin, nd.Q[v.a]);
            nd.qmax = std::max(nd.qmax, nd.Q[v.a]);
        }
    }

    const Model& m_;
    double h0_;
    double haz0_ = 0;     // prior hazard baseline
    double deficit_ = 0;  // per-cell share of -log(clear_target)
    int nr_ = 1;
    std::vector<std::vector<int>> regions_;
    std::vector<int> reg_of_;  // region of each cell
    double block_risk_ = kInf;  // shield bound for path planning (off: inf)
    // per decision
    std::vector<Macro> macros_;
    std::vector<Plan> root_plan_;
    std::vector<int> root_first_;
    std::vector<Node> nodes_;
    int last_choice_ = -1;
    struct {
        bool active = false, inspect = false, cluster = false;
        int target = -1, steps = 0, max_len = 0, choice = -1, region = -1;
    } commit_;
};

}  // namespace

std::unique_ptr<Policy> make_abstract_policy(const Model& m) { return std::make_unique<AbstractPolicy>(m); }

}  // namespace uuv
