#pragma once
// All parameters in one struct. Defaults are the large-grid setting agreed
// for the paper (n=20, r=2, L=3, uniform prior); the cost weights are carried
// over from the legacy config.py.

#include <string>
#include <vector>

namespace uuv {

// Mine: H(pos) + sum_k h(P(cell k is a mine)), binary entropy: MLO vs water costs nothing
enum class InfoMeasure { Shannon = 0, Rao = 1, Mine = 2 };

struct Config {
    // ==== environment (paper Sec. 2-3) ====
    int n = 20;                  // grid side length
    int r = 3;                   // sensor range (legacy runs used 2)
    int L = 3;                   // labels: 0 empty, 1 mine, 2 object
    std::vector<double> q;       // map prior q(l); empty -> uniform 1/L
    double slip = 0.1;           // zeta: transition slip probability
    bool stay_no_slip = false;   // "stay" holds position exactly (station keeping)
    // objects are obstacles: a move whose (intended or slipped) target cell
    // holds an object is blocked, the UUV stays put and a collision is
    // counted/costed (strike_obj). Collisions are not sensed directly.
    // Default false: objects are passable with a cost (paper eq. 3).
    bool objects_block = false;
    double eps = 0.01;           // confusion-matrix noise
    // how well the sonar tells mines from objects: 1 = paper Table 1, 0 = not at
    // all (every contact is only "mine-like"). Detection doesn't change.
    double sonar_class = 1.0;
    int p0 = 0;                  // start cell index i*n + j (known exactly)
    bool known_position = false; // benchmark switch: true position revealed
    // what the sensor sees beyond the grid edge:
    //   "clip"  no reading (paper Delta(p)); the clipping pattern leaks position
    //   "water" open water: offsets outside the grid read label 0 through rho,
    //           so the edge no longer reveals where the UUV is
    //   "unknown" the grid is a window on the infinite grid Z^2
    //           (work in progress): offsets outside the window
    //           read untracked cells with the prior q (likelihood
    //           sum_l q(l) rho(y|l)); the true labels there come from the
    //           hashed world (Model::world_label). Exact Z^2 while nothing
    //           comes within r of the edge (StepRecord::edge_margin >= 0),
    //           guaranteed for n >= 2(horizon + r) + 1 with p0 at the centre.
    //           The true world is drawn per cell from a hash of the cell's
    //           position relative to p0, so it is translation invariant:
    //           the same seed gives the same world in any window size.
    std::string boundary = "clip";
    // observe y_0 at the (known) launch cell before the first move (paper:
    // observations arrive for t >= 0). Without it the first move is blind.
    bool initial_scan = true;
    // the TRUE map never has a mine at the launch cell (its label is redrawn
    // from q restricted to non-mine labels). The prior/belief stays iid: the
    // UUV is not told; the initial scan reveals its own cell.
    bool safe_launch = true;

    // ==== clearance mission ====
    // Start in a home square (known mine-free, top-left corner, contains
    // p0), clear the area A (a rectangle, default a 4-row channel across the
    // middle) to P(no undeclared mine in A) >= clear_target, then return
    // home. The episode ends on the return home after clearance, or at the
    // horizon. A cell with P(mine) >= declare_p is a declared mine (assumed
    // marked / neutralised) and drops out of the clearance product.
    bool mission = false;
    int home_size = 3;
    int home_r0 = 0, home_c0 = 0;   // top-left cell of the home square (default: grid corner)
    int area_r0 = -1, area_r1 = -1, area_c0 = -1, area_c1 = -1;  // inclusive; -1 = default channel
    double clear_target = 0.95;
    double declare_p = 0.95;
    double lambda_clear = 100.0;    // cost -lambda_clear * (log P_clear' - log P_clear); tuned
    double lambda_move = 0.0;     // effort: cost per move (not for "stay"); any mode
    double mission_reward = 500.0;  // reward (negative cost) on returning home cleared; tuned

    // ==== hunting: identification sensor ====
    // inspect=true adds action 9 "inspect": hold position (no slip) for one
    // step and read cells within Chebyshev radius id_radius with the
    // identification sensor (correct label w.p. id_acc, errors split evenly)
    // instead of the survey sonar. Off: the action set is the 9 moves.
    bool inspect = false;
    int id_radius = 1;
    double id_acc = 0.99;

    // ==== true world (how the simulator draws the TRUE map) ====
    // The agent's prior is q. The true map can come from a different
    // distribution (a misspecified prior, e.g. agent uniform, world sparse):
    //   world_q       iid per-cell probabilities (empty = same as q)
    //   world_mines   exact number of mines, placed uniformly at random
    //   world_objects exact number of objects
    // If either count is >= 0 the map is drawn in count mode: exactly that
    // many mines / objects (an unset count means 0), the rest empty.
    std::vector<double> world_q;
    int world_mines = -1;
    int world_objects = -1;
    bool world_mines_in_area = false;  // count mode + mission: mines only inside the clearance area (objects anywhere)
    // count mode: s > 1 draws the map of the s times coarser grid (n/s, with
    // the same seed) and puts each mine / object in the centre cell (offset
    // s/2) of its s x s block. n, the home square and the area must line up
    // with the blocks. Only changes the true map, not the agent's model.
    int world_scale = 1;

    // ==== seabed (bathymetry) and the depth sensor ====
    // seabed=true gives every episode a seabed: a depth in metres per cell,
    // shallow along the grid edges (the shore) and deeper towards the middle,
    // with random valleys, banks and roughness (Model::make_seabed). It is a
    // continuous field over the unit square sampled at the cell centres, so the
    // same seabed_seed gives the same seabed on a finer grid. seabed_seed < 0:
    // Episode derives it from the episode seed (own stream: the mines, objects
    // and sonar noise of a seed don't change). The agent knows the seabed (a chart).
    bool seabed = false;
    long long seabed_seed = -1;
    double depth_shore = 5.0;    // metres at the grid edge
    double depth_deep = 60.0;    // metres in the middle (before valleys and noise)
    double depth_relief = 0.35;  // size of valleys, banks and noise, as a fraction of depth_deep - depth_shore
    // depth_obs=true (needs seabed): every observation also carries a depth
    // reading at the UUV's own cell. The UUV follows the seabed down to
    // depth_max, its maximum operating depth; over deeper water it stays at
    // depth_max, so every deeper cell reads the same. The reading is
    // min(seabed, depth_max) + N(0, depth_sigma^2) (Model::sample_depth /
    // Model::depth_likelihood: change the channel there).
    bool depth_obs = false;
    double depth_max = 40.0;
    double depth_sigma = 1.0;

    // ==== NV magnetometer (magnetometer.hpp) ====
    // Either switch adds one field-strength reading (nT) to every observation.
    //   mag_map    the background varies over the grid and the agent carries a
    //              map of it (synthetic, one per episode seed): a position fix
    //   mag_mines  mines and objects are magnetic dipoles that change the reading
    // Placeholders, not data from a real device or real mines: mag_moment_*,
    // mag_height, mag_map_*, mag_drift_tau. From the nvmag simulation:
    //   mag_sigma     its white noise averages to about 1 nT over a 3 s cell
    //                 crossing (5 m at 1.5 m/s); 2 leaves room for map error
    //   mag_drift_sd  its bias magnet drifts 60 nT/K as a vector, about 35 nT/K
    //                 rms along the field, times 1.5 K of warming
    bool mag_map = false;
    bool mag_mines = false;
    long long mag_seed = -1;           // background map; < 0: from the episode seed (own stream)
    double cell_m = 5.0;               // cell size in metres (only the magnetometer uses it)
    double mag_height = 5.0;           // height above the mines, metres
    double mag_moment_mine = 50.0;     // A m^2; test targets in published trials: about 0.1 to 80
    double mag_moment_object = 25.0;   // the largest; an object's own is uniform in [0, this]
    double mag_object_none = 0.5;      // P(an object isn't magnetic)
    int mag_range = 3;                 // cells; dipoles further away are left out (world and agent)
    double mag_map_sd = 50.0;          // background variation, nT
    double mag_map_scale = 40.0;       // its typical wavelength, metres
    // The true background = the agent's map + an error field with this sd and the
    // same wavelength. The agent knows the sd, not the field, and counts it as
    // fresh noise at every reading.
    double mag_map_err_sd = 0.0;
    double mag_sigma = 2.0;            // white noise per reading, nT
    double mag_drift_sd = 50.0;        // long-run sd of the drift, nT (0 at launch)
    double mag_drift_tau = 60.0;       // its time constant, steps
    double mag_outlier = 0.001;        // filter: P(a reading is useless), so one reading can't decide alone
    int mag_exact = 4;                 // rbpf: cells per reading whose labels are enumerated (factored: at most 2)

    // ==== stage cost (paper eq. 21) ====
    double d_min = 1.0;
    double lambda_exp = 5.0;
    double lambda_mine = 3.0;
    double lambda_obj = 1.0;
    // strike cost: the UUV's own cell holds a mine / object (on top of the
    // proximity cost above). Paper eq. 20 generalised to a distance-dependent
    // weight: w_l(0) = lambda_l + strike_l, w_l(d) = lambda_l for 0 < d <= d_min
    // Defaults chosen with scripts/safety_tradeoff.py (strikes vs mapping).
    double strike_mine = 300.0;
    double strike_obj = 30.0;
    // P(a mine goes off | the UUV is in its cell), per step. 1 = every entry is
    // a strike (paper). Below 1 the UUV passes above mines at mag_height: each
    // step over one is a strike with this probability, and the strike cost, the
    // shield and the paths use the reduced risk. Placeholder values, no data.
    double mine_trigger = 1.0;

    // ==== safety evaluation and constraints ====
    // how planners evaluate the safety cost of the action they execute:
    //   "exact_root"  on the joint belief (per particle) at the root of the
    //                 search; deeper nodes use the factored projection
    //   "marginal"    marginals everywhere (position-map coupling ignored)
    std::string safety_eval = "exact_root";
    // per-step chance constraint ("shield"): only actions with
    // P(next cell is a mine) <= shield_delta are allowed (0 = off). If none
    // qualify, the least risky action is taken.
    double shield_delta = 0.0;
    double beta = 0.98;
    InfoMeasure info = InfoMeasure::Shannon;  // H_fact, Rao or Mine

    // ==== episode ====
    int horizon = 200;

    // ==== Rao-Blackwellized particle filter ====
    int particles = 200;
    double resample_threshold = 0.5;  // resample when ESS < threshold * K

    // ==== planners ====
    int rh_depth = 2;        // receding-horizon lookahead depth ("greedy" = 1)
    int rh_samples = 6;      // sampled observations per (belief, action)
    int mcts_sims = 800;     // MCTS simulations per decision
    int mcts_depth = 25;     // planning horizon (tree + rollout)
    int rollout_depth = 3;   // max rollout length below a new leaf (short = low variance)
    double ucb_c = 1.0;      // exploration constant (scaled by Q range)
    double pw_k = 2.0;       // observation progressive widening: k * N^alpha
    double pw_alpha = 0.3;
    double rollout_eps = 0.2;  // rollout: random action probability
    int threads = 1;         // MCTS root-parallel trees

    // ==== CC-POMCP (Lee, Kim, Poupart & Kim, NeurIPS 2018) ====
    // MCTS keeps separate estimates Q_R (cost without mine strikes) and Q_C
    // (expected discounted mine strikes), searches on Q_R + lambda * Q_C, and
    // updates lambda online toward the admissible budget c_hat:
    //   lambda <- clip(lambda + alpha_n (Q_C(root, a*) - c_hat), 0, lambda_max)
    // After acting, c_hat <- (c_hat - C(b, a)) / beta (deterministic policy).
    // The shield (shield_delta) still applies on top. Without mcts_cc the
    // weight is the fixed strike_mine.
    bool mcts_cc = false;
    double cc_budget = 0.5;       // c_hat at t=0: E[sum_t beta^t mine strikes]
    double cc_alpha = 500.0;      // step size alpha_n = cc_alpha / n^0.6
    double cc_lambda0 = 300.0;    // initial lambda (warm-started across steps)
    double cc_lambda_max = 5000.0;
    bool record_root = false;

    // ==== safe path planner (lawnmower routing; destinations later) ====
    // Shortest path over the belief map, 8-connected. Entering cell k costs
    // 1 + path_risk_weight * max(0, P(mine at k) - q_mine) (objects added
    // when they block): only risk above the prior counts, since every
    // unscanned route has it. Cells with P(mine) >= path_block are impassable. The shield
    // still checks every executed step.
    double path_risk_weight = 20.0;
    double path_block = 0.5;

    // ==== destination planner ("dest") ====
    // Candidates: the 9 single moves, "go home" (mission), up to
    // dest_area_targets cells of the area still to clear, and up to
    // dest_frontier_targets exploration frontiers. Each is scored by
    // dest_samples rollouts over the same dest_horizon-step window: follow
    // the candidate's safe path (or its move), then the default behaviour
    // (clear the area; go home once cleared; else explore). Replans each step.
    int dest_horizon = 50;  // tuned
    int dest_samples = 4;
    int dest_area_targets = 5;
    int dest_frontier_targets = 2;
    bool dest_sweep = true;  // offer the area's sweep lanes as a candidate (ablation switch)
    // check mine-like contacts with the magnetometer (needs mag_mines): for each
    // uncleared contact offer the nearby cell where a mine would show up best
    // instead of the contact's own cell, and wait there in the rollouts
    bool dest_check = false;
    int dest_base = 0;       // rollout default after the waypoints: 0 base_action, 1 stay, 2 random move (ablation)

    // ==== abstract (macro-action) planner ("abstract") ====
    // Open-loop MCTS over macro-action sequences: Go(region), GoHome,
    // Relocalize, Scan (stay), Inspect. Regions are abs_region x abs_region
    // blocks; the root offers Go for the abs_regions_k most promising
    // regions. Each simulation runs abs_depth macros (Go capped at
    // abs_macro_len steps) on the factored belief. See abstract.cpp.
    int abs_region = 5;
    int abs_sims = 120;       // total simulations (at least abs_scenarios x root macros)
    int abs_scenarios = 8;    // determinized worlds shared by all root macros
    int abs_depth = 3;
    int abs_macro_len = 12;
    int abs_regions_k = 6;
    double abs_ucb_c = 1.0;
    bool abs_reloc = true;   // offer Relocalize (ablation switch)
    bool abs_shield_paths = true;  // routes avoid cells the shield would refuse (needs shield_delta > 0)
    bool abs_commit = true;  // run a chosen macro to its end before replanning (PUMA); false = replan every step
    bool abs_inspect_cluster = false;  // offer InspectCluster: inspect the nearest seen-but-uncleared area cells of one region until cleared / declared
    double abs_reloc_hpos = 0.0;       // offer Relocalize only when H_pos (nats) exceeds this (0: always)

    // ==== leaf evaluation ====
    std::string eval = "none";  // none | net
    std::string value_net;      // weights file for eval = "net"

    std::vector<double> prior() const;
    void validate() const;   // throws std::invalid_argument
    Config coarse_world() const;  // world_scale > 1: the coarser grid its map is drawn on
};

}  // namespace uuv
