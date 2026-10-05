#pragma once
// All parameters in one struct. Defaults are the large-grid setting agreed
// for the paper (n=20, r=2, L=3, uniform prior); the cost weights are carried
// over from the legacy config.py.

#include <string>
#include <vector>

namespace uuv {

enum class InfoMeasure { Shannon = 0, Rao = 1 };

struct Config {
    // ==== environment (paper Sec. 2-3) ====
    int n = 20;                  // grid side length
    int r = 2;                   // sensor range
    int L = 3;                   // labels: 0 empty, 1 mine, 2 object
    std::vector<double> q;       // map prior q(l); empty -> uniform 1/L
    double slip = 0.1;           // zeta: transition slip probability
    double eps = 0.01;           // confusion-matrix noise
    int p0 = 0;                  // start cell index i*n + j (known exactly)
    bool known_position = false; // benchmark switch: true position revealed
    // what the sensor sees beyond the grid edge:
    //   "clip"  no reading (paper Delta(p)); the clipping pattern leaks position
    //   "water" open water: offsets outside the grid read label 0 through rho,
    //           so the edge no longer reveals where the UUV is
    std::string boundary = "clip";

    // ==== stage cost (paper eq. 21) ====
    double d_min = 1.0;
    double lambda_exp = 5.0;
    double lambda_mine = 3.0;
    double lambda_obj = 1.0;
    double beta = 0.98;
    InfoMeasure info = InfoMeasure::Shannon;  // H_fact or Rao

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

    // ==== search extensions (receding horizon) ====
    int rh_time_ms = 0;        // >0: iterative deepening until this budget
    double rh_quiesce = 0.0;   // >0: extend a leaf one ply if H(pos) exceeds this
    double rh_prune = 0.0;     // >0: below the root, skip actions whose expected
                               //     safety cost exceeds the best by this margin

    // ==== leaf evaluation ====
    std::string eval = "none";  // none | net
    std::string value_net;      // weights file for eval = "net"

    std::vector<double> prior() const;
    void validate() const;   // throws std::invalid_argument
};

}  // namespace uuv
