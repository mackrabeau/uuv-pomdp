#pragma once
// One simulated episode: true map + true vehicle, a belief filter, a policy.
//
// Random streams are derived from the episode seed so that different
// policies/filters run with the same seed see the same true map and the same
// per-step environment noise (common random numbers for comparisons).

#include <memory>
#include <string>
#include <vector>

#include "uuv/belief.hpp"
#include "uuv/gospa.hpp"
#include "uuv/policy.hpp"

namespace uuv {

struct StepRecord {
    int t = 0;
    int action = -1;          // action taken at t-1 -> t (-1 at t=0)
    int true_pos = 0;
    double depth = 0;         // depth reading at this step (metres); NaN without depth_obs
    double mag = 0;           // magnetometer reading (nT); NaN without mag_map / mag_mines
    double mag_drift = 0, mag_drift_est = 0;  // true drift and the filter's mean (nT)
    // boundary = "unknown": min over the true position and every position with
    // belief mass of (edge_distance - r). < 0: the window edge was within sensor
    // range, so the run is no longer exact Z^2. Large positive under other boundaries
    // too (same formula); only meaningful for "unknown".
    int edge_margin = 0;
    // map error restricted to the clearance area A (window-size independent);
    // 0 without a mission
    double area_hamming = 0;   // sum over A of 1 - b_k(true label)
    double area_accuracy = 0;  // fraction of A whose argmax label is correct
    // belief quality vs. truth (paper Sec. 4 metrics)
    double hamming = 0;       // MSEE_map: E[d_H(M, M*)] under cell marginals
    double msee_pos = 0;      // E[||p - p*||_2] under position marginal
    double p_true_pos = 0;    // pi^pos(p*)
    double map_accuracy = 0;  // fraction of cells whose argmax label is correct
    // mine detection (prior-independent): true mines with P(mine) >= 0.5,
    // non-mine cells with P(mine) >= 0.5, and the number of true mines
    double mines_found = 0, false_mines = 0, mines_total = 0;
    double area_mines_found = 0, area_mines_total = 0;  // the same, inside the clearance area only
    double H_fact = 0, H_pos = 0, rao = 0;
    // costs of the step that led here
    double c_safe = 0;        // expected safety cost c_safe(pi_{t-1}, u), joint belief
    double p_strike = 0;      // P(mine at the cell reached | pi_{t-1}, u) * mine_trigger: the risk taken
    double c_exp = 0;         // realised lambda_exp * (I(pi_t) - I(pi_{t-1}))
    double cost = 0;          // c_safe + c_exp
    double disc_cost = 0;     // cumulative sum beta^s cost_s
    int mine_exposure = 0;    // cumulative steps within d_min of a mine
    int obj_exposure = 0;     // cumulative steps within d_min of an object
    int mine_strikes = 0;     // cumulative ENTRIES into a mine cell; mine_trigger < 1: mines that went off
    int obj_strikes = 0;      // cumulative entries into an object cell (collisions if objects_block)
    int mine_occupancy = 0;   // cumulative steps spent on a mine cell
    int obj_occupancy = 0;    // cumulative steps spent on an object cell (parking)
    double plan_ms = 0, filter_ms = 0;
    double cc_lambda = 0, cc_hat = 0;  // CC-POMCP multiplier and admissible budget after this step
    // clearance mission
    double clearance = 0;     // P(no undeclared mine in the area | belief)
    double c_clear = 0;       // realised -lambda_clear * (log P_clear' - log P_clear)
    double c_term = 0;        // -mission_reward on the step that completes the mission
    int cleared = 0;          // 1 once clearance >= clear_target has been reached
    int in_home = 0;          // true position in the home square
    int complete = 0;         // returned home with the area cleared (episode over)
    int choice = -1;          // dest: kind of the winning candidate (Policy::last_choice)
};

class Episode {
public:
    Episode(const Config& cfg, const std::string& filter, const std::string& policy, uint64_t seed);
    Episode(const Episode&) = delete;  // filter/policy hold pointers into model_
    Episode& operator=(const Episode&) = delete;

    void step();
    void step_with(int a);  // take action a instead of asking the policy (replaying saved actions)
    void run();  // until horizon
    bool done() const { return complete_ || t_ >= model_.cfg().horizon; }
    bool complete() const { return complete_; }
    int t() const { return t_; }

    const Model& model() const { return model_; }
    const Belief& belief() const { return *belief_; }
    const Policy& policy() const { return *policy_; }
    const std::vector<int8_t>& true_map() const { return map_; }
    int true_pos() const { return pos_; }
    const std::vector<int>& path() const { return path_; }
    const std::vector<StepRecord>& log() const { return log_; }
    const Obs& last_obs() const { return last_obs_; }
    // score the map (gospa.hpp) now, every o.every steps from now on, and at the end.
    // Stays off (false) when a label has more than 100 expected cells (too slow).
    bool track_gospa(const GospaOptions& o);
    const std::vector<GospaScore>& gospa_scores() const { return gospa_scores_; }
    const GospaOptions& gospa_options() const { return gospa_; }
    uint64_t seed() const { return seed_; }

private:
    void advance(int a, double plan_ms);
    void record(int action, double c_safe, double c_exp, double c_clear, double c_term, double plan_ms,
                double filter_ms);

    Model model_;
    uint64_t seed_;
    uint64_t world_seed_ = 0;  // translation-invariant world hash seed (boundary=unknown)
    std::unique_ptr<Belief> belief_;
    std::unique_ptr<Policy> policy_;
    Rng filter_rng_, policy_rng_;
    std::vector<int8_t> map_;
    int pos_;
    int t_ = 0;
    double disc_ = 1.0;
    double I_ = 0, C_ = 0;  // information measure, log P_clear of the current belief
    bool cleared_ = false, complete_ = false;
    double p_strike_ = 0;
    bool collided_ = false;
    std::vector<int> path_;
    std::vector<StepRecord> log_;
    Obs last_obs_;
    MagTruth mag_;
    void score_gospa();
    GospaOptions gospa_;
    std::vector<GospaScore> gospa_scores_;
};

// Run many episodes on a thread pool (seeds[i] -> result[i]).
std::vector<std::vector<StepRecord>> run_batch(const Config& cfg, const std::string& filter, const std::string& policy,
                                               const std::vector<uint64_t>& seeds, int threads);

}  // namespace uuv
