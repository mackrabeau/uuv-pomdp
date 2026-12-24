#pragma once
// The POMDP model (paper Sec. 2): grid, actions, transition kernel T,
// sensor offsets Delta(p), confusion model rho, safety geometry.
//
// Conventions match the legacy Python (state_space.py):
//   * cell index k = i*n + j, positions are cells
//   * actions (di, dj) in the order [(x, y) for x in (0,1,-1) for y in (0,1,-1)]
//   * an observation is a vector over all sensor offsets (fixed order),
//     -1 where the offset is out of bounds. Readings are relative to the
//     TRUE position, which the agent does not know.

#include <array>
#include <cstdint>
#include <limits>
#include <vector>

#include "uuv/config.hpp"
#include "uuv/rng.hpp"

namespace uuv {

struct Action { int di, dj; };
struct Offset { int di, dj; double dist; };
struct FootEntry { int off; int cell; };   // offset index -> absolute cell
struct Trans { int pos; double prob; };
struct MagEntry { int cell, slot; double g, e2; };  // dipole kernel: mean and mean square over the UUV's cell, nT per A m^2
struct MagDrift { double mean = 0, var = 0; };      // Gaussian belief over the magnetometer drift, nT
struct MagTruth { std::vector<double> background, moments; double drift = 0; };  // true field and moment per cell, drift

// bitmask over sensor offsets (up to kMaxOffsets): bit o set iff offset o
// produced a reading. 256 bits allow a sonar radius up to r = 9
// (253 offsets; r = 8 if the identification sensor is on).
struct ObsMask {
    static constexpr int kMaxOffsets = 256;
    std::array<uint64_t, kMaxOffsets / 64> w{};
    void set(int o) { w[o >> 6] |= uint64_t(1) << (o & 63); }
    bool test(int o) const { return (w[o >> 6] >> (o & 63)) & 1; }
    bool operator==(const ObsMask& b) const { return w == b.w; }
    bool operator!=(const ObsMask& b) const { return w != b.w; }
};

struct Obs {
    std::vector<int8_t> y;  // reading per offset, -1 = no reading
    ObsMask mask;           // bit o set iff offset o produced a reading
    int pos_hint = -1;      // true position (known_position mode only)
    int sensor = 0;         // 0 survey sonar, 1 identification sensor (inspect)
    double depth = std::numeric_limits<double>::quiet_NaN();  // depth reading (metres); NaN = none
    double mag = std::numeric_limits<double>::quiet_NaN();    // magnetometer reading (nT); NaN = none
};

class Model {
public:
    explicit Model(const Config& cfg);

    const Config& cfg() const { return cfg_; }

    int n, r, L, num_cells, obs_len;
    // actions 0..8: moves incl. "stay" (index 0); 9: "inspect" (cfg.inspect).
    // Arrays are sized num_actions; with inspect off, action 9 is disabled
    // (active_actions() == 9) and behaves as "stay" with the sonar.
    static constexpr int num_actions = 10;
    static constexpr int kInspect = 9;
    int active_actions() const { return cfg_.inspect ? num_actions : num_actions - 1; }
    bool action_enabled(int a) const { return a < active_actions(); }
    int sensor_of(int a) const { return (a == kInspect && cfg_.inspect) ? 1 : 0; }

    const std::vector<Action>& actions() const { return actions_; }
    const std::vector<Offset>& offsets() const { return offsets_; }
    const std::vector<double>& prior() const { return prior_; }
    // agent's prior for cell k (home cells are known empty in a mission)
    const double* cell_prior(int k) const { return in_home(k) ? home_prior_.data() : prior_.data(); }

    // ---- clearance mission ----
    bool mission() const { return cfg_.mission; }
    bool in_home(int k) const { return !home_.empty() && home_[k]; }
    bool in_area(int k) const { return !area_.empty() && area_[k]; }
    const std::vector<int>& area_cells() const { return area_list_; }
    const std::vector<int>& home_cells() const { return home_list_; }
    int area_r0() const { return ar0_; }
    int area_r1() const { return ar1_; }
    int area_c0() const { return ac0_; }
    int area_c1() const { return ac1_; }
    // effort cost of action a (lambda_move per move; "stay" is free)
    double effort(int a) const {
        return (actions_[a].di == 0 && actions_[a].dj == 0) ? 0.0 : cfg_.lambda_move;
    }
    int stay_action() const { return stay_; }

    int cell(int i, int j) const { return i * n + j; }
    bool inside(int i, int j) const { return i >= 0 && i < n && j >= 0 && j < n; }
    // boundary = "unknown": the grid is a window on Z^2 (Config::boundary)
    bool unknown_boundary() const { return cfg_.boundary == "unknown"; }
    // Chebyshev distance from cell k to the nearest window edge cell (0 on the edge)
    int edge_distance(int k) const {
        const int i = row(k), j = col(k);
        int d = i < j ? i : j;
        if (n - 1 - i < d) d = n - 1 - i;
        if (n - 1 - j < d) d = n - 1 - j;
        return d;
    }
    int row(int k) const { return k / n; }
    int col(int k) const { return k % n; }
    int action_index(int di, int dj) const;

    // tau(p, u): intended cell after boundary clipping
    int tau(int pos, int a) const;

    // objects are obstacles (cfg.objects_block, needs the object label L > 2)
    bool blocks() const { return cfg_.objects_block && L > 2; }
    static constexpr int kObject = 2;

    // P(c | p, u): distribution of the ATTEMPTED cell c (center + in-bounds
    // neighbours, zero entries dropped). Without blocking c is the next cell;
    // with blocking the UUV stays at p when c != p holds an object.
    const std::vector<Trans>& trans(int pos, int a) const { return trans_[pos * num_actions + a]; }

    // in-bounds sensor offsets for a position, and the bitmask of offsets
    // that produce a reading (all offsets under boundary = "water")
    // offsets 0..sonar_len-1: survey sonar; sonar_len..obs_len-1:
    // identification sensor (only when cfg.inspect)
    const std::vector<FootEntry>& footprint(int pos, int sensor = 0) const {
        return sensor ? foot_id_[pos] : foot_[pos];
    }
    const ObsMask& mask(int pos, int sensor = 0) const { return sensor ? mask_id_[pos] : mask_[pos]; }
    int sonar_len = 0;

    // boundary = "water" / "unknown": offsets that fall outside the grid
    const std::vector<int>& outside(int pos, int sensor = 0) const { return sensor ? no_outside_ : outside_[pos]; }
    // prod over outside offsets of rho(y_o | water) ("water"), of
    // sum_l q(l) rho(y_o | l) ("unknown"); 1 under "clip"
    double outside_likelihood(int pos, const Obs& y) const;
    // reading distribution (length L) of an outside offset `off`, as the agent
    // models it: rho(. | water) under "water", sum_l q(l) rho(. | l) under "unknown"
    const double* outside_obs_dist(int off) const;

    // ---- seabed and depth sensor (cfg.seabed / cfg.depth_obs) ----
    // depth in metres per cell (num_cells), empty without cfg.seabed
    const std::vector<double>& seabed() const { return seabed_; }
    bool depth_obs() const { return cfg_.depth_obs; }
    // depth the UUV travels at over cell k: the seabed, at most depth_max
    double travel_depth(int k) const { return seabed_[k] < cfg_.depth_max ? seabed_[k] : cfg_.depth_max; }
    // the depth channel: a reading at cell pos, and its likelihood (up to a
    // constant factor, which the filters normalise away). 1 if y has no reading.
    double sample_depth(int pos, Rng& rng) const;
    double depth_likelihood(int pos, double reading) const;
    // every factor of P(y | position) that doesn't depend on the map:
    // outside_likelihood * depth_likelihood
    double pos_likelihood(int pos, const Obs& y) const { return outside_likelihood(pos, y) * depth_likelihood(pos, y.depth); }
    // the seabed field for seed s on an n x n grid (cell centres of the unit square)
    static std::vector<double> make_seabed(const Config& c, uint64_t s);

    // ---- magnetometer (cfg.mag_map / cfg.mag_mines, see magnetometer.hpp) ----
    bool mag_obs() const { return cfg_.mag_map || cfg_.mag_mines; }
    double mag_map(int k) const { return mag_map_[k]; }          // the agent's map of the background, nT
    double mag_map_var(int k) const { return mag_map_var_[k]; }  // its variance: position inside the cell + map error
    const std::vector<double>& mag_background() const { return mag_map_; }  // empty without the magnetometer
    const std::vector<MagEntry>& mag_footprint(int pos) const { return mag_foot_[pos]; }
    int mag_slots() const { return mag_slots_; }                 // kernel cells (0 without mag_mines)
    int mag_slot(int off) const { return mag_slot_[off]; }       // kernel slot of a sonar offset, -1 = none
    double mag_mean(int l) const { return mag_mean_[l]; }        // E[moment | label]
    double mag_m2(int l) const { return mag_m2_[l]; }            // E[moment^2 | label]
    MagDrift predict_drift(const MagDrift& d) const { return {mag_phi_ * d.mean, mag_phi_ * mag_phi_ * d.var + mag_q2_}; }
    std::vector<double> true_background() const;  // the agent's map + this mag_seed's map error
    double sample_drift(double drift, Rng& rng) const;
    std::vector<double> sample_moments(const std::vector<int8_t>& map, Rng& rng) const;
    double sample_mag(int pos, const MagTruth& truth, Rng& rng) const;

    // rho_delta(obs | true) for offset index `off`
    double rho(int off, int true_l, int obs_l) const { return rho_[(off * L + true_l) * L + obs_l]; }
    const double* rho_row(int off, int true_l) const { return &rho_[(off * L + true_l) * L]; }

    // cells k with ||p' - k|| <= d_min (safety cost geometry)
    const std::vector<int>& prox(int pos) const { return prox_[pos]; }
    double lambda(int l) const { return lambda_[l]; }
    double strike(int l) const { return strike_[l]; }

    // expected hazard of being at cell p (proximity + strike), given
    // per-cell label marginals `cells` (n^2 x L)
    double hazard(int p, const double* cells) const {
        return hazard_r(p, cells) + strike_[1] * cells[p * L + 1];
    }
    // the same without the MINE strike term: hazard = hazard_r + strike_mine * P(mine at p).
    // Separates the constrained quantity (mine strikes) from the rest of the cost.
    double hazard_r(int p, const double* cells) const {
        double h = 0;
        for (int k : prox_[p])
            for (int l = 1; l < L; ++l) h += lambda_[l] * cells[k * L + l];
        for (int l = 2; l < L; ++l) h += strike_[l] * cells[p * L + l];
        return h;
    }

    // sampling the true system
    std::vector<int8_t> sample_map(Rng& rng) const;    // iid from the agent's prior q
    // the true map (world_* settings, safe_launch). Under "unknown" the map is
    // drawn per cell by world_label from a world seed taken from rng, which is
    // returned in *world_seed (0 otherwise); world count mode is not allowed there.
    std::vector<int8_t> sample_world(Rng& rng, uint64_t* world_seed = nullptr) const;
    // "unknown": true label of the Z^2 cell at window coordinates (i, j), which
    // may lie outside the window. Depends only on (world_seed, i - row(p0),
    // j - col(p0)) and the world settings (home square and safe launch included),
    // and equals sample_world(...)[cell(i, j)] inside the window.
    int world_label(uint64_t world_seed, int i, int j) const;
    int sample_next(int pos, int a, Rng& rng) const;
    // world_seed: under "unknown", outside offsets read world_label(world_seed, .)
    // through rho (ignored otherwise)
    // mag: the true moments and drift; without it there is no magnetometer reading
    Obs sample_observation(const std::vector<int8_t>& map, int pos, Rng& rng, int sensor = 0,
                           uint64_t world_seed = 0, const MagTruth* mag = nullptr) const;

private:
    Config cfg_;
    std::vector<double> prior_, home_prior_;
    std::vector<char> home_, area_;
    std::vector<int> home_list_, area_list_;
    int stay_ = 0;
    int ar0_ = -1, ar1_ = -1, ac0_ = -1, ac1_ = -1;
    std::vector<Action> actions_;
    std::vector<Offset> offsets_;
    std::vector<double> rho_;
    std::vector<std::vector<Trans>> trans_;
    std::vector<std::vector<FootEntry>> foot_;
    std::vector<ObsMask> mask_;
    std::vector<std::vector<int>> outside_;
    std::vector<std::vector<FootEntry>> foot_id_;
    std::vector<ObsMask> mask_id_;
    std::vector<int> no_outside_;
    std::vector<std::vector<int>> prox_;
    std::vector<double> lambda_, strike_;
    std::vector<double> seabed_;
    void init_mag();
    std::vector<double> mag_field(uint64_t seed, double sd) const;
    std::vector<double> mag_map_, mag_map_var_, mag_mean_, mag_m2_;
    std::vector<std::vector<MagEntry>> mag_foot_;
    std::vector<int> mag_slot_;
    int mag_slots_ = 0;
    double mag_phi_ = 0, mag_q2_ = 0;
};

}  // namespace uuv
