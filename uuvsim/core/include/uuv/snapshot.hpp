#pragma once
// Everything the viewer draws for one step of an episode. uuv_viz fills it from
// its own episode, or (--watch) reads it from files that a running experiment
// writes with save_snapshot. Reading or writing one never changes the episode.

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "uuv/episode.hpp"

namespace uuv {

struct Snapshot {
    bool valid = false, done = false, complete = false;
    std::string error;
    int n = 0, L = 3, t = 0, horizon = 0, true_pos = 0, last_action = -1, fallbacks = 0, particles_k = 0;
    std::string policy, filter, eval;
    bool known = false, mission = false;
    int ar0 = 0, ar1 = -1, ac0 = 0, ac1 = -1;  // channel (inclusive), mission only
    std::vector<int> home;
    double clear_target = 0;
    uint64_t seed = 0;
    std::vector<int8_t> map;
    std::vector<int> path;
    std::vector<double> pos, cells;
    std::vector<std::pair<int, double>> particles;
    std::vector<int> footprint;  // cells observed at the last step
    StepRecord rec;
    std::vector<float> ham_hist, pos_hist, cost_hist, clear_hist;
    GospaOptions gospa;  // every = 0: not tracked
    CellRect pad;        // area + c cells, what GospaScore::area covers
    std::vector<GospaScore> gospa_hist;
    std::vector<double> seabed;  // metres per cell; empty without cfg.seabed
    bool depth_obs = false;
    double depth_max = 0;
    std::vector<float> depth_hist;  // depth reading per step (NaN = none)
};

void capture(const Episode& ep, Snapshot& s);

// Writes a temporary file and renames it, so a reader never sees half a
// snapshot. Never throws: false = not written (e.g. the file was being read).
bool save_snapshot(const Snapshot& s, const std::string& path) noexcept;
// false (s unchanged) if the file is missing, damaged or from another build
bool load_snapshot(const std::string& path, Snapshot& s) noexcept;

// Steps ep until time t or the end. With a non-empty path, also saves a
// snapshot at most every `interval` seconds, plus one at the start and end.
void run_until(Episode& ep, int t, const std::string& path = "", double interval = 0.1);

}  // namespace uuv
