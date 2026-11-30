#pragma once
// GOSPA map error (evaluation only, no planner uses it): the C++ version of
// python/uuvsim/metrics.py, so an episode can track it while it runs. See
// there for the definition (p = 1, alpha = 2) and the reference.

#include <cstdint>
#include <utility>
#include <vector>

#include "uuv/belief.hpp"

namespace uuv {

struct Gospa {
    double total = 0, loc = 0;  // total = loc + c / 2 * (missed + extra)
    int missed = 0, extra = 0;  // extra = false points
};
using Point = std::pair<double, double>;
Gospa gospa(const std::vector<Point>& truth, const std::vector<Point>& est, double c);

struct GospaOptions {
    double c = 2;       // cut-off in grid cells, also the padding around the area
    double scale = 1;   // scores are divided by this (k on a k times finer grid)
    int every = 0;      // steps between scores (0 = off)
    int samples = 100;  // maps drawn from the joint belief per score
};

struct GospaScore {
    int t = 0;
    double all = 0, area = 0;  // whole map / area + c cells of padding (0 without a mission)
};

// Clearance area plus ceil(c) cells on every side, inside the grid (inclusive)
struct CellRect {
    int r0 = 0, r1 = -1, c0 = 0, c1 = -1;
};
CellRect padded_area(const Model& m, double c);

// Expected GOSPA(mines) + GOSPA(objects) against the true map
GospaScore map_gospa(const Model& m, const Belief& b, const std::vector<int8_t>& truth, const GospaOptions& o,
                     uint64_t seed);

}  // namespace uuv
