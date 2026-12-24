#pragma once
// NV magnetometer channel (Config::mag_map / mag_mines).
//
// One scalar reading per step, the field strength minus Earth's, in nT:
//   z = A(p) + sum_k m_k g(k - p) + d + noise
//     A    known magnetic map of the background (mag_map)
//     m_k  magnetic moment of what lies in cell k, g the dipole kernel (mag_mines)
//     d    slow sensor drift, d' = phi d + N(0, sd^2 (1 - phi^2))
// The reading depends on several map cells at once, so the cells are no longer
// independent given the path. mag_eval enumerates the labels of the `exact`
// cells that matter most and treats the rest as Gaussian noise (not updated).

#include <vector>

#include "uuv/model.hpp"

namespace uuv {

constexpr int kMagMaxExact = 5, kMagMaxLabels = 8;

struct MagPosterior {
    double lik = 1.0;   // density of z given the position (normalised)
    MagDrift drift;     // drift after the reading
    int count = 0;      // cells updated
    int cell[kMagMaxExact], slot[kMagMaxExact];
    double post[kMagMaxExact][kMagMaxLabels];
};

// Reading z at position q. `cells`: label probabilities per kernel slot
// (Model::mag_slots() x L), already updated with the sonar of the same step.
void mag_eval(const Model& m, int q, double z, const double* cells, const MagDrift& prior, int exact,
              MagPosterior& out);

}  // namespace uuv
