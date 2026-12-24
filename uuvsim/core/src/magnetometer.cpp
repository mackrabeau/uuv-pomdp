#include "uuv/magnetometer.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace uuv {

namespace {

constexpr double kTwoPi = 6.283185307179586;
// Mid-latitude North American field direction, north-east-down (rows run south, columns east)
constexpr double kEarth[3] = {18.0, -4.0, 50.0};
constexpr double kOutlierRange = 1000.0;  // nT, width of the flat outlier density

// Change in field strength (nT) per A m^2 at the UUV, for an induced dipole
// (moment along Earth's field) `north`, `east` metres away and `down` below.
double dipole_kernel(double north, double east, double down) {
    const double e = std::sqrt(kEarth[0] * kEarth[0] + kEarth[1] * kEarth[1] + kEarth[2] * kEarth[2]);
    const double d2 = north * north + east * east + down * down, d = std::sqrt(d2);
    const double along = (north * kEarth[0] + east * kEarth[1] + down * kEarth[2]) / (e * d);
    return 100.0 * (3.0 * along * along - 1.0) / (d2 * d);  // mu0 / 4 pi = 1e-7 T m / A
}

}  // namespace

// a sum of plane waves, in metres from the grid centre, with standard deviation sd
std::vector<double> Model::mag_field(uint64_t seed, double sd) const {
    std::vector<double> f(num_cells, 0.0);
    Rng rng(seed);
    constexpr int W = 32;
    const double amp = sd * std::sqrt(2.0 / W);
    for (int w = 0; w < W; ++w) {
        const double lambda = cfg_.mag_map_scale * std::pow(2.0, 2.0 * rng.uniform() - 1.0);
        const double dir = kTwoPi * rng.uniform(), phase = kTwoPi * rng.uniform();
        const double kx = kTwoPi / lambda * std::cos(dir), ky = kTwoPi / lambda * std::sin(dir);
        for (int k = 0; k < num_cells; ++k) {
            const double x = (col(k) - 0.5 * (n - 1)) * cfg_.cell_m, y = (row(k) - 0.5 * (n - 1)) * cfg_.cell_m;
            f[k] += amp * std::cos(kx * x + ky * y + phase);
        }
    }
    return f;
}

std::vector<double> Model::true_background() const {
    std::vector<double> f = mag_map_;
    if (!cfg_.mag_map || cfg_.mag_map_err_sd <= 0) return f;
    const auto err = mag_field(hash_seed(cfg_.mag_seed < 0 ? 0 : (uint64_t)cfg_.mag_seed, 0x455252), cfg_.mag_map_err_sd);
    for (int k = 0; k < num_cells; ++k) f[k] += err[k];
    return f;
}

void Model::init_mag() {
    mag_mean_.assign(L, 0.0);
    mag_m2_.assign(L, 0.0);
    if (!mag_obs()) return;
    const Config& c = cfg_;
    mag_phi_ = std::exp(-1.0 / c.mag_drift_tau);
    mag_q2_ = c.mag_drift_sd * c.mag_drift_sd * (1.0 - mag_phi_ * mag_phi_);
    const uint64_t seed = c.mag_seed < 0 ? 0 : (uint64_t)c.mag_seed;

    mag_map_.assign(num_cells, 0.0);
    mag_map_var_.assign(num_cells, 0.0);
    if (c.mag_map) {
        mag_map_ = mag_field(hash_seed(seed, 0x4d4150), c.mag_map_sd);
        // the UUV is anywhere in its cell: variance from the local slope
        for (int k = 0; k < num_cells; ++k) {
            const int i = row(k), j = col(k);
            const int i0 = std::max(0, i - 1), i1 = std::min(n - 1, i + 1), j0 = std::max(0, j - 1), j1 = std::min(n - 1, j + 1);
            const double di = i1 > i0 ? (mag_map_[cell(i1, j)] - mag_map_[cell(i0, j)]) / (i1 - i0) : 0.0;
            const double dj = j1 > j0 ? (mag_map_[cell(i, j1)] - mag_map_[cell(i, j0)]) / (j1 - j0) : 0.0;
            mag_map_var_[k] = (di * di + dj * dj) / 12.0 + c.mag_map_err_sd * c.mag_map_err_sd;
        }
    }

    mag_foot_.assign(num_cells, {});
    mag_slot_.assign(obs_len, -1);
    if (!c.mag_mines) return;
    // moment of each label: mines fixed, objects nothing (mag_object_none) or uniform up to mag_moment_object
    for (int l = 1; l < L; ++l) {
        const double M = l == 1 ? c.mag_moment_mine : c.mag_moment_object, p = 1.0 - c.mag_object_none;
        mag_mean_[l] = l == 1 ? M : p * M / 2.0;
        mag_m2_[l] = l == 1 ? M * M : p * M * M / 3.0;
    }
    // kernel averaged over the UUV's position inside its cell
    const int R = c.mag_range, side = 2 * R + 1;
    mag_slots_ = side * side;
    std::vector<double> g(mag_slots_), e2(mag_slots_);
    constexpr int S = 9;
    for (int di = -R; di <= R; ++di)
        for (int dj = -R; dj <= R; ++dj) {
            double s1 = 0, s2 = 0;
            for (int a = 0; a < S; ++a)
                for (int b = 0; b < S; ++b) {
                    const double v = dipole_kernel(-(di + (a + 0.5) / S - 0.5) * c.cell_m,
                                                   (dj + (b + 0.5) / S - 0.5) * c.cell_m, c.mag_height);
                    s1 += v, s2 += v * v;
                }
            const int slot = (di + R) * side + dj + R;
            g[slot] = s1 / (S * S), e2[slot] = s2 / (S * S);
        }
    for (int k = 0; k < num_cells; ++k)
        for (int di = -R; di <= R; ++di)
            for (int dj = -R; dj <= R; ++dj)
                if (inside(row(k) + di, col(k) + dj)) {
                    const int slot = (di + R) * side + dj + R;
                    mag_foot_[k].push_back({cell(row(k) + di, col(k) + dj), slot, g[slot], e2[slot]});
                }
    for (int o = 0; o < obs_len; ++o)
        if (std::abs(offsets_[o].di) <= R && std::abs(offsets_[o].dj) <= R)
            mag_slot_[o] = (offsets_[o].di + R) * side + offsets_[o].dj + R;
}

std::vector<double> Model::sample_moments(const std::vector<int8_t>& map, Rng& rng) const {
    std::vector<double> mom(num_cells, 0.0);
    if (!cfg_.mag_mines) return mom;
    for (int k = 0; k < num_cells; ++k) {
        const double u = rng.uniform(), v = rng.uniform();  // always drawn: cell k's draw doesn't depend on the others
        if (map[k] == 1) mom[k] = cfg_.mag_moment_mine;
        if (map[k] > 1 && u >= cfg_.mag_object_none) mom[k] = cfg_.mag_moment_object * v;
    }
    return mom;
}

double Model::sample_drift(double drift, Rng& rng) const {
    return mag_phi_ * drift + std::sqrt(mag_q2_) * rng.normal();
}

double Model::sample_mag(int pos, const MagTruth& truth, Rng& rng) const {
    // the map error is in the true background, so it isn't noise here
    const double err2 = cfg_.mag_map ? cfg_.mag_map_err_sd * cfg_.mag_map_err_sd : 0.0;
    double z = truth.background[pos] + truth.drift;
    double var = cfg_.mag_sigma * cfg_.mag_sigma + std::max(0.0, mag_map_var_[pos] - err2);
    for (const auto& f : mag_foot_[pos]) {
        const double M = truth.moments[f.cell];
        z += M * f.g;
        var += M * M * (f.e2 - f.g * f.g);
    }
    return z + std::sqrt(var) * rng.normal();
}

void mag_eval(const Model& m, int q, double z, const double* cells, const MagDrift& prior, int exact,
              MagPosterior& out) {
    const int L = m.L;
    const double eps = m.cfg().mag_outlier;
    double mean = m.mag_map(q) + prior.mean;
    double var = m.cfg().mag_sigma * m.cfg().mag_sigma + m.mag_map_var(q) + prior.var;

    // the `exact` cells with the largest spread, by insertion
    struct Top { double v, mu; const MagEntry* f; } top[kMagMaxExact];
    int J = 0;
    for (const auto& f : m.mag_footprint(q)) {
        const double* b = &cells[f.slot * L];
        double mu = 0, x2 = 0;
        for (int l = 1; l < L; ++l) mu += b[l] * m.mag_mean(l), x2 += b[l] * m.mag_m2(l);
        if (x2 <= 0) continue;
        mu *= f.g;
        const double v = std::max(0.0, x2 * f.e2 - mu * mu);
        mean += mu, var += v;
        if (J == exact && (J == 0 || v <= top[J - 1].v)) continue;
        int i = J < exact ? J++ : J - 1;
        for (; i > 0 && top[i - 1].v < v; --i) top[i] = top[i - 1];
        top[i] = {v, mu, &f};
    }
    for (int j = 0; j < J; ++j) mean -= top[j].mu, var -= top[j].v;
    var = std::max(var, m.cfg().mag_sigma * m.cfg().mag_sigma);

    out.count = J;
    for (int j = 0; j < J; ++j) {
        out.cell[j] = top[j].f->cell, out.slot[j] = top[j].f->slot;
        for (int l = 0; l < L; ++l) out.post[j][l] = 0;
    }
    // mixture over the labels of those cells
    int lab[kMagMaxExact] = {0};
    double total = 0, d1 = 0, d2 = 0;
    for (;;) {
        double w = 1.0 - eps, mc = mean, vc = var;
        for (int j = 0; j < J && w > 0; ++j) {
            const MagEntry& f = *top[j].f;
            const double mu = m.mag_mean(lab[j]) * f.g;
            w *= cells[f.slot * L + lab[j]];
            mc += mu;
            vc += m.mag_m2(lab[j]) * f.e2 - mu * mu;
        }
        if (w > 0) {
            const double r = z - mc;
            w *= std::exp(-0.5 * r * r / vc) / std::sqrt(kTwoPi * vc);
            total += w;
            for (int j = 0; j < J; ++j) out.post[j][lab[j]] += w;
            const double K = prior.var / vc, d = prior.mean + K * r;
            d1 += w * d;
            d2 += w * (d * d + prior.var * (1.0 - K));
        }
        int j = 0;
        while (j < J && ++lab[j] == L) lab[j++] = 0;
        if (j == J) break;
    }
    // outlier: the reading says nothing about the map or the drift
    const double wo = eps / kOutlierRange;
    total += wo;
    if (total <= 0) {  // only without an outlier term: impossible reading
        out.lik = 0, out.count = 0, out.drift = prior;
        return;
    }
    out.lik = total;
    for (int j = 0; j < J; ++j)
        for (int l = 0; l < L; ++l) out.post[j][l] = (out.post[j][l] + wo * cells[out.slot[j] * L + l]) / total;
    d1 = (d1 + wo * prior.mean) / total;
    d2 = (d2 + wo * (prior.mean * prior.mean + prior.var)) / total;
    out.drift = {d1, std::max(0.0, d2 - d1 * d1)};
}

}  // namespace uuv
