#include "uuv/gospa.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace uuv {

namespace {

// Hungarian algorithm, O(rows^2 cols), rows <= cols. Returns the column of each row.
std::vector<int> assign(const std::vector<double>& cost, int rows, int cols) {
    const double inf = std::numeric_limits<double>::infinity();
    std::vector<double> u(rows + 1, 0.0), v(cols + 1, 0.0);
    std::vector<int> row_of(cols + 1, 0), way(cols + 1, 0);  // 1-based, 0 = none
    for (int i = 1; i <= rows; ++i) {
        row_of[0] = i;
        int j0 = 0;
        std::vector<double> best(cols + 1, inf);
        std::vector<char> used(cols + 1, 0);
        do {
            used[j0] = 1;
            const int i0 = row_of[j0];
            double delta = inf;
            int j1 = 0;
            for (int j = 1; j <= cols; ++j) {
                if (used[j]) continue;
                const double cur = cost[(size_t)(i0 - 1) * cols + j - 1] - u[i0] - v[j];
                if (cur < best[j]) best[j] = cur, way[j] = j0;
                if (best[j] < delta) delta = best[j], j1 = j;
            }
            for (int j = 0; j <= cols; ++j) {
                if (used[j])
                    u[row_of[j]] += delta, v[j] -= delta;
                else
                    best[j] -= delta;
            }
            j0 = j1;
        } while (row_of[j0] != 0);
        do {
            const int j1 = way[j0];
            row_of[j0] = row_of[j1];
            j0 = j1;
        } while (j0);
    }
    std::vector<int> col_of(rows, -1);
    for (int j = 1; j <= cols; ++j)
        if (row_of[j]) col_of[row_of[j] - 1] = j - 1;
    return col_of;
}

}  // namespace

Gospa gospa(const std::vector<Point>& truth, const std::vector<Point>& est, double c) {
    if (c <= 0) throw std::invalid_argument("GOSPA cut-off must be > 0");
    const auto& a = truth.size() <= est.size() ? truth : est;  // symmetric, so put the smaller set in the rows
    const auto& b = truth.size() <= est.size() ? est : truth;
    const int rows = (int)a.size(), cols = (int)b.size();
    Gospa g;
    int matched = 0;
    if (rows > 0) {
        std::vector<double> d((size_t)rows * cols);
        for (int i = 0; i < rows; ++i)
            for (int j = 0; j < cols; ++j)
                d[(size_t)i * cols + j] = std::min(c, std::hypot(a[i].first - b[j].first, a[i].second - b[j].second));
        const std::vector<int> col = assign(d, rows, cols);
        for (int i = 0; i < rows; ++i) {
            const double x = d[(size_t)i * cols + col[i]];
            if (x < c) g.loc += x, ++matched;
        }
    }
    g.missed = (int)truth.size() - matched;
    g.extra = (int)est.size() - matched;
    g.total = g.loc + 0.5 * c * (g.missed + g.extra);
    return g;
}

CellRect padded_area(const Model& m, double c) {
    if (!m.mission()) return {};
    const int p = (int)std::ceil(c);
    return {std::max(0, m.area_r0() - p), std::min(m.n - 1, m.area_r1() + p), std::max(0, m.area_c0() - p),
            std::min(m.n - 1, m.area_c1() + p)};
}

GospaScore map_gospa(const Model& m, const Belief& b, const std::vector<int8_t>& truth, const GospaOptions& o,
                     uint64_t seed) {
    if (o.samples < 1 || o.scale <= 0) throw std::invalid_argument("GOSPA needs samples >= 1 and scale > 0");
    const CellRect a = padded_area(m, o.c);
    auto points = [&](const std::vector<int8_t>& map, int label, bool area) {
        std::vector<Point> p;
        for (int k = 0; k < m.num_cells; ++k) {
            if (map[k] != label) continue;
            const int i = m.row(k), j = m.col(k);
            if (!area || (i >= a.r0 && i <= a.r1 && j >= a.c0 && j <= a.c1)) p.emplace_back(i, j);
        }
        return p;
    };
    GospaScore s;
    Rng rng(seed);
    std::vector<int8_t> map;
    for (int i = 0; i < o.samples; ++i) {
        b.sample_map(rng, map);
        for (int label = 1; label < m.L; ++label) {
            s.all += gospa(points(truth, label, false), points(map, label, false), o.c).total;
            if (m.mission()) s.area += gospa(points(truth, label, true), points(map, label, true), o.c).total;
        }
    }
    s.all /= o.samples * o.scale;
    s.area /= o.samples * o.scale;
    return s;
}

}  // namespace uuv
