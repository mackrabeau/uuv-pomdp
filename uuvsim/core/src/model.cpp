#include "uuv/model.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace uuv {

std::vector<double> Config::prior() const {
    if (q.empty()) return std::vector<double>(L, 1.0 / L);
    return q;
}

Config Config::coarse_world() const {
    const int s = world_scale;
    const auto blocks = [s](int cells) {
        if (cells % s != 0)
            throw std::invalid_argument("world_scale: n, the home square and the area must line up with the blocks");
        return cells / s;
    };
    Config c = *this;
    c.world_scale = 1;
    c.n = blocks(n);
    c.r = 1;  // not used to draw the map
    c.p0 = (p0 / n / s) * c.n + (p0 % n) / s;
    if (mission) {
        c.home_size = blocks(home_size);
        c.home_r0 = blocks(home_r0);
        c.home_c0 = blocks(home_c0);
        // resolve the default channel on this grid (same rule as Model)
        c.area_r0 = blocks(area_r0 >= 0 ? area_r0 : n / 2 - 2);
        c.area_r1 = blocks((area_r1 >= 0 ? area_r1 : n / 2 + 1) + 1) - 1;
        c.area_c0 = blocks(area_c0 >= 0 ? area_c0 : 0);
        c.area_c1 = blocks((area_c1 >= 0 ? area_c1 : n - 1) + 1) - 1;
    }
    return c;
}

void Config::validate() const {
    if (n < 1) throw std::invalid_argument("n must be >= 1");
    if (r < 1) throw std::invalid_argument("r must be >= 1");
    if (L < 2 || L > 3) throw std::invalid_argument("L must be 2 or 3 (confusion model is defined for 3 labels)");
    if (!q.empty()) {
        if ((int)q.size() != L) throw std::invalid_argument("q must have L entries");
        double s = 0;
        for (double v : q) {
            if (v < 0) throw std::invalid_argument("q must be nonnegative");
            s += v;
        }
        if (std::abs(s - 1.0) > 1e-9) throw std::invalid_argument("q must sum to 1");
    }
    if (slip < 0 || slip >= 1) throw std::invalid_argument("slip must be in [0,1)");
    if (eps < 0 || eps > 1) throw std::invalid_argument("eps must be in [0,1]");
    if (sonar_class < 0 || sonar_class > 1) throw std::invalid_argument("sonar_class must be in [0,1]");
    if (p0 < 0 || p0 >= n * n) throw std::invalid_argument("p0 out of grid");
    if (beta <= 0 || beta >= 1) throw std::invalid_argument("beta must be in (0,1)");
    if (strike_mine < 0 || strike_obj < 0) throw std::invalid_argument("strike costs must be >= 0");
    if (safety_eval != "exact_root" && safety_eval != "marginal")
        throw std::invalid_argument("safety_eval must be exact_root or marginal");
    if (mine_trigger < 0 || mine_trigger > 1) throw std::invalid_argument("mine_trigger must be in [0,1]");
    if (shield_delta < 0 || shield_delta > 1) throw std::invalid_argument("shield_delta must be in [0,1]");
    if (particles < 1) throw std::invalid_argument("particles must be >= 1");
    {
        int disk = 0;  // sensor offsets ||delta|| <= r must fit the offset mask
        for (int di = -r; di <= r; ++di)
            for (int dj = -r; dj <= r; ++dj) disk += di * di + dj * dj <= r * r;
        const int idn = inspect ? (2 * id_radius + 1) * (2 * id_radius + 1) : 0;
        if (disk + idn > ObsMask::kMaxOffsets)
            throw std::invalid_argument("sonar disk + identification square exceed the 256-bit offset mask (r <= 8)");
    }
    if (!world_q.empty()) {
        if ((int)world_q.size() != L) throw std::invalid_argument("world_q must have L entries");
        double s = 0;
        for (double v : world_q) {
            if (v < 0) throw std::invalid_argument("world_q must be nonnegative");
            s += v;
        }
        if (std::abs(s - 1.0) > 1e-9) throw std::invalid_argument("world_q must sum to 1");
    }
    if (world_mines_in_area && (!mission || world_mines < 0))
        throw std::invalid_argument("world_mines_in_area needs mission and world_mines >= 0");
    if (world_mines + std::max(0, world_objects) >= n * n || world_objects >= n * n)
        throw std::invalid_argument("world_mines + world_objects must leave free cells");
    if ((world_mines > 0 && L < 2) || (world_objects > 0 && L < 3))
        throw std::invalid_argument("world counts need the matching labels (L)");
    if (rh_depth < 1 || rh_samples < 1) throw std::invalid_argument("rh_depth, rh_samples must be >= 1");
    if (mcts_sims < 1 || mcts_depth < 1 || rollout_depth < 0) throw std::invalid_argument("mcts_sims, mcts_depth must be >= 1, rollout_depth >= 0");
    if (threads < 1) throw std::invalid_argument("threads must be >= 1");
    if (boundary != "clip" && boundary != "water" && boundary != "unknown")
        throw std::invalid_argument("boundary must be clip, water or unknown");
    if (boundary == "unknown") {
        if (world_mines >= 0 || world_objects >= 0)
            throw std::invalid_argument("world count mode depends on the window size; use world_q under boundary=unknown");
        if (mission && (area_r0 < 0 || area_r1 < 0 || area_c0 < 0 || area_c1 < 0))
            throw std::invalid_argument("boundary=unknown with a mission needs area_r0/area_r1/area_c0/area_c1 set explicitly (the default channel depends on n)");
    }
    if (eval != "none" && eval != "net") throw std::invalid_argument("eval must be none or net");
    if (eval == "net" && value_net.empty()) throw std::invalid_argument("eval=net needs value_net");
    if (lambda_move < 0) throw std::invalid_argument("lambda_move must be >= 0");
    if (inspect && (id_radius < 0 || id_acc <= 0 || id_acc > 1))
        throw std::invalid_argument("id_radius >= 0, id_acc in (0,1]");
    if (dest_horizon < 1 || dest_samples < 1 || dest_area_targets < 0 || dest_frontier_targets < 0)
        throw std::invalid_argument("dest_horizon, dest_samples >= 1; dest targets >= 0");
    if (dest_check && !mag_mines) throw std::invalid_argument("dest_check needs mag_mines");
    if (dest_base < 0 || dest_base > 2) throw std::invalid_argument("dest_base must be 0 (base_action), 1 (stay) or 2 (random)");
    if (abs_region < 1 || abs_sims < 1 || abs_scenarios < 1 || abs_depth < 1 || abs_macro_len < 1 || abs_regions_k < 0 || abs_ucb_c < 0)
        throw std::invalid_argument("abs_region, abs_sims, abs_scenarios, abs_depth, abs_macro_len >= 1; abs_regions_k, abs_ucb_c >= 0");
    if (mission) {
        if (home_size < 1 || home_size >= n) throw std::invalid_argument("home_size must be in [1, n)");
        if (home_r0 < 0 || home_c0 < 0 || home_r0 + home_size > n || home_c0 + home_size > n)
            throw std::invalid_argument("home square out of the grid");
        if (p0 / n < home_r0 || p0 / n >= home_r0 + home_size || p0 % n < home_c0 || p0 % n >= home_c0 + home_size)
            throw std::invalid_argument("p0 must lie in the home square");
        if (clear_target <= 0 || clear_target >= 1) throw std::invalid_argument("clear_target must be in (0,1)");
        if (declare_p <= 0 || declare_p > 1) throw std::invalid_argument("declare_p must be in (0,1]");
        const int r0 = area_r0 >= 0 ? area_r0 : n / 2 - 2, r1 = area_r1 >= 0 ? area_r1 : n / 2 + 1;
        const int c0 = area_c0 >= 0 ? area_c0 : 0, c1 = area_c1 >= 0 ? area_c1 : n - 1;
        if (r0 < 0 || r1 >= n || c0 < 0 || c1 >= n || r0 > r1 || c0 > c1)
            throw std::invalid_argument("clearance area out of the grid");
        const int h_r1 = home_r0 + home_size - 1, h_c1 = home_c0 + home_size - 1;
        if (r0 <= h_r1 && r1 >= home_r0 && c0 <= h_c1 && c1 >= home_c0)
            throw std::invalid_argument("clearance area overlaps the home square");
        if (world_mines_in_area && world_mines > (r1 - r0 + 1) * (c1 - c0 + 1))
            throw std::invalid_argument("world_mines_in_area: more mines than area cells");
    }
    if (seabed) {
        if (depth_shore <= 0 || depth_deep < depth_shore)
            throw std::invalid_argument("seabed needs 0 < depth_shore <= depth_deep");
        if (depth_relief < 0) throw std::invalid_argument("depth_relief must be >= 0");
    }
    if (depth_obs) {
        if (!seabed) throw std::invalid_argument("depth_obs needs seabed");
        if (depth_max <= 0 || depth_sigma <= 0) throw std::invalid_argument("depth_max and depth_sigma must be > 0");
    }
    if (mag_map || mag_mines) {
        if (cell_m <= 0 || mag_height <= 0 || mag_sigma <= 0 || mag_drift_tau <= 0 || mag_map_scale <= 0)
            throw std::invalid_argument("cell_m, mag_height, mag_sigma, mag_drift_tau, mag_map_scale must be > 0");
        if (mag_drift_sd < 0 || mag_map_sd < 0 || mag_map_err_sd < 0 || mag_moment_mine < 0 || mag_moment_object < 0)
            throw std::invalid_argument("mag_drift_sd, mag_map_sd, mag_map_err_sd, mag_moment_* must be >= 0");
        if (mag_object_none < 0 || mag_object_none > 1 || mag_outlier < 0 || mag_outlier >= 1)
            throw std::invalid_argument("mag_object_none must be in [0,1], mag_outlier in [0,1)");
        if (mag_range < 0 || mag_range > 9) throw std::invalid_argument("mag_range must be in [0,9]");
        if (mag_exact < 1 || mag_exact > 5) throw std::invalid_argument("mag_exact must be in [1,5]");
        // cells outside the window hold mines the filters don't track
        if (mag_mines && boundary == "unknown") throw std::invalid_argument("mag_mines doesn't work with boundary=unknown");
    }
    if (world_scale < 1) throw std::invalid_argument("world_scale must be >= 1");
    if (world_scale > 1) {
        if (world_mines < 0 && world_objects < 0)
            throw std::invalid_argument("world_scale > 1 needs world_mines or world_objects");
        coarse_world().validate();  // also checks that the mines and objects fit
    }
}

Model::Model(const Config& cfg) : cfg_(cfg) {
    cfg_.validate();
    n = cfg_.n;
    r = cfg_.r;
    L = cfg_.L;
    num_cells = n * n;
    prior_ = cfg_.prior();
    home_prior_.assign(L, 0.0);
    home_prior_[0] = 1.0;
    if (cfg_.mission) {
        home_.assign(num_cells, 0);
        area_.assign(num_cells, 0);
        const int r0 = cfg_.area_r0 >= 0 ? cfg_.area_r0 : n / 2 - 2, r1 = cfg_.area_r1 >= 0 ? cfg_.area_r1 : n / 2 + 1;
        const int c0 = cfg_.area_c0 >= 0 ? cfg_.area_c0 : 0, c1 = cfg_.area_c1 >= 0 ? cfg_.area_c1 : n - 1;
        ar0_ = r0, ar1_ = r1, ac0_ = c0, ac1_ = c1;
        for (int k = 0; k < num_cells; ++k) {
            const int i = k / n, j = k % n;
            if (i >= cfg_.home_r0 && i < cfg_.home_r0 + cfg_.home_size && j >= cfg_.home_c0 &&
                j < cfg_.home_c0 + cfg_.home_size)
                home_[k] = 1, home_list_.push_back(k);
            if (i >= r0 && i <= r1 && j >= c0 && j <= c1) area_[k] = 1, area_list_.push_back(k);
        }
    }

    for (int x : {0, 1, -1})
        for (int y : {0, 1, -1}) actions_.push_back({x, y});
    actions_.push_back({0, 0});  // 9: inspect (holds position)
    stay_ = action_index(0, 0);

    // sensor offsets ||delta|| <= r, same order as the Python build_offsets()
    for (int di = -r; di <= r; ++di)
        for (int dj = -r; dj <= r; ++dj)
            if (di * di + dj * dj <= r * r) offsets_.push_back({di, dj, std::sqrt(double(di * di + dj * dj))});
    sonar_len = (int)offsets_.size();
    if (cfg_.inspect)  // identification sensor offsets: Chebyshev square of radius id_radius
        for (int di = -cfg_.id_radius; di <= cfg_.id_radius; ++di)
            for (int dj = -cfg_.id_radius; dj <= cfg_.id_radius; ++dj)
                offsets_.push_back({di, dj, std::sqrt(double(di * di + dj * dj))});
    obs_len = (int)offsets_.size();

    // confusion model rho (paper Table 1); for L=2 the 3-vector is truncated
    // and renormalised, as in the Python code
    const double e = cfg_.eps;
    rho_.assign(obs_len * L * L, 0.0);
    for (int o = sonar_len; o < obs_len; ++o)  // identification sensor: uniform accuracy
        for (int t = 0; t < L; ++t)
            for (int l = 0; l < L; ++l)
                rho_[(o * L + t) * L + l] = (l == t) ? cfg_.id_acc : (1.0 - cfg_.id_acc) / (L - 1);
    for (int o = 0; o < sonar_len; ++o) {
        const double d = 1.0 - offsets_[o].dist / r;
        for (int t = 0; t < L; ++t) {
            double p[3];
            if (t == 0) {
                p[0] = e * d + (1 - e);
                p[1] = (e / 2) * (1 - d);
                p[2] = (e / 2) * (1 - d);
            } else if (t == 1) {
                p[0] = e * (1 - d);
                p[1] = ((1 + e) / 2) * d + (1 - e) / 2;
                p[2] = ((1 - e) / 2) * (1 - d);
            } else {
                p[0] = e * (1 - d);
                p[1] = ((1 - e) / 2) * (1 - d);
                p[2] = ((1 + e) / 2) * d + (1 - e) / 2;
            }
            if (t > 0 && cfg_.sonar_class < 1) {
                const double mid = (p[1] + p[2]) / 2;
                p[1] = mid + cfg_.sonar_class * (p[1] - mid);
                p[2] = mid + cfg_.sonar_class * (p[2] - mid);
            }
            double s = 0;
            for (int l = 0; l < L; ++l) s += p[l];
            for (int l = 0; l < L; ++l) rho_[(o * L + t) * L + l] = p[l] / s;
        }
    }

    // "unknown": reading distribution of an untracked (outside) cell under the
    // agent's prior, sum_l q(l) rho(. | l), one length-L row per sonar offset,
    // appended after the obs_len x L x L confusion block (see outside_obs_dist)
    if (cfg_.boundary == "unknown") {
        rho_.resize(obs_len * L * L + sonar_len * L, 0.0);
        for (int o = 0; o < sonar_len; ++o)
            for (int y = 0; y < L; ++y) {
                double s = 0;
                for (int l = 0; l < L; ++l) s += prior_[l] * rho(o, l, y);
                rho_[obs_len * L * L + o * L + y] = s;
            }
    }

    // footprints Delta(p)
    foot_.resize(num_cells);
    outside_.resize(num_cells);
    mask_.assign(num_cells, ObsMask{});
    const bool water = cfg_.boundary == "water" || cfg_.boundary == "unknown";  // every sonar offset reads
    foot_id_.resize(num_cells);
    mask_id_.assign(num_cells, ObsMask{});
    for (int k = 0; k < num_cells; ++k) {
        const int i = row(k), j = col(k);
        for (int o = sonar_len; o < obs_len; ++o) {  // identification sensor: in-grid cells only
            const int ii = i + offsets_[o].di, jj = j + offsets_[o].dj;
            if (ii < 0 || ii >= n || jj < 0 || jj >= n) continue;
            foot_id_[k].push_back({o, cell(ii, jj)});
            mask_id_[k].set(o);
        }
        for (int o = 0; o < sonar_len; ++o) {
            const int ii = i + offsets_[o].di, jj = j + offsets_[o].dj;
            if (ii < 0 || ii >= n || jj < 0 || jj >= n) {
                if (water) {
                    outside_[k].push_back(o);
                    mask_[k].set(o);
                }
                continue;
            }
            foot_[k].push_back({o, cell(ii, jj)});
            mask_[k].set(o);
        }
    }

    // transition kernel: 1-slip on tau(p,u), slip spread over its in-bounds
    // neighbours (paper eq. 4)
    trans_.resize(num_cells * num_actions);
    for (int p = 0; p < num_cells; ++p) {
        for (int a = 0; a < num_actions; ++a) {
            const int c = tau(p, a);
            std::vector<int> nb;
            for (int b = 0; b < num_actions; ++b) {
                const int q = tau(c, b);
                if (q != c) nb.push_back(q);
            }
            auto& t = trans_[p * num_actions + a];
            const bool hold = actions_[a].di == 0 && actions_[a].dj == 0 && (cfg_.stay_no_slip || a == kInspect);
            if (nb.empty() || cfg_.slip == 0.0 || hold) {
                t.push_back({c, 1.0});
                continue;
            }
            t.push_back({c, 1.0 - cfg_.slip});
            for (int q : nb) t.push_back({q, cfg_.slip / nb.size()});
        }
    }

    // safety geometry
    prox_.resize(num_cells);
    // local window scan (row-major, so the same cells in the same order as
    // the old all-pairs loop); O(n^2 d_min^2) instead of O(n^4)
    const int dm = (int)std::floor(cfg_.d_min);
    for (int p = 0; p < num_cells; ++p)
        for (int ii = std::max(0, row(p) - dm); ii <= std::min(n - 1, row(p) + dm); ++ii)
            for (int jj = std::max(0, col(p) - dm); jj <= std::min(n - 1, col(p) + dm); ++jj) {
                const double di = row(p) - ii, dj = col(p) - jj;
                if (std::sqrt(di * di + dj * dj) <= cfg_.d_min) prox_[p].push_back(cell(ii, jj));
            }
    lambda_.assign(L, 0.0);
    if (L > 1) lambda_[1] = cfg_.lambda_mine;
    if (L > 2) lambda_[2] = cfg_.lambda_obj;
    strike_.assign(L, 0.0);
    if (L > 1) strike_[1] = cfg_.strike_mine * cfg_.mine_trigger;
    if (L > 2) strike_[2] = cfg_.strike_obj;

    init_mag();
    if (cfg_.seabed) seabed_ = make_seabed(cfg_, cfg_.seabed_seed < 0 ? 0 : (uint64_t)cfg_.seabed_seed);
}

int Model::action_index(int di, int dj) const {
    for (int a = 0; a < num_actions; ++a)
        if (actions_[a].di == di && actions_[a].dj == dj) return a;
    return -1;
}

int Model::tau(int pos, int a) const {
    const int i = row(pos) + actions_[a].di, j = col(pos) + actions_[a].dj;
    if (i < 0 || i >= n || j < 0 || j >= n) return pos;
    return cell(i, j);
}

std::vector<int8_t> Model::sample_map(Rng& rng) const {
    std::vector<int8_t> m(num_cells);
    for (int k = 0; k < num_cells; ++k) m[k] = (int8_t)rng.categorical(cell_prior(k), L);
    return m;
}

const double* Model::outside_obs_dist(int off) const {
    if (unknown_boundary()) return &rho_[obs_len * L * L + off * L];
    return rho_row(off, 0);
}

namespace {
// uniform in [0, 1) from a hash (top 53 bits)
double hash_uniform(uint64_t h) { return double(h >> 11) * (1.0 / 9007199254740992.0); }
// inverse CDF of the unnormalised weights w[0..n) at u in [0, 1) (same rule
// as Rng::categorical: zero weights are never returned)
int inverse_cdf(const double* w, int n, double u) {
    double total = 0.0;
    for (int i = 0; i < n; ++i) total += w[i];
    u *= total;
    int last = 0;
    for (int i = 0; i < n; ++i) {
        if (w[i] <= 0.0) continue;
        last = i;
        u -= w[i];
        if (u < 0.0) return i;
    }
    return last;
}
}  // namespace

int Model::world_label(uint64_t ws, int i, int j) const {
    const Config& c = cfg_;
    if (c.mission && i >= c.home_r0 && i < c.home_r0 + c.home_size && j >= c.home_c0 && j < c.home_c0 + c.home_size)
        return 0;  // the home square is mine- and object-free
    const int pi = c.p0 / n, pj = c.p0 % n;
    const int64_t di = int64_t(i) - pi, dj = int64_t(j) - pj;
    const uint64_t h = hash_seed(hash_seed(ws, (uint64_t)di), (uint64_t)dj);
    const std::vector<double>& w = c.world_q.empty() ? prior_ : c.world_q;
    int l = inverse_cdf(w.data(), L, hash_uniform(h));
    if (c.safe_launch && L > 1 && di == 0 && dj == 0 && l == 1) {
        // launch cell: redraw from w restricted to non-mine labels (second hash)
        std::vector<double> nw = w;
        nw[1] = 0.0;
        l = inverse_cdf(nw.data(), L, hash_uniform(hash_seed(h, 0x5afe1a0c5afe1a0cULL)));
    }
    return l;
}

std::vector<int8_t> Model::sample_world(Rng& rng, uint64_t* world_seed) const {
    if (unknown_boundary()) {
        const uint64_t ws = rng.next();
        if (world_seed) *world_seed = ws;
        std::vector<int8_t> m(num_cells);
        for (int k = 0; k < num_cells; ++k) m[k] = (int8_t)world_label(ws, row(k), col(k));
        return m;
    }
    if (world_seed) *world_seed = 0;
    const Config& c = cfg_;
    const bool safe = c.safe_launch && L > 1;
    if (c.world_scale > 1) {
        // same draws as the coarser grid, each label at the centre of its block
        const int s = c.world_scale;
        const Model coarse(c.coarse_world());
        const auto small = coarse.sample_world(rng);
        std::vector<int8_t> m(num_cells, 0);
        for (int k = 0; k < coarse.num_cells; ++k)
            m[(coarse.row(k) * s + s / 2) * n + coarse.col(k) * s + s / 2] = small[k];
        return m;
    }
    if (c.world_mines >= 0 || c.world_objects >= 0) {
        // count mode: exactly k mines and m objects, uniformly placed (mines
        // never on the launch cell when safe_launch)
        std::vector<int8_t> m(num_cells, 0);
        std::vector<int> free;
        for (int k = 0; k < num_cells; ++k)
            if (!(safe && k == c.p0) && !in_home(k)) free.push_back(k);
        auto place = [&](int count, int8_t label) {
            for (int i = 0; i < count && !free.empty(); ++i) {
                const int j = rng.below((int)free.size());
                m[free[j]] = label;
                free[j] = free.back();
                free.pop_back();
            }
        };
        if (c.world_mines_in_area) {
            // mines from the area cells only (never the launch cell: it is in
            // the home square); objects from every cell that is left
            const std::vector<int> all = free;
            free = area_cells();
            place(c.world_mines, 1);
            free.clear();
            for (int k : all)
                if (m[k] == 0) free.push_back(k);
        } else {
            place(std::max(0, c.world_mines), 1);
        }
        if (safe && std::max(0, c.world_objects) > 0 && !in_home(c.p0)) free.push_back(c.p0);  // objects may sit at launch
        place(std::max(0, c.world_objects), 2);
        return m;
    }
    const std::vector<double> w = c.world_q.empty() ? prior_ : c.world_q;
    std::vector<int8_t> m(num_cells);
    for (auto& v : m) v = (int8_t)rng.categorical(w.data(), L);
    if (safe && m[c.p0] == 1) {
        // redraw only the launch cell, from w restricted to non-mine labels
        std::vector<double> nw = w;
        nw[1] = 0.0;
        m[c.p0] = (int8_t)rng.categorical(nw.data(), L);
    }
    for (int k : home_list_) m[k] = 0;  // the home square is mine- and object-free
    return m;
}

int Model::sample_next(int pos, int a, Rng& rng) const {
    const auto& t = trans(pos, a);
    double u = rng.uniform();
    for (const auto& e : t) {
        u -= e.prob;
        if (u < 0) return e.pos;
    }
    return t.back().pos;
}

double Model::outside_likelihood(int pos, const Obs& y) const {
    double lik = 1.0;
    for (int o : outside(pos, y.sensor)) {
        const int rv = y.y[o];
        if (rv >= 0) lik *= outside_obs_dist(o)[rv];
    }
    return lik;
}

Obs Model::sample_observation(const std::vector<int8_t>& map, int pos, Rng& rng, int sensor, uint64_t world_seed,
                              const MagTruth* mag) const {
    Obs o;
    o.y.assign(obs_len, -1);
    o.sensor = sensor;
    o.mask = mask(pos, sensor);
    for (const auto& fe : footprint(pos, sensor))
        o.y[fe.off] = (int8_t)rng.categorical(rho_row(fe.off, map[fe.cell]), L);
    if (unknown_boundary()) {  // outside cells read the hashed Z^2 world
        const int i = row(pos), j = col(pos);
        for (int off : outside(pos, sensor)) {
            const int l = world_label(world_seed, i + offsets_[off].di, j + offsets_[off].dj);
            o.y[off] = (int8_t)rng.categorical(rho_row(off, l), L);
        }
    } else {
        for (int off : outside(pos, sensor)) o.y[off] = (int8_t)rng.categorical(rho_row(off, 0), L);
    }
    if (cfg_.known_position) o.pos_hint = pos;
    if (cfg_.depth_obs) o.depth = sample_depth(pos, rng);  // after the sonar: its draws don't change
    if (mag && mag_obs()) o.mag = sample_mag(pos, *mag, rng);
    return o;
}

// ---------------------------------------------------------------- seabed

namespace {
double lattice(uint64_t s, int64_t i, int64_t j) {  // in [-1, 1)
    return 2.0 * hash_uniform(hash_seed(hash_seed(s, (uint64_t)i), (uint64_t)j)) - 1.0;
}
// smooth value noise in [-1, 1], unit lattice spacing
double value_noise(uint64_t s, double x, double y) {
    const double fx = std::floor(x), fy = std::floor(y);
    const int64_t i = (int64_t)fx, j = (int64_t)fy;
    double tx = x - fx, ty = y - fy;
    tx = tx * tx * (3 - 2 * tx);
    ty = ty * ty * (3 - 2 * ty);
    const double a = lattice(s, i, j), b = lattice(s, i + 1, j), c = lattice(s, i, j + 1), d = lattice(s, i + 1, j + 1);
    return (a + (b - a) * tx) * (1 - ty) + (c + (d - c) * tx) * ty;
}
// fractal noise in about [-1, 1]: `oct` octaves from frequency f
double fbm(uint64_t s, double x, double y, double f, int oct) {
    double v = 0, amp = 1, norm = 0;
    for (int o = 0; o < oct; ++o, f *= 2, amp *= 0.5) {
        v += amp * value_noise(hash_seed(s, (uint64_t)o), x * f, y * f);
        norm += amp;
    }
    return v / norm;
}
double seg_dist(double x, double y, double ax, double ay, double bx, double by) {
    const double vx = bx - ax, vy = by - ay, wx = x - ax, wy = y - ay;
    double t = (vx * wx + vy * wy) / (vx * vx + vy * vy);
    t = t < 0 ? 0 : t > 1 ? 1 : t;
    const double dx = wx - t * vx, dy = wy - t * vy;
    return std::sqrt(dx * dx + dy * dy);
}
}  // namespace

std::vector<double> Model::make_seabed(const Config& c, uint64_t s) {
    // Coordinates: x = column, y = row, both in [0, 1] (cell centres), so the
    // field doesn't depend on n. Shore = the grid edge.
    Rng rng(hash_seed(s, 0x5eabed));
    const double span = c.depth_deep - c.depth_shore, rel = c.depth_relief;
    struct Valley { double ax, ay, bx, by, w, a; };
    struct Bank { double x, y, w, a; };
    std::vector<Valley> valleys;
    std::vector<Bank> banks;
    // valleys: from near the shore towards the middle (old river beds, scour channels)
    const int nv = 2 + rng.below(2);
    for (int v = 0; v < nv; ++v) {
        const double side = rng.uniform() * 4, along = 0.15 + 0.7 * rng.uniform(), in = 0.05 + 0.1 * rng.uniform();
        double ax, ay;
        if (side < 1) ax = along, ay = in;
        else if (side < 2) ax = along, ay = 1 - in;
        else if (side < 3) ax = in, ay = along;
        else ax = 1 - in, ay = along;
        const double bx = 0.3 + 0.4 * rng.uniform(), by = 0.3 + 0.4 * rng.uniform();
        valleys.push_back({ax, ay, bx, by, 0.04 + 0.05 * rng.uniform(), rel * (1.0 + 1.0 * rng.uniform())});
    }
    // banks: shallow patches (sand banks, rock)
    const int nb = 1 + rng.below(3);
    for (int b = 0; b < nb; ++b)
        banks.push_back({0.2 + 0.6 * rng.uniform(), 0.2 + 0.6 * rng.uniform(), 0.05 + 0.1 * rng.uniform(),
                         rel * (1.0 + 1.0 * rng.uniform())});
    const uint64_t sw = hash_seed(s, 1), sx = hash_seed(s, 2), sy = hash_seed(s, 3);

    const int n = c.n;
    std::vector<double> d((size_t)n * n);
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) {
            const double x0 = (j + 0.5) / n, y0 = (i + 0.5) / n;
            // warp the coordinates so the depth contours wander instead of following the edge
            const double x = x0 + 0.16 * fbm(sx, x0, y0, 2.0, 3), y = y0 + 0.16 * fbm(sy, x0, y0, 2.0, 3);
            double e = 2 * std::min(std::min(x, y), std::min(1 - x, 1 - y));  // 0 at the shore, 1 in the middle
            e = e < 0 ? 0 : e > 1 ? 1 : e;
            const double shelf = 1 - (1 - e) * (1 - e);  // steep near the shore, flat in the middle
            double h = shelf;
            for (const auto& v : valleys) {
                const double dd = seg_dist(x, y, v.ax, v.ay, v.bx, v.by);
                h += v.a * std::exp(-dd * dd / (2 * v.w * v.w)) * (0.3 + 0.7 * shelf);
            }
            for (const auto& b : banks) {
                const double dx = x - b.x, dy = y - b.y;
                h -= b.a * std::exp(-(dx * dx + dy * dy) / (2 * b.w * b.w)) * shelf;
            }
            h += 0.5 * rel * fbm(sw, x0, y0, 4.0, 4) * (0.2 + 0.8 * shelf);
            d[(size_t)i * n + j] = std::max(0.5 * c.depth_shore, c.depth_shore + span * h);
        }
    return d;
}

double Model::sample_depth(int pos, Rng& rng) const {
    // Box-Muller (two uniforms per reading)
    const double u1 = 1.0 - rng.uniform(), u2 = rng.uniform();
    const double z = std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2);
    return travel_depth(pos) + cfg_.depth_sigma * z;
}

double Model::depth_likelihood(int pos, double reading) const {
    if (!cfg_.depth_obs || std::isnan(reading)) return 1.0;
    const double z = (reading - travel_depth(pos)) / cfg_.depth_sigma;
    return std::exp(-0.5 * z * z);
}

}  // namespace uuv
