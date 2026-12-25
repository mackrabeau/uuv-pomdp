#include "uuv/episode.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <thread>

namespace uuv {

namespace {

double ms_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

enum Stream : uint64_t { kMap = 1, kEnv = 2, kFilter = 3, kPolicy = 4, kInitScan = 5, kSeabed = 6, kMag = 7, kMagDrift = 8, kTrigger = 9 };

// seabed_seed / mag_seed < 0: one seabed and one magnetic map per episode seed, from their own streams
Config with_world_seeds(Config c, uint64_t seed) {
    if (c.seabed && c.seabed_seed < 0) c.seabed_seed = (long long)(hash_seed(seed, kSeabed) >> 1);
    if ((c.mag_map || c.mag_mines) && c.mag_seed < 0) c.mag_seed = (long long)(hash_seed(seed, kMag) >> 1);
    return c;
}

}  // namespace

Episode::Episode(const Config& cfg, const std::string& filter, const std::string& policy, uint64_t seed)
    : model_(with_world_seeds(cfg, seed)),
      seed_(seed),
      filter_rng_(hash_seed(seed, kFilter)),
      policy_rng_(hash_seed(seed, kPolicy)) {
    belief_ = make_belief(filter, model_, cfg.p0);
    policy_ = make_policy(policy, model_);
    Rng map_rng(hash_seed(seed, kMap));
    map_ = model_.sample_world(map_rng, &world_seed_);
    if (model_.mag_obs()) {
        Rng r(hash_seed((uint64_t)model_.cfg().mag_seed, kMag));
        mag_.moments = model_.sample_moments(map_, r);
        mag_.background = model_.true_background();
        if (cfg.initial_scan) {  // the filters predict the drift before the first reading too
            Rng d(hash_seed(seed, kMagDrift));
            mag_.drift = model_.sample_drift(0.0, d);
        }
    }
    pos_ = cfg.p0;
    path_.push_back(pos_);
    if (cfg.initial_scan) {
        // observe at the known launch cell: a "stay" update with the position
        // pinned to p0 is exactly the observation-only update F(pi_0, y_0)
        Rng env(hash_seed(seed_, kInitScan));
        last_obs_ = model_.sample_observation(map_, pos_, env, 0, world_seed_, &mag_);
        last_obs_.pos_hint = pos_;
        belief_->update(model_.action_index(0, 0), last_obs_, filter_rng_);
    }
    I_ = info_measure(belief_->pos_marginal(), belief_->cell_marginals(), model_.L, cfg.info);
    C_ = log_clear(model_, belief_->cell_marginals());
    record(-1, 0, 0, 0, 0, 0, 0);
}

void Episode::step() {
    if (done()) return;
    const auto t0 = std::chrono::steady_clock::now();
    const int a = policy_->act(*belief_, policy_rng_);
    advance(a, ms_since(t0));
}

void Episode::step_with(int a) {
    if (a < 0 || a >= model_.active_actions()) throw std::invalid_argument("action out of range");
    if (!done()) advance(a, 0.0);
}

void Episode::advance(int a, double plan_ms) {
    const Config& c = model_.cfg();
    const double c_safe = safety_cost_joint(model_, *belief_, a);
    p_strike_ = strike_prob(model_, *belief_, a);

    // true system: per-step noise stream depends only on (seed, t)
    Rng env(hash_seed(hash_seed(seed_, kEnv), (uint64_t)t_));
    const int attempt = model_.sample_next(pos_, a, env);
    collided_ = model_.blocks() && attempt != pos_ && map_[attempt] == Model::kObject;
    if (!collided_) pos_ = attempt;
    if (model_.mag_obs()) {
        Rng r(hash_seed(hash_seed(seed_, kMagDrift), (uint64_t)t_));
        mag_.drift = model_.sample_drift(mag_.drift, r);
    }
    last_obs_ = model_.sample_observation(map_, pos_, env, model_.sensor_of(a), world_seed_, &mag_);

    const auto t0 = std::chrono::steady_clock::now();
    belief_->update(a, last_obs_, filter_rng_);
    const double filter_ms = ms_since(t0);

    const double I2 = info_measure(belief_->pos_marginal(), belief_->cell_marginals(), model_.L, c.info);
    const double c_exp = c.lambda_exp * (I2 - I_);
    I_ = I2;
    double c_clear = 0, c_term = 0;
    if (model_.mission()) {
        const double C2 = log_clear(model_, belief_->cell_marginals());
        c_clear = -c.lambda_clear * (C2 - C_);
        C_ = C2;
        if (C_ >= std::log(c.clear_target)) cleared_ = true;
        // the mission ends when the UUV is (truly) back home with the area
        // cleared under its belief; "must clear first, then return"
        if (cleared_ && C_ >= std::log(c.clear_target) && model_.in_home(pos_)) {
            complete_ = true;
            c_term = -c.mission_reward;
        }
    }

    ++t_;
    path_.push_back(pos_);
    record(a, c_safe, c_exp, c_clear, c_term, plan_ms, filter_ms);
    if (gospa_.every > 0 && (t_ % gospa_.every == 0 || done())) score_gospa();
}

bool Episode::track_gospa(const GospaOptions& o) {
    gospa_ = GospaOptions{};
    gospa_scores_.clear();
    if (o.every <= 0) return false;
    if (o.c <= 0 || o.scale <= 0 || o.samples < 1) throw std::invalid_argument("bad GOSPA options");
    for (int l = 1; l < model_.L; ++l) {
        const double expected = model_.prior()[l] * model_.num_cells;
        if (std::max(expected, (double)std::count(map_.begin(), map_.end(), l)) > 100) return false;
    }
    gospa_ = o;
    score_gospa();
    return true;
}

void Episode::score_gospa() {
    // own generator with the same seed every time: less jitter between steps
    GospaScore s = map_gospa(model_, *belief_, map_, gospa_, seed_);
    s.t = t_;
    gospa_scores_.push_back(s);
}

void Episode::run() {
    while (!done()) step();
}

void Episode::record(int action, double c_safe, double c_exp, double c_clear, double c_term, double plan_ms,
                     double filter_ms) {
    const Model& m = model_;
    const auto& pos = belief_->pos_marginal();
    const auto& cells = belief_->cell_marginals();
    StepRecord r;
    r.t = t_;
    r.action = action;
    r.true_pos = pos_;
    r.depth = last_obs_.depth;
    r.mag = last_obs_.mag;
    r.mag_drift = mag_.drift;
    r.mag_drift_est = belief_->mag_drift().mean;

    double ham = 0, correct = 0;
    for (int k = 0; k < m.num_cells; ++k) {
        const double* b = &cells[k * m.L];
        ham += 1.0 - b[map_[k]];
        const int am = int(std::max_element(b, b + m.L) - b);
        correct += (am == map_[k]);
    }
    r.hamming = ham;
    if (m.L > 1) {
        for (int k = 0; k < m.num_cells; ++k) {
            const bool det = cells[k * m.L + 1] >= 0.5;
            if (map_[k] == 1) {
                r.mines_total += 1;
                r.mines_found += det;
                if (m.in_area(k)) r.area_mines_total += 1, r.area_mines_found += det;
            } else {
                r.false_mines += det;
            }
        }
    }
    r.map_accuracy = correct / m.num_cells;

    double msee = 0;
    for (int p = 0; p < m.num_cells; ++p) {
        if (pos[p] <= 0) continue;
        const double di = m.row(p) - m.row(pos_), dj = m.col(p) - m.col(pos_);
        msee += pos[p] * std::sqrt(di * di + dj * dj);
    }
    r.msee_pos = msee;

    int emin = m.edge_distance(pos_);
    for (int p = 0; p < m.num_cells; ++p)
        if (pos[p] > 0) emin = std::min(emin, m.edge_distance(p));
    r.edge_margin = emin - m.r;
    double ah = 0, ac = 0;
    for (int k : m.area_cells()) {
        const double* b = &cells[k * m.L];
        ah += 1.0 - b[map_[k]];
        ac += (int(std::max_element(b, b + m.L) - b) == map_[k]);
    }
    if (!m.area_cells().empty()) ac /= (double)m.area_cells().size();
    r.area_hamming = ah;
    r.area_accuracy = ac;
    r.p_true_pos = pos[pos_];
    r.H_pos = shannon_pos(pos);
    r.H_fact = r.H_pos + shannon_cells(cells, m.L);
    r.rao = rao_cells(cells, m.L);

    r.c_safe = c_safe;
    r.p_strike = action >= 0 ? p_strike_ : 0.0;
    r.c_exp = c_exp;
    r.c_clear = c_clear;
    r.c_term = c_term;
    r.clearance = m.mission() ? std::exp(C_) : 0.0;
    r.cleared = cleared_;
    r.in_home = m.in_home(pos_);
    r.complete = complete_;
    r.cost = c_safe + c_exp + c_clear + c_term;
    const StepRecord* prev = log_.empty() ? nullptr : &log_.back();
    r.disc_cost = (prev ? prev->disc_cost : 0.0) + (action >= 0 ? disc_ * r.cost : 0.0);
    if (action >= 0) disc_ *= m.cfg().beta;

    bool mine = false, obj = false;
    if (action >= 0) {
        for (int k : m.prox(pos_)) {
            mine |= (map_[k] == 1);
            obj |= (map_[k] == 2);
        }
    }
    r.mine_exposure = (prev ? prev->mine_exposure : 0) + (mine ? 1 : 0);
    r.obj_exposure = (prev ? prev->obj_exposure : 0) + (obj ? 1 : 0);
    // a strike is an ENTRY into a hazard cell (moved this step, incl. by slip), if the mine goes off;
    // occupancy counts every step spent on one (parking diagnostic)
    const bool moved = action >= 0 && path_.size() >= 2 && path_[path_.size() - 2] != pos_;
    bool strike = moved && map_[pos_] == 1;
    const double trigger = m.cfg().mine_trigger;
    if (trigger < 1)  // any step above a mine can set it off
        strike = action >= 0 && map_[pos_] == 1 && Rng(hash_seed(hash_seed(seed_, kTrigger), (uint64_t)t_)).uniform() < trigger;
    r.mine_strikes = (prev ? prev->mine_strikes : 0) + (strike ? 1 : 0);
    // with obstacles an object "strike" is a collision (blocked attempt)
    const bool obj_hit = model_.blocks() ? (action >= 0 && collided_) : (moved && map_[pos_] == 2);
    r.obj_strikes = (prev ? prev->obj_strikes : 0) + (obj_hit ? 1 : 0);
    r.mine_occupancy = (prev ? prev->mine_occupancy : 0) + (action >= 0 && map_[pos_] == 1 ? 1 : 0);
    r.obj_occupancy = (prev ? prev->obj_occupancy : 0) + (action >= 0 && map_[pos_] == 2 ? 1 : 0);
    r.plan_ms = plan_ms;
    r.cc_lambda = policy_->cc_lambda();
    r.cc_hat = policy_->cc_hat();
    r.choice = action >= 0 ? policy_->last_choice() : -1;
    r.filter_ms = filter_ms;
    log_.push_back(r);
}

std::vector<std::vector<StepRecord>> run_batch(const Config& cfg, const std::string& filter, const std::string& policy,
                                               const std::vector<uint64_t>& seeds, int threads) {
    std::vector<std::vector<StepRecord>> out(seeds.size());
    std::atomic<size_t> next{0};
    std::exception_ptr err;
    std::mutex err_mu;
    auto work = [&]() {
        try {
            for (size_t i = next++; i < seeds.size(); i = next++) {
                Episode ep(cfg, filter, policy, seeds[i]);
                ep.run();
                out[i] = ep.log();
            }
        } catch (...) {
            std::lock_guard<std::mutex> lk(err_mu);
            if (!err) err = std::current_exception();
            next = seeds.size();
        }
    };
    threads = std::max(1, std::min<int>(threads, (int)seeds.size()));
    std::vector<std::thread> pool;
    for (int t = 1; t < threads; ++t) pool.emplace_back(work);
    work();
    for (auto& th : pool) th.join();
    if (err) std::rethrow_exception(err);
    return out;
}

}  // namespace uuv
