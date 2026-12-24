#pragma once
// Belief filters F(pi, y, u) (paper eq. 9) over x = (M, p).
//
//   ExactBelief    full joint over L^(n^2) maps x n^2 positions. Ground truth,
//                  only feasible for tiny grids (n <= 3).
//   FactoredBelief position marginal x independent per-cell label marginals,
//                  updated by assumed-density filtering (Bayes update, then
//                  projection back onto the factored family). Exact when the
//                  position is known; otherwise ignores position-map coupling.
//   RBPFBelief     Rao-Blackwellized particle filter: K position-trajectory
//                  particles, each with an exact per-cell map posterior given
//                  its trajectory (given the path, cells are independent, so
//                  this is exact as K -> infinity). Optimal proposal over the
//                  <= 9 successor cells.
//
// All filters expose the position marginal (n^2) and per-cell label
// marginals (n^2 * L, cell-major), which is what costs, metrics, planners
// and the viewer consume.

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "uuv/model.hpp"

namespace uuv {

struct MagPosterior;  // magnetometer.hpp

class Belief {
public:
    virtual ~Belief() = default;
    virtual std::unique_ptr<Belief> clone() const = 0;
    virtual void update(int a, const Obs& y, Rng& rng) = 0;
    virtual const std::vector<double>& pos_marginal() const = 0;
    virtual const std::vector<double>& cell_marginals() const = 0;
    virtual const char* name() const = 0;
    // weighted position hypotheses (particles for the RBPF, support otherwise)
    virtual void particles(std::vector<std::pair<int, double>>& out) const;
    // E_pi[ sum_{p'} T(p'|p,a) f(p', map) ], where f sees the map as per-cell
    // label probabilities (n^2 x L). Evaluated on the JOINT belief where the
    // filter has one (exact: per map; RBPF: per particle, with that particle's
    // own map), so the position-map coupling is kept. The default (and the
    // factored filter) uses marginals, i.e. treats position and map as
    // independent. Used for the safety cost and the strike probability.
    using CellFn = std::function<double(int, const double*)>;
    virtual double expect_next(const Model& m, int a, const CellFn& f) const;
    // One map M ~ pi_map (n^2 labels), for evaluation. Drawn from the JOINT
    // belief where the filter has one (exact: a whole map; RBPF: a particle by
    // weight, then its own cells), so dependence between cells is kept. The
    // default (and the factored filter) draws each cell from its marginal.
    virtual void sample_map(Rng& rng, std::vector<int8_t>& out) const;
    // One state (M, p) ~ pi: fills the map and returns the position. Joint where
    // the filter has a joint belief, so the map belongs to that position; the
    // default draws the map and the position independently.
    virtual int sample_state(Rng& rng, std::vector<int8_t>& map) const;

    // magnetometer drift (nT), over all hypotheses
    virtual MagDrift mag_drift() const { return {}; }

    // number of updates where no hypothesis explained y (soft fallback used)
    int fallbacks() const { return fallbacks_; }

protected:
    int fallbacks_ = 0;
};

// kind: "exact" | "factored" | "rbpf"
std::unique_ptr<Belief> make_belief(const std::string& kind, const Model& m, int p0);

// ---- information measures I(pi) on the marginals ----
double info_measure(const std::vector<double>& pos, const std::vector<double>& cells, int L, InfoMeasure im);
double shannon_pos(const std::vector<double>& pos);
double shannon_cells(const std::vector<double>& cells, int L);
double rao_cells(const std::vector<double>& cells, int L);

// ---- clearance mission ----
// log P(no undeclared mine in the clearance area) under independent cell
// marginals: sum over area cells with P(mine) < declare_p of log(1 - P(mine))
double cell_clear(const Model& m, int k, const double* b);
double log_clear(const Model& m, const std::vector<double>& cells);
// Phi(pi) = lambda_exp I(pi) - lambda_clear log P_clear(pi): the belief-change
// part of the stage cost is Phi(pi') - Phi(pi)
double objective_potential(const Model& m, const std::vector<double>& pos, const std::vector<double>& cells);

// ---- safety cost c_safe(pi, u) (paper eq. 20 + strike term) + effort ----
// (FactoredBelief::safety is the marginal approximation)
// on the joint belief (exact for ExactBelief, per-particle for RBPFBelief)
double safety_cost_joint(const Model& m, const Belief& b, int a);
// P(the cell reached after action a holds a mine), on the joint belief
double strike_prob(const Model& m, const Belief& b, int a);

// ------------------------------------------------------------------------

class FactoredBelief final : public Belief {
public:
    FactoredBelief(const Model& m, int p0);
    FactoredBelief(const Model& m, const std::vector<double>& pos, const std::vector<double>& cells);

    std::unique_ptr<Belief> clone() const override { return std::make_unique<FactoredBelief>(*this); }
    void update(int a, const Obs& y, Rng& rng) override;
    const std::vector<double>& pos_marginal() const override { return pos_; }
    const std::vector<double>& cell_marginals() const override { return cells_; }
    const char* name() const override { return "factored"; }
    void particles(std::vector<std::pair<int, double>>& out) const override;

    // planner helpers (cached / incremental, so cheap in tree search)
    double info(InfoMeasure im) const;
    double potential() const;                 // objective_potential, incrementally cached
    double log_clear() const { return sumC_; }
    double cell_entropy(int k) const { return H_[k]; }
    const std::vector<int>& support() const { return support_; }
    int map_position() const;                 // argmax of the position marginal
    double safety(int a) const;               // c_safe(pi, a)
    Obs sample_observation(int a, Rng& rng) const;  // y ~ G(. | pi, a)
    const Model& model() const { return *m_; }
    MagDrift mag_drift() const override { return drift_; }
    void set_mag_drift(const MagDrift& d) { drift_ = d; }

private:
    void init_caches();
    double likelihood(int q, const Obs& y, bool ignore_mask, const MagDrift& d, MagPosterior* mag) const;

    const Model* m_;
    std::vector<double> pos_, cells_;
    std::vector<double> H_, M_, G_, C_;  // per-cell Shannon entropy, P(mine) entropy, Rao term, log P(clear)
    double sumH_ = 0, sumM_ = 0, sumG_ = 0, sumC_ = 0;
    std::vector<int> support_;
    MagDrift drift_;
};

class ExactBelief final : public Belief {
public:
    ExactBelief(const Model& m, int p0);

    std::unique_ptr<Belief> clone() const override { return std::make_unique<ExactBelief>(*this); }
    void update(int a, const Obs& y, Rng& rng) override;
    const std::vector<double>& pos_marginal() const override { return pos_; }
    const std::vector<double>& cell_marginals() const override { return cells_; }
    const char* name() const override { return "exact"; }
    double expect_next(const Model& m, int a, const CellFn& f) const override;
    void sample_map(Rng& rng, std::vector<int8_t>& out) const override { sample_state(rng, out); }
    int sample_state(Rng& rng, std::vector<int8_t>& map) const override;

    // joint belief B[map * n^2 + pos], maps in base-L with cell 0 most significant
    const std::vector<double>& joint() const { return B_; }
    int num_maps() const { return num_maps_; }
    MagDrift mag_drift() const override;

    static long long state_count(const Model& m);  // L^(n^2) * n^2 (or -1 on overflow)

private:
    void marginals();

    const Model* m_;
    int num_maps_;
    std::vector<int8_t> maps_;  // num_maps x n^2
    std::vector<double> B_, pos_, cells_;
    std::vector<MagDrift> D_;  // drift per state (moment matched where paths merge); empty without the magnetometer
};

class RBPFBelief final : public Belief {
public:
    RBPFBelief(const Model& m, int p0, int K);

    std::unique_ptr<Belief> clone() const override { return std::make_unique<RBPFBelief>(*this); }
    void update(int a, const Obs& y, Rng& rng) override;
    const std::vector<double>& pos_marginal() const override;
    const std::vector<double>& cell_marginals() const override;
    const char* name() const override { return "rbpf"; }
    double expect_next(const Model& m, int a, const CellFn& f) const override;
    void sample_map(Rng& rng, std::vector<int8_t>& out) const override { sample_state(rng, out); }
    int sample_state(Rng& rng, std::vector<int8_t>& map) const override;
    void particles(std::vector<std::pair<int, double>>& out) const override;

    MagDrift mag_drift() const override;
    int num_particles() const { return K_; }
    double ess() const;
    int resamples() const { return resamples_; }

private:
    // optional override: cell `ocell` uses distribution `ob` instead of the
    // particle's map (transition evidence about the attempted cell)
    double likelihood(int i, int q, const Obs& y, bool ignore_mask, int ocell = -1,
                      const double* ob = nullptr) const;
    void compute_marginals() const;

    const Model* m_;
    int K_;
    std::vector<int> pos_;
    std::vector<double> w_;
    std::vector<double> maps_;  // K x n^2 x L
    std::vector<MagDrift> drift_;  // per particle
    int resamples_ = 0;

    mutable bool dirty_ = true;
    mutable std::vector<double> mpos_, mcells_;
};

}  // namespace uuv
