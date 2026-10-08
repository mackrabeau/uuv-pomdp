#pragma once
// Leaf evaluators V(pi) ~ optimal discounted cost-to-go, used by the
// planners where the search stops (receding-horizon leaves, MCTS rollouts).
//
//   none       V = 0 (pure lookahead; the original behaviour)
//   net        learned CNN value function (trained by scripts/train_value.py)
//
// (A hand-written heuristic evaluator was tried and removed: it never beat
// "none" and was fragile to tune.)
//
// The CNN is fully convolutional with a SUM over cells at the end, so the
// same weights apply to any grid size and the value scales with the grid.

#include <memory>
#include <string>
#include <vector>

#include "uuv/belief.hpp"

namespace uuv {

// Per-cell input features of a (factored) belief, channel-major C x n x n:
//   0..2  label marginals b_k(l)  (channel 2 is 0 when L = 2)
//   3     cell entropy / log L
//   4     position marginal
//   5     expected hazard sum_l lambda_l b_k(l) / max lambda
//   6     ones (lets the net see the grid edge through zero padding)
constexpr int kFeatureChannels = 7;
void belief_features(const FactoredBelief& b, std::vector<float>& out);

class Evaluator {
public:
    virtual ~Evaluator() = default;
    // scalar cost-to-go of the full stage cost (incl. strike_mine * strikes)
    virtual double value(const FactoredBelief& b) const = 0;
    // split cost-to-go: vr = everything except mine strikes, vc = expected
    // discounted mine strikes (the constrained quantity). value = vr +
    // strike_mine * vc. Single-output nets return (value, 0).
    virtual void values(const FactoredBelief& b, double* vr, double* vc) const {
        *vr = value(b);
        *vc = 0.0;
    }
    virtual bool has_cost_head() const { return false; }
    virtual const char* name() const = 0;
};

// Built from cfg.eval / cfg.value_net. Returns nullptr for "none".
// Network files are loaded once per path and shared.
std::shared_ptr<const Evaluator> make_evaluator(const Model& m);

class ValueNet final : public Evaluator {
public:
    struct Layer {
        int cin, cout, k, dil;
        bool relu;
        std::vector<float> w;  // [cout][cin][k][k]
        std::vector<float> b;  // [cout]
    };
    // a head maps the trunk output to one channel, applies `transform`
    // per cell (0 identity, 1 softplus), sums over cells, then scale/bias
    struct Head {
        std::vector<Layer> layers;
        int transform = 0;
        float scale = 1.0f, bias = 0.0f;
    };

    // v1 files: one head (the whole stack). v2: shared trunk + heads, head 0 =
    // V_R, head 1 = V_C (expected discounted mine strikes).
    static std::shared_ptr<ValueNet> load(const std::string& path);

    double value(const FactoredBelief& b) const override;
    void values(const FactoredBelief& b, double* vr, double* vc) const override;
    bool has_cost_head() const override { return heads_.size() >= 2; }
    const char* name() const override { return "net"; }

    // raw forward pass on features x (C x n x n): one output per head
    void forward_heads(const float* x, int n, double* out) const;
    // legacy single-number interface: head 0 (+ strike-free); for tests
    double forward(const float* x, int n) const;
    int num_heads() const { return (int)heads_.size(); }

private:
    std::vector<Layer> trunk_;
    std::vector<Head> heads_;
};

}  // namespace uuv
