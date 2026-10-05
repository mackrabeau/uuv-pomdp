#pragma once
// Leaf evaluators V(pi) ~ optimal discounted cost-to-go, used by the
// planners where the search stops (receding-horizon leaves, MCTS rollouts).
//
//   none       V = 0 (pure lookahead; the original behaviour)
//   heuristic  hand-written: remaining uncertainty, discounted by travel time
//   net        learned CNN value function (trained by scripts/train_value.py)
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
    virtual double value(const FactoredBelief& b) const = 0;
    virtual const char* name() const = 0;
};

// Built from cfg.eval / cfg.value_net / cfg.heur_scale. Returns nullptr for "none".
// Network files are loaded once per path and shared.
std::shared_ptr<const Evaluator> make_evaluator(const Model& m);

class HeuristicEvaluator final : public Evaluator {
public:
    explicit HeuristicEvaluator(const Model& m) : m_(m) {}
    double value(const FactoredBelief& b) const override;
    const char* name() const override { return "heuristic"; }

private:
    const Model& m_;
};

class ValueNet final : public Evaluator {
public:
    struct Layer {
        int cin, cout, k, dil;
        bool relu;
        std::vector<float> w;  // [cout][cin][k][k]
        std::vector<float> b;  // [cout]
    };

    static std::shared_ptr<ValueNet> load(const std::string& path);

    double value(const FactoredBelief& b) const override;
    const char* name() const override { return "net"; }

    // raw forward pass on features x (C x n x n); exposed for testing
    double forward(const float* x, int n) const;

    const std::vector<Layer>& layers() const { return layers_; }

private:
    std::vector<Layer> layers_;
    float out_scale_ = 1.0f, out_bias_ = 0.0f;
};

}  // namespace uuv
