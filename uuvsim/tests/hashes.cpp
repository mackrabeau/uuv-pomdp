// Behaviour-preservation check (CLAUDE.md practice, large_maps.md Step 0).
// Prints one FNV-1a hash per (setup, filter, policy): over every step's
// action and true position, plus the bits of the final belief marginals.
//   ./uuv_hashes > now.txt && diff baseline.txt now.txt
// A behaviour-preserving refactor must leave every line identical.
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "uuv/episode.hpp"

namespace {

struct Fnv {
    uint64_t h = 1469598103934665603ULL;
    void add(const void* p, size_t n) {
        const auto* b = static_cast<const unsigned char*>(p);
        for (size_t i = 0; i < n; ++i) h = (h ^ b[i]) * 1099511628211ULL;
    }
    template <class T> void add(const T& v) { add(&v, sizeof v); }
};

uuv::Config base(const std::string& setup) {
    uuv::Config c;
    c.n = 12;
    c.r = 3;
    c.horizon = 40;
    c.slip = 0.1;
    c.stay_no_slip = true;
    c.shield_delta = 0.02;
    c.particles = 64;
    c.mcts_sims = 120;
    c.rh_samples = 3;
    c.abs_sims = 40;
    c.abs_scenarios = 4;
    c.dest_horizon = 20;
    c.dest_samples = 2;
    if (setup == "uniform") return c;
    c.q = {0.9, 0.05, 0.05};
    if (setup == "water") c.boundary = "water";
    if (setup == "block") c.objects_block = true;
    if (setup == "mission" || setup == "hunt") {
        c.mission = true;
        c.lambda_move = 0.5;
    }
    if (setup == "hunt") c.inspect = true;
    if (setup == "r2") c.r = 2;
    return c;
}

}  // namespace

int main() {
    const std::vector<std::string> setups = {"uniform", "sparse", "water", "block", "mission", "hunt", "r2"};
    const std::vector<std::string> filters = {"rbpf", "factored"};
    const std::vector<std::string> policies = {"random", "lawnmower", "greedy", "rh",       "mcts",
                                               "dest",   "base",      "base_safe", "abstract"};
    for (const auto& s : setups)
        for (const auto& f : filters)
            for (const auto& p : policies) {
                if (p == "rh" && f == "rbpf" && s != "sparse") continue;  // slow; one combo is enough
                Fnv h;
                for (uint64_t seed : {1ULL, 2ULL}) {
                    uuv::Episode ep(base(s), f, p, seed);
                    ep.run();
                    for (const auto& r : ep.log()) {
                        h.add(r.action);
                        h.add(r.true_pos);
                    }
                    for (double v : ep.belief().cell_marginals()) h.add(v);
                    for (double v : ep.belief().pos_marginal()) h.add(v);
                }
                std::printf("%-8s %-8s %-10s %016llx\n", s.c_str(), f.c_str(), p.c_str(), (unsigned long long)h.h);
            }
    return 0;
}
