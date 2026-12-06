// Timing / quick comparison at the target scale.
//   ./uuv_bench --policy mcts --filter rbpf --episodes 8 [--any_config_key value ...]
#include <chrono>
#include <cstdio>
#include <string>
#include <thread>
#include <vector>

#include "uuv/cli.hpp"
#include "uuv/episode.hpp"

int main(int argc, char** argv) {
    uuv::Config c;
    std::string policy = "mcts", filter = "rbpf";
    int episodes = 1, seed = 1;
    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string k = std::string(argv[i]).substr(2), v = argv[i + 1];
        if (k == "policy") policy = v;
        else if (k == "filter") filter = v;
        else if (k == "episodes") episodes = std::stoi(v);
        else if (k == "seed") seed = std::stoi(v);
        else if (!uuv::apply_config_arg(c, k, v)) {
            std::fprintf(stderr, "unknown option --%s\n", k.c_str());
            return 2;
        }
    }
    std::vector<uint64_t> seeds;
    for (int e = 0; e < episodes; ++e) seeds.push_back(seed + e);
    // parallelise over episodes; planner threads stay as configured
    const int ep_threads = std::max(1u, std::thread::hardware_concurrency()) / std::max(1, c.threads);
    const auto t0 = std::chrono::steady_clock::now();
    auto logs = uuv::run_batch(c, filter, policy, seeds, ep_threads);
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    double plan = 0, filt = 0, ham = 0, acc = 0, msee = 0, mine = 0, cost = 0, strikes = 0;
    int done = 0;
    for (const auto& log : logs) {
        for (const auto& r : log) {
            plan += r.plan_ms;
            filt += r.filter_ms;
        }
        ham += log.back().hamming;
        acc += log.back().map_accuracy;
        msee += log.back().msee_pos;
        mine += log.back().mine_exposure;
        strikes += log.back().mine_strikes;
        cost += log.back().disc_cost;
        done += log.back().complete;
    }
    const double E = episodes, steps = E * c.horizon;
    std::printf("%-9s %-8s n=%d r=%d T=%d E=%d  %.1fs | plan %.1f ms/step filter %.2f ms/step | "
                "hamming %.1f acc %.3f msee_pos %.3f mine_exp %.1f strikes %.2f disc_cost %.1f",
                policy.c_str(), filter.c_str(), c.n, c.r, c.horizon, episodes, s, plan / steps, filt / steps,
                ham / E, acc / E, msee / E, mine / E, strikes / E, cost / E);
    if (c.mission) std::printf(" success %d/%d", done, episodes);
    std::printf("\n");
    return 0;
}
