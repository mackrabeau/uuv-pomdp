"""Does the NV magnetometer help? Clearance missions with the sensor off, with
the magnetic map only, with mine detection only, with both, and with both plus
a planner that goes close to check mine-like contacts (check).

Same seeds = same mines, objects and sonar noise in every variant. Sparse
world, default mission layout. --boundary clip: the sonar sees the grid edge,
which fixes the position; water: open water, so it can't.

    python uuvsim/scripts/mag_runs.py --boundary water --episodes 32
    python uuvsim/scripts/mag_runs.py --boundary clip water --set mag_map_sd=10
    python uuvsim/scripts/mag_runs.py --setup mlo --boundary water --variants map both check
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

import uuvsim
from uuvsim.setups import make_config
from uuvsim.stats import mean_ci, paired_diff

VARIANTS = {"off": {}, "map": {"mag_map": True}, "mines": {"mag_mines": True},
            "both": {"mag_map": True, "mag_mines": True},
            "check": {"mag_map": True, "mag_mines": True, "dest_check": True}}


def run_one(cfg, policy, seed):
    ep = uuvsim.Episode(cfg, "rbpf", policy, seed)
    ep.run()
    return ep


def episode_row(ep, cfg, horizon, window):
    log = ep.log()
    p_mine = np.asarray(ep.cell_marginals())[..., 1]
    declared = ep.area_mask & (p_mine >= cfg.declare_p)
    w = slice(0, window + 1)  # fixed step window: failed runs last longer
    return {"success": int(log["complete"][-1]), "steps": int(log["t"][-1]) if log["complete"][-1] else horizon,
            "mine_strikes": int(log["mine_strikes"][-1]), "steps_over_mines": int(log["mine_occupancy"][-1]),
            "mines_found": float(log["area_mines_found"][-1]),
            "declared": int((declared & (ep.true_map == 1)).sum()), "false_declared": int((declared & (ep.true_map != 1)).sum()),
            "map_error": float(log["hamming"][-1]), "pos_error": float(np.mean(log["msee_pos"][w])),
            "drift_error": float(np.mean(np.abs(log["mag_drift"] - log["mag_drift_est"])[w])),
            "filter_ms": float(np.mean(log["filter_ms"])), "plan_ms": float(np.mean(log["plan_ms"]))}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--setup", default="mission", choices=["mission", "mlo", "mlo-over"])
    ap.add_argument("--variants", nargs="+", default=["off", "map", "mines", "both"], choices=list(VARIANTS))
    ap.add_argument("--boundary", nargs="+", default=["clip", "water"], choices=["clip", "water"])
    ap.add_argument("--policy", default="dest", choices=uuvsim.policy_kinds())
    ap.add_argument("--episodes", type=int, default=32)
    ap.add_argument("--seed0", type=int, default=960_000)
    ap.add_argument("--horizon", type=int, default=600)
    ap.add_argument("--window", type=int, default=60, help="steps for the position and drift error")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="Config overrides for every variant")
    ap.add_argument("--threads", type=int, default=os.cpu_count())
    ap.add_argument("--out", default="results/mag")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    seeds = [args.seed0 + s for s in range(args.episodes)]
    rows = []
    for boundary in args.boundary:
        first = None
        print(f"\n{args.policy}, {boundary}, {args.episodes} paired seeds; mean ± 95 % CI, "
              f"* = paired difference to '{args.variants[0]}' excludes 0")
        for name in args.variants:
            cfg = make_config(args.setup, args.set, boundary=boundary, horizon=args.horizon, **VARIANTS[name])
            if name == args.variants[0]:
                with open(os.path.join(args.out, f"config_{boundary}.json"), "w") as f:
                    json.dump({**cfg.to_dict(), "info": str(cfg.info)}, f, indent=1)
            t0 = time.time()
            with ThreadPoolExecutor(args.threads) as pool:
                eps = list(pool.map(lambda s: run_one(cfg, args.policy, s), seeds))
            res = [episode_row(ep, cfg, args.horizon, args.window) for ep in eps]
            rows += [{"boundary": boundary, "variant": name, "seed": s, **r} for s, r in zip(seeds, res)]
            col = {k: [r[k] for r in res] for k in res[0]}
            first = first or col
            line = f"  {name:6s}"
            for k, label, scale in (("success", "success %", 100), ("pos_error", "pos err", 1), ("mine_strikes", "strikes", 1), ("steps_over_mines", "over mines", 1),
                                    ("mines_found", "found", 1), ("declared", "declared", 1), ("false_declared", "false decl", 1), ("steps", "steps", 1), ("drift_error", "drift err nT", 1)):
                m, h = mean_ci(col[k])
                star = "*" if col is not first and k != "drift_error" and paired_diff(col[k], first[k])["significant"] else " "
                line += f" | {label} {scale * m:.2f} ± {scale * h:.2f}{star}"
            print(line + f" | plan {np.mean(col['plan_ms']):.0f} ms, filter {np.mean(col['filter_ms']):.1f} ms ({time.time() - t0:.0f} s)",
                  flush=True)
            with open(os.path.join(args.out, "episodes.csv"), "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)


if __name__ == "__main__":
    main()
