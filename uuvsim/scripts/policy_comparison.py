"""Policy comparison at scale (paper Sec. 4).

Runs every (policy x exploration measure) on the same seeds -- same true maps
and environment noise -- and reports map/position MSEE over time, safety
exposure and discounted cost.

Episodes are stepped in lockstep on a thread pool (the C++ step releases the
GIL), so with --wandb the across-episode mean curves stream live, one wandb
run per policy, grouped under one experiment.

    python uuvsim/scripts/policy_comparison.py                      # n=20, all policies, Shannon
    python uuvsim/scripts/policy_comparison.py --info both --episodes 32 --wandb
    python uuvsim/scripts/policy_comparison.py --policies rh mcts --set mcts_sims=1600 slip=0.2
    python uuvsim/scripts/policy_comparison.py --known-position     # localisation benchmark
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
from uuvsim.plots import plot_curves
from uuvsim.setups import apply_mission_defaults
from uuvsim.stats import paired_diff

PLOT_METRICS = ["hamming", "msee_pos", "map_accuracy", "disc_cost", "mine_strikes", "H_fact"]
TABLE_METRICS = ["hamming", "map_accuracy", "msee_pos", "mine_strikes", "mine_exposure", "obj_exposure", "disc_cost", "plan_ms"]


def parse_value(v: str):
    for cast in (int, float):
        try:
            return cast(v)
        except ValueError:
            pass
    if v.lower() in ("true", "false"):
        return v.lower() == "true"
    return v


def make_config(args, info: str) -> uuvsim.Config:
    cfg = uuvsim.Config(n=args.n, r=args.r, slip=args.slip, horizon=args.horizon,
                        known_position=args.known_position, particles=args.particles, boundary=args.boundary,
                        threads=args.planner_threads)
    cfg.info = uuvsim.InfoMeasure.Rao if info == "rao" else uuvsim.InfoMeasure.Shannon
    for kv in args.set:
        k, v = kv.split("=", 1)
        if not hasattr(cfg, k):
            raise SystemExit(f"unknown config field: {k}")
        setattr(cfg, k, [float(x) for x in v.split(",")] if k in ("q", "world_q") else parse_value(v))
    apply_mission_defaults(cfg, {kv.split("=", 1)[0] for kv in args.set})
    cfg.validate()
    return cfg


def run_group(name, cfg, policy, args, pool, wb_group):
    seeds = [args.seed + e for e in range(args.episodes)]
    eps = [uuvsim.Episode(cfg, args.filter, policy, s) for s in seeds]
    wb = None
    if args.wandb:
        import wandb

        wb = wandb.init(project=args.project, group=wb_group, name=name, job_type="policy-comparison",
                        config={**cfg.to_dict(), "policy": policy, "filter": args.filter,
                                "episodes": args.episodes, "seed": args.seed}, reinit=True)
    t0 = time.time()
    for t in range(cfg.horizon + 1):
        if t > 0:
            list(pool.map(lambda e: e.step(), eps))
        if wb is not None:
            lasts = [e.last() for e in eps]
            wb.log({m: float(np.mean([l[m] for l in lasts])) for m in uuvsim.METRICS}, step=t)
    logs = [e.log() for e in eps]
    dt = time.time() - t0
    if wb is not None:
        wb.summary.update({f"final/{m}": float(np.mean([l[m][-1] for l in logs])) for m in TABLE_METRICS})
        wb.summary["wall_s"] = dt
        wb.finish()
    print(f"  {name:<22} {dt:7.1f}s")
    return logs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--r", type=int, default=3)
    ap.add_argument("--slip", type=float, default=0.1)
    ap.add_argument("--horizon", type=int, default=200)
    ap.add_argument("--particles", type=int, default=200)
    ap.add_argument("--known-position", action="store_true")
    ap.add_argument("--boundary", default="clip", choices=["clip", "water"])
    ap.add_argument("--filter", default="rbpf", choices=["rbpf", "factored"])
    ap.add_argument("--policies", nargs="+", default=["random", "lawnmower", "greedy", "rh", "mcts", "dest"])
    ap.add_argument("--info", default="shannon", choices=["shannon", "rao", "both"])
    ap.add_argument("--episodes", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=os.cpu_count(), help="episodes stepped in parallel")
    ap.add_argument("--planner-threads", type=int, default=1, help="MCTS root-parallel trees per episode")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="override any Config field")
    ap.add_argument("--out", default="results/policy_comparison")
    ap.add_argument("--ref", default="rh", help="reference policy for paired differences")
    ap.add_argument("--wandb", action="store_true")
    ap.add_argument("--project", default="uuv-pomdp")
    args = ap.parse_args()

    infos = ["shannon", "rao"] if args.info == "both" else [args.info]
    wb_group = f"compare-n{args.n}-{time.strftime('%Y%m%d-%H%M%S')}"
    os.makedirs(args.out, exist_ok=True)

    results = {}
    with ThreadPoolExecutor(max_workers=args.threads) as pool:
        for info in infos:
            cfg = make_config(args, info)
            for policy in args.policies:
                # random / lawnmower do not use the cost: run once, unprefixed
                if policy in ("random", "lawnmower") and info != infos[0]:
                    continue
                name = policy if (len(infos) == 1 or policy in ("random", "lawnmower")) else f"{policy}-{info}"
                results[name] = run_group(name, cfg, policy, args, pool, wb_group)

    # ---- table ----
    rows = []
    hdr = f"{'policy':<16}" + "".join(f"{m:>15}" for m in TABLE_METRICS)
    print("\nfinal values, mean ± 95% CI over episodes\n" + hdr)
    for name, logs in results.items():
        row = {"policy": name}
        line = f"{name:<16}"
        for m in TABLE_METRICS:
            vals = np.array([np.mean(l[m][1:]) if m == "plan_ms" else l[m][-1] for l in logs])
            ci = 1.96 * vals.std(ddof=1) / np.sqrt(len(vals)) if len(vals) > 1 else 0.0
            row[m], row[m + "_ci"] = float(vals.mean()), float(ci)
            line += f"{vals.mean():>9.2f} ±{ci:<4.1f}"
        rows.append(row)
        print(line)

    # paired differences vs the reference (same seeds -> same maps and noise)
    if args.ref in results:
        print(f"\npaired difference vs {args.ref} (policy - {args.ref}), 95% CI; * = CI excludes 0")
        print(f"{'policy':<16}" + "".join(f"{m:>18}" for m in ("disc_cost", "hamming", "mine_exposure")))
        ref = results[args.ref]
        for name, logs in results.items():
            if name == args.ref:
                continue
            line = f"{name:<16}"
            for m in ("disc_cost", "hamming", "mine_exposure"):
                pd = paired_diff([l[m][-1] for l in logs], [l[m][-1] for l in ref])
                line += f"{pd['diff']:>10.2f} ±{pd['ci']:<5.1f}{'*' if pd['significant'] else ' '}"
                next(r for r in rows if r["policy"] == name)[f"{m}_diff_vs_{args.ref}"] = pd["diff"]
                next(r for r in rows if r["policy"] == name)[f"{m}_diff_ci"] = pd["ci"]
            print(line)

    tag = f"n{args.n}_r{args.r}_slip{args.slip}{'_known' if args.known_position else ''}"
    with open(os.path.join(args.out, f"summary_{tag}.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=sorted({k for r in rows for k in r}, key=lambda k: (k != "policy", k)))
        w.writeheader()
        w.writerows(rows)
    np.savez_compressed(os.path.join(args.out, f"curves_{tag}.npz"),
                        **{f"{name}/{m}": np.stack([l[m] for l in logs]) for name, logs in results.items()
                           for m in uuvsim.METRICS})
    with open(os.path.join(args.out, f"config_{tag}.json"), "w") as fh:
        json.dump({"args": vars(args), "config": make_config(args, infos[0]).to_dict()}, fh, indent=2)
    series = {name: {m: np.stack([l[m] for l in logs]) for m in PLOT_METRICS} for name, logs in results.items()}
    plot_curves(series, PLOT_METRICS, os.path.join(args.out, f"curves_{tag}.png"),
                nonneg=("hamming", "msee_pos", "mine_strikes"))


if __name__ == "__main__":
    main()
