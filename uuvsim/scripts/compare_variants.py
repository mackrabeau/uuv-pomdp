"""Paired comparison of planner variants (same seeds = same maps and noise).

Each variant is NAME=POLICY[:KEY=VAL,KEY=VAL...]. Reports per grid size the
final map error, discounted mine strikes, fraction of steps the UUV did not
move ("still"), distinct cells visited, MAP map accuracy, mines found
(P(mine) >= 0.5 at a true mine, summed over episodes), false mine calls per
episode, and planning ms per step; then paired differences (95% CI)
against the first variant.

The horizon scales with the grid area by default (T = horizon * (n/20)^2),
so large grids can actually be covered.

    python uuvsim/scripts/compare_variants.py --sizes 20 40 \\
        rh2=rh mcts=mcts mcts_r10=mcts:rollout_depth=10 lawn=lawnmower
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

import uuvsim
from uuvsim.setups import SETUPS, make_config
from uuvsim.stats import mean_ci, paired_diff


def disc_strikes(log, beta):
    inc = np.diff(log["mine_strikes"])
    return float((beta ** np.arange(len(inc))) @ inc)


def parse_variant(spec):
    name, rest = spec.split("=", 1)
    policy, _, kv = rest.partition(":")
    over = [x for x in kv.split(",") if x] if kv else []
    return name, policy, over


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("variants", nargs="+", help="NAME=POLICY[:KEY=VAL,...]; the first is the reference")
    ap.add_argument("--setup", default="sparse", choices=list(SETUPS))
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="overrides for every variant")
    ap.add_argument("--sizes", type=int, nargs="+", default=[20, 40])
    ap.add_argument("--horizon", type=int, default=200, help="horizon at n=20")
    ap.add_argument("--fixed-horizon", action="store_true", help="do not scale the horizon with the area")
    ap.add_argument("--episodes", type=int, default=16)
    ap.add_argument("--seed0", type=int, default=600_000)
    ap.add_argument("--threads", type=int, default=os.cpu_count())
    ap.add_argument("--out", default="results/variants")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    variants = [parse_variant(v) for v in args.variants]
    seeds = [args.seed0 + s for s in range(args.episodes)]
    res = {}
    for n in args.sizes:
        T = args.horizon if args.fixed_horizon else max(args.horizon, round(args.horizon * (n / 20) ** 2))
        print(f"\nn={n}  T={T}  {args.episodes} paired seeds  setup={args.setup}")
        print(f"  {'variant':<14} {'map err':>14} {'disc strikes':>15} {'strikes':>8} {'still':>6} {'cells':>6}"
              f" {'acc':>6} {'mines found':>12} {'false':>6} {'ms/step':>8}")
        rows = {}
        for name, policy, over in variants:
            cfg = make_config(args.setup, list(args.set) + over, n=n, horizon=T)
            t0 = time.time()
            logs = uuvsim.run_batch(cfg, "rbpf", policy, seeds, threads=args.threads)
            r = {
                "hamming": [float(l["hamming"][-1]) for l in logs],
                "hamming0": float(np.mean([l["hamming"][0] for l in logs])),
                "disc_strikes": [disc_strikes(l, cfg.beta) for l in logs],
                "mine_strikes": [float(l["mine_strikes"][-1]) for l in logs],
                "still": [float(np.mean(np.diff(l["true_pos"]) == 0)) for l in logs],
                "map_accuracy": [float(l["map_accuracy"][-1]) for l in logs],
                "mines_found": [float(l["mines_found"][-1]) for l in logs],
                "mines_total": [float(l["mines_total"][-1]) for l in logs],
                "false_mines": [float(l["false_mines"][-1]) for l in logs],
                "distinct": [len(set(l["true_pos"].astype(int).tolist())) for l in logs],
                "complete": [float(l["complete"][-1]) for l in logs],
                "clearance": [float(l["clearance"][-1]) for l in logs],
                "t_clear": [float(np.argmax(l["cleared"] > 0)) if l["cleared"].max() > 0 else float("nan") for l in logs],
                "t_end": [float(len(l["t"]) - 1) for l in logs],
                "plan_ms": float(np.mean([l["plan_ms"][1:].mean() for l in logs])),
                "wall_s": time.time() - t0,
            }
            rows[name] = r
            hm, ds = mean_ci(r["hamming"]), mean_ci(r["disc_strikes"])
            if cfg.mission:
                tc = [x for x in r["t_clear"] if x == x]
                te = [t for t, ok in zip(r["t_end"], r["complete"]) if ok]
                print(f"  {'':<14} mission: success {100 * np.mean(r['complete']):3.0f}%  cleared in "
                      f"{100 * len(tc) / len(r['t_clear']):3.0f}% (median t {np.median(tc) if tc else float('nan'):.0f})"
                      f"  median t home {np.median(te) if te else float('nan'):.0f}  final clearance "
                      f"{np.mean(r['clearance']):.3f}")
            print(f"  {name:<14} {hm[0]:7.1f} ±{hm[1]:<5.1f} {ds[0]:7.3f} ±{ds[1]:<6.3f} "
                  f"{np.mean(r['mine_strikes']):8.2f} {100 * np.mean(r['still']):5.0f}% {np.mean(r['distinct']):6.0f}"
                  f" {100 * np.mean(r['map_accuracy']):5.1f}% {np.sum(r['mines_found']):5.0f}/{np.sum(r['mines_total']):<6.0f}"
                  f" {np.mean(r['false_mines']):6.2f} {r['plan_ms']:8.1f}", flush=True)
        ref = variants[0][0]
        print(f"  initial map err {rows[ref]['hamming0']:.1f}")
        print(f"  paired vs {ref}: map err, disc strikes  (* = 95% CI excludes 0)")
        mission = any(r["complete"] and max(r["complete"]) > 0 for r in rows.values()) or \
            bool(make_config(args.setup, list(args.set), n=n).mission)
        for name, _, _ in variants[1:]:
            a = paired_diff(rows[name]["hamming"], rows[ref]["hamming"])
            b = paired_diff(rows[name]["disc_strikes"], rows[ref]["disc_strikes"])
            line = (f"    {name:<14} {a['diff']:+7.1f} ±{a['ci']:<5.1f}{'*' if a['significant'] else ' '}"
                    f"  {b['diff']:+7.3f} ±{b['ci']:<6.3f}{'*' if b['significant'] else ' '}")
            if mission:  # paired difference in mission success (percentage points)
                c = paired_diff(rows[name]["complete"], rows[ref]["complete"])
                line += f"  success {100 * c['diff']:+5.1f} ±{100 * c['ci']:<4.1f}pp{'*' if c['significant'] else ' '}"
            print(line)
        res[n] = {"T": T, "rows": rows}

    out = os.path.join(args.out, f"variants_{args.setup}_n{'-'.join(map(str, args.sizes))}.json")
    with open(out, "w") as fh:
        json.dump({"args": vars(args), "results": res}, fh, indent=1)
    print(f"\n  wrote {out}")


if __name__ == "__main__":
    main()
