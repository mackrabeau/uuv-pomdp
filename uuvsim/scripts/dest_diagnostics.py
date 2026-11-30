"""Before-building tests for the abstract planner.

1. Which dest candidate wins each step (single move / home / area target /
   sweep / frontier), from the per-step `choice` log.
2. dest with the sweep candidate removed (dest_sweep=False), paired against
   the default on the paper seed block: success, strike-free success,
   strikes, map error, time to complete.

    python uuvsim/scripts/dest_diagnostics.py                  # 64 seeds, both worlds
    python uuvsim/scripts/dest_diagnostics.py --episodes 8     # quick
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

import uuvsim
from uuvsim.setups import make_config
from uuvsim.stats import mean_ci, paired_diff

from paper_figures import INSPECT, STAY, effort_table, first_step  # same effort / speed metrics

KINDS = {0: "single move", 1: "go home", 2: "area target", 3: "sweep", 4: "frontier", -1: "fallback"}
WORLDS = [("prior world", {"world_mines": -1, "world_objects": -1}),
          ("sparse world", {"world_mines": 4, "world_objects": 8})]
SEED0 = 700_000  # paper seed block (paper_figures.py)


def metrics(logs):
    succ = np.array([float(l["complete"][-1]) for l in logs])
    strikes = np.array([float(l["mine_strikes"][-1]) for l in logs])
    choice = np.concatenate([l["choice"][1:] for l in logs]).astype(int)
    t_end = np.array([len(l["t"]) - 1 for l in logs], float)
    return {
        "success": succ.tolist(),
        "clean": (succ * (strikes == 0)).tolist(),
        "strikes": strikes.tolist(),
        "hamming": [float(l["hamming"][-1]) for l in logs],
        "t_end": t_end.tolist(),
        "distance": [float(np.sum(np.diff(l["true_pos"]) != 0)) for l in logs],
        "moves_cmd": [float(np.sum((l["action"][1:] != STAY) & (l["action"][1:] != INSPECT))) for l in logs],
        "inspects": [float(np.sum(l["action"][1:] == INSPECT)) for l in logs],
        "t_clear": [first_step(l["cleared"]) for l in logs],
        "t_complete": float(np.median(t_end[succ > 0])) if succ.any() else float("nan"),
        "choice": {KINDS[k]: float(np.mean(choice == k)) for k in KINDS},
        # choices split by phase: before / after the area first reaches the target
        "choice_before_cleared": {KINDS[k]: float(np.mean(np.concatenate(
            [l["choice"][1:][l["cleared"][1:] == 0] for l in logs]).astype(int) == k)) for k in KINDS},
    }


def ci(v, scale=1.0, d=1):
    m, h = mean_ci(np.asarray(v, float) * scale)
    return f"{m:.{d}f} ± {h:.{d}f}"


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--episodes", type=int, default=64)
    ap.add_argument("--horizon", type=int, default=600)
    ap.add_argument("--threads", type=int, default=os.cpu_count())
    ap.add_argument("--out", default="results/dest_diagnostics")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    seeds = list(range(SEED0, SEED0 + args.episodes))
    md = [f"# dest diagnostics (hunt, n=20, T={args.horizon}, {args.episodes} paired seeds, seed block {SEED0})\n"]
    raw = {}
    for world, wover in WORLDS:
        res = {}
        for name, over in (("dest (default)", {}), ("dest, no sweep", {"dest_sweep": False})):
            cfg = make_config("hunt", [], n=20, horizon=args.horizon, **wover, **over)
            res[name] = metrics(uuvsim.run_batch(cfg, "rbpf", "dest", seeds, threads=args.threads))
            print(f"  {world}: {name} done", flush=True)
        raw[world] = res
        ref = res["dest (default)"]
        md.append(f"## {world}\n")
        md.append("Winning candidate per step (default dest), all steps / steps before the area is cleared:\n")
        md.append("| kind | all steps | before cleared |\n|---|---|---|")
        for k in KINDS.values():
            md.append(f"| {k} | {100 * ref['choice'][k]:.1f} % | {100 * ref['choice_before_cleared'][k]:.1f} % |")
        md.append("\n| variant | success | strike-free success | strikes | map error | median t complete | "
                  "Δ success | Δ strike-free |\n|---|---|---|---|---|---|---|---|")
        for name, r in res.items():
            same = r is ref
            p, q = paired_diff(r["success"], ref["success"]), paired_diff(r["clean"], ref["clean"])
            md.append(f"| {name} | {ci(r['success'], 100, 0)} % | {ci(r['clean'], 100, 0)} % | "
                      f"{ci(r['strikes'], 1, 2)} | {ci(r['hamming'])} | {r['t_complete']:.0f} | "
                      + ("—" if same else f"{100 * p['diff']:+.1f} ± {100 * p['ci']:.1f} pp{' *' if p['significant'] else ''}")
                      + " | " + ("—" if same else f"{100 * q['diff']:+.1f} ± {100 * q['ci']:.1f} pp{' *' if q['significant'] else ''}")
                      + " |")
        md.append("")
        effort_table(md, res)
    md.append("* = paired 95 % CI excludes 0.\n")
    with open(os.path.join(args.out, "raw.json"), "w", encoding="utf-8") as fh:
        json.dump(raw, fh)
    with open(os.path.join(args.out, "SUMMARY.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
