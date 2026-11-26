"""Abstract (macro-action) planner vs dest (research_notes/abstract_planner.md).

Paired on the paper seed block, hunt setup, both worlds. Variants: dest
(default), abstract (default), and either ablations (--set ablation: no
Relocalize, no macro commitment, no shield-aware paths) or search budgets
(--set budget: depth x simulations). Reports success, strike-free
success, strikes, map error, time to complete, paired differences against
dest, the effort / speed table, and which macro wins per step.

    python uuvsim/scripts/abstract_eval.py                  # 64 seeds, both worlds
    python uuvsim/scripts/abstract_eval.py --set budget     # depth / simulations
    python uuvsim/scripts/abstract_eval.py --episodes 8     # quick
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

import uuvsim
from uuvsim.setups import make_config
from uuvsim.stats import mean_ci, paired_diff

from paper_figures import INSPECT, STAY, effort_table, first_step  # same effort / speed metrics

MACROS = {1: "go home", 5: "go region", 9: "clear region", 6: "relocalize", 7: "scan", 8: "inspect", -1: "fallback"}
WORLDS = [("prior world", {}), ("sparse world", {"world_mines": 4, "world_objects": 8})]
ABLATION = [("dest", "dest", {}),
            ("abstract", "abstract", {}),
            ("abstract, no relocalize", "abstract", {"abs_reloc": False}),
            ("abstract, no commit", "abstract", {"abs_commit": False}),
            ("abstract, no shield-aware paths", "abstract", {"abs_shield_paths": False})]
# search budget: depth x simulations (the root round robin alone is
# abs_scenarios x root macros ~ 8 x 18 = 144 simulations)
BUDGET = [("dest", "dest", {}),
          ("abstract d3 s120", "abstract", {}),
          ("abstract d3 s400", "abstract", {"abs_sims": 400}),
          ("abstract d5 s120", "abstract", {"abs_depth": 5}),
          ("abstract d5 s400", "abstract", {"abs_depth": 5, "abs_sims": 400}),
          ("abstract d5 s400, no relocalize", "abstract", {"abs_depth": 5, "abs_sims": 400, "abs_reloc": False})]
SETS = {"ablation": ABLATION, "budget": BUDGET}
SEED0 = 700_000  # paper seed block (paper_figures.py)


def metrics(logs, secs):
    succ = np.array([float(l["complete"][-1]) for l in logs])
    strikes = np.array([float(l["mine_strikes"][-1]) for l in logs])
    t_end = np.array([len(l["t"]) - 1 for l in logs], float)
    choice = np.concatenate([l["choice"][1:] for l in logs]).astype(int)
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
        "plan_ms": float(np.mean(np.concatenate([l["plan_ms"][1:] for l in logs]))),
        "secs": secs,
        "choice": {MACROS[k]: float(np.mean(choice == k)) for k in MACROS},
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
    ap.add_argument("--set", choices=sorted(SETS), default="ablation")
    ap.add_argument("--out", default=None, help="default results/abstract_eval (ablation) or results/abstract_budget")
    args = ap.parse_args()
    VARIANTS = SETS[args.set]
    args.out = args.out or ("results/abstract_eval" if args.set == "ablation" else "results/abstract_budget")
    os.makedirs(args.out, exist_ok=True)
    seeds = list(range(SEED0, SEED0 + args.episodes))
    md = [f"# abstract planner vs dest, {args.set} set (hunt, n=20, T={args.horizon}, {args.episodes} paired seeds, "
          f"seed block {SEED0})\n"]
    raw = {}
    for world, wover in WORLDS:
        res = {}
        for name, pol, over in VARIANTS:
            cfg = make_config("hunt", [], n=20, horizon=args.horizon, **wover, **over)
            t0 = time.time()
            logs = uuvsim.run_batch(cfg, "rbpf", pol, seeds, threads=args.threads)
            res[name] = metrics(logs, time.time() - t0)
            print(f"  {world}: {name} done ({res[name]['secs']:.0f} s)", flush=True)
        raw[world] = res
        ref = res["dest"]
        md.append(f"## {world}\n")
        md.append("| variant | success | strike-free success | strikes | map error | median t complete | "
                  "plan ms / step | Δ success vs dest | Δ strike-free vs dest |\n|---|---|---|---|---|---|---|---|---|")
        for name, r in res.items():
            same = r is ref
            p, q = paired_diff(r["success"], ref["success"]), paired_diff(r["clean"], ref["clean"])
            md.append(f"| {name} | {ci(r['success'], 100, 0)} % | {ci(r['clean'], 100, 0)} % | "
                      f"{ci(r['strikes'], 1, 2)} | {ci(r['hamming'])} | {r['t_complete']:.0f} | {r['plan_ms']:.0f} | "
                      + ("—" if same else f"{100 * p['diff']:+.1f} ± {100 * p['ci']:.1f} pp{' *' if p['significant'] else ''}")
                      + " | " + ("—" if same else f"{100 * q['diff']:+.1f} ± {100 * q['ci']:.1f} pp{' *' if q['significant'] else ''}")
                      + " |")
        md.append("")
        effort_table(md, res)
        md.append("Winning macro per step (share of steps):\n")
        abs_names = [n for n, pol, _ in VARIANTS if pol == "abstract"]
        md.append("| macro | " + " | ".join(abs_names) + " |\n|---|" + "---|" * len(abs_names))
        for k in MACROS.values():
            md.append(f"| {k} | " + " | ".join(f"{100 * res[n]['choice'][k]:.1f} %" for n in abs_names) + " |")
        md.append("")
    md.append("* = paired 95 % CI excludes 0.\n")
    with open(os.path.join(args.out, "raw.json"), "w", encoding="utf-8") as fh:
        json.dump(raw, fh)
    with open(os.path.join(args.out, "SUMMARY.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
