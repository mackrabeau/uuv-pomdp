"""Abstract (macro-action) planner vs dest (research_notes/abstract_planner.md).

Paired on the paper seed block, hunt setup, both worlds. Variants: dest
(default), abstract (default), and either ablations (--set ablation: no
Relocalize, no macro commitment, no shield-aware paths) or search budgets
(--set budget: depth x simulations), or dest ablations (--set dest: the
base policy alone, rollout default = stay / random, single moves only),
or the final comparison (--set final: InspectCluster, H_pos-gated
Relocalize, and the old ablations on current code). Reports success, strike-free
success, strikes, map error, time to complete, paired differences against
dest, the effort / speed table, and which macro wins per step.

    python uuvsim/scripts/abstract_eval.py                  # 64 seeds, both worlds
    python uuvsim/scripts/abstract_eval.py --set budget     # depth / simulations
    python uuvsim/scripts/abstract_eval.py --set dest       # why dest works -> results/dest_ablation
    python uuvsim/scripts/abstract_eval.py --set final      # -> results/abstract_final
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

MACROS = {1: "go home", 5: "go region", 9: "clear region", 6: "relocalize", 7: "scan", 8: "inspect",
          10: "inspect cluster", -1: "fallback"}
KINDS = {0: "single move", 1: "go home", 2: "area target", 3: "sweep", 4: "frontier", -1: "fallback"}  # dest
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
# why dest works: the base policy alone vs the rollout over it, other rollout
# defaults, single moves only (no area / frontier / sweep candidates)
DEST = [("dest", "dest", {}),
        ("base policy alone", "base", {}),
        ("base policy, safe paths", "base_safe", {}),
        ("dest, rollout default = stay", "dest", {"dest_base": 1}),
        ("dest, rollout default = random move", "dest", {"dest_base": 2}),
        ("dest, single moves only", "dest", {"dest_area_targets": 0, "dest_frontier_targets": 0, "dest_sweep": False})]
# final comparison; H_pos threshold 0.3 nats: between the mean H_pos of
# successful (0.19) and failed (0.43) dest missions, prior world
# (research_notes/abstract_planner.md); fixed before the run, not tuned
FINAL = [("dest", "dest", {}),
         ("abstract", "abstract", {}),
         ("abstract + inspect cluster", "abstract", {"abs_inspect_cluster": True}),
         ("abstract + reloc if H_pos > 0.3", "abstract", {"abs_reloc_hpos": 0.3}),
         ("abstract + cluster + reloc H_pos", "abstract", {"abs_inspect_cluster": True, "abs_reloc_hpos": 0.3}),
         ("abstract, no relocalize", "abstract", {"abs_reloc": False}),
         ("abstract, no commit", "abstract", {"abs_commit": False}),
         ("abstract, no shield-aware paths", "abstract", {"abs_shield_paths": False})]
SETS = {"ablation": ABLATION, "budget": BUDGET, "dest": DEST, "final": FINAL}
OUTS = {"ablation": "results/abstract_eval", "budget": "results/abstract_budget", "dest": "results/dest_ablation",
        "final": "results/abstract_final"}
SEED0 = 700_000  # paper seed block (paper_figures.py)


def metrics(logs, secs, pol="abstract"):
    succ = np.array([float(l["complete"][-1]) for l in logs])
    strikes = np.array([float(l["mine_strikes"][-1]) for l in logs])
    t_end = np.array([len(l["t"]) - 1 for l in logs], float)
    choice = np.concatenate([l["choice"][1:] for l in logs]).astype(int)
    action = np.concatenate([l["action"][1:] for l in logs]).astype(int)
    labels = KINDS if pol in ("dest", "base", "base_safe") else MACROS
    insp = action == INSPECT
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
        "choice": {labels[k]: float(np.mean(choice == k)) for k in labels},
        # executed inspects: share of steps, and which candidate / macro chose them
        "inspect_share": float(np.mean(insp)),
        "inspect_by": {labels[k]: float(np.mean(choice[insp] == k)) if insp.any() else float("nan") for k in labels},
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
    args.out = args.out or OUTS[args.set]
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
            res[name] = metrics(logs, time.time() - t0, pol)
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
        if "abstract" in res and args.set == "final":
            ab = res["abstract"]
            md.append("Paired differences vs abstract (default):\n")
            md.append("| variant | Δ success | Δ strike-free | Δ strikes | Δ map error |\n|---|---|---|---|---|")
            for name, r in res.items():
                if name in ("dest", "abstract"):
                    continue
                cells = []
                for key, sc in (("success", 100), ("clean", 100), ("strikes", 1), ("hamming", 1)):
                    p = paired_diff(np.asarray(r[key]) * sc, np.asarray(ab[key]) * sc)
                    unit = " pp" if sc == 100 else ""
                    cells.append(f"{p['diff']:+.{1 if sc == 100 else 2}f} ± {p['ci']:.{1 if sc == 100 else 2}f}{unit}"
                                 f"{' *' if p['significant'] else ''}")
                md.append(f"| {name} | " + " | ".join(cells) + " |")
            md.append("")
        effort_table(md, res)
        md.append("Inspects (share of executed steps; who chose them):\n")
        md.append("| variant | inspect steps | chosen by |\n|---|---|---|")
        for name, r in res.items():
            by = ", ".join(f"{k} {100 * v:.0f} %" for k, v in r["inspect_by"].items() if v == v and v > 0.005)
            md.append(f"| {name} | {100 * r['inspect_share']:.1f} % | {by or '—'} |")
        md.append("")
        for title, pols, labels in (("Winning macro per step (share of steps):", ("abstract",), MACROS),
                                    ("Winning dest candidate per step (share of steps):", ("dest", "base", "base_safe"), KINDS)):
            names = [n for n, pol, _ in VARIANTS if pol in pols]
            if not names:
                continue
            md.append(title + "\n")
            md.append("| choice | " + " | ".join(names) + " |\n|---|" + "---|" * len(names))
            for k in labels.values():
                md.append(f"| {k} | " + " | ".join(f"{100 * res[n]['choice'][k]:.1f} %" for n in names) + " |")
            md.append("")
    md.append("* = paired 95 % CI excludes 0.\n")
    with open(os.path.join(args.out, "raw.json"), "w", encoding="utf-8") as fh:
        json.dump(raw, fh)
    with open(os.path.join(args.out, "SUMMARY.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
