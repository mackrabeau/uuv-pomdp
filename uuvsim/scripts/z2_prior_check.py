"""Why does dest barely clear on Z^2? Prior / boundary / frontier check (16 seeds).

Smoke runs on the infinite grid (research_notes/infinite_grid.md, 2026-11-28):
dest clearance ~0.001 vs lawnmower ~0.99. Candidate causes, one condition each:

    uniform        agent prior q uniform, boundary unknown (the Z^2 default)
    matched        agent prior q = world_q (sparse), boundary unknown
    uniform_water  uniform prior, boundary water (known open water outside)
    matched_water  matched prior, boundary water
    uniform_nofr   uniform prior, unknown, dest_frontier_targets = 0
                   (under a uniform prior every cell outside A counts as unexplored,
                   so frontier options may pull dest away from the area)

Every condition runs dest and lawnmower (reference) on the same seeds. Within the
unknown boundary the true world depends only on the seed (hashed world), so
uniform / matched / uniform_nofr are paired on the same worlds; the water
conditions draw their worlds differently (paired with each other, not with unknown).

Logged per episode besides the z2_runs.py columns: the fraction of steps dest chose
each option (move, home, area, sweep, frontier; Policy::last_choice), and the
clearance at fixed steps (25/50/100 % of the horizon; final value carried forward
after completion) so short successful episodes are compared fairly.

    python uuvsim/scripts/z2_prior_check.py --smoke             # laptop, ~1 min
    python uuvsim/scripts/z2_prior_check.py                     # desktop: 16 seeds, T=150

Output: results/z2_prior_check/<tag>/episodes.csv and SUMMARY.md (per-condition
table, choice mix, paired matched - uniform and nofr - uniform differences for dest).
"""

from __future__ import annotations

import argparse
import csv
import os
import shlex
import sys
import time

import numpy as np

import uuvsim
from uuvsim.setups import make_z2
from uuvsim.stats import mean_ci

CONDITIONS = ["uniform", "matched", "uniform_water", "matched_water", "uniform_nofr"]
CHOICES = ["move", "home", "area", "sweep", "frontier"]  # last_choice 0..4 (-1: fallback)


def parse_area(s):
    v = tuple(int(x) for x in s.split(","))
    if len(v) != 4:
        raise argparse.ArgumentTypeError("--area needs dr0,dr1,dc0,dc1")
    return v


def condition_overrides(name, world_q):
    ov = []
    if name.startswith("matched"):
        ov.append("q=" + ",".join(f"{x:.10g}" for x in world_q))
    if name.endswith("_water"):
        ov.append("boundary=water")
    if name.endswith("_nofr"):
        ov.append("dest_frontier_targets=0")
    return ov


def episode_row(cond, pol, seed, log, horizon):
    t = np.asarray(log["t"])
    clr = np.asarray(log["clearance"], dtype=float)
    choice = np.asarray(log["choice"])[1:]  # step 0 has no decision
    row = {
        "condition": cond, "policy": pol, "seed": seed,
        "success": int(log["complete"][-1]), "steps": int(t[-1]),
        "clearance": float(clr[-1]),
        "mine_strikes": int(log["mine_strikes"][-1]), "obj_strikes": int(log["obj_strikes"][-1]),
        "min_edge_margin": int(np.min(log["edge_margin"])),
        "area_accuracy": float(log["area_accuracy"][-1]),
        "plan_ms": float(np.mean(log["plan_ms"][1:])) if len(t) > 1 else 0.0,
    }
    for frac in (25, 50, 100):
        step = max(1, int(round(horizon * frac / 100)))
        idx = np.searchsorted(t, step, side="right") - 1  # last record at or before step
        row[f"clear_{frac}"] = float(clr[max(idx, 0)])
    n = max(len(choice), 1)
    for k, name in enumerate(CHOICES):
        row[f"ch_{name}"] = float(np.sum(choice == k)) / n
    row["ch_fallback"] = float(np.sum(choice < 0)) / n
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--horizon", type=int, default=150)
    ap.add_argument("--r", type=int, default=4)
    ap.add_argument("--mine_density", type=float, default=0.02)
    ap.add_argument("--object_density", type=float, default=0.02)
    ap.add_argument("--area", type=parse_area, default=(5, 12, -20, 20),
                    help="dr0,dr1,dc0,dc1: clearance area as offsets from the launch cell")
    ap.add_argument("--conditions", default=",".join(CONDITIONS))
    ap.add_argument("--policies", default="dest,lawnmower")
    ap.add_argument("--filter", default="rbpf")
    ap.add_argument("--particles", type=int, default=100)
    ap.add_argument("--seeds", type=int, default=16)
    ap.add_argument("--seed0", type=int, default=1)
    ap.add_argument("--threads", type=int, default=os.cpu_count())
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", dest="overrides",
                    help="extra Config override for every condition (not r: use --r)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--mem_limit_gb", type=float, default=4.0)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="horizon 60, area 4,7,-6,6, 2 seeds, 64 particles")
    args = ap.parse_args()

    if args.smoke:
        args.horizon, args.area, args.seeds, args.particles = 60, (4, 7, -6, 6), 2, 64
    conds = [c for c in args.conditions.split(",") if c]
    for c in conds:
        if c not in CONDITIONS:
            sys.exit(f"unknown condition {c!r}; choose from {CONDITIONS}")
    if any(kv.split("=", 1)[0] == "r" for kv in args.overrides):
        sys.exit("use --r, not --set r=... (the window size depends on r)")
    policies = [p for p in args.policies.split(",") if p]
    world_q = [1.0 - args.mine_density - args.object_density, args.mine_density, args.object_density]

    cfgs = {}
    for c in conds:
        ov = list(args.overrides) + [f"particles={args.particles}"] + condition_overrides(c, world_q)
        cfgs[c] = make_z2(args.horizon, r=args.r, mine_density=args.mine_density,
                          object_density=args.object_density, area=args.area, overrides=ov)
    cfg0 = cfgs[conds[0]]
    mem = args.particles * cfg0.n * cfg0.n * cfg0.L * 8
    threads_live = min(args.threads, args.seeds)
    print(f"n = {cfg0.n}, RBPF map memory ~ {2 * mem / 1e9:.2f} GB per episode with resampling, "
          f"x{threads_live} threads = {2 * mem * threads_live / 1e9:.2f} GB")
    if args.filter == "rbpf" and 2 * mem * threads_live / 1e9 > args.mem_limit_gb and not args.force:
        sys.exit(f"refusing: estimate above --mem_limit_gb {args.mem_limit_gb} (use --force, --threads or --particles)")

    tag = (f"h{args.horizon}_r{args.r}_md{args.mine_density:g}_"
           f"a{'_'.join(map(str, args.area))}_p{args.particles}_s{args.seeds}")
    out = args.out or os.path.join("results", "z2_prior_check", tag)
    os.makedirs(out, exist_ok=True)
    seeds = [args.seed0 + i for i in range(args.seeds)]

    rows = []
    for c in conds:
        for pol in policies:
            t0 = time.time()
            logs = uuvsim.run_batch(cfgs[c], args.filter, pol, seeds, threads=args.threads)
            print(f"{c:>14} {pol:>10}: {len(seeds)} episodes in {time.time() - t0:.1f} s", flush=True)
            rows += [episode_row(c, pol, s, l, args.horizon) for s, l in zip(seeds, logs)]
            with open(os.path.join(out, "episodes.csv"), "w", newline="") as fh:  # checkpoint
                w = csv.DictWriter(fh, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)

    def fmt(vals):
        m, h = mean_ci(vals)
        return f"{m:.3g} ± {h:.2g}"

    def sel(c, p):
        return sorted((r for r in rows if r["condition"] == c and r["policy"] == p), key=lambda r: r["seed"])

    cols = [("success", "success"), ("clearance", "clearance"), ("clear_25", "clr@25%"),
            ("clear_50", "clr@50%"), ("steps", "steps"), ("mine_strikes", "mine strikes"),
            ("area_accuracy", "area acc"), ("plan_ms", "plan ms")]
    L = ["# Z^2 dest prior check", "", f"Command: `{shlex.join(sys.argv)}`", "",
         f"n = {cfg0.n}, horizon = {args.horizon}, r = {args.r}, world_q = {world_q}, "
         f"area offsets = {args.area}, seeds = {seeds[0]}..{seeds[-1]}, {args.filter} {args.particles}", "",
         "Means ± 95% CI over seeds. clr@x% = clearance at x % of the horizon (carried forward).", "",
         "| condition | policy | " + " | ".join(c[1] for c in cols) + " | min edge margin |",
         "|" + "---|" * (len(cols) + 3)]
    for c in conds:
        for p in policies:
            rs = sel(c, p)
            L.append(f"| {c} | {p} | " + " | ".join(fmt([r[k] for r in rs]) for k, _ in cols) +
                     f" | {min(r['min_edge_margin'] for r in rs)} |")

    if "dest" in policies:
        L += ["", "## dest option mix (fraction of steps)", "",
              "| condition | " + " | ".join(CHOICES) + " | fallback |", "|" + "---|" * (len(CHOICES) + 2)]
        for c in conds:
            rs = sel(c, "dest")
            L.append(f"| {c} | " + " | ".join(f"{np.mean([r['ch_' + k] for r in rs]):.2f}"
                                              for k in CHOICES + ['fallback']) + " |")
        L += ["", "## Paired differences for dest (same seeds, same worlds)", "",
              "| comparison | success | clearance | clr@50% |", "|---|---|---|---|"]
        for a, b in [("matched", "uniform"), ("uniform_nofr", "uniform"), ("matched_water", "uniform_water")]:
            if a in conds and b in conds:
                ra, rb = sel(a, "dest"), sel(b, "dest")
                L.append(f"| {a} - {b} | " + " | ".join(
                    fmt([x[k] - y[k] for x, y in zip(ra, rb)]) for k in ("success", "clearance", "clear_50")) + " |")

    bad = [r for r in rows if r["min_edge_margin"] < 0 and r["condition"] in ("uniform", "matched", "uniform_nofr")]
    if bad:
        L += ["", f"**WARNING: window edge reached in {len(bad)} unknown-boundary episodes: not exact Z^2.**"]
    L += ["", "## Config (first condition; others differ only by the overrides above)", "", "```"]
    L += [f"{k} = {v}" for k, v in cfg0.to_dict().items()] + ["```", ""]
    with open(os.path.join(out, "SUMMARY.md"), "w") as fh:
        fh.write("\n".join(L))
    print("\n".join(L[: L.index("## Config (first condition; others differ only by the overrides above)")]))
    print(f"wrote {out}/episodes.csv and SUMMARY.md")


if __name__ == "__main__":
    main()
