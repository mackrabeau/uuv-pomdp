"""Infinite grid Z^2 (boundary=unknown): clearance mission on a window that is exact Z^2.

Builds the config with uuvsim.setups.make_z2 (window n = 2*(horizon + r) + 1,
launch cell at the centre, clearance area as offsets from the launch cell),
runs every policy on the same seeds, writes a per-episode CSV and SUMMARY.md.

    python uuvsim/scripts/z2_runs.py --smoke --out /tmp/z2_smoke
    python uuvsim/scripts/z2_runs.py --horizon 400 --seeds 16 --policies dest,lawnmower

Heavy runs (horizon 400: n = 809, 200 particles) belong on the desktop; the
RBPF map memory estimate is printed first and the run is refused above
--mem_limit_gb unless --force.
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


def parse_area(s):
    v = tuple(int(x) for x in s.split(","))
    if len(v) != 4:
        raise argparse.ArgumentTypeError("--area needs dr0,dr1,dc0,dc1")
    return v


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--horizon", type=int, default=400)
    ap.add_argument("--r", type=int, default=4)
    ap.add_argument("--mine_density", type=float, default=0.02)
    ap.add_argument("--object_density", type=float, default=0.02)
    ap.add_argument("--area", type=parse_area, default=(5, 12, -20, 20),
                    help="dr0,dr1,dc0,dc1: clearance area as offsets from the launch cell")
    ap.add_argument("--policies", default="dest,lawnmower")
    ap.add_argument("--filter", default="rbpf")
    ap.add_argument("--particles", type=int, default=200)
    ap.add_argument("--seeds", type=int, default=16)
    ap.add_argument("--seed0", type=int, default=1)
    ap.add_argument("--threads", type=int, default=os.cpu_count())
    ap.add_argument("--max_n", type=int, default=None)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", dest="overrides")
    ap.add_argument("--out", default=None)
    ap.add_argument("--mem_limit_gb", type=float, default=2.0)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--smoke", action="store_true",
                    help="horizon 60, area 4,7,-6,6, 2 seeds, 64 particles, dest+lawnmower")
    ap.add_argument("--boundary", default="unknown", help=argparse.SUPPRESS)
    args = ap.parse_args()

    if args.smoke:
        args.horizon, args.area, args.seeds, args.particles = 60, (4, 7, -6, 6), 2, 64
        args.policies = "dest,lawnmower"
    policies = [p for p in args.policies.split(",") if p]
    overrides = list(args.overrides) + [f"particles={args.particles}"]
    if args.boundary != "unknown":
        overrides.append(f"boundary={args.boundary}")
    cfg = make_z2(args.horizon, r=args.r, mine_density=args.mine_density, object_density=args.object_density,
                  area=args.area, max_n=args.max_n, overrides=overrides)

    mem = args.particles * cfg.n * cfg.n * cfg.L * 8
    print(f"n = {cfg.n}, cells = {cfg.n * cfg.n}, RBPF map memory ~ {mem / 1e9:.2f} GB "
          f"(x2 with resampling = {2 * mem / 1e9:.2f} GB), per episode")
    if args.filter == "rbpf" and 2 * mem / 1e9 > args.mem_limit_gb and not args.force:
        sys.exit(f"refusing: estimate above --mem_limit_gb {args.mem_limit_gb} (use --force or --max_n/--particles)")

    tag = (f"h{args.horizon}_r{args.r}_md{args.mine_density:g}_od{args.object_density:g}_"
           f"a{'_'.join(map(str, args.area))}_p{args.particles}_s{args.seeds}")
    out = args.out or os.path.join("results", "z2", tag)
    os.makedirs(out, exist_ok=True)
    seeds = [args.seed0 + i for i in range(args.seeds)]

    rows = []
    for pol in policies:
        t0 = time.time()
        logs = uuvsim.run_batch(cfg, args.filter, pol, seeds, threads=args.threads)
        print(f"{pol}: {len(seeds)} episodes in {time.time() - t0:.1f} s")
        for s, l in zip(seeds, logs):
            rows.append({
                "policy": pol, "seed": s, "success": int(l["complete"][-1]), "steps": int(l["t"][-1]),
                "clearance": float(l["clearance"][-1]), "mine_strikes": int(l["mine_strikes"][-1]),
                "obj_strikes": int(l["obj_strikes"][-1]), "min_edge_margin": int(np.min(l["edge_margin"])),
                "plan_ms": float(np.mean(l["plan_ms"][1:])) if len(l["t"]) > 1 else 0.0,
                "filter_ms": float(np.mean(l["filter_ms"][1:])) if len(l["t"]) > 1 else 0.0,
                "area_accuracy": float(l["area_accuracy"][-1]),
                "area_mines_found": float(l["area_mines_found"][-1]),
                "area_mines_total": float(l["area_mines_total"][-1]),
            })

    with open(os.path.join(out, "episodes.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    bad = [r for r in rows if r["min_edge_margin"] < 0]
    if bad:
        print(f"WARNING: window edge reached in {len(bad)}/{len(rows)} episodes (min edge_margin < 0): "
              "not exact Z^2", file=sys.stderr)

    def cell(rs, key):
        m, h = mean_ci([r[key] for r in rs])
        return f"{m:.3g} ± {h:.2g}"

    cols = [("success", "success"), ("steps", "steps"), ("clearance", "clearance"),
            ("mine_strikes", "mine strikes"), ("obj_strikes", "obj strikes"), ("area_accuracy", "area acc"),
            ("plan_ms", "plan ms"), ("filter_ms", "filter ms")]
    lines = ["# Z^2 run summary", "", f"Command: `{shlex.join(sys.argv)}`", "",
             f"n = {cfg.n}, cells = {cfg.n * cfg.n}, seeds = {args.seed0}..{args.seed0 + args.seeds - 1}, "
             f"filter = {args.filter}, particles = {args.particles}", "",
             "Means ± 95% CI over seeds.", "",
             "| policy | " + " | ".join(c[1] for c in cols) + " | min edge margin | area mines found/total |",
             "|" + "---|" * (len(cols) + 3)]
    for pol in policies:
        rs = [r for r in rows if r["policy"] == pol]
        found = np.mean([r["area_mines_found"] for r in rs])
        tot = np.mean([r["area_mines_total"] for r in rs])
        lines.append(f"| {pol} | " + " | ".join(cell(rs, c[0]) for c in cols) +
                     f" | {min(r['min_edge_margin'] for r in rs)} | {found:.1f}/{tot:.1f} |")
    if bad:
        lines += ["", f"**WARNING: window edge reached in {len(bad)}/{len(rows)} episodes "
                      "(min edge_margin < 0): not exact Z^2.**"]
    lines += ["", "## Config", "", "```"]
    lines += [f"{k} = {v}" for k, v in cfg.to_dict().items()]
    lines += ["```", ""]
    with open(os.path.join(out, "SUMMARY.md"), "w") as fh:
        fh.write("\n".join(lines))
    print("\n".join(lines[:12 + len(policies)]))
    print(f"wrote {out}/episodes.csv and SUMMARY.md")


if __name__ == "__main__":
    main()
