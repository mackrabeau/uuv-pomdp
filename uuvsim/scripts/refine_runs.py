"""Grid refinement: the 20x20 clearance mission on a k times finer grid.

Same physical problem, smaller cells: every old cell becomes k x k cells.
k = 1 is the `mission` setup with its default layout (setups.py): the clearance
area is the bottom half of the grid, r cells in from all its sides, and every
mine is inside it. Not the paper's 64-mission layout (runs before 2026-11-30
used that one). T=600, seeds from 700000. Walls stay (boundary "clip").

  scaled with k     n, r, area, home square, d_min, horizon, dest_horizon  (x k)
                    p0 = centre of the old launch cell
  mines / objects   true map: exactly 4 mines (in the area) + 8 objects at every
                    k (--world prior: drawn from the agent's prior instead, not
                    realistic). The agent's prior is q_l / k^2, so its expected
                    counts stay the same
  slip              x k: per old cell travelled, k steps each slip by 1/k old
                    cell, so drift variance ~ slip_k / k; x k keeps it equal
  shield_delta      x k (--shield keep: fixed). A move next to one known mine
                    risks slip/8; a fixed 0.02 allows it at k=1 (0.0125) and
                    refuses it at k=2, 3 (0.025, 0.0375)
  per-step costs    lambda_move / k, lambda_mine / k, lambda_obj / k, beta^(1/k)
  kept              eps, strike costs, mission reward, lambda_exp, lambda_clear,
                    clear_target, declare_p, particles, dest_samples and number
                    of dest targets, path_risk_weight, path_block

Not the same at every k, so a difference has several possible causes:
  * about k times more readings of each cell (the sonar scans every step);
  * a mine is one fine cell, so a path crosses one about 1/k as often. Fewer
    strikes at larger k are expected from this alone;
  * position uncertainty covers about k^2 times more cells with the same number
    of particles, and mapping a one-cell mine needs k times better localisation.
Worlds differ between k (the same seed draws another map), so k comparisons are
unpaired. r <= 9 (256-bit observation mask), so k <= 3.

    python uuvsim/scripts/refine_runs.py --smoke    # laptop: code check only
    python uuvsim/scripts/refine_runs.py            # desktop: k=1,2,3, 16 seeds
    python uuvsim/scripts/refine_runs.py --set particles=1000   # particle check

Output: results/refine/<tag>/episodes.csv (saved after every batch), SUMMARY.md.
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
from uuvsim.setups import make_config
from uuvsim.stats import Z95, mean_ci

BASE_N = 20
LOC_WINDOW = 60  # old-cell steps: localisation error is averaged over a fixed window
SCALED = {"n", "r", "p0", "horizon", "q", "world_q", "world_mines", "world_objects", "slip", "shield_delta",
          "beta", "lambda_move", "lambda_mine", "lambda_obj", "d_min", "dest_horizon", "home_size", "home_r0",
          "home_c0", "area_r0", "area_r1", "area_c0", "area_c1", "boundary"}


def refined_config(k, horizon, world="sparse", shield="scale", overrides=()):
    """The 20x20 mission on a k times finer grid (rules in the module docstring)."""
    b = make_config("mission", [], n=BASE_N, horizon=horizon)  # the k = 1 values
    n = BASE_N * k
    mine, obj = b.q[1] / k**2, b.q[2] / k**2
    kw = {
        "n": n, "r": b.r * k, "p0": (k // 2) * n + k // 2, "horizon": horizon * k,
        "q": [1.0 - mine - obj, mine, obj] if k > 1 else list(b.q),
        "slip": b.slip * k, "shield_delta": b.shield_delta * (k if shield == "scale" else 1),
        "beta": b.beta ** (1.0 / k), "lambda_move": b.lambda_move / k,
        "lambda_mine": b.lambda_mine / k, "lambda_obj": b.lambda_obj / k,
        "d_min": b.d_min * k, "dest_horizon": b.dest_horizon * k, "home_size": b.home_size * k,
        # every old cell of the k = 1 area becomes k x k cells
        "area_r0": b.area_r0 * k, "area_r1": (b.area_r1 + 1) * k - 1,
        "area_c0": b.area_c0 * k, "area_c1": (b.area_c1 + 1) * k - 1,
        "world_mines": b.world_mines, "world_objects": b.world_objects,
    }
    if world == "prior":
        kw.update(world_mines=-1, world_objects=-1)
    return make_config("mission", overrides, **kw)


def episode_row(k, pol, seed, log):
    w = slice(1, LOC_WINDOW * k + 1)  # shorter if the episode ended earlier
    return {
        "k": k, "policy": pol, "seed": seed,
        "success": int(log["complete"][-1]),
        "t_end": float(log["t"][-1]) / k,  # in old-cell steps
        "clearance": float(log["clearance"][-1]),
        "mine_strikes": int(log["mine_strikes"][-1]), "obj_strikes": int(log["obj_strikes"][-1]),
        "loc_err": float(np.mean(log["msee_pos"][w])) / k,  # mean distance to the true position, old cells
        "loc_steps": len(log["msee_pos"][w]) / k,
        "area_mines_found": float(log["area_mines_found"][-1]),
        "area_mines_total": float(log["area_mines_total"][-1]),
        "plan_ms": float(np.mean(log["plan_ms"][1:])), "filter_ms": float(np.mean(log["filter_ms"][1:])),
    }


def wilson(x):
    """Success rate and its Wilson 95 % interval (valid near 0 % and 100 %)."""
    m, p, z2 = len(x), float(np.mean(x)), Z95**2
    mid = (p + z2 / (2 * m)) / (1 + z2 / m)
    h = Z95 * np.sqrt(p * (1 - p) / m + z2 / (4 * m * m)) / (1 + z2 / m)
    return p, mid - h, mid + h


def success_diff(a, b):
    """Success rate of a minus b, unpaired, with Newcombe's 95 % interval."""
    (pa, la, ua), (pb, lb, ub) = wilson(a), wilson(b)
    d = pa - pb
    return d, d - np.hypot(pa - la, ub - pb), d + np.hypot(ua - pa, pb - lb)


def summary(rows, ks, policies, cfgs, args):
    def col(k, p, key):
        return [r[key] for r in rows if r["k"] == k and r["policy"] == p]

    def ci(x, d=2):
        m, h = mean_ci(x)
        return f"{m:.{d}f} ± {h:.{d}f}"

    out = ["# Grid refinement", "", f"Command: `{shlex.join(sys.argv)}`", "",
           f"World: {args.world}; shield: {args.shield}; {args.seeds} seeds from {args.seed0}; "
           f"T = {args.horizon} old-cell steps; overrides: {args.overrides or 'none'}. Area: bottom half, r cells in "
           f"from all sides; mines only in the area: {cfgs[ks[0]].world_mines_in_area}.", "",
           "Times and distances are in old (k = 1) cells. Success: Wilson 95 % interval; the rest: mean ± 95 % CI. "
           f"Localisation error: mean distance to the true position over the first {LOC_WINDOW} old-cell steps "
           "(episodes that end earlier contribute what they have; 'short' counts them).", "",
           "| policy | k | n | r | success % | median t (successes) | mine strikes | object strikes | clearance "
           "| loc. error | short | mines found in A | plan ms/step | filter ms/step |",
           "|" + "---|" * 14]
    for p in policies:
        for k in ks:
            s = col(k, p, "success")
            m, lo, hi = wilson(s)
            t = [x for x, ok in zip(col(k, p, "t_end"), s) if ok]
            short = sum(x < min(LOC_WINDOW, args.horizon) for x in col(k, p, "loc_steps"))
            out.append(
                f"| {p} | {k} | {cfgs[k].n} | {cfgs[k].r} | {100 * m:.0f} [{100 * lo:.0f}, {100 * hi:.0f}] | "
                f"{f'{np.median(t):.0f}' if t else '—'} | {ci(col(k, p, 'mine_strikes'))} | "
                f"{ci(col(k, p, 'obj_strikes'))} | {ci(col(k, p, 'clearance'))} | {ci(col(k, p, 'loc_err'))} | "
                f"{short} | {sum(col(k, p, 'area_mines_found')):.0f}/{sum(col(k, p, 'area_mines_total')):.0f} | "
                f"{np.mean(col(k, p, 'plan_ms')):.1f} | {np.mean(col(k, p, 'filter_ms')):.1f} |")

    k0 = ks[0]
    if len(ks) > 1:
        out += ["", f"## Difference from k = {k0} (unpaired: worlds differ between k)", "",
                "An interval that contains 0 means no difference was detected, not that the results are equal. "
                "Fewer strikes at larger k are expected from geometry alone (a mine is one fine cell).", "",
                "| policy | k | success (pp) | mine strikes | loc. error |", "|---|---|---|---|---|"]
        for p in policies:
            for k in ks[1:]:
                d, lo, hi = success_diff(col(k, p, "success"), col(k0, p, "success"))
                cells = []
                for key in ("mine_strikes", "loc_err"):
                    (ma, ha), (mb, hb) = mean_ci(col(k, p, key)), mean_ci(col(k0, p, key))
                    cells.append(f"{ma - mb:+.2f} ± {np.hypot(ha, hb):.2f}")
                out.append(f"| {p} | {k} | {100 * d:+.0f} [{100 * lo:+.0f}, {100 * hi:+.0f}] | " +
                           " | ".join(cells) + " |")

    out += ["", "## Config fields that differ between k", "", "| field | " + " | ".join(f"k={k}" for k in ks) + " |",
            "|" + "---|" * (len(ks) + 1)]
    dicts = [cfgs[k].to_dict() for k in ks]
    for f in dicts[0]:
        if any(str(d[f]) != str(dicts[0][f]) for d in dicts):
            out.append(f"| {f} | " + " | ".join(str(d[f]) for d in dicts) + " |")
    out += ["", f"## Full config (k = {k0})", "", "```"] + [f"{f} = {v}" for f, v in dicts[0].items()] + ["```", ""]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ks", default="1,2,3", help="refinement factors; the first one is the reference")
    ap.add_argument("--policies", default="dest,lawnmower")
    ap.add_argument("--world", choices=["sparse", "prior"], default="sparse",
                    help="true map: 4 mines in the area + 8 objects, or drawn from the agent's prior")
    ap.add_argument("--shield", choices=["scale", "keep"], default="scale")
    ap.add_argument("--horizon", type=int, default=600, help="in old-cell steps (k times as many fine steps)")
    ap.add_argument("--seeds", type=int, default=16)
    ap.add_argument("--seed0", type=int, default=700_000)
    ap.add_argument("--threads", type=int, default=os.cpu_count())
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", dest="overrides",
                    help="Config override for every k (not for the scaled fields)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--smoke", action="store_true", help="2 seeds, 10 old-cell steps: checks the code, not the idea")
    args = ap.parse_args()
    if args.smoke:
        args.seeds, args.horizon = 2, 10
    for kv in args.overrides:
        if "=" not in kv:
            ap.error(f"--set needs KEY=VALUE, got {kv!r}")
        if kv.split("=", 1)[0] in SCALED:
            ap.error(f"{kv.split('=', 1)[0]} is set by the scaling rules; --set would give every k the same value")
    ks = [int(x) for x in args.ks.split(",")]
    if min(ks) < 1:
        ap.error("--ks must be >= 1")
    policies = [p for p in args.policies.split(",") if p]
    # build every config first, so an invalid k fails before any run
    cfgs = {k: refined_config(k, args.horizon, args.world, args.shield, args.overrides) for k in ks}

    parts = [f"{args.world}", "bottom", f"k{'-'.join(map(str, ks))}", f"T{args.horizon}", f"shield-{args.shield}",
             f"s{args.seeds}", f"from{args.seed0}"] + [kv.replace("=", "-") for kv in args.overrides]
    out = args.out or os.path.join("results", "refine", "_".join(parts) + ("_smoke" if args.smoke else ""))
    os.makedirs(out, exist_ok=True)
    seeds = list(range(args.seed0, args.seed0 + args.seeds))

    rows = []
    for k in ks:
        for pol in policies:
            t0 = time.time()
            logs = uuvsim.run_batch(cfgs[k], "rbpf", pol, seeds, threads=args.threads)
            rows += [episode_row(k, pol, s, log) for s, log in zip(seeds, logs)]
            print(f"k={k} {pol}: {len(seeds)} episodes in {time.time() - t0:.1f} s", flush=True)
            with open(os.path.join(out, "episodes.csv"), "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)

    lines = summary(rows, ks, policies, cfgs, args)
    with open(os.path.join(out, "SUMMARY.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))
    print(f"wrote {out}/episodes.csv and SUMMARY.md")


if __name__ == "__main__":
    main()
