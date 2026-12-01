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
  map layout        --maps scaled (default): the k = 1 map of the same seed, with
                    each mine / object in the centre cell (offset k // 2) of its
                    k x k block. --maps independent: another map at every k
                    (runs before 2026-12-01; always used by --world prior)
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
With scaled maps, k comparisons are paired by map, but not by noise: the number
of steps, the slips and the sensor readings still differ. Mines and objects are
then always on a grid with spacing k, which the agent doesn't know. With
independent maps, k comparisons are unpaired. r <= 9 (256-bit observation mask),
so k <= 3.

    python uuvsim/scripts/refine_runs.py --smoke    # laptop: code check only
    python uuvsim/scripts/refine_runs.py            # desktop: k=1,2,3, 16 seeds
    python uuvsim/scripts/refine_runs.py --set particles=1000   # particle check
    python uuvsim/scripts/refine_runs.py --live     # watch it run

Map quality: GOSPA (uuvsim.metrics, evaluation only) after LOC_WINDOW old-cell
steps (a fixed time, so run length does not matter) and at the end, for the
whole map, the clearance area A, and A plus c cells of padding. The cut-off c grows with the grid: c old
cells = c x k fine cells. Distances and scores are in old cells. Main score:
expected GOSPA of mines + objects in A at the end, with the first --gospa_c.

Live view: --live opens uuv_viz on the running episodes (--no-live: off).
LIVE_DEFAULT below sets what happens without either flag.

Output: results/refine/<tag>/episodes.csv, gospa.csv and actions.csv (each
episode is saved as soon as it finishes), run.json (settings), SUMMARY.md.
refine_replay.py rebuilds the episodes from the saved actions without planning.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shlex
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

import uuvsim
from uuvsim.live import LiveView
from uuvsim.metrics import map_scores, pad_mask
from uuvsim.setups import make_config
from uuvsim.stats import Z95, mean_ci, paired_diff

LIVE_DEFAULT = False  # True: open the live viewer unless --no-live is given
BASE_N = 20
DECLARE_P = 0.95  # reported mines (the Config default of declare_p)
LOC_WINDOW = 60  # old-cell steps: localisation error is averaged over a fixed window
SCALED = {"n", "r", "p0", "horizon", "q", "world_q", "world_mines", "world_objects", "world_scale", "slip",
          "shield_delta",
          "beta", "lambda_move", "lambda_mine", "lambda_obj", "d_min", "dest_horizon", "home_size", "home_r0",
          "home_c0", "area_r0", "area_r1", "area_c0", "area_c1", "boundary"}


def refined_config(k, horizon, world="sparse", shield="scale", overrides=(), maps="scaled"):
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
    elif maps == "scaled":
        kw["world_scale"] = k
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


def gospa_row(ep, k, pol, seed, when, scope, samples, cutoffs):
    mask = {"all": None, "area": ep.area_mask, "area_pad": pad_mask(ep.area_mask, cutoffs[0] * k)}[scope]
    return {"k": k, "policy": pol, "seed": seed, "when": when, "scope": scope, "t": ep.t / k,
            **map_scores(ep.true_map, samples, ep.cell_marginals(), cutoffs, scale=k, mask=mask,
                         declare_p=DECLARE_P)}


def run_episode(cfg, k, pol, seed, cutoffs, num_samples, live):
    """One episode: its rows for each CSV, {file name: rows}."""
    ep = uuvsim.Episode(cfg, "rbpf", pol, seed)
    if live.dir:  # for the viewer's graphs: once per old-cell step, same c as the main score
        ep.track_gospa(c=cutoffs[0] * k, scale=k, every=k)
    scores = []
    for when, t in ((f"t{LOC_WINDOW}", LOC_WINDOW * k), ("end", cfg.horizon)):
        ep.run_until(t, frame=live.frame(f"k{k}_{pol}_{seed}"))  # an episode that ended earlier is scored at its end
        samples = ep.sample_maps(num_samples, seed=seed)
        scores += [gospa_row(ep, k, pol, seed, when, s, samples, cutoffs) for s in ("all", "area", "area_pad")]
    log = ep.log()
    actions = {"k": k, "policy": pol, "seed": seed, "actions": " ".join(str(int(a)) for a in log["action"][1:])}
    return {"episodes": [episode_row(k, pol, seed, log)], "gospa": scores, "actions": [actions]}


def save_csv(path, rows):
    tmp = path + ".tmp"  # a crash while writing can't damage the saved file
    with open(tmp, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, path)


class Results:
    """Rows of every CSV, saved whenever an episode finishes, in a fixed order."""

    def __init__(self, out, ks, policies):
        self.out, self.ks, self.policies = out, ks, policies
        self.rows, self.lock = {}, threading.Lock()

    def add(self, new):
        with self.lock:
            for name, rows in new.items():
                have = self.rows.setdefault(name, [])
                have += rows
                have.sort(key=lambda r: (self.ks.index(r["k"]), self.policies.index(r["policy"]), r["seed"]))
                save_csv(os.path.join(self.out, f"{name}.csv"), have)


def mean_diff(a, b, paired):
    """Mean of a minus b and its 95 % CI half-width; paired = same maps, in the same order."""
    if paired:
        p = paired_diff(a, b)
        return p["diff"], p["ci"]
    (ma, ha), (mb, hb) = mean_ci(a), mean_ci(b)
    return ma - mb, float(np.hypot(ha, hb))


def gospa_summary(scores, ks, policies, cutoffs, num_samples, paired):
    def col(k, p, when, scope, key):
        return [r[key] for r in scores
                if (r["k"], r["policy"], r["when"], r["scope"]) == (k, p, when, scope)]

    def ci(x):
        m, h = mean_ci(x)
        return f"{m:.2f} ± {h:.2f}"

    c0 = cutoffs[0]
    early = f"t{LOC_WINDOW}"
    out = ["", "## Map quality: GOSPA (lower is better)", "",
           f"p = 1, alpha = 2, c = {c0:g} old cells ({c0:g} x k fine cells); scores and distances in old cells, "
           f"missed / false are counts. score = location + c/2 x (missed + false). Expected = mean over {num_samples} "
           f"maps drawn from the particles; declared = mines with P >= {DECLARE_P:g}. Mean ± 95 % CI over episodes. "
           f"{early} = after {LOC_WINDOW} old-cell steps (or the end, if earlier). Failed runs are longer, so the end "
           "compares final maps, not equal times. Unexplored cells add expected false items from the prior. "
           f"area_pad = the area plus {c0:g} old cells on every side (what the viewer shows). "
           "**Main score: mines + objects, area, end.**", "",
           "| policy | k | when | scope | mines + objects | mines | location | missed | false | declared mines "
           "| location | missed | false | true / expected / declared mines |", "|" + "---|" * 14]
    for p in policies:
        for when in ("end", early):
            for scope in ("area", "area_pad", "all"):
                for k in ks:
                    keys = [f"map_c{c0:g}"] + [f"{kind}_c{c0:g}_{part}" for kind in ("mine", "decl")
                                              for part in ("total", "loc", "missed", "false")]
                    counts = " / ".join(f"{np.mean(col(k, p, when, scope, key)):.1f}"
                                        for key in ("n_mines", "n_expected", "n_declared"))
                    out.append(f"| {p} | {k} | {when} | {scope} | " +
                               " | ".join(ci(col(k, p, when, scope, key)) for key in keys) + f" | {counts} |")
    if len(ks) > 1:
        out += ["", f"### Mines + objects GOSPA at the end: difference from k = {ks[0]} "
                f"({'paired by map' if paired else 'unpaired'})", "",
                "Other cut-offs check whether the choice of c changes the conclusion. Not corrected for "
                "multiple comparisons.", "",
                "| policy | k | scope | " + " | ".join(f"c = {c:g}" for c in cutoffs) + " |",
                "|" + "---|" * (3 + len(cutoffs))]
        for p in policies:
            for scope in ("area", "area_pad", "all"):
                for k in ks[1:]:
                    cells = []
                    for c in cutoffs:
                        d, h = mean_diff(*(col(x, p, "end", scope, f"map_c{c:g}") for x in (k, ks[0])), paired)
                        cells.append(f"{d:+.2f} ± {h:.2f}")
                    out.append(f"| {p} | {k} | {scope} | " + " | ".join(cells) + " |")
    return out


def wilson(x):
    """Success rate and its Wilson 95 % interval (valid near 0 % and 100 %)."""
    m, p, z2 = len(x), float(np.mean(x)), Z95**2
    mid = (p + z2 / (2 * m)) / (1 + z2 / m)
    h = Z95 * np.sqrt(p * (1 - p) / m + z2 / (4 * m * m)) / (1 + z2 / m)
    return p, mid - h, mid + h


def success_diff(a, b, paired):
    """Success rate of a minus b with Newcombe's 95 % interval (1998): unpaired, or
    paired by map (method 10, which adds the correlation phi). Unlike a normal
    interval, it keeps a width when every pair agrees."""
    (pa, la, ua), (pb, lb, ub) = wilson(a), wilson(b)
    d, phi = pa - pb, 0.0
    if paired:
        a, b = np.asarray(a, bool), np.asarray(b, bool)
        both, only_a, only_b, none = (a & b).sum(), (a & ~b).sum(), (~a & b).sum(), (~a & ~b).sum()
        margins = float(a.sum()) * (~a).sum() * b.sum() * (~b).sum()
        if margins > 0:
            num = float(both * none - only_a * only_b)
            phi = (max(num - len(a) / 2, 0.0) if num > 0 else num) / np.sqrt(margins)

    def half(x, y):
        return np.sqrt(max(x * x - 2 * phi * x * y + y * y, 0.0))

    return d, d - half(pa - la, ub - pb), d + half(ua - pa, pb - lb)


def summary(rows, scores, ks, policies, cfgs, args, cutoffs):
    paired = args.maps == "scaled"

    def col(k, p, key):
        return [r[key] for r in rows if r["k"] == k and r["policy"] == p]

    def ci(x, d=2):
        m, h = mean_ci(x)
        return f"{m:.{d}f} ± {h:.{d}f}"

    out = ["# Grid refinement", "", f"Command: `{shlex.join(sys.argv)}`", "",
           f"World: {args.world}; maps: {args.maps}; shield: {args.shield}; {args.seeds} seeds from {args.seed0}; "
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
        how = ("paired by map: the k = 1 map scaled up; the noise still differs" if paired
               else "unpaired: maps differ between k")
        out += ["", f"## Difference from k = {k0} ({how})", "",
                "An interval that contains 0 means no difference was detected, not that the results are equal. "
                "Fewer strikes at larger k are expected from geometry alone (a mine is one fine cell). "
                "Success: Newcombe 95 % interval. "
                + (f"Only one succeeds: maps where only this k / only k = {k0} succeeds." if paired else ""), "",
                "| policy | k | success (pp) |" + (" only one succeeds |" if paired else "")
                + " mine strikes | loc. error |", "|" + "---|" * (6 if paired else 5)]
        for p in policies:
            for k in ks[1:]:
                a, b = col(k, p, "success"), col(k0, p, "success")
                d, lo, hi = success_diff(a, b, paired)
                cells = []
                if paired:
                    cells.append(f"{sum(x > y for x, y in zip(a, b))} / {sum(x < y for x, y in zip(a, b))}")
                for key in ("mine_strikes", "loc_err"):
                    dm, h = mean_diff(col(k, p, key), col(k0, p, key), paired)
                    cells.append(f"{dm:+.2f} ± {h:.2f}")
                out.append(f"| {p} | {k} | {100 * d:+.0f} [{100 * lo:+.0f}, {100 * hi:+.0f}] | " +
                           " | ".join(cells) + " |")

    out += gospa_summary(scores, ks, policies, cutoffs, args.gospa_samples, paired)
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
    ap.add_argument("--maps", choices=["scaled", "independent"], default="scaled",
                    help="scaled: the k = 1 map of the same seed, on the finer grid; independent: another map "
                         "at every k (always used by --world prior)")
    ap.add_argument("--shield", choices=["scale", "keep"], default="scale")
    ap.add_argument("--horizon", type=int, default=600, help="in old-cell steps (k times as many fine steps)")
    ap.add_argument("--seeds", type=int, default=16)
    ap.add_argument("--seed0", type=int, default=700_000)
    ap.add_argument("--gospa_c", default="2,1,4",
                    help="GOSPA cut-offs in old cells (x k in fine cells); the first is the main one")
    ap.add_argument("--gospa_samples", type=int, default=200, help="maps drawn from the belief per score")
    ap.add_argument("--threads", type=int, default=os.cpu_count())
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", dest="overrides",
                    help="Config override for every k (not for the scaled fields)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--live", action=argparse.BooleanOptionalAction, default=LIVE_DEFAULT,
                    help="show the running episodes in uuv_viz")
    ap.add_argument("--smoke", action="store_true", help="2 seeds, 10 old-cell steps: checks the code, not the idea")
    args = ap.parse_args()
    if args.smoke:
        args.seeds, args.horizon = 2, 10
    if args.world == "prior":
        args.maps = "independent"  # there are no exact counts to scale
    for kv in args.overrides:
        if "=" not in kv:
            ap.error(f"--set needs KEY=VALUE, got {kv!r}")
        if kv.split("=", 1)[0] in SCALED:
            ap.error(f"{kv.split('=', 1)[0]} is set by the scaling rules; --set would give every k the same value")
    ks = [int(x) for x in args.ks.split(",")]
    if min(ks) < 1:
        ap.error("--ks must be >= 1")
    cutoffs = [float(x) for x in args.gospa_c.split(",")]
    if min(cutoffs) <= 0 or args.gospa_samples < 1:
        ap.error("--gospa_c must be > 0 and --gospa_samples >= 1")
    policies = [p for p in args.policies.split(",") if p]
    # build every config first, so an invalid k fails before any run
    cfgs = {k: refined_config(k, args.horizon, args.world, args.shield, args.overrides, args.maps) for k in ks}
    if any(c.declare_p != DECLARE_P for c in cfgs.values()):
        ap.error("declare_p must stay at DECLARE_P: it also sets which mines GOSPA counts as declared")

    parts = [f"{args.world}", "bottom", f"maps-{args.maps}", f"k{'-'.join(map(str, ks))}", f"T{args.horizon}",
             f"shield-{args.shield}", f"s{args.seeds}", f"from{args.seed0}"] + [kv.replace("=", "-") for kv in args.overrides]
    out = args.out or os.path.join("results", "refine", "_".join(parts) + ("_smoke" if args.smoke else ""))
    os.makedirs(out, exist_ok=True)
    seeds = list(range(args.seed0, args.seed0 + args.seeds))

    live = LiveView(args.live, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "build"))
    with open(os.path.join(out, "run.json"), "w", encoding="utf-8") as fh:  # for refine_replay.py
        json.dump(vars(args), fh, indent=1)
    results = Results(out, ks, policies)

    def job(*job_args):
        results.add(run_episode(*job_args))

    # the C++ steps release the GIL, so threads run episodes in parallel
    with ThreadPoolExecutor(max(1, args.threads)) as pool:
        for k in ks:
            for pol in policies:
                t0 = time.time()
                jobs = [pool.submit(job, cfgs[k], k, pol, s, cutoffs, args.gospa_samples, live) for s in seeds]
                for j in jobs:
                    j.result()  # each job has already saved its episode; this only raises its errors
                print(f"k={k} {pol}: {len(seeds)} episodes in {time.time() - t0:.1f} s", flush=True)

    r = results.rows
    lines = summary(r["episodes"], r["gospa"], ks, policies, cfgs, args, cutoffs)
    with open(os.path.join(out, "SUMMARY.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))
    print(f"wrote {out}/: episodes.csv, gospa.csv, actions.csv and SUMMARY.md")


if __name__ == "__main__":
    main()
