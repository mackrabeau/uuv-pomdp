"""Regenerate every figure and table of the track-1 paper in one run.

    python uuvsim/scripts/paper_figures.py                    # all figures but f3 (overnight)
    python uuvsim/scripts/paper_figures.py --only f3 f4       # a subset
    python uuvsim/scripts/paper_figures.py --quick            # smoke test (minutes, tiny)

Output folder (default results/paper/): one PDF + PNG per figure, raw
per-episode data as JSON, and SUMMARY.md with every table (means, 95 % CIs,
paired differences, tail statistics). Every figure uses the same seeds
(common random numbers), so differences are paired and the default
configuration gives the same numbers wherever it appears.

  f1  filter accuracy vs exact (factored, RBPF K)      -> compare_filters.py
  f2  online planners vs quantized exact VI (toy)       -> compare_exact_vi.py
  f3  stall vs slip: coverage / map error / H(pos), rh2, n40, + known position
      (only with --only f3: its true maps are drawn from the prior q)
  f4  safety knee: mission success vs strikes over the shield delta
  f5  mission comparison: dest, rh2, lawnmower, dest known position
  f6  success vs time Pareto: effort weight lambda_move sweep (tuned)
  f7  tails: q95 / CVaR90 of map error and strikes (from f5, no extra runs)
  f8  Shannon vs Rao exploration cost in the mission, incl. tails
  f9  cost ablation: exploration + clearance vs clearance only vs exploration
      only (+ neither), dest

The missions (f4-f9) use the sparse world: 4 mines in the area + 8 objects.
They don't use the inspect action (setup `mission`); "stay" holds position
without slip and takes a normal sonar reading.
Their GOSPA map scores (uuvsim.metrics, evaluation only, no planner uses them)
and actions are saved in raw.json; f5 also has GOSPA tables.

Tail metrics follow Gusija, Alajaji & Yuksel (2026): q95 = 95th percentile,
CVaR90 = mean of the worst 10 % of episodes.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor

import numpy as np

import uuvsim
from uuvsim.plots import PALETTE, _style
from uuvsim.setups import make_config
from uuvsim.stats import mean_ci, paired_diff

from refine_runs import DECLARE_P, LOC_WINDOW, gospa_row  # same GOSPA scores as the refinement runs

HERE = os.path.dirname(os.path.abspath(__file__))
INK, INK2, MUTED = "#1f1f1d", "#52514e", "#9a9994"


# ---------------------------------------------------------------- running

def disc_strikes(log, beta):
    inc = np.diff(log["mine_strikes"])
    return float((beta ** np.arange(len(inc))) @ inc)


SEED0 = 700_000
STAY = 0  # action index (model.cpp: 0 = stay, 1-8 = moves)
GOSPA_C = (2.0, 1.0, 4.0)  # cut-offs in cells, main one first (refine_runs.py defaults)
GOSPA_SAMPLES = 200
GOSPA_SCOPES = ("area", "area_pad", "all")


def paper_seeds(args):
    """One seed block for every figure: the default configuration, which
    appears in f4, f5, f6 and f8, then gives identical rows everywhere."""
    return list(range(SEED0, SEED0 + args.episodes))


def run_scored(cfg, policy, seeds, threads):
    """run_batch plus scoring: (logs, {"gospa": per-episode score rows, "actions": ...}).

    The maps are scored after LOC_WINDOW steps and at the end (an episode that
    ended earlier is scored at its end). This doesn't change the runs. The
    actions allow rescoring without planning (Episode.step_with).
    """
    if not cfg.mission:  # no area, and too many mines and objects to match
        return uuvsim.run_batch(cfg, "rbpf", policy, seeds, threads=threads), {}
    if cfg.declare_p != DECLARE_P:
        raise ValueError("declare_p must be DECLARE_P: it sets which mines GOSPA counts as declared")

    def job(seed):
        ep = uuvsim.Episode(cfg, "rbpf", policy, seed)
        rows = []
        for when, t in ((f"t{LOC_WINDOW}", min(LOC_WINDOW, cfg.horizon)), ("end", cfg.horizon)):
            ep.run_until(t)
            samples = ep.sample_maps(GOSPA_SAMPLES, seed=seed)
            rows += [gospa_row(ep, 1, policy, seed, when, s, samples, GOSPA_C) for s in GOSPA_SCOPES]
        return ep.log(), rows

    with ThreadPoolExecutor(max(1, threads)) as pool:  # the C++ steps release the GIL
        done = list(pool.map(job, seeds))
    logs = [log for log, _ in done]
    actions = [" ".join(str(int(a)) for a in log["action"][1:]) for log in logs]
    return logs, {"gospa": [rows for _, rows in done], "actions": actions}


def gospa_values(r, when, scope, key):
    """One GOSPA value per episode, in seed order."""
    return [row[key] for rows in r["gospa"] for row in rows if (row["when"], row["scope"]) == (when, scope)]


def gospa_table(md, res, ref):
    """GOSPA of every variant in res, and paired differences against the variant `ref`."""
    c0, early = f"c{GOSPA_C[0]:g}", f"t{LOC_WINDOW}"

    def diff(name, when, scope, key):
        if name == ref:
            return "—"
        p = paired_diff(gospa_values(res[name], when, scope, key), gospa_values(res[ref], when, scope, key))
        return f"{p['diff']:+.2f} ± {p['ci']:.2f}{' *' if p['significant'] else ''}"

    md.append(f"GOSPA map error (lower is better; evaluation only). p = 1, alpha = 2, c = {GOSPA_C[0]:g} cells: "
              "location error of matched items + c/2 x (missed + false). Map = mines + objects, mean over "
              f"{GOSPA_SAMPLES} maps drawn from the belief. Declared = mines with P >= {DECLARE_P:g}. "
              f"Scope: area = clearance area, area_pad = area + {GOSPA_C[0]:g} cells on every side, all = whole "
              f"map. {early} = after {LOC_WINDOW} steps (or the end, if earlier); the end is at different times "
              "for different runs. Main score: map, area, end. A low score doesn't mean the clearance was correct: "
              f"a contact one cell off costs 1, a miss alone c/2 = {GOSPA_C[0] / 2:g}, and a miss plus a false item "
              f"c = {GOSPA_C[0]:g}. Mean ± 95 % CI; Δ = paired vs {ref}; * = CI "
              "excludes 0, not corrected for multiple comparisons.\n")
    md.append(f"| variant | scope | map, end | Δ | map, {early} | Δ | declared, end | Δ | location | missed "
              "| false |\n|" + "---|" * 11)
    for scope in GOSPA_SCOPES:
        for name, r in res.items():
            cells = [name, scope]
            for when, key in (("end", f"map_{c0}"), (early, f"map_{c0}"), ("end", f"decl_{c0}_total")):
                cells += [ci_str(gospa_values(r, when, scope, key), 2), diff(name, when, scope, key)]
            cells += [ci_str(gospa_values(r, "end", scope, f"decl_{c0}_{part}"), 2)
                      for part in ("loc", "missed", "false")]
            md.append("| " + " | ".join(cells) + " |")
    md.append("\nSame paired differences (map, area, end) with each cut-off, to check that c doesn't change the "
              "conclusion:\n")
    md.append("| variant | " + " | ".join(f"c = {c:g}" for c in GOSPA_C) + " |\n|" + "---|" * (1 + len(GOSPA_C)))
    for name in res:
        if name != ref:
            md.append(f"| {name} | " + " | ".join(diff(name, "end", "area", f"map_c{c:g}") for c in GOSPA_C)
                      + " |")
    md.append("")


CFG_SET: list[str] = []  # --cfg KEY=VALUE: Config overrides for every run (applied last)


def summary_header(md):
    if CFG_SET:
        md.append("Config overrides for every run (--cfg): " + ", ".join(f"`{kv}`" for kv in CFG_SET) + "\n")


def run_variants(setup, variants, n, horizon, seeds, threads, common=None):
    """variants: [(name, policy, overrides)] -> {name: per-episode metrics}."""
    out = {}
    for name, policy, over in variants:
        cfg = make_config(setup, CFG_SET, n=n, horizon=horizon, **{**(common or {}), **over})
        t0 = time.time()
        logs, scores = run_scored(cfg, policy, seeds, threads)
        r = {
            **scores,
            "success": [float(l["complete"][-1]) for l in logs],
            "t_end": [float(len(l["t"]) - 1) for l in logs],
            "hamming": [float(l["hamming"][-1]) for l in logs],
            "hamming0": [float(l["hamming"][0]) for l in logs],
            "strikes": [float(l["mine_strikes"][-1]) for l in logs],
            "disc_strikes": [disc_strikes(l, cfg.beta) for l in logs],
            "distinct": [float(len(set(l["true_pos"].astype(int).tolist()))) for l in logs],
            "still": [float(np.mean(np.diff(l["true_pos"]) == 0)) for l in logs],
            # effort / speed: cells actually moved (incl. slips), commanded moves, stays,
            # and the first step with P_clear >= target (nan if never)
            "distance": [float(np.sum(np.diff(l["true_pos"]) != 0)) for l in logs],
            "moves_cmd": [float(np.sum(l["action"][1:] != STAY)) for l in logs],
            "stays": [float(np.sum(l["action"][1:] == STAY)) for l in logs],
            "t_clear": [first_step(l["cleared"]) for l in logs],
            "H_pos": [max(0.0, float(np.mean(l["H_pos"]))) for l in logs],  # rounding: -1e-17 -> 0
            "clearance": [float(l["clearance"][-1]) for l in logs],
            "mines_found": [float(l["mines_found"][-1]) for l in logs],
            "mines_total": [float(l["mines_total"][-1]) for l in logs],
            "area_mines_found": [float(l["area_mines_found"][-1]) for l in logs],
            "area_mines_total": [float(l["area_mines_total"][-1]) for l in logs],
            "plan_ms": float(np.mean([l["plan_ms"][1:].mean() for l in logs])),
            "wall_s": time.time() - t0,
        }
        out[name] = r
        print(f"    {name:<22} done in {r['wall_s']:.0f}s", flush=True)
    return out


def first_step(flag):
    idx = np.flatnonzero(np.asarray(flag) > 0)
    return float(idx[0]) if len(idx) else float("nan")


def ci_sub(vals, d=0):
    """mean ± 95 % CI over the finite entries, with their count; '—' if none"""
    v = np.asarray([x for x in vals if x == x], float)
    if len(v) == 0:
        return "—"
    if len(v) == 1:
        return f"{v[0]:.{d}f} (n=1)"
    m, h = mean_ci(v)
    return f"{m:.{d}f} ± {h:.{d}f} (n={len(v)})"


def effort_table(md, res):
    """effort and speed per mission for every variant in res (mean ± 95 % CI);
    times are over the missions that got there, so they are not paired"""
    md.append("Effort and speed (per mission; strike-free = completed with 0 mine strikes; stays include any "
              "waiting until T in failed missions):\n")
    md.append("| variant | strike-free success | distance travelled | moves commanded | stays | "
              "steps to clearance | steps to complete |\n|---|---|---|---|---|---|---|")
    for name, r in res.items():
        clean = np.asarray(r["success"]) * (np.asarray(r["strikes"]) == 0)
        t_done = [t if s else float("nan") for t, s in zip(r["t_end"], r["success"])]
        md.append(f"| {name} | {ci_str(clean, 0, 100)} % | {ci_str(r['distance'], 0)} | "
                  f"{ci_str(r['moves_cmd'], 0)} | {ci_str(r['stays'], 0)} | {ci_sub(r['t_clear'])} | "
                  f"{ci_sub(t_done)} |")
    md.append("")


def q95(x):
    return float(np.quantile(np.asarray(x, float), 0.95))


def cvar(x, a=0.90):
    x = np.sort(np.asarray(x, float))
    k = max(1, int(np.ceil((1 - a) * len(x))))
    return float(x[-k:].mean())


def t_complete(r):
    t = [te for te, s in zip(r["t_end"], r["success"]) if s]
    return float(np.median(t)) if t else float("nan")


def fmt(x, d=1):
    return "—" if x != x else f"{x:.{d}f}"


def ci_str(vals, d=1, scale=1.0):
    m, h = mean_ci(np.asarray(vals, float) * scale)
    return f"{m:.{d}f} ± {h:.{d}f}"


# ---------------------------------------------------------------- plotting

def new_fig(ncols=1, w=3.6, h=2.8):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, ncols, figsize=(w * ncols, h), squeeze=False)
    for ax in axes[0]:
        _style(ax)
    return fig, axes[0]


def save(fig, out, name, layout=True):
    if layout:
        fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"), dpi=200)
    import matplotlib.pyplot as plt

    plt.close(fig)


def errbar(ax, x, vals, color, label=None, marker="o", scale=1.0, lo=0.0, hi=None):
    """Mean with a 95 % CI bar, clipped to the metric's range [lo, hi]."""
    m, h = mean_ci(np.asarray(vals, float) * scale)
    # min/max with m: a mean that rounds just outside the range (e.g. an
    # entropy of -1e-17) must not give a negative bar length
    low = min(m, max(lo, m - h)) if lo is not None else m - h
    high = max(m, min(hi, m + h)) if hi is not None else m + h
    ax.errorbar([x], [m], yerr=[[m - low], [high - m]], fmt=marker, ms=6, color=color, ecolor=color, elinewidth=1.5, capsize=3,
                label=label, zorder=3)
    return m


# ---------------------------------------------------------------- figures

def f1(args, out, md):
    d = os.path.join(out, "f1_filters")
    cmd = [sys.executable, os.path.join(HERE, "compare_filters.py"), "--out", d,
           "--episodes", str(4 if args.quick else 50), "--steps", str(10 if args.quick else 40)]
    print("  " + " ".join(cmd[1:]), flush=True)
    subprocess.run(cmd, check=True)
    md.append("## f1. Filter accuracy vs exact\n\nSee `f1_filters/` (figure + JSON from compare_filters.py).\n")


def f2(args, out, md):
    d = os.path.join(out, "f2_exact_vi")
    cmd = [sys.executable, os.path.join(HERE, "compare_exact_vi.py"), "--out", d,
           "--episodes", str(20 if args.quick else 400)]
    if args.quick:
        cmd += ["--N", "1", "--horizon", "20"]
    print("  " + " ".join(cmd[1:]), flush=True)
    subprocess.run(cmd, check=True, cwd=os.path.dirname(os.path.dirname(HERE)))  # repo root
    md.append("## f2. Online planners vs quantized exact VI (toy grid)\n\nSee `f2_exact_vi/` "
              "(figure + JSON from compare_exact_vi.py).\n")


def f3(args, out, md):
    n, T = (12, 60) if args.quick else (40, 400)
    seeds = paper_seeds(args)
    slips = [0.0, 0.02, 0.05, 0.1]
    variants = [(f"slip {z:g}", "rh", {"slip": z}) for z in slips]
    variants.append(("known position (slip 0.1)", "rh", {"known_position": True}))
    res = run_variants("sparse", variants, n, T, seeds, args.threads)
    fig, ax = new_fig(3, w=3.0)
    titles = ["distinct cells visited", "final map error", r"mean $H(\pi^{pos})$"]
    keys = ["distinct", "hamming", "H_pos"]
    for a, key, title in zip(ax, keys, titles):
        for i, z in enumerate(slips):
            errbar(a, z, res[f"slip {z:g}"][key], PALETTE[0], label="unknown position" if i == 0 else None)
        xs = [z for z in slips]
        a.plot(xs, [np.mean(res[f"slip {z:g}"][key]) for z in slips], color=PALETTE[0], lw=1.5, zorder=2)
        errbar(a, 0.1, res["known position (slip 0.1)"][key], PALETTE[1], marker="s",
               label="known position")
        a.set_xlabel(r"slip probability $\zeta$", fontsize=9, color=INK2)
        a.set_title(title, fontsize=9, color=INK)
    ax[0].legend(frameon=False, fontsize=8)
    save(fig, out, "f3_stall_vs_slip")
    md.append(f"## f3. Stall vs slip (rh2, sparse, n={n}, T={T}, {len(seeds)} paired seeds)\n")
    md.append("| setting | distinct cells | map error | mean H(pos) | still |\n|---|---|---|---|---|")
    for name, r in res.items():
        md.append(f"| {name} | {ci_str(r['distinct'], 0)} | {ci_str(r['hamming'])} | {ci_str(r['H_pos'], 2)} "
                  f"| {100 * np.mean(r['still']):.0f} % |")
    md.append(f"\nInitial map error {np.mean(res['slip 0']['hamming0']):.1f}.\n")
    return res


def f4(args, out, md):
    T = 150 if args.quick else 600
    seeds = paper_seeds(args)
    deltas = [0.0, 0.005, 0.01, 0.015, 0.02, 0.03, 0.05]
    variants = [(f"delta {d:g}", "dest", {"shield_delta": d}) for d in deltas]
    res = run_variants("mission", variants, 20, T, seeds, args.threads)
    fig, ax = new_fig(2, w=3.4)
    knee = 0.1 / 8
    xs = [d for d in deltas if d > 0]
    for a, key, label, scale in ((ax[0], "success", "mission success (%)", 100), (ax[1], "strikes",
                                                                               "mine strikes per mission", 1)):
        ms = [np.mean(res[f"delta {d:g}"][key]) * scale for d in xs]
        a.plot(xs, ms, color=PALETTE[0], lw=1.5, zorder=2)
        for d in xs:
            errbar(a, d, res[f"delta {d:g}"][key], PALETTE[0], scale=scale, hi=100 if key == "success" else None)
        a.axhline(np.mean(res["delta 0"][key]) * scale, color=MUTED, lw=1, ls="--", label="no shield")
        a.axvline(knee, color=PALETTE[1], lw=1, ls=":", label=r"$\zeta/8$")
        a.set_xlabel(r"shield $\delta$", fontsize=9, color=INK2)
        a.set_title(label, fontsize=9, color=INK)
    ax[0].legend(frameon=False, fontsize=8)
    save(fig, out, "f4_safety_knee")
    md.append(f"## f4. Safety knee (dest, mission, n=20, T={T}, {len(seeds)} paired seeds)\n")
    md.append("| shield δ | success | strikes / mission | P(no strike) | median t complete | still | "
              "Δ success vs δ=0.02 (paired) |\n|---|---|---|---|---|---|---|")
    ref = res["delta 0.02"]
    for d in deltas:
        r = res[f"delta {d:g}"]
        p = paired_diff(r["success"], ref["success"])
        md.append(f"| {d:g} | {ci_str(r['success'], 0, 100)} % | {ci_str(r['strikes'], 2)} | "
                  f"{np.mean(np.asarray(r['strikes']) == 0):.2f} | {fmt(t_complete(r), 0)} | "
                  f"{100 * np.mean(r['still']):.0f} % | {100 * p['diff']:+.1f} ± {100 * p['ci']:.1f} pp"
                  f"{' *' if p['significant'] and d != 0.02 else ''} |")
    md.append(f"\nζ/8 = {knee:.4f}. * = paired 95 % CI excludes 0.\n")
    effort_table(md, res)
    return res


F5_VARIANTS = [("dest", "dest", {}),
               ("rh2", "rh", {}),
               ("lawnmower + return", "lawnmower", {}),
               ("dest, known position", "dest", {"known_position": True})]
WORLDS = [("sparse world (4 mines + 8 MLOs)", {"world_mines": 4, "world_objects": 8})]


def f5(args, out, md):
    T = 150 if args.quick else 600
    seeds = paper_seeds(args)
    allres = {}
    md.append(f"## f5. Mission comparison (mission, n=20, T={T}, {len(seeds)} paired seeds)\n")
    fig, ax = new_fig(3, w=3.2, h=3.0)
    for wi, (world, wover) in enumerate(WORLDS):
        print(f"  world: {world}", flush=True)
        res = run_variants("mission", F5_VARIANTS, 20, T, seeds, args.threads, common=wover)
        allres[world] = res
        ref = res["dest"]
        md.append(f"### {world}\n")
        md.append("| planner | success | median t complete | strikes / mission | final map error | "
                  "mines found in A | Δ success vs dest | Δ strikes |\n|---|---|---|---|---|---|---|---|")
        for name, _, _ in F5_VARIANTS:
            r = res[name]
            p = paired_diff(r["success"], ref["success"])
            q = paired_diff(r["strikes"], ref["strikes"])
            same = name == "dest"
            md.append(f"| {name} | {ci_str(r['success'], 0, 100)} % | {fmt(t_complete(r), 0)} | "
                      f"{ci_str(r['strikes'], 2)} | {ci_str(r['hamming'])} | "
                      f"{sum(r['area_mines_found']):.0f}/{sum(r['area_mines_total']):.0f} | "
                      + ("—" if same else f"{100 * p['diff']:+.1f} ± {100 * p['ci']:.1f} pp{' *' if p['significant'] else ''}")
                      + " | " + ("—" if same else f"{q['diff']:+.2f} ± {q['ci']:.2f}{' *' if q['significant'] else ''}")
                      + " |")
        md.append("")
        effort_table(md, res)
        gospa_table(md, res, "dest")
        x = np.arange(len(F5_VARIANTS)) + (wi - (len(WORLDS) - 1) / 2) * 0.3
        for a, key, scale in ((ax[0], "success", 100), (ax[1], "strikes", 1), (ax[2], "hamming", 1)):
            for xi, (name, _, _) in zip(x, F5_VARIANTS):
                errbar(a, xi, res[name][key], PALETTE[wi], marker="o" if wi == 0 else "s", scale=scale,
                       hi=100 if key == "success" else None,
                       label=world if (key == "success" and name == F5_VARIANTS[0][0]) else None)
    labels = ["dest", "rh2", "lawn+ret", "dest\nknown pos"]
    for a, t in zip(ax, ["mission success (%)", "mine strikes per mission", "final map error"]):
        a.set_xticks(range(len(labels)), labels, fontsize=7, rotation=30)
        a.set_title(t, fontsize=9, color=INK)
    fig.legend(*ax[0].get_legend_handles_labels(), frameon=False, fontsize=8, loc="upper center", ncol=2)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    save(fig, out, "f5_missions", layout=False)
    md.append("Mines found in A: true mines in the clearance area with P(mine) >= 0.5 at the end, summed over "
              "episodes. * = paired 95 % CI excludes 0.\n")
    return allres


def f6(args, out, md):
    T = 150 if args.quick else 600
    seeds = paper_seeds(args)
    moves = [0.0, 0.5, 1.0, 2.0, 4.0]
    variants = [(f"lambda_move {v:g}", "dest", {"lambda_move": v}) for v in moves]
    res = run_variants("mission", variants, 20, T, seeds, args.threads)
    fig, ax = new_fig(1, w=3.8, h=3.0)
    pts = []
    for i, v in enumerate(moves):
        r = res[f"lambda_move {v:g}"]
        x, y = t_complete(r), 100 * np.mean(r["success"])
        pts.append((x, y))
        ax[0].scatter([x], [y], s=40, color=PALETTE[0], zorder=3)
        ax[0].annotate(rf"$\lambda_{{move}}={v:g}$", (x, y), textcoords="offset points", xytext=(5, 4),
                       fontsize=7, color=INK2)
    ax[0].plot([p[0] for p in pts], [p[1] for p in pts], color=PALETTE[0], lw=1, alpha=0.6, zorder=2)
    ax[0].set_xlabel("median steps to complete (successful missions)", fontsize=9, color=INK2)
    ax[0].set_ylabel("mission success (%)", fontsize=9, color=INK2)
    save(fig, out, "f6_pareto_effort")
    md.append(f"## f6. Success vs time: effort weight sweep (dest, mission, tuned defaults, "
              f"{len(seeds)} paired seeds)\n")
    md.append("| λ_move | success | median t complete | strikes / mission |\n|---|---|---|---|")
    for v in moves:
        r = res[f"lambda_move {v:g}"]
        md.append(f"| {v:g} | {ci_str(r['success'], 0, 100)} % | {fmt(t_complete(r), 0)} | {ci_str(r['strikes'], 2)} |")
    md.append("")
    effort_table(md, res)
    return res


def f7(args, out, md, f5res):
    md.append("## f7. Tails (from f5): q95 and CVaR90 per planner\n")
    md.append("| world | planner | map error mean / q95 / CVaR90 | strikes mean / q95 / CVaR90 |\n|---|---|---|---|")
    for world, res in f5res.items():
        for name, r in res.items():
            md.append(f"| {world} | {name} | {np.mean(r['hamming']):.1f} / {q95(r['hamming']):.1f} / "
                      f"{cvar(r['hamming']):.1f} | {np.mean(r['strikes']):.2f} / {q95(r['strikes']):.0f} / "
                      f"{cvar(r['strikes']):.2f} |")
    md.append("")


def f8(args, out, md):
    T = 150 if args.quick else 600
    seeds = paper_seeds(args)
    variants = [("Shannon", "dest", {"info": uuvsim.InfoMeasure.Shannon}),
                ("Rao (W~1, Hamming metric)", "dest", {"info": uuvsim.InfoMeasure.Rao})]
    res = run_variants("mission", variants, 20, T, seeds, args.threads)
    ref, rao = res["Shannon"], res["Rao (W~1, Hamming metric)"]
    fig, ax = new_fig(1, w=3.6, h=2.8)
    bins = np.linspace(0, max(max(ref["hamming"]), max(rao["hamming"])) + 1, 20)
    ax[0].hist(ref["hamming"], bins=bins, color=PALETTE[0], alpha=0.55, label="Shannon")
    ax[0].hist(rao["hamming"], bins=bins, color=PALETTE[1], alpha=0.55, label="Rao")
    ax[0].set_xlabel("final map error", fontsize=9, color=INK2)
    ax[0].set_ylabel("episodes", fontsize=9, color=INK2)
    ax[0].legend(frameon=False, fontsize=8)
    save(fig, out, "f8_shannon_vs_rao")
    p = paired_diff(rao["hamming"], ref["hamming"])
    s = paired_diff(rao["success"], ref["success"])
    md.append(f"## f8. Shannon vs Rao exploration cost (dest, mission, {len(seeds)} paired seeds)\n")
    md.append("| cost | success | map error mean / q95 / CVaR90 | strikes / mission |\n|---|---|---|---|")
    for name, r in res.items():
        md.append(f"| {name} | {ci_str(r['success'], 0, 100)} % | {np.mean(r['hamming']):.1f} / "
                  f"{q95(r['hamming']):.1f} / {cvar(r['hamming']):.1f} | {ci_str(r['strikes'], 2)} |")
    md.append(f"\nPaired Rao − Shannon: map error {p['diff']:+.1f} ± {p['ci']:.1f}"
              f"{' *' if p['significant'] else ''}; success {100 * s['diff']:+.1f} ± {100 * s['ci']:.1f} pp"
              f"{' *' if s['significant'] else ''}. λ_exp is the same for both, so the scales differ "
              "(Rao ≤ Shannon per cell); a fair comparison would tune λ_exp per cost as Gusija et al. do.\n")
    effort_table(md, res)
    return res


F9_VARIANTS = [("exploration + clearance", "dest", {}),
               ("clearance only (λ_exp 0)", "dest", {"lambda_exp": 0.0}),
               ("exploration only (λ_clear 0)", "dest", {"lambda_clear": 0.0}),
               ("neither (λ_exp 0, λ_clear 0)", "dest", {"lambda_exp": 0.0, "lambda_clear": 0.0})]


def f9(args, out, md):
    """Cost ablation: Phi = lambda_exp I - lambda_clear log P_clear with each
    term switched off. Safety, effort and the mission reward stay on in every
    arm; mission success (P_clear >= 0.95, then home) does not depend on the
    weights, so only the planner's incentives change."""
    T = 150 if args.quick else 600
    seeds = paper_seeds(args)
    allres = {}
    md.append(f"## f9. Cost ablation: exploration vs clearance term ({args.f9_policy}, mission, n=20, T={T}, "
              f"{len(seeds)} paired seeds)\n")
    fig, ax = new_fig(3, w=3.2, h=3.0)
    for wi, (world, wover) in enumerate(WORLDS):
        print(f"  world: {world}", flush=True)
        variants = [(name, args.f9_policy, over) for name, _, over in F9_VARIANTS]
        res = run_variants("mission", variants, 20, T, seeds, args.threads, common=wover)
        allres[world] = res
        ref = res[F9_VARIANTS[0][0]]
        md.append(f"### {world}\n")
        md.append("| cost | success | median t complete | strikes / mission | final map error | "
                  "mines found in A | Δ success vs both | Δ map error vs both |\n|---|---|---|---|---|---|---|---|")
        for name, _, _ in F9_VARIANTS:
            r = res[name]
            p = paired_diff(r["success"], ref["success"])
            q = paired_diff(r["hamming"], ref["hamming"])
            same = name == F9_VARIANTS[0][0]
            md.append(f"| {name} | {ci_str(r['success'], 0, 100)} % | {fmt(t_complete(r), 0)} | "
                      f"{ci_str(r['strikes'], 2)} | {ci_str(r['hamming'])} | "
                      f"{sum(r['area_mines_found']):.0f}/{sum(r['area_mines_total']):.0f} | "
                      + ("—" if same else f"{100 * p['diff']:+.1f} ± {100 * p['ci']:.1f} pp{' *' if p['significant'] else ''}")
                      + " | " + ("—" if same else f"{q['diff']:+.1f} ± {q['ci']:.1f}{' *' if q['significant'] else ''}")
                      + " |")
        md.append("")
        effort_table(md, res)
        x = np.arange(len(F9_VARIANTS)) + (wi - (len(WORLDS) - 1) / 2) * 0.3
        for a, key, scale in ((ax[0], "success", 100), (ax[1], "strikes", 1), (ax[2], "hamming", 1)):
            for xi, (name, _, _) in zip(x, F9_VARIANTS):
                errbar(a, xi, res[name][key], PALETTE[wi], marker="o" if wi == 0 else "s", scale=scale,
                       hi=100 if key == "success" else None,
                       label=world if (key == "success" and name == F9_VARIANTS[0][0]) else None)
    labels = ["both", "clear only", "explore only", "neither"]
    for a, t in zip(ax, ["mission success (%)", "mine strikes per mission", "final map error"]):
        a.set_xticks(range(len(labels)), labels, fontsize=7, rotation=30)
        a.set_title(t, fontsize=9, color=INK)
    fig.legend(*ax[0].get_legend_handles_labels(), frameon=False, fontsize=8, loc="upper center", ncol=2)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    save(fig, out, "f9_cost_ablation", layout=False)
    md.append("Every arm keeps c_safe, λ_move and the mission reward R; 'neither' is the control with no belief "
              "shaping. * = paired 95 % CI excludes 0.\n")
    return allres


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="+", default=["f1", "f2", "f4", "f5", "f6", "f7", "f8", "f9"],
                    help="figures to make (default: all but f3, whose maps are drawn from the prior q)")
    ap.add_argument("--episodes", type=int, default=None, help="paired seeds per variant (default 64; quick 4)")
    ap.add_argument("--quick", action="store_true", help="tiny smoke test")
    ap.add_argument("--threads", type=int, default=os.cpu_count())
    ap.add_argument("--out", default="results/paper")
    ap.add_argument("--f9-policy", default="dest", help="planner for the f9 cost ablation (dest, rh, mcts)")
    ap.add_argument("--cfg", action="append", default=[], metavar="KEY=VALUE",
                    help="Config override for every mission run (f4-f9), e.g. --cfg seabed=true --cfg depth_obs=true")
    args = ap.parse_args()
    CFG_SET[:] = args.cfg
    args.episodes = args.episodes or (4 if args.quick else 64)
    args.out = os.path.abspath(args.out)  # f2 runs from the repo root
    os.makedirs(args.out, exist_ok=True)
    md = ["# Paper figures and tables (track 1)\n",
          f"Generated {time.strftime('%Y-%m-%d %H:%M')} — {args.episodes} paired seeds per variant"
          + (" — QUICK SMOKE TEST, not for the paper" if args.quick else "") + ".\n"]
    summary_header(md)
    raw = {}
    t0 = time.time()
    order = ["f1", "f2", "f3", "f4", "f5", "f6", "f7", "f8", "f9"]
    for f in order:
        if f not in args.only:
            continue
        print(f"[{f}] ({(time.time() - t0) / 60:.1f} min elapsed)", flush=True)
        if f == "f7":
            if "f5" not in raw:
                print("  f7 needs f5 in the same run; skipped")
                continue
            f7(args, args.out, md, raw["f5"])
            continue
        try:
            res = globals()[f](args, args.out, md)
        except Exception:  # keep going: one broken figure must not cost the night
            traceback.print_exc()
            md.append(f"## {f}: FAILED (see console), rerun with --only {f}\n")
            continue
        if res is not None:
            raw[f] = res
        with open(os.path.join(args.out, "raw.json"), "w") as fh:
            json.dump(raw, fh)
        with open(os.path.join(args.out, "SUMMARY.md"), "w", encoding="utf-8") as fh:
            fh.write("\n".join(md))
    print(f"done in {(time.time() - t0) / 60:.1f} min -> {args.out}/SUMMARY.md")


if __name__ == "__main__":
    main()
