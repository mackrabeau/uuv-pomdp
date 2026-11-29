"""Scalable planners vs. the paper's quantized exact value iteration (toy grids).

The legacy solver builds the finite belief-MDP_N on the type lattice Pi_N
(paper Sec. 2.8) and solves it exactly; Theorem 2.3 says J(gamma_N) -> J* as
N grows. This script measures, on the same toy problem,

  * J(gamma_N) for each lattice resolution N   (near-optimality sweep)
  * V_N(pi_0), the finite model's own prediction of its cost
  * J of the scalable planners (greedy, rh, mcts, ...) run on the exact belief
  * optionally Perseus PBVI (--pbvi)

J(gamma) is estimated by simulation with the paper's expected stage cost
c~(pi_t, u_t) (legacy CostModel, exact over observations), truncated at
--horizon (truncation error <= beta^T max|c| / (1-beta), reported). All
policies see the same maps and noise streams, so differences are paired.

Default boundary is open water: on toy grids the clipped sensor pattern
reveals the position, which would turn the SLAM problem into pure mapping.

    python uuvsim/scripts/compare_exact_vi.py                       # n=2, L=2, N in 1..3
    python uuvsim/scripts/compare_exact_vi.py --N 1 2 --episodes 400 --pbvi
    python uuvsim/scripts/compare_exact_vi.py --boundary clip       # paper's original sensor
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import replace

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "reference"))  # legacy Python modules

import uuvsim  # noqa: E402
from uuvsim.stats import mean_ci, paired_diff  # noqa: E402

import solve as legacy  # noqa: E402
from config import POMDPConfig  # noqa: E402


def legacy_config(args, N):
    q_mine = 1.0 / args.L  # uniform prior
    return POMDPConfig(n=args.n, detection_radius=args.r, num_objects=args.L, q_mine=q_mine, q_obj=q_mine,
                       slip_prob=args.slip, epsilon=args.eps, d_min=args.d_min, lambda_exp=args.lambda_exp,
                       lambda_mine=args.lambda_mine, lambda_obj=args.lambda_obj, beta=args.beta,
                       use_rao=args.info == "rao", N_res=N, open_water=args.boundary == "water",
                       vi_tol=args.vi_tol)


def cpp_config(args):
    lc = legacy_config(args, 1)
    cfg = uuvsim.Config(n=args.n, r=args.r, L=args.L, q=list(legacy.make_prior(lc)), slip=args.slip, eps=args.eps,
                        d_min=args.d_min, lambda_exp=args.lambda_exp, lambda_mine=args.lambda_mine,
                        lambda_obj=args.lambda_obj, beta=args.beta, p0=args.p0, boundary=args.boundary,
                        horizon=args.horizon,
                        # the legacy finite model has the paper's eq. 20 only: no strike term,
                        # no initial scan, so planners optimise the same objective as VI
                        strike_mine=0.0, strike_obj=0.0, initial_scan=False, safe_launch=False)
    cfg.info = uuvsim.InfoMeasure.Rao if args.info == "rao" else uuvsim.InfoMeasure.Shannon
    return cfg


def rollout(args, ref, model, cfg, act, e):
    """One episode. `ref` (a legacy solver) provides the exact filter and
    cost; `act(b_legacy, b_cpp) -> action index`. Returns discounted cost."""
    ss = ref.ss
    q = legacy.make_prior(ref.config)
    p0 = ss.all_positions[args.p0]
    b_l = ref.filter.initial_belief(p0, q)
    b_c = uuvsim.Belief(model, "exact", args.p0)
    base = (args.seed * 1_000_003 + e) * 100_003  # deterministic seeds (no Python hash())
    true_map = model.sample_map(base)
    pos = args.p0
    J, disc, mines = 0.0, 1.0, 0
    for t in range(args.horizon):
        a = act(b_l, b_c)
        u = ss.actions[a]
        J += disc * ref.costs.stage_cost(b_l, u)
        disc *= args.beta
        s = 2 * (base + t + 1)  # same noise stream for every policy
        pos = model.sample_next(pos, a, s)
        y = model.sample_observation(true_map, pos, s + 1)
        b_l = ref.filter.F(b_l, y, u)
        b_c.update(a, y)
        i, j = divmod(pos, args.n)
        mines += any(true_map[k // args.n, k % args.n] == 1
                     for k in range(args.n * args.n)
                     if np.hypot(k // args.n - i, k % args.n - j) <= args.d_min)
    return J, mines


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=2)
    ap.add_argument("--L", type=int, default=2)
    ap.add_argument("--r", type=int, default=1)
    ap.add_argument("--slip", type=float, default=0.1)
    ap.add_argument("--eps", type=float, default=0.1)
    ap.add_argument("--d-min", type=float, default=1.0)
    ap.add_argument("--lambda-exp", type=float, default=5.0)
    ap.add_argument("--lambda-mine", type=float, default=3.0)
    ap.add_argument("--lambda-obj", type=float, default=1.0)
    ap.add_argument("--beta", type=float, default=0.9)
    ap.add_argument("--info", default="shannon", choices=["shannon", "rao"])
    ap.add_argument("--boundary", default="water", choices=["water", "clip"])
    ap.add_argument("--p0", type=int, default=0, help="start cell index i*n+j")
    ap.add_argument("--N", type=int, nargs="+", default=[1, 2, 3], help="type-lattice resolutions")
    ap.add_argument("--vi-tol", type=float, default=1e-6)
    ap.add_argument("--pbvi", action="store_true", help="also run legacy Perseus PBVI")
    ap.add_argument("--policies", nargs="+", default=["greedy", "rh", "mcts", "random"])
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--horizon", type=int, default=80)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/exact_vi")
    ap.add_argument("--replot", default=None, help="re-draw the figure from a saved results .json")
    ap.add_argument("--wandb", action="store_true")
    ap.add_argument("--project", default="uuv-pomdp")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    if args.replot:
        with open(args.replot) as fh:
            plot(json.load(fh)["rows"], args, args.replot.replace(".json", ".png"))
        return
    cfg = cpp_config(args)
    model = uuvsim.Model(cfg)
    print(f"toy problem: n={args.n} L={args.L} r={args.r} boundary={args.boundary} |X|={uuvsim.exact_state_count(cfg)}"
          f"  beta={args.beta}  horizon={args.horizon}")

    # ---- finite belief-MDPs (Theorem 2.3) ----
    solvers, predicted, solve_s = {}, {}, {}
    for N in args.N:
        t0 = time.time()
        mdp = legacy.build_and_solve(legacy_config(args, N), verbose=False, checkpoint=False)
        solve_s[f"vi-N{N}"] = time.time() - t0
        solvers[f"vi-N{N}"] = mdp
        predicted[f"vi-N{N}"] = float(legacy.value_at_initial_belief(mdp, mdp.config, mdp.ss.all_positions[args.p0]))
        print(f"  vi-N{N}: |Pi_N|={len(mdp.points)}  covering radius {mdp.lattice.covering_radius():.4f}  "
              f"V_N(pi0)={predicted[f'vi-N{N}']:.3f}  ({solve_s[f'vi-N{N}']:.1f}s)")
    if args.pbvi:
        t0 = time.time()
        solvers["pbvi"] = legacy.build_and_solve(replace(legacy_config(args, args.N[0]), use_pbvi=True),
                                                 verbose=False)
        solve_s["pbvi"] = time.time() - t0
    ref = solvers[f"vi-N{args.N[-1]}"]  # exact filter + cost used for every rollout

    # ---- policies ----
    acts = {}
    for name, mdp in solvers.items():
        acts[name] = (lambda m: lambda b_l, b_c: int(np.flatnonzero(
            (m.ss.actions == np.asarray(m.action_for(b_l))).all(axis=1))[0]))(mdp)
    planners = {k: uuvsim.Planner(cfg, k, seed=args.seed) for k in args.policies}
    for k, pl in planners.items():
        acts[k] = (lambda p: lambda b_l, b_c: p.act(b_c))(pl)

    J = {k: np.zeros(args.episodes) for k in acts}
    mines = {k: np.zeros(args.episodes) for k in acts}
    t0 = time.time()
    for e in range(args.episodes):
        for k, act in acts.items():
            if k in planners:
                planners[k].reset()
            J[k][e], mines[k][e] = rollout(args, ref, model, cfg, act, e)
        if (e + 1) % max(1, args.episodes // 10) == 0:
            print(f"  episodes {e + 1}/{args.episodes}  ({time.time() - t0:.0f}s)")

    # ---- report ----
    best = f"vi-N{args.N[-1]}"
    cmax = max(abs(args.lambda_mine) * 5, abs(args.lambda_exp) * args.n**2 * np.log(args.L) + 1)
    trunc = args.beta**args.horizon * cmax / (1 - args.beta)
    print(f"\nJ(gamma) over {args.episodes} paired episodes (lower is better); truncation error <= {trunc:.3g}")
    print(f"{'policy':<10}{'J':>10}{'±95%':>8}{'V_N(pi0)':>11}{'vs ' + best:>16}{'±95%':>8}  {'mine steps':>10}")
    rows = []
    for k in J:
        m, h = mean_ci(J[k])
        pd = paired_diff(J[k], J[best])
        star = "*" if pd["significant"] and k != best else " "
        pv = f"{predicted[k]:.3f}" if k in predicted else ""
        print(f"{k:<10}{m:>10.3f}{h:>8.3f}{pv:>11}{pd['diff']:>15.3f}{star}{pd['ci']:>8.3f}  {mines[k].mean():>10.2f}")
        rows.append({"policy": k, "J": m, "J_ci": h, "V_N_pi0": predicted.get(k), "diff_vs_best_vi": pd["diff"],
                     "diff_ci": pd["ci"], "significant": pd["significant"], "mine_steps": float(mines[k].mean()),
                     "solve_s": solve_s.get(k)})
    print("* = paired 95% CI on the difference excludes 0")

    tag = f"n{args.n}_L{args.L}_r{args.r}_{args.boundary}"
    with open(os.path.join(args.out, f"exact_vi_{tag}.json"), "w") as fh:
        json.dump({"args": vars(args), "rows": rows, "truncation_bound": trunc}, fh, indent=2)
    np.savez_compressed(os.path.join(args.out, f"exact_vi_{tag}.npz"), **{f"J/{k}": v for k, v in J.items()})
    plot(rows, args, os.path.join(args.out, f"exact_vi_{tag}.png"))

    if args.wandb:
        import wandb

        wb = wandb.init(project=args.project, job_type="exact-vi", config=vars(args))
        wb.log({"results": wandb.Table(columns=list(rows[0].keys()), data=[list(r.values()) for r in rows])})
        wb.finish()


def plot(rows, args, path):
    """Dot + CI per policy; lattice resolutions as an ordinal gray series."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from uuvsim.plots import GRAY_RAMP, _style, color_for, ordinal_colors

    vi = [r["policy"] for r in rows if r["policy"].startswith("vi-")]
    oc = ordinal_colors(vi, GRAY_RAMP)  # neutral ramp: never clashes with planner hues
    fig, ax = plt.subplots(figsize=(max(5, 0.9 * len(rows) + 2), 3.6))
    _style(ax)
    for i, r in enumerate(rows):
        c = oc.get(r["policy"], color_for(r["policy"]))
        ax.errorbar(i, r["J"], yerr=r["J_ci"], fmt="o", color=c, markersize=8, capsize=4, linewidth=2)
        if r["V_N_pi0"] is not None:
            ax.plot(i, r["V_N_pi0"], marker="_", markersize=18, color=c, markeredgewidth=2)
    ax.set_xticks(range(len(rows)), [r["policy"] for r in rows], fontsize=9)
    ax.set_ylabel(r"$J(\gamma)$  (lower is better)", fontsize=9, color="#52514e")
    ax.set_title(f"toy grid n={args.n}, L={args.L}, {args.boundary} boundary — dots: simulated J ± 95% CI, "
                 f"dashes: $V_N(\\pi_0)$", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    print(f"  wrote {path}")


if __name__ == "__main__":
    main()
