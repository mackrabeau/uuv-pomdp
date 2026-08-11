"""Phase 3 — noise sensitivity sweep over (ε, ζ).

Question: does the Phase-2 winner hold up as sensor/motion noise changes?

Modest grid (default 4×3 = 12). For each (ε, ζ) and each policy, log the same
summary stats as Phase 2 (terminal MSEE, CVaR cost, violations). Reuses the
Phase-2 paired trial runner.

Run from repo root:
    python -m tests.noise_sensitivity
    python -m tests.noise_sensitivity --epsilons 0.01 0.05 --slip-probs 0.0 0.01
"""

from __future__ import annotations

import argparse
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np

from tests.common import (
    PHASE2_POLICIES, RESULTS_DIR, WANDB_PROJECT, config_dict,
    make_solver, run_paired_trials, summarize_trials, wandb_init,
)
from config import POMDPConfig
import solve


DEFAULT_EPSILONS = (0.01, 0.05, 0.1, 0.2)
DEFAULT_SLIP = (0.0, 0.01, 0.05)


def run_noise_sweep(
    n: int = 2,
    detection_radius: int = 1,
    num_objects: int = 2,
    N_res: int = 3,
    epsilons=DEFAULT_EPSILONS,
    slip_probs=DEFAULT_SLIP,
    solver_kind: str = "pbvi",
    policies=PHASE2_POLICIES,
    num_episodes: int = 20,
    horizon: int = 20,
    seed: int = 0,
    num_beliefs: int = 200,
    max_iter: int = 80,
    tol: float = 1e-3,
    cache: bool = True,
    project: str = WANDB_PROJECT,
    wandb_mode: str | None = None,
    verbose: bool = True,
):
    run = wandb_init(
        project=project,
        name=f"noise-sensitivity-{solver_kind}-n{n}",
        config={
            "n": n, "detection_radius": detection_radius,
            "num_objects": num_objects, "N_res": N_res,
            "epsilons": list(epsilons), "slip_probs": list(slip_probs),
            "solver": solver_kind, "policies": list(policies),
            "num_episodes": num_episodes, "horizon": horizon,
            "seed": seed, "phase": 3,
        },
        mode=wandb_mode,
    )
    import wandb

    out_dir = os.path.join(RESULTS_DIR, "noise_sensitivity")
    os.makedirs(out_dir, exist_ok=True)

    rows = []
    step = 0
    for eps in epsilons:
        for zeta in slip_probs:
            cfg = POMDPConfig(
                n=n, detection_radius=detection_radius,
                num_objects=num_objects, N_res=N_res,
                epsilon=float(eps), slip_prob=float(zeta),
            )
            if verbose:
                print("\n" + "=" * 60)
                print(f" eps={eps}  zeta={zeta}")
                print("=" * 60)

            solver = make_solver(
                solver_kind, cfg, verbose=verbose, cache=cache,
                ckpt_dir=os.path.join(out_dir, "checkpoints"),
                num_beliefs=num_beliefs, max_iter=max_iter, tol=tol,
                seed=seed,
            )
            trials = run_paired_trials(
                solver, cfg, policies=policies, num_episodes=num_episodes,
                horizon=horizon, seed=seed, verbose=verbose,
            )
            summaries = summarize_trials(trials)

            # Rao–Shannon gap on terminal MSEE_map (negative => Rao better)
            if "rao" in summaries and "shannon" in summaries:
                rao_shannon_gap = (
                    summaries["rao"]["terminal_msee_map_mean"]
                    - summaries["shannon"]["terminal_msee_map_mean"]
                )
            else:
                rao_shannon_gap = float("nan")

            for name, s in summaries.items():
                row = {
                    "epsilon": float(eps),
                    "slip_prob": float(zeta),
                    "policy": name,
                    **s,
                    "rao_shannon_msee_gap": rao_shannon_gap,
                }
                rows.append(row)
                wandb.log({
                    "epsilon": float(eps),
                    "slip_prob": float(zeta),
                    "policy": name,
                    "rao_shannon_msee_gap": rao_shannon_gap,
                    **{f"{name}/{k}": v for k, v in s.items()
                       if isinstance(v, (int, float))},
                    # flat keys for easy UI panels
                    "terminal_msee_map": s["terminal_msee_map_mean"],
                    "cost_mean": s["cost_mean"],
                    "cost_cvar25": s["cost_cvar25"],
                    "violations_mean": s["violations_mean"],
                }, step=step)
                step += 1

            wandb.log({
                "epsilon": float(eps),
                "slip_prob": float(zeta),
                "rao_shannon_msee_gap": rao_shannon_gap,
            })

    table = wandb.Table(columns=list(rows[0].keys()))
    for r in rows:
        table.add_data(*[r[c] for c in rows[0].keys()])
    wandb.log({"noise_sensitivity_table": table})

    solve._write_json(rows, os.path.join(out_dir, "noise_sensitivity.json"))
    solve._write_csv(rows, list(rows[0].keys()),
                     os.path.join(out_dir, "noise_sensitivity.csv"))

    if verbose:
        print("\n=== Phase 3 summary (terminal MSEE_map) ===")
        print(f"  {'eps':>6} {'zeta':>6} {'policy':>8} {'MSEE':>10} "
              f"{'cost':>10} {'cvar':>10} {'viol':>8}")
        for r in rows:
            print(f"  {r['epsilon']:>6.3f} {r['slip_prob']:>6.3f} "
                  f"{r['policy']:>8} {r['terminal_msee_map_mean']:>10.4f} "
                  f"{r['cost_mean']:>10.4f} {r['cost_cvar25']:>10.4f} "
                  f"{r['violations_mean']:>8.3f}")

    run.finish()
    return rows


def main(argv=None):
    p = argparse.ArgumentParser(description="Phase 3: noise sensitivity sweep")
    p.add_argument("--n", type=int, default=2)
    p.add_argument("--detection-radius", type=int, default=1)
    p.add_argument("--num-objects", type=int, default=2)
    p.add_argument("--n-res", type=int, default=3)
    p.add_argument("--epsilons", type=float, nargs="+",
                   default=list(DEFAULT_EPSILONS))
    p.add_argument("--slip-probs", type=float, nargs="+",
                   default=list(DEFAULT_SLIP))
    p.add_argument("--solver", type=str, default="pbvi",
                   choices=["pbvi", "vi", "exact", "exactvi", "perseus"])
    p.add_argument("--policies", type=str, nargs="+", default=list(PHASE2_POLICIES))
    p.add_argument("--episodes", type=int, default=20)
    p.add_argument("--horizon", type=int, default=20)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--num-beliefs", type=int, default=200)
    p.add_argument("--max-iter", type=int, default=80)
    p.add_argument("--tol", type=float, default=1e-3)
    p.add_argument("--no-cache", action="store_true")
    p.add_argument("--project", type=str, default=WANDB_PROJECT)
    p.add_argument("--wandb-mode", type=str, default=None)
    args = p.parse_args(argv)

    run_noise_sweep(
        n=args.n, detection_radius=args.detection_radius,
        num_objects=args.num_objects, N_res=args.n_res,
        epsilons=tuple(args.epsilons), slip_probs=tuple(args.slip_probs),
        solver_kind=args.solver, policies=tuple(args.policies),
        num_episodes=args.episodes, horizon=args.horizon, seed=args.seed,
        num_beliefs=args.num_beliefs, max_iter=args.max_iter, tol=args.tol,
        cache=not args.no_cache, project=args.project,
        wandb_mode=args.wandb_mode,
    )


if __name__ == "__main__":
    main()
