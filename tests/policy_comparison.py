"""Phase 2 — main policy comparison (random / greedy / Shannon / Rao).

Question: does exploration-cost choice move MSEE, safety, and cost?

Fix one representative (ε, ζ) setting and the solver Phase 1 picked (default:
PBVI). Run N paired trials (common RNG seeds across policies). Log per-trial
MSEE_map(t), MSEE_pos(t), safety violations, and cost decomposed into
exploration vs safety components.

Run from repo root:
    python -m tests.policy_comparison
    python -m tests.policy_comparison --solver vi --episodes 50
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
    make_solver, run_paired_trials, summarize_trials, trajectory_means,
    wandb_init,
)
from config import POMDPConfig
import solve


def run_comparison(
    n: int = 2,
    detection_radius: int = 1,
    num_objects: int = 2,
    N_res: int = 3,
    epsilon: float | None = None,
    slip_prob: float | None = None,
    solver_kind: str = "pbvi",
    policies=PHASE2_POLICIES,
    num_episodes: int = 30,
    horizon: int = 20,
    seed: int = 0,
    num_beliefs: int = 250,
    max_iter: int = 100,
    tol: float = 1e-4,
    cache: bool = True,
    project: str = WANDB_PROJECT,
    wandb_mode: str | None = None,
    verbose: bool = True,
):
    kwargs = dict(n=n, detection_radius=detection_radius,
                  num_objects=num_objects, N_res=N_res)
    if epsilon is not None:
        kwargs["epsilon"] = epsilon
    if slip_prob is not None:
        kwargs["slip_prob"] = slip_prob
    cfg = POMDPConfig(**kwargs)

    run = wandb_init(
        project=project,
        name=f"policy-comparison-{solver_kind}-n{n}",
        config={
            **config_dict(cfg),
            "solver": solver_kind,
            "policies": list(policies),
            "num_episodes": num_episodes,
            "horizon": horizon,
            "seed": seed,
            "num_beliefs": num_beliefs,
            "phase": 2,
        },
        mode=wandb_mode,
    )
    import wandb

    out_dir = os.path.join(RESULTS_DIR, "policy_comparison")
    os.makedirs(out_dir, exist_ok=True)

    if verbose:
        print("=" * 60)
        print(f" Phase 2 policy comparison  solver={solver_kind}  "
              f"n={n}  eps={cfg.epsilon}  zeta={cfg.slip_prob}")
        print("=" * 60)

    # Optimal / myopic policies that need a value function still share the
    # same environment model; solve once so `optimal` is available if listed.
    solver = make_solver(
        solver_kind, cfg, verbose=verbose, cache=cache,
        ckpt_dir=os.path.join(out_dir, "checkpoints"),
        num_beliefs=num_beliefs, max_iter=max_iter, tol=tol, seed=seed,
    )

    trials = run_paired_trials(
        solver, cfg, policies=policies, num_episodes=num_episodes,
        horizon=horizon, seed=seed, verbose=verbose,
    )
    summaries = summarize_trials(trials)
    curves = trajectory_means(trials)

    # ---- wandb: scalar summaries ----
    for name, s in summaries.items():
        wandb.log({f"summary/{name}/{k}": v for k, v in s.items()})

    summary_table = wandb.Table(
        columns=["policy"] + list(next(iter(summaries.values())).keys())
    )
    for name, s in summaries.items():
        summary_table.add_data(name, *[s[k] for k in s.keys()])
    wandb.log({"policy_summary": summary_table})

    # ---- wandb: mean trajectories vs t ----
    T = horizon + 1
    for t in range(T):
        payload = {"t": t}
        for name in policies:
            mean_h, se_h = curves[name]["hamming"]
            mean_p, se_p = curves[name]["msee_pos"]
            payload[f"msee_map/{name}"] = float(mean_h[t])
            payload[f"msee_map_se/{name}"] = float(se_h[t])
            payload[f"msee_pos/{name}"] = float(mean_p[t])
            payload[f"msee_pos_se/{name}"] = float(se_p[t])
        wandb.log(payload, step=t)

    # ---- per-episode cost / violation table ----
    ep_table = wandb.Table(columns=[
        "policy", "episode", "discounted_cost", "cost_exp", "cost_safe",
        "mine_exposure", "terminal_msee_map", "terminal_msee_pos",
    ])
    for name, runs in trials.items():
        for e, r in enumerate(runs):
            ep_table.add_data(
                name, e, r["discounted_cost"], r["discounted_cost_exp"],
                r["discounted_cost_safe"], r["mine_exposure"],
                r["metrics"]["hamming"][-1], r["metrics"]["msee_pos"][-1],
            )
    wandb.log({"episodes": ep_table})

    # local JSON dump
    record = {
        "config": config_dict(cfg),
        "solver": solver_kind,
        "summaries": summaries,
        "curves": {
            name: {k: {"mean": mean.tolist(), "se": se.tolist()}
                   for k, (mean, se) in cur.items()}
            for name, cur in curves.items()
        },
    }
    solve._write_json(record, os.path.join(out_dir, "policy_comparison.json"))

    if verbose:
        print("\n=== Phase 2 summary ===")
        print(f"  {'policy':>8} {'cost':>12} {'exp':>10} {'safe':>10} "
              f"{'viol':>8} {'MSEE_map':>10} {'MSEE_pos':>10}")
        for name, s in summaries.items():
            print(f"  {name:>8} {s['cost_mean']:>12.4f} {s['cost_exp_mean']:>10.4f} "
                  f"{s['cost_safe_mean']:>10.4f} {s['violations_mean']:>8.3f} "
                  f"{s['terminal_msee_map_mean']:>10.4f} "
                  f"{s['terminal_msee_pos_mean']:>10.4f}")

    run.finish()
    return trials, summaries


def main(argv=None):
    p = argparse.ArgumentParser(description="Phase 2: policy comparison")
    p.add_argument("--n", type=int, default=2)
    p.add_argument("--detection-radius", type=int, default=1)
    p.add_argument("--num-objects", type=int, default=2)
    p.add_argument("--n-res", type=int, default=3)
    p.add_argument("--epsilon", type=float, default=None)
    p.add_argument("--slip-prob", type=float, default=None)
    p.add_argument("--solver", type=str, default="pbvi",
                   choices=["pbvi", "vi", "exact", "exactvi", "perseus"])
    p.add_argument("--policies", type=str, nargs="+", default=list(PHASE2_POLICIES))
    p.add_argument("--episodes", type=int, default=30)
    p.add_argument("--horizon", type=int, default=20)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--num-beliefs", type=int, default=250)
    p.add_argument("--max-iter", type=int, default=100)
    p.add_argument("--tol", type=float, default=1e-4)
    p.add_argument("--no-cache", action="store_true")
    p.add_argument("--project", type=str, default=WANDB_PROJECT)
    p.add_argument("--wandb-mode", type=str, default=None)
    args = p.parse_args(argv)

    run_comparison(
        n=args.n, detection_radius=args.detection_radius,
        num_objects=args.num_objects, N_res=args.n_res,
        epsilon=args.epsilon, slip_prob=args.slip_prob,
        solver_kind=args.solver, policies=tuple(args.policies),
        num_episodes=args.episodes, horizon=args.horizon, seed=args.seed,
        num_beliefs=args.num_beliefs, max_iter=args.max_iter, tol=args.tol,
        cache=not args.no_cache, project=args.project,
        wandb_mode=args.wandb_mode,
    )


if __name__ == "__main__":
    main()
