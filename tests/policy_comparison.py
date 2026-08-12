""" 2 — Policy comparison (optimal / greedy / random).

Question: how does the solved policy compare to myopic greedy and random
under a fixed exploration cost (config.use_rao) and solver (config.use_pbvi)?

Fix one representative (ε, ζ) setting. Run N paired trials (common RNG seeds
across policies). Log per-trial MSEE_map(t), MSEE_pos(t), safety violations,
and cost decomposed into exploration vs safety components.

Run from repo root:
    python -m tests.policy_comparison
    python -m tests.policy_comparison --use-pbvi --episodes 50
    python -m tests.policy_comparison --use-rao
"""

from __future__ import annotations

import argparse
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from tests.common import (
    POLICIES, RESULTS_DIR, WANDB_PROJECT, config_dict,
    define_trajectory_metrics, log_single_result, run_single, wandb_init,
    write_json,
)
from config import POMDPConfig


def run_comparison(
    n: int = 2,
    detection_radius: int = 1,
    num_objects: int = 2,
    N_res: int = 3,
    epsilon: float | None = None,
    slip_prob: float | None = None,
    use_pbvi: bool = False,
    use_rao: bool = False,
    policies=POLICIES,
    num_episodes: int = 30,
    horizon: int = 20,
    seed: int = 0,
    checkpoint: bool = True,
    project: str = WANDB_PROJECT,
    wandb_mode: str | None = None,
    verbose: bool = True,
):
    kwargs = dict(n=n, detection_radius=detection_radius,
                  num_objects=num_objects, N_res=N_res,
                  use_pbvi=use_pbvi, use_rao=use_rao)
    if epsilon is not None:
        kwargs["epsilon"] = epsilon
    if slip_prob is not None:
        kwargs["slip_prob"] = slip_prob
    cfg = POMDPConfig(**kwargs)

    solver_label = "pbvi" if use_pbvi else "vi"
    exp_label = "rao" if use_rao else "shannon"
    run = wandb_init(
        project=project,
        name=f"policy-comparison-{solver_label}-{exp_label}-n{n}",
        config={
            **config_dict(cfg),
            "policies": list(policies),
            "num_episodes": num_episodes,
            "horizon": horizon,
            "seed": seed,
            "phase": 2,
        },
        mode=wandb_mode,
    )
    define_trajectory_metrics()

    out_dir = os.path.join(RESULTS_DIR, "policy_comparison")
    os.makedirs(out_dir, exist_ok=True)

    if verbose:
        print("=" * 60)
        print(f" Policy comparison  solver={solver_label}  "
              f"exp={exp_label}  n={n}  eps={cfg.epsilon}  zeta={cfg.slip_prob}")
        print("=" * 60)

    result = run_single(
        cfg, policies=policies, num_episodes=num_episodes, horizon=horizon,
        seed=seed, checkpoint=checkpoint, verbose=verbose, out_dir=out_dir,
    )
    log_single_result(
        result, policies=policies, horizon=horizon, out_dir=out_dir,
    )

    record = {
        "config": config_dict(cfg),
        "summaries": result.summaries,
        "curves": {
            name: {k: {"mean": mean.tolist(), "se": se.tolist()}
                   for k, (mean, se) in cur.items()}
            for name, cur in result.curves.items()
        },
    }
    write_json(record, os.path.join(out_dir, "policy_comparison.json"))

    if verbose:
        print("\n=== Policy comparison summary ===")
        print(f"  {'policy':>8} {'cost':>12} {'exp':>10} {'safe':>10} "
              f"{'viol':>8} {'MSEE_map':>10} {'MSEE_pos':>10}")
        for name, s in result.summaries.items():
            print(f"  {name:>8} {s['cost_mean']:>12.4f} {s['cost_exp_mean']:>10.4f} "
                  f"{s['cost_safe_mean']:>10.4f} {s['violations_mean']:>8.3f} "
                  f"{s['terminal_msee_map_mean']:>10.4f} "
                  f"{s['terminal_msee_pos_mean']:>10.4f}")

    run.finish()
    return result.trials, result.summaries


def main(argv=None):
    p = argparse.ArgumentParser(description="Policy comparison")
    p.add_argument("--n", type=int, default=2)
    p.add_argument("--detection-radius", type=int, default=1)
    p.add_argument("--num-objects", type=int, default=2)
    p.add_argument("--n-res", type=int, default=3)
    p.add_argument("--epsilon", type=float, default=None)
    p.add_argument("--slip-prob", type=float, default=None)
    p.add_argument("--use-pbvi", action="store_true", default=True)
    p.add_argument("--use-vi", action="store_true",
                   help="use Exact VI instead of PBVI")
    p.add_argument("--use-rao", action="store_true",
                   help="use Rao exploration cost instead of Shannon")
    p.add_argument("--policies", type=str, nargs="+", default=list(POLICIES))
    p.add_argument("--episodes", type=int, default=30)
    p.add_argument("--horizon", type=int, default=20)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-checkpoint", action="store_true")
    p.add_argument("--project", type=str, default=WANDB_PROJECT)
    p.add_argument("--wandb-mode", type=str, default=None)
    args = p.parse_args(argv)

    run_comparison(
        n=args.n, detection_radius=args.detection_radius,
        num_objects=args.num_objects, N_res=args.n_res,
        epsilon=args.epsilon, slip_prob=args.slip_prob,
        use_pbvi=not args.use_vi, use_rao=args.use_rao,
        policies=tuple(args.policies),
        num_episodes=args.episodes, horizon=args.horizon, seed=args.seed,
        checkpoint=not args.no_checkpoint, project=args.project,
        wandb_mode=args.wandb_mode,
    )


if __name__ == "__main__":
    main()
