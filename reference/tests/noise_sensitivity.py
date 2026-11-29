""" 3 — Noise sensitivity sweep over (ε, ζ, β).

Question: does the Phase-2 ranking of optimal / greedy / random hold up as
sensor/motion noise and discount change?

For each (ε, ζ, β) and each policy, log the same
summary stats as Phase 2 (terminal MSEE, CVaR cost, violations).

Run from repo root:
    python -m tests.noise_sensitivity
    python -m tests.noise_sensitivity --epsilons 0.01 0.05 --slip-probs 0.0 0.01
    python -m tests.noise_sensitivity --betas 0.99 0.95 0.90
    python -m tests.noise_sensitivity --use-vi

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
    flatten_summaries, log_noise_cell, run_single, wandb_init,
    write_csv, write_json,
)
from config import POMDPConfig


DEFAULT_EPSILONS = (0.01, 0.05, 0.1, 0.2)
DEFAULT_SLIPS = (0.0, 0.01, 0.05)
DEFAULT_BETAS = (0.99, 0.95, 0.90)


def run_noise_sweep(
    n: int = 2,
    detection_radius: int = 1,
    num_objects: int = 2,
    N_res: int = 5,
    epsilons=DEFAULT_EPSILONS,
    slip_probs=DEFAULT_SLIPS,
    betas=DEFAULT_BETAS,
    use_pbvi: bool = True,
    use_rao: bool = False,
    policies=POLICIES,
    num_episodes: int = 20,
    horizon: int = 20,
    seed: int = 0,
    checkpoint: bool = True,
    project: str = WANDB_PROJECT,
    wandb_mode: str | None = None,
    verbose: bool = True,
):
    solver_label = "pbvi" if use_pbvi else "vi"
    exp_label = "rao" if use_rao else "shannon"
    base_cfg = POMDPConfig(
        n=n, detection_radius=detection_radius,
        num_objects=num_objects, N_res=N_res,
        use_pbvi=use_pbvi, use_rao=use_rao,
    )
    run = wandb_init(
        project=project,
        name=f"noise-sensitivity-{solver_label}-{exp_label}-n{n}",
        config={
            **config_dict(base_cfg),
            "epsilons": list(epsilons),
            "slip_probs": list(slip_probs),
            "betas": list(betas),
            "policies": list(policies),
            "num_episodes": num_episodes,
            "horizon": horizon,
            "seed": seed,
            "phase": 3,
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
            for beta in betas:
                cfg = POMDPConfig(
                    n=n, detection_radius=detection_radius,
                    num_objects=num_objects, N_res=N_res,
                    epsilon=float(eps), slip_prob=float(zeta),
                    beta=float(beta),
                    use_pbvi=use_pbvi, use_rao=use_rao,
                )
                if verbose:
                    print("\n" + "=" * 60)
                    print(f" eps={eps}  zeta={zeta}  beta={beta}")
                    print("=" * 60)

                result = run_single(
                    cfg, policies=policies, num_episodes=num_episodes,
                    horizon=horizon, seed=seed, checkpoint=checkpoint,
                    verbose=verbose,
                )
                rows.extend(flatten_summaries(
                    result.summaries,
                    epsilon=float(eps), slip_prob=float(zeta),
                    beta=float(beta),
                ))
                step = log_noise_cell(
                    result, epsilon=float(eps), slip_prob=float(zeta),
                    beta=float(beta), step=step,
                )

    table = wandb.Table(columns=list(rows[0].keys()))
    for r in rows:
        table.add_data(*[r[c] for c in rows[0].keys()])
    wandb.log({"noise_sensitivity_table": table})

    write_json(rows, os.path.join(out_dir, "noise_sensitivity.json"))
    write_csv(rows, list(rows[0].keys()),
              os.path.join(out_dir, "noise_sensitivity.csv"))

    if verbose:
        print("\n=== Noise sensitivity summary (terminal MSEE_map) ===")
        print(f"  {'eps':>6} {'zeta':>6} {'beta':>6} {'policy':>8} {'MSEE':>10} "
              f"{'cost':>10} {'cvar':>10} {'viol':>8}")
        for r in rows:
            print(f"  {r['epsilon']:>6.3f} {r['slip_prob']:>6.3f} "
                  f"{r['beta']:>6.3f} {r['policy']:>8} "
                  f"{r['terminal_msee_map_mean']:>10.4f} "
                  f"{r['cost_mean']:>10.4f} {r['cost_cvar25']:>10.4f} "
                  f"{r['violations_mean']:>8.3f}")

    run.finish()
    return rows


def main(argv=None):
    p = argparse.ArgumentParser(description="Noise sensitivity sweep")
    p.add_argument("--n", type=int, default=2)
    p.add_argument("--detection-radius", type=int, default=1)
    p.add_argument("--num-objects", type=int, default=2)
    p.add_argument("--n-res", type=int, default=3)
    p.add_argument("--epsilons", type=float, nargs="+",
                   default=list(DEFAULT_EPSILONS))
    p.add_argument("--slip-probs", type=float, nargs="+",
                   default=list(DEFAULT_SLIPS))
    p.add_argument("--betas", type=float, nargs="+",
                   default=list(DEFAULT_BETAS))
    p.add_argument("--use-pbvi", action="store_true", default=True)
    p.add_argument("--use-vi", action="store_true",
                   help="use Exact VI instead of PBVI")
    p.add_argument("--use-rao", action="store_true")
    p.add_argument("--policies", type=str, nargs="+", default=list(POLICIES))
    p.add_argument("--episodes", type=int, default=20)
    p.add_argument("--horizon", type=int, default=20)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-checkpoint", action="store_true")
    p.add_argument("--project", type=str, default=WANDB_PROJECT)
    p.add_argument("--wandb-mode", type=str, default=None)
    args = p.parse_args(argv)

    run_noise_sweep(
        n=args.n, detection_radius=args.detection_radius,
        num_objects=args.num_objects, N_res=args.n_res,
        epsilons=tuple(args.epsilons), slip_probs=tuple(args.slip_probs),
        betas=tuple(args.betas),
        use_pbvi=not args.use_vi, use_rao=args.use_rao,
        policies=tuple(args.policies),
        num_episodes=args.episodes, horizon=args.horizon, seed=args.seed,
        checkpoint=not args.no_checkpoint, project=args.project,
        wandb_mode=args.wandb_mode,
    )


if __name__ == "__main__":
    main()
