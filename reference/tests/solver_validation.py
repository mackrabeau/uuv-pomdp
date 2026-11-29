""" 1 - Solver validation (Exact VI vs Perseus PBVI).

Question: is PBVI trustworthy once VI stops being tractable?

Fix everything except quantization resolution M (= N_res): one small grid,
one exploration cost, one (ε, ζ) setting. Sweep M, compute Exact-VI J* and
PBVI J* at each level, log runtimes and |J_VI − J_PBVI| to wandb.

Run from repo root:
    python -m tests.solver_validation
    WANDB_MODE=offline python -m tests.solver_validation --n-values 1 2 3 4
"""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import replace

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from tests.common import (
    RESULTS_DIR, WANDB_PROJECT, compare_solvers, config_dict, wandb_init,
    write_csv, write_json,
)
from config import POMDPConfig


def run_validation(
    n: int = 2,
    detection_radius: int = 1,
    num_objects: int = 2,
    N_values=(1, 2, 3, 4),
    num_beliefs: int = 250,
    max_iter: int = 100,
    tol: float = 1e-4,
    num_episodes: int = 20,
    horizon: int = 5,
    seed: int = 0,
    use_rao: bool = False,
    checkpoint: bool = True,
    project: str = WANDB_PROJECT,
    wandb_mode: str | None = None,
    verbose: bool = True,
):
    """Sweep N_res, compare ExactVI vs PerseusPBVI, log to wandb."""
    base_cfg = POMDPConfig(
        n=n, detection_radius=detection_radius, num_objects=num_objects,
        use_rao=use_rao,
        pbvi_num_beliefs=num_beliefs, pbvi_max_iter=max_iter,
        pbvi_tol=tol, pbvi_seed=seed,
    )
    run = wandb_init(
        project=project,
        name=f"solver-validation-n{n}-L{num_objects}",
        config={
            **config_dict(base_cfg),
            "N_values": list(N_values),
            "num_episodes": num_episodes,
            "horizon": horizon,
            "seed": seed,
            "phase": 1,
        },
        mode=wandb_mode,
    )
    import wandb

    rows = []
    out_dir = os.path.join(RESULTS_DIR, "solver_validation")
    os.makedirs(out_dir, exist_ok=True)

    for N in N_values:
        cfg = replace(base_cfg, N_res=N)
        if verbose:
            print("\n" + "=" * 60)
            print(f" N_res = {N}")
            print("=" * 60)

        row = compare_solvers(
            cfg, num_episodes=num_episodes, horizon=horizon, seed=seed,
            checkpoint=checkpoint, verbose=verbose,
        )
        rows.append(row)

        if verbose:
            print(f"  V0_vi={row['V0_vi']:.5f}  V0_pbvi={row['V0_pbvi']:.5f}  "
                  f"|gap|={row['abs_V0_gap']:.5f}")
            print(f"  time vi={row['vi_time_s']:.2f}s  "
                  f"pbvi={row['pbvi_time_s']:.2f}s")
            print(f"  policy agree on B: {100 * row['policy_agreement_B']:.1f}%")

        wandb.log({
            "N_res": N,
            "covering_radius_b2": row["covering_radius_b2"],
            "num_lattice_points": row["num_lattice_points"],
            "num_beliefs": row["num_beliefs"],
            "V0_vi": row["V0_vi"],
            "V0_pbvi": row["V0_pbvi"],
            "abs_V0_gap": row["abs_V0_gap"],
            "vi_time_s": row["vi_time_s"],
            "pbvi_time_s": row["pbvi_time_s"],
            "value_gap_mean_B": row["value_gap_mean_B"],
            "value_gap_max_B": row["value_gap_max_B"],
            "policy_agreement_B": row["policy_agreement_B"],
            "J_vi_mean": row["J_vi_mean"],
            "J_pbvi_mean": row["J_pbvi_mean"],
        }, step=N)

    table = wandb.Table(columns=list(rows[0].keys()))
    for r in rows:
        table.add_data(*[r[c] for c in rows[0].keys()])
    wandb.log({"validation_table": table})

    write_json(rows, os.path.join(out_dir, "solver_validation.json"))
    write_csv(rows, list(rows[0].keys()),
              os.path.join(out_dir, "solver_validation.csv"))

    if verbose:
        print("\n=== VI vs PBVI summary ===")
        print(f"  {'N':>3} {'|Pi_N|':>8} {'b2':>8} {'V0_vi':>10} {'V0_pbvi':>10} "
              f"{'|gap|':>10} {'t_vi':>8} {'t_pbvi':>8}")
        for r in rows:
            print(f"  {r['N_res']:>3} {r['num_lattice_points']:>8} "
                  f"{r['covering_radius_b2']:>8.5f} {r['V0_vi']:>10.5f} "
                  f"{r['V0_pbvi']:>10.5f} {r['abs_V0_gap']:>10.5f} "
                  f"{r['vi_time_s']:>8.2f} {r['pbvi_time_s']:>8.2f}")

    run.finish()
    return rows


def main(argv=None):
    p = argparse.ArgumentParser(description="Exact VI vs PBVI validation")
    p.add_argument("--n", type=int, default=2)
    p.add_argument("--detection-radius", type=int, default=1)
    p.add_argument("--num-objects", type=int, default=2)
    p.add_argument("--n-values", type=int, nargs="+", default=[1, 2, 3])
    p.add_argument("--num-beliefs", type=int, default=250)
    p.add_argument("--max-iter", type=int, default=100)
    p.add_argument("--tol", type=float, default=1e-4)
    p.add_argument("--episodes", type=int, default=20)
    p.add_argument("--horizon", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--use-rao", action="store_true")
    p.add_argument("--no-checkpoint", action="store_true")
    p.add_argument("--project", type=str, default=WANDB_PROJECT)
    p.add_argument("--wandb-mode", type=str, default=None,
                   help="online | offline | disabled")
    args = p.parse_args(argv)

    run_validation(
        n=args.n, detection_radius=args.detection_radius,
        num_objects=args.num_objects, N_values=tuple(args.n_values),
        num_beliefs=args.num_beliefs, max_iter=args.max_iter, tol=args.tol,
        num_episodes=args.episodes, horizon=args.horizon, seed=args.seed,
        use_rao=args.use_rao, checkpoint=not args.no_checkpoint,
        project=args.project, wandb_mode=args.wandb_mode,
    )


if __name__ == "__main__":
    main()
