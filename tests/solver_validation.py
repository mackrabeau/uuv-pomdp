"""Phase 1 — solver validation (Exact VI vs Perseus PBVI).

Question: is PBVI trustworthy once VI stops being tractable?

Fix everything except quantization resolution M (= N_res): one small grid,
one exploration cost, one (ε, ζ) setting. Sweep M, compute Exact-VI J* and
PBVI J* at each level, log runtimes and |J_VI − J_PBVI| to wandb.

Run from repo root:
    python -m tests.solver_validation
    WANDB_MODE=offline python -m tests.solver_validation --n-values 1 2 3
"""

from __future__ import annotations

import argparse
import os
import sys
import time

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np

from tests.common import (
    RESULTS_DIR, WANDB_PROJECT, config_dict, initial_value, make_solver,
    wandb_init,
)
from config import POMDPConfig
from solve_pbvi import PerseusPBVI
import solve


def run_validation(
    n: int = 2,
    detection_radius: int = 1,
    num_objects: int = 2,
    N_values=(1, 2, 3),
    num_beliefs: int = 250,
    max_iter: int = 100,
    tol: float = 1e-4,
    num_episodes: int = 20,
    horizon: int = 5,
    seed: int = 0,
    cache: bool = True,
    project: str = WANDB_PROJECT,
    wandb_mode: str | None = None,
    verbose: bool = True,
):
    """Sweep N_res, compare ExactVI vs PerseusPBVI, log to wandb."""
    base_cfg = POMDPConfig(n=n, detection_radius=detection_radius,
                           num_objects=num_objects)
    run = wandb_init(
        project=project,
        name=f"solver-validation-n{n}-L{num_objects}",
        config={
            **config_dict(base_cfg),
            "N_values": list(N_values),
            "num_beliefs": num_beliefs,
            "max_iter": max_iter,
            "tol": tol,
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
        cfg = POMDPConfig(n=n, detection_radius=detection_radius,
                          num_objects=num_objects, N_res=N)
        if verbose:
            print("\n" + "=" * 60)
            print(f" N_res = {N}")
            print("=" * 60)

        # ---- Exact VI ----
        t0 = time.time()
        vi = make_solver(
            "vi", cfg, verbose=verbose, cache=cache,
            ckpt_dir=os.path.join(out_dir, "checkpoints"),
        )
        vi_time = time.time() - t0
        if vi.solve_time is None:
            vi.solve_time = vi_time
        V0_vi = initial_value(vi, cfg)
        b2 = float(vi.lattice.covering_radius())

        # ---- Perseus PBVI ----
        t0 = time.time()
        pbvi = PerseusPBVI(cfg)
        pbvi.solve(num_beliefs=num_beliefs, max_iter=max_iter, tol=tol,
                   seed=seed, verbose=verbose)
        pbvi_time = time.time() - t0
        V0_pbvi = initial_value(pbvi, cfg)

        # value / policy agreement on PBVI belief set
        v_exact_B = np.empty(len(pbvi.B))
        a_exact_B = np.empty(len(pbvi.B), dtype=int)
        for i, b in enumerate(pbvi.B):
            qi = vi.index[vi._key(vi.lattice.quantize(b))]
            v_exact_B[i] = vi.V[qi]
            a_exact_B[i] = vi.policy[qi]
        abs_diff = np.abs(v_exact_B - pbvi.V)
        policy_agree = float(np.mean(a_exact_B == pbvi.policy))

        # paired sims under the solved (optimal) policy
        def _sim_mean(owner):
            costs = []
            for e in range(num_episodes):
                env_rng = np.random.default_rng(seed + e)
                pol_rng = np.random.default_rng(seed + e + 1_000_000)
                res = solve.simulate(owner, cfg, solve.policy_optimal, horizon,
                                     env_rng, pol_rng)
                costs.append(res["discounted_cost"])
            return float(np.mean(costs)), float(np.std(costs))

        J_vi, J_vi_std = _sim_mean(vi)
        J_pbvi, J_pbvi_std = _sim_mean(pbvi)
        gap = abs(V0_vi - V0_pbvi)

        row = {
            "N_res": N,
            "m": vi.ss.m,
            "num_lattice_points": len(vi.points),
            "num_beliefs": int(pbvi.B.shape[0]),
            "covering_radius_b2": b2,
            "V0_vi": V0_vi,
            "V0_pbvi": V0_pbvi,
            "abs_V0_gap": gap,
            "vi_time_s": float(vi.solve_time),
            "pbvi_time_s": float(pbvi.solve_time or pbvi_time),
            "value_gap_mean_B": float(abs_diff.mean()),
            "value_gap_max_B": float(abs_diff.max()),
            "policy_agreement_B": policy_agree,
            "J_vi_mean": J_vi,
            "J_vi_std": J_vi_std,
            "J_pbvi_mean": J_pbvi,
            "J_pbvi_std": J_pbvi_std,
            "vi_iterations": vi.iterations,
            "pbvi_iterations": pbvi.iterations,
        }
        rows.append(row)

        if verbose:
            print(f"  V0_vi={V0_vi:.5f}  V0_pbvi={V0_pbvi:.5f}  |gap|={gap:.5f}")
            print(f"  time vi={row['vi_time_s']:.2f}s  pbvi={row['pbvi_time_s']:.2f}s")
            print(f"  policy agree on B: {100 * policy_agree:.1f}%")

        wandb.log({
            "N_res": N,
            "covering_radius_b2": b2,
            "num_lattice_points": row["num_lattice_points"],
            "num_beliefs": row["num_beliefs"],
            "V0_vi": V0_vi,
            "V0_pbvi": V0_pbvi,
            "abs_V0_gap": gap,
            "vi_time_s": row["vi_time_s"],
            "pbvi_time_s": row["pbvi_time_s"],
            "value_gap_mean_B": row["value_gap_mean_B"],
            "value_gap_max_B": row["value_gap_max_B"],
            "policy_agreement_B": policy_agree,
            "J_vi_mean": J_vi,
            "J_pbvi_mean": J_pbvi,
        }, step=N)

    # summary table artifact
    table = wandb.Table(columns=list(rows[0].keys()))
    for r in rows:
        table.add_data(*[r[c] for c in rows[0].keys()])
    wandb.log({"validation_table": table})

    solve._write_json(rows, os.path.join(out_dir, "solver_validation.json"))
    fields = list(rows[0].keys())
    solve._write_csv(rows, fields, os.path.join(out_dir, "solver_validation.csv"))

    if verbose:
        print("\n=== Phase 1 summary ===")
        print(f"  {'N':>3} {'|Pi_N|':>8} {'b2':>8} {'V0_vi':>10} {'V0_pbvi':>10} "
              f"{'|gap|':>10} {'t_vi':>8} {'t_pbvi':>8}")
        for r in rows:
            print(f"  {r['N_res']:>3} {r['num_lattice_points']:>8} "
                  f"{r['covering_radius_b2']:>8.5f} {r['V0_vi']:>10.5f} "
                  f"{r['V0_pbvi']:>10.5f} {r['abs_V0_gap']:>10.5f} "
                  f"{r['vi_time_s']:>8.2f} {r['pbvi_time_s']:>8.2f}")
        print("  Recommendation: use PBVI as workhorse for Phase 2/3; "
              "keep Exact VI as ground truth at n=2/3.")

    run.finish()
    return rows


def main(argv=None):
    p = argparse.ArgumentParser(description="Phase 1: Exact VI vs PBVI validation")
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
    p.add_argument("--no-cache", action="store_true")
    p.add_argument("--project", type=str, default=WANDB_PROJECT)
    p.add_argument("--wandb-mode", type=str, default=None,
                   help="online | offline | disabled")
    args = p.parse_args(argv)

    run_validation(
        n=args.n, detection_radius=args.detection_radius,
        num_objects=args.num_objects, N_values=tuple(args.n_values),
        num_beliefs=args.num_beliefs, max_iter=args.max_iter, tol=args.tol,
        num_episodes=args.episodes, horizon=args.horizon, seed=args.seed,
        cache=not args.no_cache, project=args.project,
        wandb_mode=args.wandb_mode,
    )


if __name__ == "__main__":
    main()
