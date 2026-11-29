"""Shared helpers for experiment scripts.

Core entry points:
  run_single(cfg)      — solve one config, paired policy trials, summarize
  compare_solvers(cfg) — Exact VI vs PBVI on one config (Phase 1)
"""

from __future__ import annotations

import os
import sys
import time
from dataclasses import asdict, dataclass, replace
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

# allow `python -m tests.*` from reference/
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from config import POMDPConfig
import solve

WANDB_PROJECT = "uuv-pomdp"
RESULTS_DIR = os.path.join(os.path.dirname(_ROOT), "results")  # <repo root>/results

# optimal (solved) + myopic stage-cost greedy + random walk
POLICIES = ("optimal", "greedy", "random")


@dataclass
class SingleResult:
    """Output of run_single: one solved config + paired policy evaluation."""
    config: POMDPConfig
    solver: Any
    trials: Dict[str, List[dict]]
    summaries: Dict[str, dict]
    curves: Dict[str, Dict[str, Tuple[np.ndarray, np.ndarray]]]


def config_dict(cfg: POMDPConfig) -> dict:
    d = asdict(cfg)
    if "actions" in d:
        d["actions"] = [tuple(map(int, a)) for a in np.asarray(d["actions"])]
    return d


def write_json(obj, path: str) -> None:
    solve._write_json(obj, path)


def write_csv(rows, fields, path: str) -> None:
    solve._write_csv(rows, fields, path)


def make_solver(config: POMDPConfig, *, verbose=True, checkpoint=True,
                checkpoint_every=50):
    """Solve with ExactVI or PerseusPBVI according to config.use_pbvi."""
    return solve.build_and_solve(
        config, verbose=verbose, checkpoint=checkpoint,
        checkpoint_every=checkpoint_every,
    )


def initial_value(solver, config: POMDPConfig, p0=None) -> float:
    return solve.value_at_initial_belief(solver, config, p0=p0)


def run_paired_trials(
    solver,
    config: POMDPConfig,
    policies: Sequence[str] = POLICIES,
    num_episodes: int = 30,
    horizon: int = 20,
    seed: int = 0,
    verbose: bool = True,
) -> Dict[str, List[dict]]:
    """Common-random-number paired rollouts across policies.

    Same env seed per episode index for every policy (CRN).
    Returns dict policy -> list of per-episode result dicts.
    """
    out: Dict[str, List[dict]] = {name: [] for name in policies}
    for e in range(num_episodes):
        for name in policies:
            pol = solve.POLICIES[name]
            env_rng = np.random.default_rng(seed + e)
            pol_rng = np.random.default_rng(seed + e + 1_000_000)
            res = solve.simulate(solver, config, pol, horizon, env_rng, pol_rng)
            out[name].append(res)
        if verbose and ((e + 1) % max(1, num_episodes // 5) == 0 or e == 0):
            print(f"  episode {e + 1}/{num_episodes}")
    return out


def summarize_trials(trials: Dict[str, List[dict]]) -> Dict[str, dict]:
    """Per-policy scalar summaries (means / stds / CVaR of total cost)."""
    summaries = {}
    for name, runs in trials.items():
        costs = np.array([r["discounted_cost"] for r in runs])
        costs_exp = np.array([r["discounted_cost_exp"] for r in runs])
        costs_safe = np.array([r["discounted_cost_safe"] for r in runs])
        viol = np.array([r["mine_exposure"] for r in runs], dtype=float)
        term_hamming = np.array([r["metrics"]["hamming"][-1] for r in runs])
        term_msee_pos = np.array([r["metrics"]["msee_pos"][-1] for r in runs])
        summaries[name] = {
            "num_runs": len(runs),
            "cost_mean": float(costs.mean()),
            "cost_std": float(costs.std()),
            "cost_cvar25": float(_cvar(costs, 0.25)),
            "cost_exp_mean": float(costs_exp.mean()),
            "cost_safe_mean": float(costs_safe.mean()),
            "violations_mean": float(viol.mean()),
            "violations_std": float(viol.std()),
            "terminal_msee_map_mean": float(term_hamming.mean()),
            "terminal_msee_pos_mean": float(term_msee_pos.mean()),
        }
    return summaries


def trajectory_means(
    trials: Dict[str, List[dict]],
    keys: Sequence[str] = ("hamming", "msee_pos", "p_true_map", "H_fact", "H_pos"),
) -> Dict[str, Dict[str, Tuple[np.ndarray, np.ndarray]]]:
    """Per-policy mean ± stderr curves for each metric key."""
    curves = {}
    for name, runs in trials.items():
        curves[name] = {}
        n = len(runs)
        for k in keys:
            mat = np.stack([r["metrics"][k] for r in runs], axis=0)
            mean = mat.mean(axis=0)
            se = mat.std(axis=0) / max(np.sqrt(n), 1.0)
            curves[name][k] = (mean, se)
    return curves


def run_single(
    config: POMDPConfig,
    *,
    policies: Sequence[str] = POLICIES,
    num_episodes: int = 30,
    horizon: int = 20,
    seed: int = 0,
    checkpoint: bool = True,
    verbose: bool = True,
    out_dir: Optional[str] = None,
    write_disk: bool = False,
    plot: bool = False,
) -> SingleResult:
    """Solve one config, run paired policy trials, return summaries/curves.

    Callers own wandb_init / run.finish. Use log_single_result to push
    a full Phase-2-style payload, or flatten_summaries for sweep rows.
    """
    if verbose:
        solver_label = "pbvi" if config.use_pbvi else "vi"
        exp_label = "rao" if config.use_rao else "shannon"
        print(f"  solve  solver={solver_label}  exp={exp_label}  "
              f"n={config.n}  eps={config.epsilon}  zeta={config.slip_prob}   beta={config.beta}")

    solver = make_solver(config, verbose=verbose, checkpoint=checkpoint)
    trials = run_paired_trials(
        solver, config, policies=policies, num_episodes=num_episodes,
        horizon=horizon, seed=seed, verbose=verbose,
    )
    summaries = summarize_trials(trials)
    curves = trajectory_means(trials)
    result = SingleResult(
        config=config, solver=solver, trials=trials,
        summaries=summaries, curves=curves,
    )

    if out_dir is not None:
        os.makedirs(out_dir, exist_ok=True)
        if plot:
            solve.plot_msee_trajectories(trials, out_dir)
        if write_disk:
            record = {
                "config": config_dict(config),
                "summaries": summaries,
                "curves": {
                    name: {k: {"mean": mean.tolist(), "se": se.tolist()}
                           for k, (mean, se) in cur.items()}
                    for name, cur in curves.items()
                },
            }
            write_json(record, os.path.join(out_dir, "single_result.json"))

    return result


def flatten_summaries(
    summaries: Dict[str, dict],
    **extra,
) -> List[dict]:
    """One flat row per policy; `extra` fields (e.g. epsilon) prepended."""
    rows = []
    for name, s in summaries.items():
        rows.append({**extra, "policy": name, **s})
    return rows


def define_trajectory_metrics() -> None:
    """Bind MSEE time series to custom x-axis `t` (call once per wandb run)."""
    import wandb
    wandb.define_metric("t")
    wandb.define_metric("msee_map/*", step_metric="t")
    wandb.define_metric("msee_map_se/*", step_metric="t")
    wandb.define_metric("msee_pos/*", step_metric="t")
    wandb.define_metric("msee_pos_se/*", step_metric="t")


def log_single_result(
    result: SingleResult,
    *,
    policies: Optional[Sequence[str]] = None,
    horizon: Optional[int] = None,
    out_dir: Optional[str] = None,
    include_trajectories: bool = True,
    include_episodes: bool = True,
    include_plot: bool = True,
) -> None:
    """Log a full Phase-2-style wandb payload for one SingleResult."""
    import wandb

    summaries = result.summaries
    trials = result.trials
    curves = result.curves
    if policies is None:
        policies = tuple(summaries.keys())

    for name, s in summaries.items():
        wandb.log({f"summary/{name}/{k}": v for k, v in s.items()})

    summary_table = wandb.Table(
        columns=["policy"] + list(next(iter(summaries.values())).keys())
    )
    for name, s in summaries.items():
        summary_table.add_data(name, *[s[k] for k in s.keys()])
    wandb.log({"policy_summary": summary_table})

    if include_trajectories and horizon is not None:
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
            wandb.log(payload)

    if include_episodes:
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

    if include_plot and out_dir is not None:
        fig_path = solve.plot_msee_trajectories(trials, out_dir)
        if fig_path is not None:
            wandb.log({"msee_trajectories": wandb.Image(fig_path)})


def _current_wandb_step() -> int:
    """Return the current wandb global step, or 0 if unavailable."""
    try:
        import wandb
        run = getattr(wandb, "run", None)
        if run is None:
            return 0
        for attr in ("step", "_step"):
            value = getattr(run, attr, None)
            if value is not None:
                try:
                    return int(value)
                except (TypeError, ValueError):
                    pass
    except Exception:
        return 0
    return 0


def log_noise_cell(
    result: SingleResult,
    *,
    epsilon: float,
    slip_prob: float,
    beta: float,
    step: int,
) -> int:
    """Log one (ε, ζ, β) cell: one wandb step per policy. Returns next step."""
    import wandb
    step = max(step, _current_wandb_step())
    for name, s in result.summaries.items():
        wandb.log({
            "epsilon": float(epsilon),
            "slip_prob": float(slip_prob),
            "beta": float(beta),
            "policy": name,
            **{f"{name}/{k}": v for k, v in s.items()
               if isinstance(v, (int, float))},
            "terminal_msee_map": s["terminal_msee_map_mean"],
            "cost_mean": s["cost_mean"],
            "cost_cvar25": s["cost_cvar25"],
            "violations_mean": s["violations_mean"],
        }, step=step)
        step += 1
    return step


def compare_solvers(
    config: POMDPConfig,
    *,
    num_episodes: int = 20,
    horizon: int = 5,
    seed: int = 0,
    checkpoint: bool = True,
    verbose: bool = True,
) -> dict:
    """Exact VI vs Perseus PBVI on one config. Returns a flat metrics row."""
    # ---- Exact VI ----
    t0 = time.time()
    vi = make_solver(replace(config, use_pbvi=False),
                     verbose=verbose, checkpoint=checkpoint)
    vi_time = time.time() - t0
    if vi.solve_time is None:
        vi.solve_time = vi_time
    V0_vi = initial_value(vi, config)
    b2 = float(vi.lattice.covering_radius())

    # ---- Perseus PBVI ----
    t0 = time.time()
    pbvi = make_solver(replace(config, use_pbvi=True),
                       verbose=verbose, checkpoint=checkpoint)
    pbvi_time = time.time() - t0
    if pbvi.solve_time is None:
        pbvi.solve_time = pbvi_time
    V0_pbvi = initial_value(pbvi, config)

    # value / policy agreement on PBVI belief set
    v_exact_B = np.empty(len(pbvi.B))
    a_exact_B = np.empty(len(pbvi.B), dtype=int)
    for i, b in enumerate(pbvi.B):
        qi = vi.index[vi._key(vi.lattice.quantize(b))]
        v_exact_B[i] = vi.V[qi]
        a_exact_B[i] = vi.policy[qi]
    abs_diff = np.abs(v_exact_B - pbvi.V)
    policy_agree = float(np.mean(a_exact_B == pbvi.policy))

    def _sim_mean(owner):
        costs = []
        for e in range(num_episodes):
            env_rng = np.random.default_rng(seed + e)
            pol_rng = np.random.default_rng(seed + e + 1_000_000)
            res = solve.simulate(owner, config, solve.policy_optimal, horizon,
                                 env_rng, pol_rng)
            costs.append(res["discounted_cost"])
        return float(np.mean(costs)), float(np.std(costs))

    J_vi, J_vi_std = _sim_mean(vi)
    J_pbvi, J_pbvi_std = _sim_mean(pbvi)
    gap = abs(V0_vi - V0_pbvi)

    return {
        "N_res": config.N_res,
        "m": vi.ss.m,
        "num_lattice_points": len(vi.points),
        "num_beliefs": int(pbvi.B.shape[0]),
        "covering_radius_b2": b2,
        "V0_vi": V0_vi,
        "V0_pbvi": V0_pbvi,
        "abs_V0_gap": gap,
        "vi_time_s": float(vi.solve_time),
        "pbvi_time_s": float(pbvi.solve_time),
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


def _cvar(samples: np.ndarray, alpha: float = 0.25) -> float:
    """Empirical CVaR at level alpha (mean of the worst alpha-fraction)."""
    s = np.sort(np.asarray(samples, dtype=float))
    if len(s) == 0:
        return float("nan")
    k = max(1, int(np.ceil(alpha * len(s))))
    return float(s[-k:].mean())


def wandb_init(project: str, name: str, config: dict, mode: Optional[str] = None):
    import wandb
    kwargs = dict(project=project, name=name, config=config)
    if mode is not None:
        kwargs["mode"] = mode
    elif os.environ.get("WANDB_MODE"):
        kwargs["mode"] = os.environ["WANDB_MODE"]
    return wandb.init(**kwargs)
