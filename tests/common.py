"""Shared helpers for Phase 1–3 experiment scripts."""

from __future__ import annotations

import os
import sys
from dataclasses import asdict
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

# allow `python -m tests.*` from repo root
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from config import POMDPConfig
from belief_mdp import ExactVI
from solve_pbvi import PerseusPBVI
import solve

WANDB_PROJECT = "uuv-pomdp"
RESULTS_DIR = os.path.join(_ROOT, "results")

PHASE2_POLICIES = ("random", "greedy", "shannon", "rao")


def config_dict(cfg: POMDPConfig) -> dict:
    d = asdict(cfg)
    # numpy arrays are not wandb-friendly
    if "actions" in d:
        d["actions"] = [tuple(map(int, a)) for a in np.asarray(d["actions"])]
    return d


def make_solver(kind: str, config: POMDPConfig, *, verbose=True,
                cache=True, ckpt_dir=None, num_beliefs=250, max_iter=100,
                tol=1e-4, seed=0, checkpoint_seconds=60):
    """Build and solve with ExactVI or PerseusPBVI (same .solve() / .action_for API)."""
    kind = kind.lower()
    if kind in ("vi", "exact", "exactvi"):
        if cache:
            return solve.build_and_solve(
                config, verbose=verbose, cache=True,
                ckpt_dir=ckpt_dir or os.path.join(RESULTS_DIR, "checkpoints"),
                checkpoint_seconds=checkpoint_seconds,
            )
        solver = ExactVI(config)
        solver.solve(verbose=verbose)
        return solver
    if kind in ("pbvi", "perseus"):
        solver = PerseusPBVI(config)
        solver.solve(num_beliefs=num_beliefs, max_iter=max_iter, tol=tol,
                     seed=seed, verbose=verbose)
        return solver
    raise ValueError(f"unknown solver kind: {kind!r} (use 'vi' or 'pbvi')")


def initial_value(solver, config: POMDPConfig, p0=None) -> float:
    return solve.value_at_initial_belief(solver, config, p0=p0)


def run_paired_trials(
    solver,
    config: POMDPConfig,
    policies: Sequence[str] = PHASE2_POLICIES,
    num_episodes: int = 30,
    horizon: int = 20,
    seed: int = 0,
    verbose: bool = True,
) -> Dict[str, List[dict]]:
    """Common-random-number paired rollouts across policies.

    Same env seed per episode index for every policy (Gusija-style CRN).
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
            "n": len(runs),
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


def cumulative_violations(
    trials: Dict[str, List[dict]], horizon: int,
) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Mean ± stderr cumulative mine-exposure count vs t (0..horizon).

    Exposure is counted per step in simulate; we reconstruct a step indicator
    approx by distributing total exposure uniformly is wrong — instead we only
    have the episode total. Prefer logging totals; this helper returns a flat
    cumulative from totals for summary plots when per-step exposure isn't stored.
    """
    # Per-step exposure isn't stored; expose terminal totals as a length-1 series
    # and let callers log scalars. Kept for API stability.
    out = {}
    for name, runs in trials.items():
        totals = np.array([r["mine_exposure"] for r in runs], dtype=float)
        out[name] = (np.array([totals.mean()]), np.array([totals.std() / max(np.sqrt(len(runs)), 1.0)]))
    return out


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
