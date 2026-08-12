"""Policy comparison (optimal / greedy / random) × exploration cost.

Default: Shannon and Rao in one run — three MSEE figures:
  1. all five: optimal-shannon, greedy-shannon, optimal-rao, greedy-rao, random
  2. shannon only: optimal, greedy, random
  3. rao only: optimal, greedy, random

Opt into a single exploration cost with --exp shannon or --exp rao
(then only the matching figure(s) are produced).

Run from repo root:
    python -m tests.policy_comparison
    python -m tests.policy_comparison --exp shannon
    python -m tests.policy_comparison --exp rao --policies optimal greedy random
    python -m tests.policy_comparison --use-vi --episodes 50
"""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import replace

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import solve
from tests.common import (
    RESULTS_DIR, WANDB_PROJECT, SingleResult, config_dict,
    define_trajectory_metrics, log_single_result, run_single, wandb_init,
    write_json,
)
from config import POMDPConfig

# Default: three policies × two exploration costs; random is shared (not
# exp-prefixed) so the combined plot has 5 curves.
DEFAULT_POLICIES = ("optimal", "greedy", "random")
EXP_MODES = ("shannon", "rao")
# Action selection for these does not depend on c_exp; keep one unprefixed
# curve on the combined plot (MSEE identical under CRN across exp modes).
SHARED_POLICIES = frozenset({"random"})


def _parse_exp(s: str) -> tuple[str, ...]:
    s = s.lower()
    if s == "both":
        return EXP_MODES
    if s in EXP_MODES:
        return (s,)
    raise argparse.ArgumentTypeError(
        f"exp must be shannon, rao, or both (got {s!r})"
    )


def _relabel(result: SingleResult, exp: str) -> SingleResult:
    """Prefix policy keys with exploration label (e.g. optimal-shannon).

    Shared baselines (random) keep their short name.
    """
    def pref(d):
        out = {}
        for k, v in d.items():
            key = k if k in SHARED_POLICIES else f"{k}-{exp}"
            out[key] = v
        return out
    return SingleResult(
        config=result.config,
        solver=result.solver,
        trials=pref(result.trials),
        summaries=pref(result.summaries),
        curves=pref(result.curves),
    )


def _merge(parts: list[SingleResult], config: POMDPConfig) -> SingleResult:
    """Merge labeled results; first write wins for shared (random) keys."""
    trials, summaries, curves = {}, {}, {}
    for r in parts:
        for d_dst, d_src in (
            (trials, r.trials),
            (summaries, r.summaries),
            (curves, r.curves),
        ):
            for k, v in d_src.items():
                if k not in d_dst:
                    d_dst[k] = v
    return SingleResult(
        config=config, solver=None, trials=trials,
        summaries=summaries, curves=curves,
    )


def _plot_comparison_figures(
    merged: SingleResult,
    by_exp_trials: dict[str, dict],
    out_dir: str,
) -> dict[str, str]:
    """Write combined + per-exp MSEE PNGs. Returns name -> path."""
    paths = {}
    p = solve.plot_msee_trajectories(
        merged.trials, out_dir,
        filename="msee_all.png",
        title="all policies",
    )
    if p is not None:
        paths["all"] = p

    for exp, trials in by_exp_trials.items():
        p = solve.plot_msee_trajectories(
            trials, out_dir,
            filename=f"msee_{exp}.png",
            title=f"{exp}: optimal / greedy / random",
        )
        if p is not None:
            paths[exp] = p
    return paths


def run_comparison(
    n: int = 2,
    detection_radius: int = 1,
    num_objects: int = 2,
    N_res: int = 4,
    epsilon: float | None = None,
    slip_prob: float | None = None,
    use_pbvi: bool = False,
    exp_modes: tuple[str, ...] = EXP_MODES,
    policies=DEFAULT_POLICIES,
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
                  use_pbvi=use_pbvi, use_rao=False)
    if epsilon is not None:
        kwargs["epsilon"] = epsilon
    if slip_prob is not None:
        kwargs["slip_prob"] = slip_prob
    base_cfg = POMDPConfig(**kwargs)

    solver_label = "pbvi" if use_pbvi else "vi"
    exp_label = "-".join(exp_modes) if len(exp_modes) > 1 else exp_modes[0]
    run = wandb_init(
        project=project,
        name=f"policy-comparison-{solver_label}-{exp_label}-n{n}",
        config={
            **config_dict(base_cfg),
            "exp_modes": list(exp_modes),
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
              f"exp={exp_label}  policies={list(policies)}  "
              f"n={n}  eps={base_cfg.epsilon}  zeta={base_cfg.slip_prob}")
        print("=" * 60)

    parts = []
    by_exp = {}
    by_exp_trials = {}
    for exp in exp_modes:
        cfg = replace(base_cfg, use_rao=(exp == "rao"))
        if verbose:
            print(f"\n--- exploration cost: {exp} ---")
        result = run_single(
            cfg, policies=policies, num_episodes=num_episodes,
            horizon=horizon, seed=seed, checkpoint=checkpoint,
            verbose=verbose, out_dir=out_dir,
        )
        by_exp_trials[exp] = result.trials
        labeled = _relabel(result, exp)
        parts.append(labeled)
        by_exp[exp] = {
            "config": config_dict(cfg),
            "summaries": result.summaries,
        }

    merged = _merge(parts, base_cfg)
    series = tuple(merged.summaries.keys())
    log_single_result(
        merged, policies=series, horizon=horizon, out_dir=out_dir,
        include_plot=False,
    )

    plot_paths = _plot_comparison_figures(merged, by_exp_trials, out_dir)
    if plot_paths:
        import wandb
        wandb.log({
            f"msee_trajectories/{name}": wandb.Image(path)
            for name, path in plot_paths.items()
        })

    record = {
        "exp_modes": list(exp_modes),
        "policies": list(policies),
        "by_exp": by_exp,
        "summaries": merged.summaries,
        "curves": {
            name: {k: {"mean": mean.tolist(), "se": se.tolist()}
                   for k, (mean, se) in cur.items()}
            for name, cur in merged.curves.items()
        },
        "plots": plot_paths,
    }
    write_json(record, os.path.join(out_dir, "policy_comparison.json"))

    if verbose:
        print("\n=== Policy comparison summary ===")
        print(f"  {'series':>18} {'cost':>12} {'exp':>10} {'safe':>10} "
              f"{'viol':>8} {'MSEE_map':>10} {'MSEE_pos':>10}")
        for name, s in merged.summaries.items():
            print(f"  {name:>18} {s['cost_mean']:>12.4f} "
                  f"{s['cost_exp_mean']:>10.4f} {s['cost_safe_mean']:>10.4f} "
                  f"{s['violations_mean']:>8.3f} "
                  f"{s['terminal_msee_map_mean']:>10.4f} "
                  f"{s['terminal_msee_pos_mean']:>10.4f}")
        if plot_paths:
            print("\n  plots:")
            for name, path in plot_paths.items():
                print(f"    {name}: {path}")

    run.finish()
    return merged.trials, merged.summaries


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
    p.add_argument(
        "--exp", type=_parse_exp, default=EXP_MODES,
        help="exploration cost: shannon, rao, or both "
             "(default: both → 5-line + per-exp 3-line plots)",
    )
    p.add_argument(
        "--policies", type=str, nargs="+", default=list(DEFAULT_POLICIES),
        help="policies to compare (default: optimal greedy random)",
    )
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
        use_pbvi=not args.use_vi, exp_modes=args.exp,
        policies=tuple(args.policies),
        num_episodes=args.episodes, horizon=args.horizon, seed=args.seed,
        checkpoint=not args.no_checkpoint, project=args.project,
        wandb_mode=args.wandb_mode,
    )


if __name__ == "__main__":
    main()
