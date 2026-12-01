"""Tune planner hyperparameters: best map under a safety budget.

Objective (agreed): among settings whose expected discounted mine strikes
meet the budget D on the tuning seeds, pick the best final map
(E[d_H(M,M*)], lower is better). The discounted cost J is reported as a
secondary column. Optionally also require a compute budget (ms per step).

Tuning seeds are disjoint from the evaluation seeds used by the other
scripts (offset 50_000), so the chosen setting is not fitted to the
evaluation episodes.

Only planner settings are searched (depth, samples, MCTS budget and
exploration, rollouts, particles). The model, the cost and the safety mode
are fixed by --set (e.g. --set shield_delta=0.01).

    python uuvsim/scripts/tune_planners.py --policy rh --budget 0.5
    python uuvsim/scripts/tune_planners.py --policy mcts --budget 0.5 --trials 24 --ms-budget 60
    python uuvsim/scripts/tune_planners.py --policy rh --q 1/3 --set stay_no_slip=true

Clearance mission (--objective mission): rank by success rate, then median
time to complete, among settings meeting the strike budget. The space
"dest-mission" tunes the mission cost weights and the destination planner:

    python uuvsim/scripts/tune_planners.py --policy dest --space dest-mission --setup mission \
        --objective mission --budget 0.1 --horizon 600 --episodes 16
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import random
from fractions import Fraction

import numpy as np

import uuvsim
from uuvsim.stats import mean_ci

SPACES = {
    "dest-mission": {"lambda_clear": [20.0, 50.0, 100.0], "lambda_exp": [1.0, 5.0],
                     "lambda_move": [0.0, 0.5, 2.0], "mission_reward": [100.0, 200.0, 500.0],
                     "dest_horizon": [30, 50]},
    # beyond the edges of dest-mission: 3 x 2 x 2 x 2 = 24 x lambda_exp fixed 5
    "dest-mission-wide": {"lambda_clear": [100.0, 200.0, 400.0], "lambda_exp": [5.0],
                          "lambda_move": [0.0, 0.5], "mission_reward": [500.0, 1000.0],
                          "dest_horizon": [50, 80]},
    "rh": {"rh_depth": [1, 2, 3], "rh_samples": [3, 6, 12]},
    "greedy": {"rh_samples": [3, 6, 12, 24]},
    "mcts": {"mcts_sims": [400, 800, 1600], "ucb_c": [0.3, 1.0, 3.0], "pw_k": [1.0, 2.0, 4.0],
             "rollout_depth": [0, 3, 6], "mcts_depth": [12, 25]},
}


def parse_value(v):
    for cast in (int, float):
        try:
            return cast(v)
        except ValueError:
            pass
    return {"true": True, "false": False}.get(v.lower(), v)


def disc_strikes(log, beta):
    inc = np.diff(log["mine_strikes"])
    return float((beta ** np.arange(len(inc))) @ inc)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", default="rh", choices=["rh", "greedy", "mcts", "dest", "lawnmower"])
    ap.add_argument("--space", default=None, help="search space name (default: the policy's own)")
    ap.add_argument("--setup", default=None, help="named setup (uuvsim.setups); overrides --q")
    ap.add_argument("--objective", default="map", choices=["map", "mission"],
                    help="map: best map error; mission: best success rate, then median time to complete")
    ap.add_argument("--budget", type=float, required=True, help="D: max E[sum_t beta^t mine strikes]")
    ap.add_argument("--conservative", action="store_true", help="require the upper 95%% CI <= D, not the mean")
    ap.add_argument("--ms-budget", type=float, default=None, help="max planning ms per step (compute budget)")
    ap.add_argument("--ms-cap", type=float, default=300.0,
                    help="skip settings whose 20-step probe exceeds this ms/step (practical cap so one "
                         "setting cannot take hours; 0 = no cap). Skipped settings are reported.")
    ap.add_argument("--trials", type=int, default=0, help="random search over the space (0 = full grid)")
    ap.add_argument("--particles", type=int, nargs="+", default=[200])
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--horizon", type=int, default=200)
    ap.add_argument("--q", nargs="+", default=["0.9", "0.05", "0.05"], help="iid prior; '1/3' = uniform")
    ap.add_argument("--episodes", type=int, default=16)
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="fixed Config overrides")
    ap.add_argument("--threads", type=int, default=os.cpu_count())
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/tuning")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    q = [float(Fraction(v)) for v in args.q]
    q = [] if len(q) == 1 else q
    space = {**SPACES[args.space or args.policy], "particles": args.particles}
    keys = list(space)
    grid = list(itertools.product(*[space[k] for k in keys]))
    if args.trials and args.trials < len(grid):
        grid = random.Random(args.seed).sample(grid, args.trials)
    seeds = [50_000 + args.seed * 1000 + e for e in range(args.episodes)]

    rows = []
    print(f"tuning {args.policy}: {len(grid)} settings x {args.episodes} episodes, budget D={args.budget}"
          f"{' (upper CI)' if args.conservative else ''}{f', <= {args.ms_budget} ms/step' if args.ms_budget else ''}\n")
    from uuvsim.setups import SETUPS, apply_mission_defaults

    given = {kv.split("=", 1)[0] for kv in args.set} | set(keys) | set(SETUPS[args.setup] if args.setup else ())

    def new_config(**kw):
        if args.setup:
            c = uuvsim.Config(**{**SETUPS[args.setup], **kw})
        else:
            c = uuvsim.Config(q=q, **kw)
        return c

    for vals in grid:
        cfg = new_config(n=args.n, horizon=args.horizon)
        for kv in args.set:
            k, v = kv.split("=", 1)
            setattr(cfg, k, parse_value(v))
        setting = dict(zip(keys, vals))
        for k, v in setting.items():
            setattr(cfg, k, v)
        apply_mission_defaults(cfg, given)
        cfg.validate()
        if args.ms_cap > 0:
            probe = new_config(n=cfg.n, particles=cfg.particles, horizon=20)
            for k, v in setting.items():
                setattr(probe, k, v)
            for kv in args.set:
                k, v = kv.split("=", 1)
                setattr(probe, k, parse_value(v))
            apply_mission_defaults(probe, given)
            pl = uuvsim.run_batch(probe, "rbpf", args.policy, [seeds[0]], threads=1)[0]
            probe_ms = float(pl["plan_ms"][1:].mean())
            if probe_ms > args.ms_cap:
                rows.append({"setting": setting, "skipped": True, "probe_ms": probe_ms, "feasible": False})
                print(f"  SKIP {setting}  probe {probe_ms:.0f} ms/step > cap {args.ms_cap:.0f}")
                continue
        logs = uuvsim.run_batch(cfg, "rbpf", args.policy, seeds, threads=args.threads)
        ds = mean_ci([disc_strikes(l, cfg.beta) for l in logs])
        hm = mean_ci([l["hamming"][-1] for l in logs])
        J = mean_ci([l["disc_cost"][-1] for l in logs])
        ms = float(np.mean([l["plan_ms"][1:].mean() for l in logs]))
        safe_val = ds[0] + ds[1] if args.conservative else ds[0]
        feasible = safe_val <= args.budget and (args.ms_budget is None or ms <= args.ms_budget)
        success = float(np.mean([l["complete"][-1] for l in logs]))
        t_done = [len(l["t"]) - 1 for l in logs if l["complete"][-1]]
        t_med = float(np.median(t_done)) if t_done else float("inf")
        rows.append({"setting": setting, "disc_strikes": ds, "hamming": hm, "J": J, "plan_ms": ms,
                     "feasible": feasible, "success": success, "t_complete_median": t_med,
                     "mine_strikes": float(np.mean([l["mine_strikes"][-1] for l in logs])),
                     "obj_occupancy": float(np.mean([l["obj_occupancy"][-1] for l in logs]))})
        print(f"  {'OK ' if feasible else '-- '}{setting}  disc strikes {ds[0]:.3f}±{ds[1]:.3f}  "
              f"map err {hm[0]:.1f}±{hm[1]:.1f}  J {J[0]:.1f}  {ms:.1f} ms"
              + (f"  success {100 * success:.0f}%  median t {t_med:.0f}" if args.objective == "mission" else ""),
              flush=True)

    if args.objective == "mission":
        key = lambda r: (-r["success"], r["t_complete_median"], r["disc_strikes"][0])  # noqa: E731
    else:
        key = lambda r: (r["hamming"][0], r["J"][0])  # noqa: E731
    feas = sorted([r for r in rows if r["feasible"] and not r.get("skipped")], key=key)
    print("\nranking (feasible only): " + ("success rate, then median time to complete" if args.objective == "mission" else "map error, then J as a secondary column"))
    print(f"{'#':>3}  {'success':>8} {'t med':>6}  {'map err':>12}  {'J':>9}  {'disc strikes':>13}  {'ms':>6}  setting")
    for i, r in enumerate(feas[:10]):
        print(f"{i + 1:>3}  {100 * r['success']:>7.0f}% {r['t_complete_median']:>6.0f}  "
              f"{r['hamming'][0]:>7.1f}±{r['hamming'][1]:<4.1f}  {r['J'][0]:>9.1f}  "
              f"{r['disc_strikes'][0]:>7.3f}±{r['disc_strikes'][1]:<5.3f}  {r['plan_ms']:>6.1f}  {r['setting']}")
    if not feas:
        print("  none: no setting meets the budget (lower the strike risk or relax D)")

    qs = args.setup or ("uniform" if not q else "q" + "-".join(args.q))
    out = os.path.join(args.out, f"tune_{args.policy}_{args.space or args.policy}_n{args.n}_{qs}_{args.objective}.json")
    with open(out, "w") as fh:
        json.dump({"args": vars(args), "rows": rows, "best": feas[0] if feas else None}, fh, indent=1)
    print(f"\n  wrote {out}")


if __name__ == "__main__":
    main()
