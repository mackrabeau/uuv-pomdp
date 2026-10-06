"""Constrained safety: per-step shield (A) vs Lagrangian constrained POMDP (B).

Mines are the critical failure; objects stay in the cost (proximity lambda_obj
and strike_obj) but are not constrained.

  (A) shield     only actions with P(next cell is a mine) <= delta, with the
                 probability evaluated on the joint (particle) belief. Expected
                 discounted mine strikes are then <= delta * sum_t beta^t ~ 50 delta.
  (B) Lagrangian minimise J subject to E[sum_t beta^t strikes] <= D. The mine
                 strike weight becomes a multiplier mu, set by dual ascent over
                 batches of training episodes (log-space update
                 mu <- mu * exp(eta (C_hat / D - 1))), then frozen and
                 evaluated on held-out seeds. D is matched to the shield's
                 budget: D = delta * sum_t beta^t.

Cost variants (Q3: should mine safety be in the cost as well as the constraint?):
  full      lambda_mine (proximity) and strike_mine in the cost
  prox      proximity only (no mine strike weight)
  none      no mine terms in the cost (constraint only)

References rows: "weights" (strike_mine=300, no constraint), "weights-marginal"
(same, safety on marginals) and "unsafe" (no mine terms, no constraint).

    python uuvsim/scripts/safety_constraints.py                     # sparse prior, rh
    python uuvsim/scripts/safety_constraints.py --q 1/3 --deltas 0.01
    python uuvsim/scripts/safety_constraints.py --stay-no-slip
"""

from __future__ import annotations

import argparse
import json
import math
import os
from fractions import Fraction

import numpy as np

import uuvsim
from uuvsim.stats import mean_ci, paired_diff

COST_VARIANTS = {
    "full": {"lambda_mine": 3.0, "strike_mine": 300.0},
    "prox": {"lambda_mine": 3.0, "strike_mine": 0.0},
    "none": {"lambda_mine": 0.0, "strike_mine": 0.0},
}


def parse_q(vals):
    if vals is None:
        return []
    q = [float(Fraction(v)) for v in vals]
    if len(q) == 1:  # "1/3" -> uniform shorthand
        return []
    return q


def base_config(args, **over):
    cfg = uuvsim.Config(n=args.n, slip=args.slip, horizon=args.horizon, q=parse_q(args.q),
                        stay_no_slip=args.stay_no_slip, objects_block=args.objects_block,
                        lambda_obj=1.0, strike_obj=30.0)
    for k, v in over.items():
        setattr(cfg, k, v)
    cfg.validate()
    return cfg


def disc_strikes(log, beta):
    inc = np.diff(log["mine_strikes"])  # strike at step t -> t+1
    return float((beta ** np.arange(len(inc))) @ inc)


def run(args, cfg, seeds):
    logs = uuvsim.run_batch(cfg, "rbpf", args.policy, seeds, threads=args.threads)
    return {
        "mine_strikes": [l["mine_strikes"][-1] for l in logs],
        "disc_strikes": [disc_strikes(l, cfg.beta) for l in logs],
        "obj_strikes": [l["obj_strikes"][-1] for l in logs],
        "obj_occupancy": [l["obj_occupancy"][-1] for l in logs],
        "hamming": [l["hamming"][-1] for l in logs],
        "msee_pos": [l["msee_pos"][-1] for l in logs],
        "risk": [float(np.sum(l["p_strike"])) for l in logs],  # expected strikes under the belief
        "still": [float(np.mean(np.diff(l["true_pos"]) == 0)) for l in logs],
    }


def dual_ascent(args, D, cost_over):
    """(B) tune the mine-strike multiplier mu so that E[disc. strikes] ~ D."""
    mu, trace = args.mu0, []
    for it in range(args.dual_iters):
        seeds = [10_000 + 1000 * it + s for s in range(args.dual_episodes)]
        cfg = base_config(args, **{**cost_over, "strike_mine": cost_over["strike_mine"] + mu})
        r = run(args, cfg, seeds)
        c_hat = float(np.mean(r["disc_strikes"] if args.dual_signal == "true" else
                              [x for x in r["risk"]]))
        trace.append({"iter": it, "mu": mu, "C_hat": c_hat})
        mu = float(np.clip(mu * math.exp(args.eta * (c_hat / D - 1.0)), 1e-2, 1e6))
    return mu, trace


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--slip", type=float, default=0.1)
    ap.add_argument("--horizon", type=int, default=200)
    ap.add_argument("--q", nargs="+", default=["0.9", "0.05", "0.05"],
                    help="iid map prior; a single value (e.g. 1/3) means uniform")
    ap.add_argument("--stay-no-slip", action="store_true")
    ap.add_argument("--objects-block", action="store_true", help="objects are obstacles (collisions)")
    ap.add_argument("--policy", default="rh")
    ap.add_argument("--deltas", type=float, nargs="+", default=[0.1, 0.01, 0.001])
    ap.add_argument("--variants", nargs="+", default=["full", "prox", "none"], choices=list(COST_VARIANTS))
    ap.add_argument("--episodes", type=int, default=16, help="held-out evaluation episodes")
    ap.add_argument("--dual-iters", type=int, default=8)
    ap.add_argument("--dual-episodes", type=int, default=16)
    ap.add_argument("--dual-signal", default="true", choices=["true", "belief"],
                    help="dual update on realised strikes (the constraint) or on belief risk (lower variance)")
    ap.add_argument("--mu0", type=float, default=30.0)
    ap.add_argument("--eta", type=float, default=0.5)
    ap.add_argument("--skip-lagrangian", action="store_true")
    ap.add_argument("--threads", type=int, default=os.cpu_count())
    ap.add_argument("--out", default="results/constraints")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    beta = uuvsim.Config().beta
    horizon_mass = sum(beta**t for t in range(args.horizon))
    seeds = list(range(args.episodes))  # held-out, shared by every row (paired)
    rows = []

    def record(name, family, cfg_over, extra=None):
        r = run(args, base_config(args, **cfg_over), seeds)
        rows.append({"name": name, "family": family, "cfg": cfg_over, **(extra or {}), "raw": r})
        ms, ds, hm = mean_ci(r["mine_strikes"]), mean_ci(r["disc_strikes"]), mean_ci(r["hamming"])
        print(f"{name:<34} strikes {ms[0]:6.2f} ±{ms[1]:<5.2f} disc {ds[0]:6.3f} ±{ds[1]:<5.3f} "
              f"obj {np.mean(r['obj_strikes']):5.2f} (on {np.mean(r['obj_occupancy']):5.1f})  map err {hm[0]:6.1f} ±{hm[1]:<5.1f} "
              f"pos {np.mean(r['msee_pos']):.3f}  still {100 * np.mean(r['still']):3.0f}%")

    qs = "uniform" if not parse_q(args.q) else "q=" + ",".join(args.q)
    print(f"n={args.n} {qs} policy={args.policy} slip={args.slip} stay_no_slip={args.stay_no_slip} "
          f"T={args.horizon}  (sum beta^t = {horizon_mass:.1f})\n")
    record("unsafe (no mine terms)", "ref", {**COST_VARIANTS["none"]})
    record("weights (strike 300)", "ref", {**COST_VARIANTS["full"]})
    record("weights, marginal safety", "ref", {**COST_VARIANTS["full"], "safety_eval": "marginal"})

    for delta in args.deltas:
        D = delta * horizon_mass
        for v in args.variants:
            record(f"A shield d={delta:g} cost={v}", "A", {**COST_VARIANTS[v], "shield_delta": delta},
                   {"delta": delta, "variant": v})
        if args.skip_lagrangian:
            continue
        for v in args.variants:
            mu, trace = dual_ascent(args, D, COST_VARIANTS[v])
            over = {**COST_VARIANTS[v], "strike_mine": COST_VARIANTS[v]["strike_mine"] + mu}
            record(f"B lagr D={D:.3g} cost={v} mu={mu:.3g}", "B", over,
                   {"D": D, "delta": delta, "variant": v, "mu": mu, "trace": trace})

    # paired differences vs the weights-only reference
    ref = next(r for r in rows if r["name"].startswith("weights (strike"))
    print("\npaired difference vs 'weights (strike 300)': mine strikes, map error  (* = 95% CI excludes 0)")
    for r in rows:
        if r is ref:
            continue
        a = paired_diff(r["raw"]["mine_strikes"], ref["raw"]["mine_strikes"])
        b = paired_diff(r["raw"]["hamming"], ref["raw"]["hamming"])
        print(f"  {r['name']:<34} {a['diff']:+7.2f} ±{a['ci']:<5.2f}{'*' if a['significant'] else ' '}"
              f" {b['diff']:+8.1f} ±{b['ci']:<5.1f}{'*' if b['significant'] else ' '}")

    tag = ("_uniform" if not parse_q(args.q) else "_q" + "-".join(args.q)) + ("_hold" if args.stay_no_slip else "") + ("_block" if args.objects_block else "")
    out = os.path.join(args.out, f"constraints_n{args.n}{tag}.json")
    with open(out, "w") as fh:
        json.dump({"args": vars(args), "rows": rows}, fh, indent=1)
    print(f"\n  wrote {out}")


if __name__ == "__main__":
    main()
