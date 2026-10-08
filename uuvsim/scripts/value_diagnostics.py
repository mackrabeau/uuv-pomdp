"""How well does a value net predict the realised discounted cost-to-go?

Plays fresh episodes (no net in the loop, so the planner cannot steer toward
the net's errors), then compares V_theta(pi_t) with the realised return
sum_k beta^k c_{t+k} for early t (the horizon is long enough that truncation
is small). Run this before trusting a net inside a planner: a planner
exploits value errors. Target (TODO 1): corr > 0.9.

Two-head (v2) nets are scored per head and scalarised:
    R  cost without the mine-strike term   c_R = cost - strike_mine * p_strike
    C  expected mine strikes               c_C = p_strike
    V  V_R + strike_mine * V_C  vs the full cost
One-head (v1) nets are scored on the full cost only.

    python uuvsim/scripts/value_diagnostics.py models/gpu/value_best.bin --sizes 20 40
    python uuvsim/scripts/value_diagnostics.py net.bin --policy rh --setup uniform
"""

import argparse
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np

import uuvsim
from uuvsim.setups import SETUPS, make_config


def corr(a, b):
    return float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else float("nan")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("net")
    ap.add_argument("--setup", default="sparse", choices=list(SETUPS))
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    ap.add_argument("--policy", default="mcts", help="planner generating the episodes (no net)")
    ap.add_argument("--sizes", type=int, nargs="+", default=[20, 40])
    ap.add_argument("--episodes", type=int, default=8)
    ap.add_argument("--horizon", type=int, default=250)
    ap.add_argument("--tmax", type=int, default=100, help="evaluate states t < tmax")
    ap.add_argument("--threads", type=int, default=os.cpu_count())
    args = ap.parse_args()

    for n in args.sizes:
        cfg = make_config(args.setup, args.set, n=n, horizon=args.horizon, particles=100, mcts_sims=200,
                          rollout_depth=0, ucb_c=3.0, pw_k=1.0)
        beta, w = cfg.beta, cfg.strike_mine
        eps = [uuvsim.Episode(cfg, "rbpf", args.policy, 700_000 + s) for s in range(args.episodes)]
        X = [[e.features()] for e in eps]
        with ThreadPoolExecutor(args.threads) as pool:
            for _ in range(args.horizon):
                list(pool.map(lambda e: e.step(), eps))
                for e, x in zip(eps, X):
                    x.append(e.features())
        rows = {"R": ([], []), "C": ([], []), "V": ([], [])}
        for e, x in zip(eps, X):
            log = e.log()
            c = log["cost"][1:]
            cc = log["p_strike"][1:]
            disc = beta ** np.arange(len(c))
            for t in range(0, min(args.tmax, len(c)), 3):
                gR = float(disc[: len(c) - t] @ (c[t:] - w * cc[t:]))
                gC = float(disc[: len(c) - t] @ cc[t:])
                h = uuvsim.net_forward_heads(args.net, x[t])
                vr, vc = h[0], (h[1] if len(h) > 1 else 0.0)
                if len(h) > 1:
                    rows["R"][0].append(vr), rows["R"][1].append(gR)
                    rows["C"][0].append(vc), rows["C"][1].append(gC)
                rows["V"][0].append(vr + w * vc), rows["V"][1].append(gR + w * gC)
        for k, (p, g) in rows.items():
            if not p:
                continue
            p, g = np.array(p), np.array(g)
            print(f"n={n} {k}: corr {corr(p, g):.3f}  mean realised {g.mean():.3f}  mean predicted {p.mean():.3f}"
                  f"  RMSE {np.sqrt(((p - g) ** 2).mean()):.3f}")


if __name__ == "__main__":
    main()
