"""How well does a value net predict the realised discounted cost-to-go?

Plays fresh episodes with plain receding horizon, then compares V_theta(pi_t)
with the realised return sum_k beta^k c_{t+k} for early t (the horizon is
long enough that truncation is negligible). Run this before trusting a net
inside a planner: a planner exploits value errors.

    python uuvsim/scripts/value_diagnostics.py models/value_best.bin --sizes 20 32
"""

import argparse
from concurrent.futures import ThreadPoolExecutor

import numpy as np

import uuvsim


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("net")
    ap.add_argument("--sizes", type=int, nargs="+", default=[20, 32])
    ap.add_argument("--episodes", type=int, default=8)
    ap.add_argument("--horizon", type=int, default=250)
    ap.add_argument("--tmax", type=int, default=60, help="evaluate states t < tmax")
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()

    for n in args.sizes:
        cfg = uuvsim.Config(n=n, horizon=args.horizon, particles=100)
        beta = cfg.beta
        eps = [uuvsim.Episode(cfg, "rbpf", "rh", 700_000 + s) for s in range(args.episodes)]
        X = [[e.features()] for e in eps]
        with ThreadPoolExecutor(args.threads) as pool:
            for _ in range(args.horizon):
                list(pool.map(lambda e: e.step(), eps))
                for e, x in zip(eps, X):
                    x.append(e.features())
        pred, true = [], []
        for e, x in zip(eps, X):
            c = e.log()["cost"][1:]
            disc = beta ** np.arange(len(c))
            for t in range(0, args.tmax, 3):
                true.append(float(disc[: len(c) - t] @ c[t:]))
                pred.append(uuvsim.net_forward(args.net, x[t]))
        pred, true = np.array(pred), np.array(true)
        print(f"n={n}: corr {np.corrcoef(pred, true)[0, 1]:.3f}  mean realised {true.mean():.1f}  "
              f"mean predicted {pred.mean():.1f}  RMSE {np.sqrt(((pred - true) ** 2).mean()):.1f}")


if __name__ == "__main__":
    main()
