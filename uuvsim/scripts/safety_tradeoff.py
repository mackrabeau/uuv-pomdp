"""Safety vs exploration: sweep the strike cost.

The paper's safety cost (eq. 20) charges proximity to hazards. With the
uniform prior two thirds of cells are hazards, so proximity is almost
unavoidable and the planners still drive ONTO mines. The strike cost adds a
large penalty for occupying a mine/object cell. Raising it should drive
strikes to ~0, at some price in mapping. This script draws that trade-off
(one curve per policy), on paired seeds.

    python uuvsim/scripts/safety_tradeoff.py
    python uuvsim/scripts/safety_tradeoff.py --strikes 0 30 100 300 1000 3000 --policies rh mcts
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np

import uuvsim
from uuvsim.plots import _style, color_for
from uuvsim.stats import mean_ci


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--slip", type=float, default=0.1)
    ap.add_argument("--horizon", type=int, default=200)
    ap.add_argument("--episodes", type=int, default=16)
    ap.add_argument("--policies", nargs="+", default=["greedy", "rh", "mcts"])
    ap.add_argument("--strikes", type=float, nargs="+", default=[0, 10, 30, 100, 300, 1000])
    ap.add_argument("--q", type=float, nargs="+", default=None,
                    help="map prior q(l), iid over cells (default uniform 1/L)")
    ap.add_argument("--tag", default="")
    ap.add_argument("--replot", default=None, help="re-draw from a saved results .json")
    ap.add_argument("--obj-ratio", type=float, default=0.1, help="strike_obj = ratio * strike_mine")
    ap.add_argument("--threads", type=int, default=os.cpu_count())
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/safety")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    if args.replot:
        with open(args.replot) as fh:
            saved = json.load(fh)
        a = argparse.Namespace(**saved["args"])
        plot(saved["rows"], a, args.replot.replace(".json", ".png"))
        return

    seeds = [args.seed + e for e in range(args.episodes)]
    rows = []
    print(f"{'policy':<8}{'strike':>8}{'mine strikes':>16}{'obj strikes':>14}{'hamming':>14}{'msee_pos':>10}"
          f"{'still %':>9}")
    for pol in args.policies:
        for s in args.strikes:
            cfg = uuvsim.Config(n=args.n, slip=args.slip, horizon=args.horizon, strike_mine=s,
                                strike_obj=args.obj_ratio * s, q=args.q or [])
            logs = uuvsim.run_batch(cfg, "rbpf", pol, seeds, threads=args.threads)
            ms = [l["mine_strikes"][-1] for l in logs]
            os_ = [l["obj_strikes"][-1] for l in logs]
            hm = [l["hamming"][-1] for l in logs]
            mp = [l["msee_pos"][-1] for l in logs]
            # fraction of steps the UUV did not change cell (refusing to explore)
            still = [float(np.mean(np.diff(l["true_pos"]) == 0)) for l in logs]
            r = {"policy": pol, "strike_mine": s, "mine_strikes": mean_ci(ms), "obj_strikes": mean_ci(os_),
                 "hamming": mean_ci(hm), "msee_pos": mean_ci(mp), "still": float(np.mean(still))}
            rows.append(r)
            print(f"{pol:<8}{s:>8g}{r['mine_strikes'][0]:>10.2f} ±{r['mine_strikes'][1]:<4.1f}"
                  f"{r['obj_strikes'][0]:>8.2f} ±{r['obj_strikes'][1]:<4.1f}"
                  f"{r['hamming'][0]:>8.1f} ±{r['hamming'][1]:<4.1f}{r['msee_pos'][0]:>10.3f}{100 * r['still']:>8.0f}%")

    with open(os.path.join(args.out, f"safety_n{args.n}{args.tag}.json"), "w") as fh:
        json.dump({"args": vars(args), "rows": rows}, fh, indent=2)
    plot(rows, args, os.path.join(args.out, f"safety_n{args.n}{args.tag}.png"))


def plot(rows, args, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    _style(ax)
    for pol in args.policies:
        rs = [r for r in rows if r["policy"] == pol]
        x = [r["mine_strikes"][0] for r in rs]
        y = [r["hamming"][0] for r in rs]
        c = color_for(pol)
        ax.errorbar(x, y, xerr=[r["mine_strikes"][1] for r in rs], yerr=[r["hamming"][1] for r in rs],
                    color=c, linewidth=2, marker="o", markersize=7, capsize=3, label=pol)
        picks = {id(r): r for r in rs[:: max(1, len(rs) // 3)] + [rs[-1]]}.values()
        for r in picks:
            ax.annotate(f"{r['strike_mine']:g}", (r["mine_strikes"][0], r["hamming"][0]), textcoords="offset points",
                        xytext=(6, 4), fontsize=8, color="#52514e")
    ax.set_xscale("symlog", linthresh=1)
    ax.set_xlabel(f"mine strikes per episode (T={args.horizon})", fontsize=9, color="#52514e")
    ax.set_ylabel(r"final map error $\mathbb{E}[d_H(M,M^*)]$", fontsize=9, color="#52514e")
    qs = "uniform" if not getattr(args, "q", None) else "q=(" + ", ".join(f"{v:g}" for v in args.q) + ")"
    ax.set_title(f"safety vs mapping, n={args.n}, {qs} (labels: strike cost)", fontsize=10)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    print(f"  wrote {path}")


if __name__ == "__main__":
    main()
