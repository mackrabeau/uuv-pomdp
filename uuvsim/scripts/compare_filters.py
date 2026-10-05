"""Approximation error of the scalable filters vs. the exact belief.

On grids small enough for the exact joint filter, run the factored filter
and the RBPF (several K) on the SAME action/observation streams and measure,
at every step,

    pos_tv   total variation between position marginals
    cell_tv  mean over cells of TV between label marginals

Default grid n=4, L=2, r=1: the 2x2 interior shares one boundary pattern, so
the position is genuinely ambiguous. (On 3x3 with r=1 every cell has a unique
pattern and position is revealed by the observation alone.)

    python uuvsim/scripts/compare_filters.py --episodes 50 --steps 40
    python uuvsim/scripts/compare_filters.py --wandb
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np

import uuvsim
from uuvsim.plots import ordinal_colors, plot_curves


def tv(a, b):
    return 0.5 * np.abs(a - b).sum()


def run(args):
    cfg = uuvsim.Config(n=args.n, L=args.L, r=args.r, slip=args.slip, eps=args.eps, p0=args.p0,
                        boundary=args.boundary)
    states = uuvsim.exact_state_count(cfg)
    print(f"exact state space |X| = {states:,}")
    model = uuvsim.Model(cfg)
    filters = ["factored"] + [f"rbpf-K{k}" for k in args.particles]
    res = {f: {"pos_tv": np.zeros((args.episodes, args.steps + 1)),
               "cell_tv": np.zeros((args.episodes, args.steps + 1))} for f in filters}

    for e in range(args.episodes):
        rng = np.random.default_rng(args.seed + e)
        true_map = model.sample_map(int(rng.integers(2**62)))
        pos = cfg.p0
        exact = uuvsim.Belief(model, "exact", cfg.p0)
        approx = {}
        for f in filters:
            if f == "factored":
                approx[f] = uuvsim.Belief(model, "factored", cfg.p0)
            else:
                k = int(f.split("K")[1])
                c = uuvsim.Config(**{**_cfg_kwargs(cfg), "particles": k})
                approx[f] = (uuvsim.Belief(uuvsim.Model(c), "rbpf", cfg.p0, seed=args.seed * 1000 + e))
        for t in range(args.steps + 1):
            if t > 0:
                a = int(rng.integers(9))
                pos = model.sample_next(pos, a, int(rng.integers(2**62)))
                y = model.sample_observation(true_map, pos, int(rng.integers(2**62)))
                exact.update(a, y)
                for b in approx.values():
                    b.update(a, y)
            pe, ce = exact.pos_marginal(), exact.cell_marginals()
            for f, b in approx.items():
                res[f]["pos_tv"][e, t] = tv(pe, b.pos_marginal())
                res[f]["cell_tv"][e, t] = 0.5 * np.abs(ce - b.cell_marginals()).sum(axis=-1).mean()
    return cfg, res


def _cfg_kwargs(cfg):
    d = cfg.to_dict()
    d["info"] = uuvsim.InfoMeasure.Rao if d["info"] == "rao" else uuvsim.InfoMeasure.Shannon
    return d


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--L", type=int, default=2)
    ap.add_argument("--r", type=int, default=1)
    ap.add_argument("--slip", type=float, default=0.2)
    ap.add_argument("--eps", type=float, default=0.1)
    ap.add_argument("--p0", type=int, default=5)
    ap.add_argument("--boundary", default="clip", choices=["clip", "water"],
                    help="water: grid edge no longer reveals position (allows n=3 toy grids)")
    ap.add_argument("--episodes", type=int, default=30)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--particles", type=int, nargs="+", default=[10, 50, 200, 1000])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/filters")
    ap.add_argument("--wandb", action="store_true", help="log curves + summary to wandb")
    ap.add_argument("--project", default="uuv-pomdp")
    args = ap.parse_args()

    cfg, res = run(args)
    os.makedirs(args.out, exist_ok=True)

    print(f"\n{'filter':<14}{'mean pos TV':>14}{'mean cell TV':>14}{'max pos TV':>12}")
    summary = {}
    for f, d in res.items():
        summary[f] = {"mean_pos_tv": float(d["pos_tv"].mean()), "mean_cell_tv": float(d["cell_tv"].mean()),
                      "max_pos_tv": float(d["pos_tv"].max())}
        print(f"{f:<14}{summary[f]['mean_pos_tv']:>14.4f}{summary[f]['mean_cell_tv']:>14.4f}"
              f"{summary[f]['max_pos_tv']:>12.4f}")
    tag = f"n{args.n}_L{args.L}_r{args.r}_{args.boundary}"
    with open(os.path.join(args.out, f"filter_error_{tag}.json"), "w") as fh:
        json.dump({"config": vars(args), "summary": summary}, fh, indent=2)
    plot_curves(res, ["pos_tv", "cell_tv"], os.path.join(args.out, f"filter_error_{tag}.png"),
                labels={"pos_tv": "position marginal TV vs exact", "cell_tv": "mean cell-marginal TV vs exact"},
                ordinal=ordinal_colors([f for f in res if f.startswith("rbpf")]), nonneg=("pos_tv", "cell_tv"))

    if args.wandb:
        import wandb

        wb = wandb.init(project=args.project, job_type="filter-error", config=vars(args))
        for t in range(args.steps + 1):
            wandb.log({f"{f}/{m}": float(res[f][m][:, t].mean()) for f in res for m in ("pos_tv", "cell_tv")},
                      step=t)
        wb.summary.update({f"{f}/{k}": v for f, s in summary.items() for k, v in s.items()})
        wb.finish()


if __name__ == "__main__":
    main()
