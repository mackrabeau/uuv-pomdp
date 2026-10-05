"""Learn the leaf evaluator V_theta(pi) by fitted value iteration.

Loop (approximate policy iteration, AlphaZero/TD-Gammon flavoured):
  1. play episodes with the receding-horizon planner, using the current
     V_theta at its leaves (iteration 0: no evaluator)
  2. regress V_theta(pi_t) onto n-step bootstrapped targets
         G_t = sum_{k<n} beta^k c_{t+k} + beta^n V_theta(pi_{t+n})
     where c is the paper's stage cost; targets are recomputed with the
     current net every epoch
  3. export the weights for the C++ planners and evaluate

V_theta approximates the optimal value function whose existence and
continuity on Pi is Theorem 2.2. Training data is augmented with the 8
symmetries of the square (the model is exactly D4-invariant), and episodes
mix grid sizes so the fully-convolutional net sees several scales.

    python uuvsim/scripts/train_value.py                          # defaults
    python uuvsim/scripts/train_value.py --iters 8 --episodes 128 --wandb
    python uuvsim/scripts/train_value.py --sizes 16 20 24 --eval-sizes 20 32

Uses CUDA for training when available; data generation and evaluation run in
the C++ core on CPU threads.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

import uuvsim
from uuvsim.valuenet import ValueCNN, d4, export


# ---------------------------------------------------------------- data

def make_config(args, n, net_path=None, horizon=None):
    cfg = uuvsim.Config(n=n, r=args.r, slip=args.slip, horizon=horizon or args.horizon,
                        particles=args.particles, rh_depth=args.play_depth, rh_samples=args.rh_samples)
    if net_path:
        cfg.eval, cfg.value_net = "net", net_path
    return cfg


def play(args, net_path, it, pool):
    """Run episodes in lockstep; return [{n, x (T+1,C,n,n) f16, cost (T,)}]."""
    rng = random.Random(args.seed * 7919 + it)
    eps = []
    for e in range(args.episodes):
        n = rng.choice(args.sizes)
        cfg = make_config(args, n, net_path)
        cfg.p0 = rng.randrange(n * n)  # varied starts -> more diverse beliefs
        eps.append(uuvsim.Episode(cfg, "rbpf", "rh", seed=10_000 * (it + 1) + e))
    feats = [[e.features().astype(np.float16)] for e in eps]
    for _ in range(args.horizon):
        list(pool.map(lambda e: e.step(), eps))
        for e, f in zip(eps, feats):
            f.append(e.features().astype(np.float16))
    out = []
    for e, f in zip(eps, feats):
        log = e.log()
        out.append({"n": e.features().shape[-1], "x": np.stack(f), "cost": log["cost"][1:].astype(np.float32),
                    "disc_cost": float(log["disc_cost"][-1]), "hamming": float(log["hamming"][-1])})
    return out


@torch.no_grad()
def values(model, x, device, chunk=256):
    vs = []
    for i in range(0, len(x), chunk):
        vs.append(model(torch.from_numpy(x[i:i + chunk]).float().to(device)).cpu())
    return torch.cat(vs).numpy()


def nstep_targets(model, ep, nstep, beta, device):
    v = values(model, ep["x"], device)  # (T+1,)
    c = ep["cost"]                         # (T,)
    T = len(c)
    disc = beta ** np.arange(nstep + 1)
    G = np.empty(T, dtype=np.float32)
    for t in range(T):
        m = min(nstep, T - t)
        G[t] = float(disc[:m] @ c[t:t + m]) + disc[m] * v[t + m]
    return G


# ---------------------------------------------------------------- training

def fit(model, buffer, args, device, opt):
    model.train()
    losses = []
    for epoch in range(args.epochs):
        model.eval()
        targets = [nstep_targets(model, ep, args.nstep, args.beta, device) for ep in buffer]
        model.train()
        # minibatches must share a grid size
        by_n = {}
        for ei, ep in enumerate(buffer):
            for t in range(len(ep["cost"])):
                by_n.setdefault(ep["n"], []).append((ei, t))
        batches = []
        for n, idx in by_n.items():
            random.shuffle(idx)
            batches += [idx[i:i + args.batch] for i in range(0, len(idx), args.batch)]
        random.shuffle(batches)
        ep_loss = 0.0
        for b in batches:
            x = torch.from_numpy(np.stack([buffer[ei]["x"][t] for ei, t in b])).float().to(device)
            y = torch.tensor([targets[ei][t] for ei, t in b], dtype=torch.float32, device=device)
            x = d4(x, random.randrange(8))
            loss = torch.nn.functional.smooth_l1_loss(model(x) / args.target_scale, y / args.target_scale)
            opt.zero_grad()
            loss.backward()
            opt.step()
            ep_loss += loss.item() * len(b)
        losses.append(ep_loss / sum(len(b) for b in batches))
    model.eval()
    return losses


def evaluate(args, net_path, pool):
    """rh + net (depth eval_depth) vs. the best plain planner (rh depth
    eval_depth_none, no evaluator), same seeds, at each eval size."""
    res = {}
    for n in args.eval_sizes:
        seeds = [900_000 + s for s in range(args.eval_episodes)]
        for name, path, depth in (("none", None, args.eval_depth_none), ("net", net_path, args.eval_depth)):
            cfg = make_config(args, n, path, horizon=args.eval_horizon)
            cfg.rh_depth = depth
            logs = uuvsim.run_batch(cfg, "rbpf", "rh", seeds, threads=args.threads)
            res[f"n{n}/{name}/disc_cost"] = float(np.mean([l["disc_cost"][-1] for l in logs]))
            res[f"n{n}/{name}/hamming"] = float(np.mean([l["hamming"][-1] for l in logs]))
            res[f"n{n}/{name}/mine_exposure"] = float(np.mean([l["mine_exposure"][-1] for l in logs]))
            res[f"n{n}/{name}/plan_ms"] = float(np.mean([l["plan_ms"][1:].mean() for l in logs]))
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--iters", type=int, default=5)
    ap.add_argument("--episodes", type=int, default=48, help="episodes played per iteration")
    ap.add_argument("--sizes", type=int, nargs="+", default=[12, 16, 20, 24])
    ap.add_argument("--horizon", type=int, default=150)
    ap.add_argument("--r", type=int, default=2)
    ap.add_argument("--slip", type=float, default=0.1)
    ap.add_argument("--particles", type=int, default=100)
    ap.add_argument("--play-depth", type=int, default=1, help="rh depth while generating data")
    ap.add_argument("--rh-samples", type=int, default=6)
    ap.add_argument("--beta", type=float, default=0.98, help="must match Config.beta")
    ap.add_argument("--nstep", type=int, default=20)
    ap.add_argument("--keep-iters", type=int, default=2, help="replay buffer: last k iterations")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--channels", type=int, default=16)
    ap.add_argument("--target-scale", type=float, default=20.0)
    ap.add_argument("--eval-sizes", type=int, nargs="+", default=[20, 32])
    ap.add_argument("--eval-episodes", type=int, default=16)
    ap.add_argument("--eval-horizon", type=int, default=200)
    ap.add_argument("--eval-depth", type=int, default=1, help="rh depth with the net (1 = TD-Gammon style)")
    ap.add_argument("--eval-depth-none", type=int, default=2, help="rh depth of the no-evaluator baseline")
    ap.add_argument("--threads", type=int, default=os.cpu_count())
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="models")
    ap.add_argument("--wandb", action="store_true")
    ap.add_argument("--project", default="uuv-pomdp")
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.out, exist_ok=True)
    model = ValueCNN(channels=args.channels).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    wb = None
    if args.wandb:
        import wandb

        wb = wandb.init(project=args.project, job_type="train-value", config=vars(args))

    print(f"device={device}  params={sum(p.numel() for p in model.parameters())}")
    history, iters_data = [], []
    net_path = None
    with ThreadPoolExecutor(max_workers=args.threads) as pool:
        for it in range(args.iters):
            t0 = time.time()
            data = play(args, net_path, it, pool)
            t_play = time.time() - t0
            iters_data = (iters_data + [data])[-args.keep_iters:]
            buffer = [ep for d in iters_data for ep in d]
            t0 = time.time()
            losses = fit(model, buffer, args, device, opt)
            t_fit = time.time() - t0
            # unique file per iteration (the C++ side caches nets by path)
            net_path = os.path.abspath(os.path.join(args.out, f"value_it{it}.bin"))
            export(model, net_path)
            export(model, os.path.join(args.out, "value_latest.bin"))
            model.to(device)
            t0 = time.time()
            ev = evaluate(args, net_path, pool)
            t_eval = time.time() - t0
            rec = {"iter": it, "loss": losses[-1], "play_disc_cost": float(np.mean([e["disc_cost"] for e in data])),
                   "play_hamming": float(np.mean([e["hamming"] for e in data])), **ev,
                   "t_play": t_play, "t_fit": t_fit, "t_eval": t_eval}
            history.append(rec)
            evs = "  ".join(f"n{n}: none {ev[f'n{n}/none/disc_cost']:.1f} -> net {ev[f'n{n}/net/disc_cost']:.1f}"
                            for n in args.eval_sizes)
            print(f"iter {it}: loss {losses[0]:.4f}->{losses[-1]:.4f}  play cost {rec['play_disc_cost']:.1f}  "
                  f"| eval disc_cost {evs}  | {t_play:.0f}s play {t_fit:.0f}s fit {t_eval:.0f}s eval")
            if wb is not None:
                wb.log(rec, step=it)
            with open(os.path.join(args.out, "history.json"), "w") as fh:
                json.dump({"args": vars(args), "history": history}, fh, indent=2)
    if wb is not None:
        wb.finish()
    print(f"final weights: {os.path.join(args.out, 'value_latest.bin')}")


if __name__ == "__main__":
    main()
