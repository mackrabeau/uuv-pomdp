"""Two-head value net for MCTS / CC-POMCP, trained on the GPU (step 4).

V_R(pi)  expected discounted cost WITHOUT the mine-strike term
V_C(pi)  expected discounted mine strikes (sum_t beta^t P(strike), the paper's C(b,a))
The planner uses V_R + w V_C at its leaves, w = strike_mine (fixed weight) or
the CC-POMCP multiplier lambda (mcts_cc=true, budget cc_budget).

Loop (fitted value iteration with search-generated data):
  1. self-play: episodes of mixed grid sizes (--sizes) played by MCTS. Before a
     net exists (and for --mix-plain of the episodes) plain MCTS with the fixed
     strike weight and no leaf value; afterwards CC-POMCP with the gated net.
     Data generation is C++ on CPU threads (the bottleneck); training is GPU.
  2. targets per state, per head:
       warm start (--mc-iters): Monte Carlo returns sum_k beta^k c_{t+k}
         (states with >= --mc-tail steps left only, so truncation is small)
       afterwards: n-step TD  sum_{k<n} beta^k c_{t+k} + beta^n V_target(pi_{t+n})
         with a target network frozen at the start of the iteration
     c_R = cost - strike_mine * p_strike, c_C = p_strike (belief-expected).
  3. optional ranking loss (--rank-weight): at recorded root decisions the
     search's Q values order the actions; the net must reproduce that order
     from one sampled child belief per action (listwise softmax loss,
     temperature = spread of the search Q's).
  4. gating: the candidate plays fixed seeds (CC-POMCP + net, --gate-size); it
     replaces the play net if its map error is lower and its discounted
     strikes stay within the budget.
  5. held-out test at the end (fresh seeds, --test-sizes) against rh depth 2
     (no net), rh 1/2 + net, MCTS shield-only + net, CC-POMCP + net.

Every 8 symmetries of the square are used for augmentation (the model is
exactly D4-invariant). Runs until --hours elapse (presets: --preset 2h,
overnight, weekend). Checkpoints locally every iteration (--resume continues;
the replay buffer is not saved) and, sparsely, to wandb as artifacts.

Windows: no multiprocessing (threads only; the C++ core releases the GIL).

    python uuvsim/scripts/train_value_gpu.py --preset 2h --wandb
    python uuvsim/scripts/train_value_gpu.py --preset overnight --wandb --resume
    python uuvsim/scripts/train_value_gpu.py --hours 0.1 --sizes 12 --test-sizes 12   # smoke test
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import random
import shutil
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.nn.functional as F

import uuvsim
from uuvsim.setups import SETUPS, make_config
from uuvsim.valuenet import ValueCNN2, d4, export_v2

PRESETS = {
    # training hours (the held-out test runs after), episodes per iteration,
    # MCTS sims while playing, trunk channels, test episodes, test sizes.
    # Measured on 4 cores: one MCTS step with a 16-channel net is ~0.1 s at
    # n=20 (150 sims), ~2x for 24 channels, ~3.5x for 32 channels.
    # The n=40 test uses an 800-step horizon (area-scaled), ~45-60 min.
    "2h": {"hours": 1.6, "episodes": 72, "play_sims": 150, "channels": 16, "artifact_every": 0,
           "test_episodes": 16, "test_sizes": [20]},
    "overnight": {"hours": 8.5, "episodes": 144, "play_sims": 200, "channels": 24, "artifact_every": 5,
                  "test_episodes": 16, "test_sizes": [20, 40]},
    "weekend": {"hours": 42.0, "episodes": 192, "play_sims": 250, "channels": 32, "artifact_every": 8,
                "test_episodes": 32, "test_sizes": [20, 40]},
}


# ---------------------------------------------------------------- configs

def cfg_for(args, n, *, policy_net=None, cc=None, horizon=None, sims=None, **kw):
    over = {"n": n, "horizon": horizon or args.horizon, "particles": args.particles,
            "mcts_sims": sims or args.play_sims, "mcts_depth": args.mcts_depth,
            "rollout_depth": args.rollout_depth, "ucb_c": args.ucb_c, "pw_k": args.pw_k,
            "cc_budget": args.budget, **kw}
    if policy_net:
        over.update(eval="net", value_net=policy_net)
    over["mcts_cc"] = bool(policy_net) if cc is None else cc
    return make_config(args.setup, args.set, **over)


# ---------------------------------------------------------------- self-play

def play(args, net_path, it, pool):
    """Episodes in lockstep (GIL released in C++). Returns a list of dicts:
    n, x (T+1,C,n,n) f16, cR (T,), cC (T,), roots [(t, info)], metrics."""
    rng = random.Random(args.seed * 7919 + it)
    eps, plain = [], []
    for e in range(args.episodes):
        n = rng.choice(args.sizes)
        use_net = net_path is not None and rng.random() >= args.mix_plain
        cfg = cfg_for(args, n, policy_net=net_path if use_net else None,
                      record_root=args.rank_weight > 0)
        eps.append(uuvsim.Episode(cfg, "rbpf", "mcts", seed=1_000_000 + 10_000 * it + e))
        plain.append(not use_net)
    feats = [[e.features().astype(np.float16)] for e in eps]
    roots = [[] for _ in eps]
    for t in range(args.horizon):
        list(pool.map(lambda e: e.step(), eps))
        record = args.rank_weight > 0 and t % args.root_every == 0
        for e, f, r in zip(eps, feats, roots):
            f.append(e.features().astype(np.float16))
            if record:
                ri = e.root_info()
                if ri is not None and ri["has_child"].sum() >= 2:
                    ri["child_feat"] = ri["child_feat"].astype(np.float16)
                    r.append((t, ri))
    out = []
    for e, f, r, pl in zip(eps, feats, roots, plain):
        log = e.log()
        cost = log["cost"][1:]
        pstrike = log["p_strike"][1:]
        out.append({
            "n": f[0].shape[-1], "x": np.stack(f),
            "cR": (cost - e_strike(args) * pstrike).astype(np.float32), "cC": pstrike.astype(np.float32),
            "roots": r, "plain": pl,
            "disc_cost": float(log["disc_cost"][-1]), "hamming": float(log["hamming"][-1]),
            "mine_strikes": float(log["mine_strikes"][-1]),
            "plan_ms": float(log["plan_ms"][1:].mean()),
        })
    return out


def e_strike(args):
    return cfg_for(args, 12).strike_mine


# ---------------------------------------------------------------- targets

@torch.no_grad()
def predict(model, x, device, chunk=256):
    vr, vc = [], []
    for i in range(0, len(x), chunk):
        a, b = model(torch.from_numpy(np.asarray(x[i:i + chunk])).float().to(device))
        vr.append(a.float().cpu())
        vc.append(b.float().cpu())
    return torch.cat(vr).numpy(), torch.cat(vc).numpy()


def disc_returns(c, beta):
    """G_t = sum_{k>=0} beta^k c_{t+k} up to the end of the episode."""
    G = np.zeros(len(c) + 1, dtype=np.float64)
    for t in range(len(c) - 1, -1, -1):
        G[t] = c[t] + beta * G[t + 1]
    return G[:-1]


def nstep(c, v, nst, beta):
    T = len(c)
    disc = beta ** np.arange(nst + 1)
    G = np.empty(T, dtype=np.float32)
    for t in range(T):
        m = min(nst, T - t)
        G[t] = float(disc[:m] @ c[t:t + m]) + disc[m] * v[t + m]
    return G


def make_targets(ep, target_model, args, device, mc):
    """(indices, yR, yC) for one episode."""
    T = len(ep["cR"])
    if mc:
        idx = np.arange(0, max(1, T - args.mc_tail))
        return idx, disc_returns(ep["cR"], args.beta)[idx], disc_returns(ep["cC"], args.beta)[idx]
    vr, vc = predict(target_model, ep["x"], device)
    return np.arange(T), nstep(ep["cR"], vr, args.nstep, args.beta), nstep(ep["cC"], vc, args.nstep, args.beta)


# ---------------------------------------------------------------- training

def value_loss(model, x, yr, yc, args):
    vr, vc = model(x)
    lr = F.smooth_l1_loss(vr / args.r_scale, yr / args.r_scale)
    lc = F.smooth_l1_loss(vc / args.c_scale, yc / args.c_scale)
    return lr, lc


def rank_loss(model, roots, args, device, k):
    """Listwise loss: softmax over actions of -Q_net/tau vs -Q_search/tau."""
    feats, qs, imm, groups = [], [], [], []
    for ri in roots:
        a = np.flatnonzero(ri["has_child"] > 0)
        w = ri["lambda"]
        q = ri["QR"][a] + w * ri["QC"][a]
        tau = max(float(q.std()), 1e-3)
        groups.append((len(feats), len(a), tau, w))
        feats.extend(ri["child_feat"][a])
        qs.extend(q)
        imm.extend(ri["child_cR"][a] + w * ri["cC"][a])
    x = d4(torch.from_numpy(np.stack(feats)).float().to(device), k)
    vr, vc = model(x)
    loss, agree = 0.0, 0
    q_t = torch.tensor(np.array(qs), dtype=torch.float32, device=device)
    imm_t = torch.tensor(np.array(imm), dtype=torch.float32, device=device)
    for s, m, tau, w in groups:
        qn = imm_t[s:s + m] + args.beta * (vr[s:s + m] + w * vc[s:s + m])
        target = torch.softmax(-q_t[s:s + m] / tau, 0)
        loss = loss - (target * torch.log_softmax(-qn / tau, 0)).sum()
        agree += int(torch.argmin(qn).item() == torch.argmin(q_t[s:s + m]).item())
    return loss / len(groups), agree / len(groups)


def fit(model, target_model, buffer, args, device, opt, mc, scaler):
    target_model.eval()
    data = [make_targets(ep, target_model, args, device, mc) for ep in buffer]
    by_n = {}
    for ei, (idx, _, _) in enumerate(data):
        by_n.setdefault(buffer[ei]["n"], []).extend((ei, j) for j in range(len(idx)))
    roots = {}  # root decisions grouped by grid size (minibatches share a size)
    for ep in buffer:
        roots.setdefault(ep["n"], []).extend(ri for _, ri in ep["roots"])
    rpos = {n: 0 for n in roots}
    model.train()
    stats = {"loss_R": [], "loss_C": [], "loss_rank": [], "rank_agree": []}
    for _ in range(args.epochs):
        batches = []
        for n, items in by_n.items():
            random.shuffle(items)
            batches += [items[i:i + args.batch] for i in range(0, len(items), args.batch)]
        random.shuffle(batches)
        for r in roots.values():
            random.shuffle(r)
        for b in batches:
            k = random.randrange(8)
            x = np.stack([buffer[ei]["x"][data[ei][0][j]] for ei, j in b])
            yr = torch.tensor([data[ei][1][j] for ei, j in b], dtype=torch.float32, device=device)
            yc = torch.tensor([data[ei][2][j] for ei, j in b], dtype=torch.float32, device=device)
            x = d4(torch.from_numpy(x).float().to(device), k)
            with torch.autocast(device_type=device, enabled=args.amp and device == "cuda"):
                lr, lc = value_loss(model, x, yr, yc, args)
                loss = lr + args.c_weight * lc
            loss = loss.float()
            n = buffer[b[0][0]]["n"]
            if args.rank_weight > 0 and roots.get(n) and not mc:
                rs = roots[n]
                chunk = rs[rpos[n]:rpos[n] + args.rank_batch]
                rpos[n] = (rpos[n] + args.rank_batch) % len(rs)
                if chunk:
                    lk, agree = rank_loss(model, chunk, args, device, k)
                    loss = loss + args.rank_weight * lk
                    stats["loss_rank"].append(lk.item())
                    stats["rank_agree"].append(agree)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
            scaler.step(opt)
            scaler.update()
            stats["loss_R"].append(lr.item())
            stats["loss_C"].append(lc.item())
    model.eval()
    return {k: float(np.mean(v)) if v else float("nan") for k, v in stats.items()}


def diagnostics(model, episodes, args, device, w):
    """corr of V with realised discounted returns on held-out self-play
    episodes, per grid size (the planner compares beliefs of one size; pooling
    sizes inflates corr through scale alone). Only states with >= --diag-tail
    steps left (beta^150 = 0.05), so the episode end barely truncates the
    realised return."""
    by_n = {}
    for ep in episodes:
        idx = np.arange(0, max(0, len(ep["cR"]) - args.diag_tail))
        if len(idx) == 0:
            continue
        vr, vc = predict(model, ep["x"][idx], device)
        d = by_n.setdefault(ep["n"], ([], [], [], []))
        d[0].extend(vr)
        d[1].extend(vc)
        d[2].extend(disc_returns(ep["cR"], args.beta)[idx])
        d[3].extend(disc_returns(ep["cC"], args.beta)[idx])

    def corr(a, b):
        return float(np.corrcoef(a, b)[0, 1]) if len(a) > 2 and a.std() > 0 and b.std() > 0 else float("nan")

    out, cs, crs, ccs, wts = {}, [], [], [], []
    for n in sorted(by_n):
        pr, pc, tr, tc = map(np.asarray, by_n[n])
        c, cr, cc = corr(pr + w * pc, tr + w * tc), corr(pr, tr), corr(pc, tc)
        out[f"corr_n{n}"] = c
        out[f"bias_R_n{n}"] = float((pr - tr).mean())
        if not np.isnan(c):
            cs.append(c), crs.append(cr), ccs.append(cc), wts.append(len(pr))
    if wts:
        out["corr"] = float(np.average(cs, weights=wts))  # mean within-size corr
        out["corr_R"] = float(np.nanmean(crs))
        out["corr_C"] = float(np.nanmean(ccs))
    else:
        out["corr"] = out["corr_R"] = out["corr_C"] = float("nan")
    out["states"] = int(sum(wts))
    return out


# ---------------------------------------------------------------- evaluation

def disc_strikes(log, beta):
    inc = np.diff(log["mine_strikes"])
    return float((beta ** np.arange(len(inc))) @ inc)


def evaluate(args, runs, sizes, seeds, horizon):
    """runs: [(name, policy, cfg overrides)] on shared seeds (paired).
    horizon: int, or a function n -> horizon. An override "max_n" skips that
    run on larger grids."""
    res = {}
    for n in sizes:
        hz = horizon(n) if callable(horizon) else horizon
        for name, policy, over in runs:
            over = dict(over)
            if n > over.pop("max_n", n):
                continue
            net = over.pop("value_net", None)
            cc = over.pop("mcts_cc", None)
            cfg = cfg_for(args, n, policy_net=net, cc=cc, horizon=hz,
                          sims=over.pop("mcts_sims", args.eval_sims), **over)
            logs = uuvsim.run_batch(cfg, "rbpf", policy, seeds, threads=args.threads)
            key = f"n{n}/{name}"
            res[f"{key}/hamming"] = float(np.mean([l["hamming"][-1] for l in logs]))
            res[f"{key}/disc_strikes"] = float(np.mean([disc_strikes(l, cfg.beta) for l in logs]))
            res[f"{key}/mine_strikes"] = float(np.mean([l["mine_strikes"][-1] for l in logs]))
            res[f"{key}/disc_cost"] = float(np.mean([l["disc_cost"][-1] for l in logs]))
            res[f"{key}/plan_ms"] = float(np.mean([l["plan_ms"][1:].mean() for l in logs]))
            res[f"{key}/raw_hamming"] = [float(l["hamming"][-1]) for l in logs]
    return res


# ---------------------------------------------------------------- checkpoints

def save_ckpt(path, model, opt, state):
    tmp = path + ".tmp"
    torch.save({"model": model.state_dict(), "net_config": model.config(), "opt": opt.state_dict(), **state}, tmp)
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preset", choices=list(PRESETS), default=None, help="run length preset (sets the defaults below)")
    ap.add_argument("--hours", type=float, default=None, help="wall-clock budget (training stops, then the test runs)")
    ap.add_argument("--max-iters", type=int, default=10_000)
    ap.add_argument("--setup", default="sparse", choices=list(SETUPS))
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="extra Config overrides")
    ap.add_argument("--sizes", type=int, nargs="+", default=[12, 16, 20, 24, 28, 32])
    ap.add_argument("--episodes", type=int, default=None, help="self-play episodes per iteration")
    ap.add_argument("--horizon", type=int, default=200)
    ap.add_argument("--particles", type=int, default=100)
    ap.add_argument("--play-sims", type=int, default=None, help="MCTS simulations per step in self-play")
    ap.add_argument("--eval-sims", type=int, default=200, help="MCTS simulations per step in gating / test")
    ap.add_argument("--mcts-depth", type=int, default=25)
    ap.add_argument("--rollout-depth", type=int, default=0, help="0 = leaf value only (tuned)")
    ap.add_argument("--ucb-c", type=float, default=3.0)
    ap.add_argument("--pw-k", type=float, default=1.0)
    ap.add_argument("--budget", type=float, default=0.05,
                    help="D = cc_budget: E[sum beta^t mine strikes] (also the gate's feasibility bound)")
    ap.add_argument("--mix-plain", type=float, default=0.2, help="fraction of self-play without the net")
    ap.add_argument("--beta", type=float, default=0.98, help="must match Config.beta")
    ap.add_argument("--mc-iters", type=int, default=1, help="warm-start iterations with Monte Carlo targets")
    ap.add_argument("--mc-tail", type=int, default=80, help="MC warm start: only states with this many steps left")
    ap.add_argument("--diag-tail", type=int, default=150, help="diagnostics: only states with this many steps left")
    ap.add_argument("--diag-iters", type=int, default=3, help="diagnostics pool: held-out episodes of the last k iterations")
    ap.add_argument("--nstep", type=int, default=20)
    ap.add_argument("--buffer-episodes", type=int, default=600, help="replay buffer size (most recent episodes)")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--clip", type=float, default=5.0)
    ap.add_argument("--amp", action="store_true", help="mixed precision on CUDA")
    ap.add_argument("--channels", type=int, default=None)
    ap.add_argument("--dilations", type=int, nargs="+", default=[1, 2, 4, 8, 16])
    ap.add_argument("--r-scale", type=float, default=50.0, help="loss scale of V_R")
    ap.add_argument("--c-scale", type=float, default=0.05, help="loss scale of V_C")
    ap.add_argument("--c-weight", type=float, default=1.0)
    ap.add_argument("--rank-weight", type=float, default=0.0,
                    help="ranking loss weight (0 = off; the 2h run did not learn it)")
    ap.add_argument("--rank-batch", type=int, default=8, help="root decisions per minibatch")
    ap.add_argument("--root-every", type=int, default=10, help="record every k-th root decision")
    ap.add_argument("--gate-size", type=int, default=20)
    ap.add_argument("--gate-episodes", type=int, default=16)
    ap.add_argument("--test-sizes", type=int, nargs="+", default=None)
    ap.add_argument("--test-horizon", default="area",
                    help="'area' = horizon * (n/20)^2 (n=40 -> 800, so the map can be covered), or an int")
    ap.add_argument("--test-episodes", type=int, default=None)
    ap.add_argument("--rh2net-max-n", type=int, default=20,
                    help="test rh depth 2 + net only up to this size (~1 s/step at n=20, ~3 s at n=40)")
    ap.add_argument("--test-rh3", action="store_true", help="also test tuned rh depth 3 x 3 (slow)")
    ap.add_argument("--threads", type=int, default=os.cpu_count())
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="models/gpu")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--wandb", action="store_true")
    ap.add_argument("--project", default="uuv-pomdp")
    ap.add_argument("--artifact-every", type=int, default=None, help="upload a checkpoint every k iterations (0 = only the final one)")
    args = ap.parse_args()
    pre = PRESETS.get(args.preset, PRESETS["2h"])
    for k, v in pre.items():
        if getattr(args, k) is None:
            setattr(args, k, v)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.out, exist_ok=True)
    ckpt_path = os.path.join(args.out, "ckpt.pt")
    model = ValueCNN2(channels=args.channels, head_channels=args.channels, dilations=args.dilations).to(device)
    if model.receptive_field() < max(args.sizes + args.test_sizes):
        print(f"warning: receptive field {model.receptive_field()} < largest grid")
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp and device == "cuda")
    state = {"iter": 0, "best_path": None, "best_score": None, "history": [], "wandb_id": None, "elapsed": 0.0}
    if args.resume and os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        state = {k: ck[k] for k in state}
        print(f"resumed at iteration {state['iter']} (replay buffer starts empty)")

    wb = None
    if args.wandb:
        import wandb

        wb = wandb.init(project=args.project, job_type="train-value-gpu", config=vars(args),
                        id=state["wandb_id"], resume="allow")
        state["wandb_id"] = wb.id

    strike_w = e_strike(args)
    budget_s = args.hours * 3600 - state["elapsed"]
    t_start = time.time()
    print(f"device={device}  params={sum(p.numel() for p in model.parameters())}  "
          f"receptive field {model.receptive_field()}  setup={args.setup}  budget {budget_s / 3600:.2f} h")
    buffer, held_hist = [], []
    gate_seeds = [900_000 + s for s in range(args.gate_episodes)]
    with ThreadPoolExecutor(max_workers=args.threads) as pool:
        it = state["iter"]
        while it < args.max_iters:
            t_iter = time.time()
            data = play(args, state["best_path"], it, pool)
            t_play = time.time() - t_iter
            held = data[-max(2, len(data) // 10):]  # not trained on; diagnostics only
            held_hist = (held_hist + [held])[-args.diag_iters:]
            buffer = (buffer + data[:len(data) - len(held)])[-args.buffer_episodes:]
            mc = it < args.mc_iters
            t0 = time.time()
            target_model = copy.deepcopy(model)
            stats = fit(model, target_model, buffer, args, device, opt, mc, scaler)
            t_fit = time.time() - t0
            diag = diagnostics(model, [e for h in held_hist for e in h], args, device, strike_w)
            cand = os.path.abspath(os.path.join(args.out, f"value_it{it}.bin"))  # C++ caches nets by path
            export_v2(model, cand)
            t0 = time.time()
            ev = evaluate(args, [("net", "mcts", {"value_net": cand, "mcts_cc": True})], [args.gate_size],
                          gate_seeds, args.horizon)
            t_eval = time.time() - t0
            key = f"n{args.gate_size}/net"
            score, ds = ev[f"{key}/hamming"], ev[f"{key}/disc_strikes"]
            accepted = ds <= args.budget and (state["best_score"] is None or score < state["best_score"])
            if accepted:
                state["best_path"], state["best_score"] = cand, score
                shutil.copyfile(cand, os.path.join(args.out, "value_best.bin"))
            play_net = [e for e in data if not e["plain"]]
            rec = {"iter": it, "mc": mc, **stats, **{f"diag/{k}": v for k, v in diag.items()},
                   "gate/hamming": score, "gate/disc_strikes": ds, "gate/plan_ms": ev[f"{key}/plan_ms"],
                   "accepted": accepted, "best_hamming": state["best_score"],
                   "play/hamming": float(np.mean([e["hamming"] for e in data])),
                   "play/mine_strikes": float(np.mean([e["mine_strikes"] for e in data])),
                   "play/plan_ms": float(np.mean([e["plan_ms"] for e in play_net])) if play_net else float("nan"),
                   "buffer_states": int(sum(len(e["cR"]) for e in buffer)),
                   "t_play": t_play, "t_fit": t_fit, "t_eval": t_eval}
            state["history"].append(rec)
            print(f"iter {it} {'MC' if mc else 'TD'}: loss R {stats['loss_R']:.3f} C {stats['loss_C']:.3f}"
                  + (f" rank {stats['loss_rank']:.3f} (agree {stats['rank_agree']:.2f})" if args.rank_weight > 0 else "")
                  + f" | corr within size {diag['corr']:.3f} (R {diag['corr_R']:.3f}, C {diag['corr_C']:.3f};"
                  + "".join(f" n{k[6:]} {v:.2f}" for k, v in diag.items() if k.startswith("corr_n"))
                  + f"; {diag['states']} states) | gate map {score:.1f} strikes {ds:.3f}"
                  + f" {'ACCEPT' if accepted else 'reject'} | {t_play:.0f}s play {t_fit:.0f}s fit {t_eval:.0f}s eval",
                  flush=True)
            it += 1
            state["iter"] = it
            state["elapsed"] += time.time() - t_iter
            save_ckpt(ckpt_path, model, opt, state)
            with open(os.path.join(args.out, "history.json"), "w") as fh:
                json.dump({"args": vars(args), "history": state["history"]}, fh, indent=1)
            if wb is not None:
                wb.log(rec, step=it)
                if args.artifact_every and it % args.artifact_every == 0:
                    art = wandb.Artifact(f"value-net-{wb.id}", type="model", metadata=rec)
                    art.add_file(ckpt_path)
                    if state["best_path"]:
                        art.add_file(os.path.join(args.out, "value_best.bin"))
                    wb.log_artifact(art)
            # stop if another iteration would not fit in the budget
            per_iter = state["elapsed"] / max(1, len(state["history"]))
            if time.time() - t_start + per_iter > budget_s:
                break

    # ------------------------------------------------ held-out test
    best = state["best_path"]
    if best is None:
        print("no candidate met the strike budget in gating; testing the last net instead")
        best = cand
    runs = [("rh2", "rh", {"rh_depth": 2}),
            ("rh1+net", "rh", {"rh_depth": 1, "eval": "net", "value_net": best}),
            ("rh2+net", "rh", {"rh_depth": 2, "eval": "net", "value_net": best, "max_n": args.rh2net_max_n}),
            ("mcts_shield+net", "mcts", {"value_net": best, "mcts_cc": False}),
            ("ccmcts+net", "mcts", {"value_net": best, "mcts_cc": True})]
    if args.test_rh3:
        runs.insert(1, ("rh3x3", "rh", {"rh_depth": 3, "rh_samples": 3}))
    test_seeds = [500_000 + s for s in range(args.test_episodes)]
    if args.test_horizon == "area":
        test_h = lambda n: max(args.horizon, round(args.horizon * (n / 20) ** 2))  # noqa: E731
    else:
        test_h = int(args.test_horizon)
    test = evaluate(args, runs, args.test_sizes, test_seeds, test_h)
    print("\nheld-out test (fresh seeds): map error / discounted strikes / ms per step")
    for n in args.test_sizes:
        for name, _, _ in runs:
            k = f"n{n}/{name}"
            if k + "/hamming" not in test:
                continue
            print(f"  n{n:<3} {name:<16} map {test[k + '/hamming']:6.1f}  strikes {test[k + '/disc_strikes']:.3f}"
                  f"  ({test[k + '/mine_strikes']:.2f} undiscounted)  {test[k + '/plan_ms']:7.1f} ms")
    with open(os.path.join(args.out, "heldout.json"), "w") as fh:
        json.dump({"net": best, "test": test}, fh, indent=1)
    if wb is not None:
        wb.summary.update({f"heldout/{k}": v for k, v in test.items() if not k.endswith("raw_hamming")})
        art = wandb.Artifact(f"value-net-{wb.id}", type="model", metadata={"final": True})
        art.add_file(ckpt_path)
        art.add_file(best, name="value_best.bin")
        art.add_file(os.path.join(args.out, "heldout.json"))
        wb.log_artifact(art)
        wb.finish()
    print(f"best weights: {os.path.join(args.out, 'value_best.bin')}")


if __name__ == "__main__":
    main()
