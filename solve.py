"""solve.py -- build, solve, simulate, and evaluate the UUV belief-MDP.

Shared runtime helpers (priors, simulation, policies, checkpointed Exact VI).
Paper experiment phases with wandb logging live under tests/:

    python -m tests.solver_validation     # Phase 1: Exact VI vs PBVI
    python -m tests.policy_comparison     # Phase 2: random/greedy/shannon/rao
    python -m tests.noise_sensitivity     # Phase 3: (eps, zeta) sweep

Legacy CLI (local JSON/CSV + matplotlib under results/):
    solve / eval / sweep / convergence / all
"""

import argparse
import csv
import hashlib
import json
import os
import pickle
import sys
import time

import numpy as np

from config import POMDPConfig
from belief_mdp import FiniteBeliefMDP


# human-readable names for the 9 grid actions u = (di, dj)
ACTION_NAMES = {
    (0, 0): "stay",
    (1, 0): "down", (-1, 0): "up",
    (0, 1): "right", (0, -1): "left",
    (1, 1): "down-right", (1, -1): "down-left",
    (-1, 1): "up-right", (-1, -1): "up-left",
}

# label -> single character for the terminal map
LABEL_CHARS = {0: ".", 1: "M", 2: "O"}

RESULTS_DIR = "results"
CKPT_DIR = os.path.join(RESULTS_DIR, "checkpoints")


# ============================================================
# checkpointing (survive laptop sleep / shutdown)
# ============================================================

def _cache_key(config):
    """Filename-safe key identifying a build/solve by its config.

    The checkpointed tables (C, eta_n, V) depend on every model parameter, not
    just the sizes, so the key includes a hash of them -- otherwise changing
    e.g. lambda_mine would silently reuse a stale build.
    """
    params = (config.q_mine, config.q_obj, config.slip_prob, config.epsilon,
              config.d_min, config.beta, config.lambda_exp,
              config.lambda_mine, config.lambda_obj)
    tag = hashlib.md5(repr(params).encode()).hexdigest()[:8]
    return (f"n{config.n}_r{config.detection_radius}"
            f"_L{config.num_objects}_N{config.N_res}_{tag}")


def _save_build(mdp, path):
    """Persist the expensive build() output (points, C, eta_n)."""
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        pickle.dump({"points": np.stack(mdp.points), "C": mdp.C,
                     "eta_n": mdp.eta_n}, f)
    os.replace(tmp, path)   # atomic: never leave a half-written checkpoint


def _load_build(mdp, path):
    """Restore a cached build into a fresh FiniteBeliefMDP (skips the slow loop)."""
    with open(path, "rb") as f:
        d = pickle.load(f)
    mdp.points = [row for row in d["points"]]
    mdp.index = {mdp._key(pt): i for i, pt in enumerate(mdp.points)}
    mdp.C = d["C"]
    mdp.eta_n = d["eta_n"]
    return mdp


def _save_vi(path, V, policy, sweep, diff):
    """Persist value-iteration progress atomically."""
    tmp = path + ".tmp"
    np.savez(tmp, V=V, policy=policy, sweep=sweep, diff=diff)
    os.replace(tmp + ".npz", path)   # np.savez appends .npz to the tmp name


def checkpointed_value_iteration(mdp, ckpt_path, checkpoint_seconds=60,
                                 resume=True, verbose=True):
    """Vectorised value iteration that saves progress every `checkpoint_seconds`
    and can resume from `ckpt_path`. Also checkpoints on Ctrl-C / interruption.

    Uses the same sparse Bellman backup as FiniteBeliefMDP.value_iteration
    (Q[:,a] = C[:,a] + beta * P_a @ V) so it is fast as well as restartable.
    """
    num_points = len(mdp.points)
    start_sweep = 0
    V = np.zeros(num_points)
    policy = np.zeros(num_points, dtype=int)

    if resume and os.path.exists(ckpt_path):
        data = np.load(ckpt_path)
        V = data["V"]
        policy = data["policy"].astype(int)
        start_sweep = int(data["sweep"])
        prev_diff = float(data["diff"])
        if prev_diff < mdp.config.vi_tol:
            mdp.V, mdp.policy, mdp.iterations = V, policy, start_sweep
            if verbose:
                print(f"  VI already converged (checkpoint {ckpt_path}); loaded.")
            return V, policy
        if verbose:
            print(f"  resuming VI from {ckpt_path} at sweep {start_sweep} "
                  f"(delta={prev_diff:.2e})")

    mdp.transition_matrices()   # build (or reuse) the sparse per-action kernels
    last_save = time.time()
    diff = np.inf
    sweep = start_sweep
    try:
        for sweep in range(start_sweep, mdp.config.vi_max_iter):
            _, V_new, policy = mdp.bellman_backup(V)
            diff = np.max(np.abs(V_new - V))
            V = V_new

            if time.time() - last_save >= checkpoint_seconds:
                _save_vi(ckpt_path, V, policy, sweep + 1, diff)
                last_save = time.time()
                if verbose:
                    print(f"  [checkpoint] sweep {sweep + 1}, delta={diff:.2e}")

            if diff < mdp.config.vi_tol:
                break
    except KeyboardInterrupt:
        _save_vi(ckpt_path, V, policy, sweep + 1, diff)
        print(f"\n  interrupted; saved VI checkpoint at sweep {sweep + 1} "
              f"-> {ckpt_path}. Re-run to resume.")
        raise

    mdp.V = V
    mdp.policy = policy
    mdp.iterations = sweep + 1
    _save_vi(ckpt_path, V, policy, sweep + 1, diff)
    if verbose:
        print(f"value iteration: {mdp.iterations} sweeps, final delta={diff:.2e}, "
              f"V in [{V.min():.3f}, {V.max():.3f}]")
    return V, policy


# ============================================================
# priors / build / solve
# ============================================================

def make_prior(config):
    """Per-cell label prior q over {0, ..., num_objects-1}."""
    if config.num_objects == 1:
        return np.array([1.0])
    if config.num_objects == 2:
        return np.array([1.0 - config.q_mine, config.q_mine])
    q = np.zeros(config.num_objects)
    q[0] = 1.0 - config.q_mine - config.q_obj
    q[1] = config.q_mine
    q[2] = config.q_obj
    return q


def build_and_solve(config, verbose=True, cache=True, ckpt_dir=CKPT_DIR,
                    checkpoint_seconds=60):
    """Build the finite belief-MDP and run value iteration on it.

    With cache=True, the build tables and value-iteration progress are saved to
    `ckpt_dir` so an interrupted run (laptop sleep/shutdown) can resume instead
    of starting over. Re-running with the same config picks up where it left off.

    Same end state as ExactVI(config).solve(): .V / .policy / .action_for / .value
    are ready.
    """
    mdp = FiniteBeliefMDP(config)
    t0 = time.time()

    if not cache:
        mdp.solve(verbose=verbose)
    else:
        os.makedirs(ckpt_dir, exist_ok=True)
        key = _cache_key(config)
        build_path = os.path.join(ckpt_dir, f"build_{key}.pkl")
        vi_path = os.path.join(ckpt_dir, f"vi_{key}.npz")

        if os.path.exists(build_path):
            if verbose:
                print(f"  loading build checkpoint {build_path}")
            _load_build(mdp, build_path)
        else:
            mdp.build(verbose=verbose)
            _save_build(mdp, build_path)
            if verbose:
                print(f"  wrote build checkpoint {build_path}")

        checkpointed_value_iteration(mdp, vi_path,
                                     checkpoint_seconds=checkpoint_seconds,
                                     resume=True, verbose=verbose)
        mdp.solve_time = time.time() - t0

    if verbose:
        print(f"  |X| = m = {mdp.ss.m}, |Pi_N| = {len(mdp.points)}, "
              f"covering radius b_2 = {mdp.lattice.covering_radius():.5f}")
    return mdp


def value_at_initial_belief(mdp, config, p0=None):
    """V(pi_0) = optimal cost-to-go at the start belief."""
    ss = mdp.ss
    if p0 is None:
        p0 = ss.all_positions[0]
    q = make_prior(config)
    pi0 = mdp.filter.initial_belief(tuple(p0), q)
    return mdp.value(pi0)


def belief_summary(mdp, belief):
    """MAP position, MAP map, and factorized entropy of a belief."""
    ss = mdp.ss
    B = belief.reshape(ss.num_maps, ss.num_positions)
    pos_hat = ss.all_positions[int(B.sum(axis=0).argmax())]
    map_hat = ss.maps[int(B.sum(axis=1).argmax())]
    H = mdp.costs.H_fact(belief)
    return pos_hat, map_hat, H


def _map_id(ss, M):
    """Index of map M in ss.maps (enumeration is base-L, first cell most
    significant, matching itertools.product order)."""
    mid = 0
    for v in np.asarray(M, dtype=np.int64).reshape(-1):
        mid = mid * ss.num_objects + int(v)
    return mid


def belief_metrics(mdp, belief, true_map, true_pos=None):
    """Belief quality against the true map M* (and optional true position).

    Returns:
      p_true_map  -- pi^map(M*)
      hamming     -- MSEE_map = E[d_H(M, M*)] under the map marginal
      msee_pos    -- E[||p - p*||_2] under the position marginal (nan if no p*)
      H_fact, H_pos
    """
    ss = mdp.ss
    B = belief.reshape(ss.num_maps, ss.num_positions)
    map_marg = B.sum(axis=1)
    pos_marg = B.sum(axis=0)

    flat = true_map.reshape(-1)
    p_correct = ((ss.maps.reshape(ss.num_maps, -1) == flat[None, :])
                 * map_marg[:, None]).sum(axis=0)

    if true_pos is None:
        msee_pos = float("nan")
    else:
        tp = np.asarray(true_pos, dtype=float)
        dists = np.array([np.linalg.norm(np.asarray(p, dtype=float) - tp)
                          for p in ss.all_positions])
        msee_pos = float(pos_marg @ dists)

    return {"p_true_map": float(map_marg[_map_id(ss, true_map)]),
            "hamming": float(len(flat) - p_correct.sum()),
            "msee_pos": msee_pos,
            "H_fact": mdp.costs.H_fact(belief),
            "H_pos": mdp.costs.H_pos(belief)}


def confusion_kls(ss):
    """KL(rho_d(.|l) || rho_d(.|l')) per label pair and in-range distance.

    These are the theoretical per-observation decay rates of the posterior
    odds of a wrong label: a cell with true label l, sensed every step at
    distance dist, has its log-odds of l' driven down by KL per step (SLLN).
    Infinite KL means one reading separates the labels with certainty.
    """
    out = []
    dists = sorted({float(np.linalg.norm(off)) for off in ss.all_offsets})
    for dist in dists:
        d = 1.0 - dist / ss.detection_radius
        rows = [np.array([ss.confusion(o, l, d) for o in range(ss.num_objects)])
                for l in range(ss.num_objects)]
        for lt in range(ss.num_objects):
            for lw in range(ss.num_objects):
                if lt == lw:
                    continue
                p, q = rows[lt], rows[lw]
                if np.any((p > 0) & (q == 0)):
                    kl = float("inf")
                else:
                    nz = p > 0
                    kl = float(np.sum(p[nz] * np.log(p[nz] / q[nz])))
                out.append({"distance": dist, "true_label": lt,
                            "wrong_label": lw, "kl": kl})
    return out


# ============================================================
# (3) policies: optimal + baselines
# ============================================================

def policy_optimal(mdp, belief, rng):
    """Solved policy: look up the VI / PBVI action at this belief."""
    return mdp.action_for(belief)


def policy_random(mdp, belief, rng):
    """Uniform random walk baseline."""
    return mdp.actions[rng.integers(len(mdp.actions))]


def policy_greedy(mdp, belief, rng):
    """Myopic baseline: minimise the one-step stage cost c(pi,u)."""
    costs = [mdp.costs.stage_cost(belief, u) for u in mdp.actions]
    return mdp.actions[int(np.argmin(costs))]


def policy_shannon(mdp, belief, rng):
    """Myopic Shannon exploration: minimise expected entropy increase c_exp."""
    costs = [mdp.costs.c_exp(belief, u) for u in mdp.actions]
    return mdp.actions[int(np.argmin(costs))]


def policy_rao(mdp, belief, rng):
    """Myopic Rao exploration: minimise expected map-Hamming diversity increase."""
    costs = [mdp.costs.c_rao(belief, u) for u in mdp.actions]
    return mdp.actions[int(np.argmin(costs))]


POLICIES = {
    "optimal": policy_optimal,
    "random": policy_random,
    "greedy": policy_greedy,
    "shannon": policy_shannon,
    "rao": policy_rao,
}


# ============================================================
# simulation (policy-agnostic, records the full trajectory)
# ============================================================

def simulate(mdp, config, policy, horizon, env_rng, policy_rng=None, p0=None):
    """Roll out `policy` for one episode in the exact model.

    `env_rng` drives the environment (true map, motion, observations) and
    `policy_rng` drives the policy (only used by the random baseline). Splitting
    the streams lets different policies see an identical environment.
    """
    ss = mdp.ss
    if policy_rng is None:
        policy_rng = env_rng
    q = make_prior(config)
    if p0 is None:
        p0 = ss.all_positions[0]

    true_map = env_rng.choice(config.num_objects, size=(config.n, config.n), p=q)
    true_pos = np.array(p0)
    belief = mdp.filter.initial_belief(tuple(true_pos), q)
    mine_cells = list(zip(*np.where(true_map == 1)))

    # per-step belief quality vs the true map (recorded at t=0 and after
    # every update, so each series has horizon+1 entries)
    metrics = {"p_true_map": [], "hamming": [], "msee_pos": [],
               "H_fact": [], "H_pos": []}

    def record():
        for key, val in belief_metrics(mdp, belief, true_map, true_pos).items():
            metrics[key].append(val)

    record()

    path = [tuple(int(x) for x in true_pos)]
    actions, obs_labels, step_costs = [], [], []
    disc_cost = disc_exp = disc_safe = 0.0
    discount = 1.0
    mine_exposure = 0
    cost_exp_steps, cost_safe_steps = [], []

    for _t in range(horizon):
        u = policy(mdp, belief, policy_rng)
        actions.append(tuple(int(x) for x in u))

        c_exp = mdp.costs.c_exp(belief, u)
        c_safe = mdp.costs.c_safe(belief, u)
        cost = config.lambda_exp * c_exp + c_safe
        step_costs.append(cost)
        cost_exp_steps.append(config.lambda_exp * c_exp)
        cost_safe_steps.append(c_safe)
        disc_cost += discount * cost
        disc_exp += discount * config.lambda_exp * c_exp
        disc_safe += discount * c_safe
        discount *= config.beta

        # advance the true position under P(p'|p,u)
        trans = ss.state_transition_kernel(true_pos, u)
        cells = list(trans.keys())
        probs = list(trans.values())
        true_pos = np.array(cells[env_rng.choice(len(cells), p=probs)])
        path.append(tuple(int(x) for x in true_pos))

        # safety exposure: within d_min of any true mine
        for mc in mine_cells:
            if np.linalg.norm(true_pos - np.array(mc)) <= config.d_min:
                mine_exposure += 1
                break

        # observe from the true state and update the belief with the exact filter
        y = ss.sample_observation(true_map, true_pos, env_rng)
        obs_labels.append(y)
        belief = mdp.filter.F(belief, y, u)
        record()

    _, map_hat, H = belief_summary(mdp, belief)
    num_cells = config.n * config.n
    map_correct = int((map_hat == true_map).sum())

    return {
        "true_map": true_map,
        "estimated_map": map_hat,
        "path": path,
        "actions": actions,
        "step_costs": step_costs,
        "step_costs_exp": cost_exp_steps,
        "step_costs_safe": cost_safe_steps,
        "discounted_cost": disc_cost,
        "discounted_cost_exp": disc_exp,
        "discounted_cost_safe": disc_safe,
        "map_accuracy": map_correct / num_cells,
        "map_cells_correct": map_correct,
        "num_cells": num_cells,
        "mine_exposure": mine_exposure,
        "final_entropy": H,
        "metrics": metrics,
    }


# ============================================================
# terminal visualization (legacy-style bracketed grid)
# ============================================================

def _render_grid(cell_strings, n):
    """Print an n x n grid of already-formatted cell strings, legacy style."""
    width = max(len(cell_strings[i][j]) for i in range(n) for j in range(n))
    for i in range(n):
        row = " ".join(cell_strings[i][j].center(width) for j in range(n))
        print(f"  [ {row} ]")


def render_map(true_map, title="true map (. empty, M mine, O object)"):
    n = true_map.shape[0]
    print(title + ":")
    cells = [[LABEL_CHARS.get(int(true_map[i, j]), "?") for j in range(n)]
             for i in range(n)]
    _render_grid(cells, n)


def render_frames(true_map, path):
    """Print one grid per step with the UUV drawn as X (the moving path)."""
    n = true_map.shape[0]
    print("path taken (X = UUV, over the true map):")
    for t, pos in enumerate(path):
        print(f"  t = {t}:")
        cells = [[LABEL_CHARS.get(int(true_map[i, j]), "?") for j in range(n)]
                 for i in range(n)]
        cells[pos[0]][pos[1]] = "X"
        _render_grid(cells, n)


def render_path_overlay(true_map, path):
    """Single grid: each visited cell tagged with the time steps spent there."""
    n = true_map.shape[0]
    visits = {}
    for t, cell in enumerate(path):
        visits.setdefault(cell, []).append(t)
    print("visit map (label:steps at that cell; step 0 = start):")
    cells = []
    for i in range(n):
        row = []
        for j in range(n):
            base = LABEL_CHARS.get(int(true_map[i, j]), "?")
            if (i, j) in visits:
                tag = ",".join(str(s) for s in visits[(i, j)])
                row.append(f"{base}:{tag}")
            else:
                row.append(base)
        cells.append(row)
    _render_grid(cells, n)


def render_trajectory_line(path, actions):
    """One-liner: (0,0) --right--> (0,1) --down--> ..."""
    parts = [str(path[0])]
    for u, nxt in zip(actions, path[1:]):
        parts.append(f" --{ACTION_NAMES.get(u, u)}--> {nxt}")
    print("trajectory: " + "".join(parts))


def visualize_run(mdp, config, result, V0):
    """Full terminal report for a single rollout."""
    print("\n" + "=" * 52)
    print(f" UUV rollout  (n={config.n}, N_res={config.N_res}, "
          f"r={config.detection_radius})")
    print("=" * 52)

    render_map(result["true_map"])
    print()

    print(f"  {'t':>2} {'position':>9} {'action':>12} {'cost':>9}")
    for t, (pos, u, c) in enumerate(zip(result["path"], result["actions"],
                                        result["step_costs"])):
        print(f"  {t:>2} {str(pos):>9} {ACTION_NAMES.get(u, u):>12} {c:>9.4f}")
    print()

    render_frames(result["true_map"], result["path"])
    print()
    render_path_overlay(result["true_map"], result["path"])
    print()
    render_trajectory_line(result["path"], result["actions"])

    print()
    render_map(result["estimated_map"],
               title="final belief -> estimated map")
    print(f"\noptimal action sequence: "
          f"{[ACTION_NAMES.get(a, a) for a in result['actions']]}")
    print(f"V_N(pi_0) optimal cost-to-go : {V0:.5f}")
    print(f"discounted cost (this episode): {result['discounted_cost']:.5f}")
    print(f"map cells correct            : "
          f"{result['map_cells_correct']}/{result['num_cells']} "
          f"({100 * result['map_accuracy']:.1f}%)")
    print(f"mine exposure (steps)        : {result['mine_exposure']}")


# ============================================================
# I/O helpers
# ============================================================

def _json_default(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"not serializable: {type(o)}")


def _write_json(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=_json_default)
    print(f"  wrote {path}")


def _write_csv(rows, fields, path):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for r in rows:
            writer.writerow(r)
    print(f"  wrote {path}")


# ============================================================
# (1) single solve + visualize
# ============================================================

def run_solve(config, horizon=5, seed=0, out_dir=RESULTS_DIR, verbose=True,
              cache=True, checkpoint_seconds=60):
    os.makedirs(out_dir, exist_ok=True)
    mdp = build_and_solve(config, verbose=verbose, cache=cache,
                          ckpt_dir=os.path.join(out_dir, "checkpoints"),
                          checkpoint_seconds=checkpoint_seconds)
    V0 = value_at_initial_belief(mdp, config)

    env_rng = np.random.default_rng(seed)
    policy_rng = np.random.default_rng(seed + 10_000)
    result = simulate(mdp, config, policy_optimal, horizon, env_rng, policy_rng)

    visualize_run(mdp, config, result, V0)

    record = {
        "config": {"n": config.n, "detection_radius": config.detection_radius,
                   "num_objects": config.num_objects, "N_res": config.N_res,
                   "beta": config.beta, "horizon": horizon, "seed": seed},
        "V_N_pi0": V0,
        "true_map": result["true_map"],
        "estimated_map": result["estimated_map"],
        "path": result["path"],
        "actions": result["actions"],
        "discounted_cost": result["discounted_cost"],
        "map_accuracy": result["map_accuracy"],
        "mine_exposure": result["mine_exposure"],
    }
    _write_json(record, os.path.join(out_dir, "single_run.json"))
    return mdp, result


# ============================================================
# (2)+(3) Monte-Carlo evaluation of optimal vs. baselines
# ============================================================

def run_eval(config, mdp=None, policies=("optimal", "greedy", "random"),
             num_episodes=50, horizon=5, seed=0, out_dir=RESULTS_DIR,
             verbose=True, cache=True, checkpoint_seconds=60):
    os.makedirs(out_dir, exist_ok=True)
    if mdp is None:
        mdp = build_and_solve(config, verbose=verbose, cache=cache,
                              ckpt_dir=os.path.join(out_dir, "checkpoints"),
                              checkpoint_seconds=checkpoint_seconds)
    V0 = value_at_initial_belief(mdp, config)

    rows = []
    for name in policies:
        pol = POLICIES[name]
        costs, accs, exps = [], [], []
        for e in range(num_episodes):
            # identical environment across policies; separate policy stream
            env_rng = np.random.default_rng(seed + e)
            policy_rng = np.random.default_rng(seed + e + 1_000_000)
            res = simulate(mdp, config, pol, horizon, env_rng, policy_rng)
            costs.append(res["discounted_cost"])
            accs.append(res["map_accuracy"])
            exps.append(res["mine_exposure"])
        rows.append({
            "policy": name,
            "num_episodes": num_episodes,
            "discounted_cost_mean": float(np.mean(costs)),
            "discounted_cost_std": float(np.std(costs)),
            "map_accuracy_mean": float(np.mean(accs)),
            "map_accuracy_std": float(np.std(accs)),
            "mine_exposure_mean": float(np.mean(exps)),
            "mine_exposure_std": float(np.std(exps)),
        })

    if verbose:
        print(f"\n=== Monte-Carlo evaluation "
              f"({num_episodes} episodes, horizon {horizon}) ===")
        print(f"V_N(pi_0) = {V0:.5f}")
        print(f"  {'policy':>8} {'disc.cost':>18} {'map acc.':>14} "
              f"{'mine exp.':>16}")
        for r in rows:
            print(f"  {r['policy']:>8} "
                  f"{r['discounted_cost_mean']:>9.4f} +/-{r['discounted_cost_std']:<5.3f} "
                  f"{100 * r['map_accuracy_mean']:>7.1f}% +/-{100 * r['map_accuracy_std']:<4.1f} "
                  f"{r['mine_exposure_mean']:>7.3f} +/-{r['mine_exposure_std']:<5.3f}")

    fields = ["policy", "num_episodes",
              "discounted_cost_mean", "discounted_cost_std",
              "map_accuracy_mean", "map_accuracy_std",
              "mine_exposure_mean", "mine_exposure_std"]
    _write_csv(rows, fields, os.path.join(out_dir, "evaluation.csv"))
    _write_json({"V_N_pi0": V0, "results": rows},
                os.path.join(out_dir, "evaluation.json"))
    return rows


# ============================================================
# (1-theory) N_res near-optimality sweep
# ============================================================

def _write_sweep(rows, out_dir):
    """Write the sweep CSV/JSON with gap-to-finest recomputed for current rows."""
    finest_J = rows[-1]["J_gamma_n"]
    for r in rows:
        r["gap_to_finest"] = abs(r["J_gamma_n"] - finest_J)
    fields = ["N_res", "m", "num_lattice_points", "covering_radius_b2",
              "V_N_pi0", "J_gamma_n", "J_gamma_n_std", "gap_to_finest",
              "vi_iterations"]
    _write_csv(rows, fields, os.path.join(out_dir, "nres_sweep.csv"))
    _write_json(rows, os.path.join(out_dir, "nres_sweep.json"))


def run_sweep(n=2, detection_radius=1, num_objects=2, N_values=(1, 2, 3),
              num_episodes=30, horizon=5, seed=0, out_dir=RESULTS_DIR,
              plot=True, verbose=True, cache=True, checkpoint_seconds=60):
    """Sweep the quantization resolution N and record convergence.

    For each N: J(gamma_n) = simulated discounted cost, the finite-model value
    V_N(pi_0), and the covering radius b_2. Validates J(gamma_n) -> J* as the
    covering radius shrinks (Saldi/Kara quantization theorem).

    Results are written after every N, so an interrupted sweep keeps the
    resolutions it already finished (and cached builds let it resume the rest).
    """
    os.makedirs(out_dir, exist_ok=True)
    rows = []
    for N in N_values:
        cfg = POMDPConfig(n=n, detection_radius=detection_radius,
                          num_objects=num_objects, N_res=N)
        if verbose:
            print(f"\n--- sweep N_res = {N} ---")
        mdp = build_and_solve(cfg, verbose=verbose, cache=cache,
                              ckpt_dir=os.path.join(out_dir, "checkpoints"),
                              checkpoint_seconds=checkpoint_seconds)
        V0 = value_at_initial_belief(mdp, cfg)

        costs = []
        for e in range(num_episodes):
            env_rng = np.random.default_rng(seed + e)
            res = simulate(mdp, cfg, policy_optimal, horizon, env_rng)
            costs.append(res["discounted_cost"])

        rows.append({
            "N_res": N,
            "m": mdp.ss.m,
            "num_lattice_points": len(mdp.points),
            "covering_radius_b2": float(mdp.lattice.covering_radius()),
            "V_N_pi0": V0,
            "J_gamma_n": float(np.mean(costs)),
            "J_gamma_n_std": float(np.std(costs)),
            "vi_iterations": mdp.iterations,
        })
        # persist partial results immediately after each resolution
        _write_sweep(rows, out_dir)

    if verbose:
        print(f"\n=== N_res sweep (n={n}, L={num_objects}, m={rows[0]['m']}) ===")
        print(f"  {'N':>3} {'|Pi_N|':>10} {'b_2':>10} {'V_N(pi0)':>12} "
              f"{'J(gamma_n)':>12} {'gap':>10}")
        for r in rows:
            print(f"  {r['N_res']:>3} {r['num_lattice_points']:>10} "
                  f"{r['covering_radius_b2']:>10.5f} {r['V_N_pi0']:>12.5f} "
                  f"{r['J_gamma_n']:>12.5f} {r['gap_to_finest']:>10.5f}")

    if plot:
        _plot_sweep(rows, out_dir, n, num_objects)
    return rows


def _plot_sweep(rows, out_dir, n, num_objects):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("  (matplotlib not available; skipping plot)")
        return

    Ns = [r["N_res"] for r in rows]
    b2 = [r["covering_radius_b2"] for r in rows]
    J = [r["J_gamma_n"] for r in rows]
    Jerr = [r["J_gamma_n_std"] for r in rows]
    gap = [r["gap_to_finest"] for r in rows]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

    ax = axes[0]
    ax.errorbar(Ns, J, yerr=Jerr, fmt="o-", color="C0", capsize=3,
                label=r"$J(\gamma_n)$")
    ax.set_xlabel("quantization resolution $N$")
    ax.set_ylabel(r"$J(\gamma_n)$", color="C0")
    ax.tick_params(axis="y", labelcolor="C0")
    ax.set_xticks(Ns)
    ax2 = ax.twinx()
    ax2.plot(Ns, b2, "s--", color="C3", label=r"covering radius $b_2$")
    ax2.set_ylabel(r"covering radius $b_2$", color="C3")
    ax2.tick_params(axis="y", labelcolor="C3")
    ax.set_title(f"near-optimality (n={n}, L={num_objects})")

    ax = axes[1]
    ax.plot(b2, gap, "o-", color="C2")
    ax.set_xlabel(r"covering radius $b_2$")
    ax.set_ylabel(r"$|J(\gamma_n) - J(\gamma_{\mathrm{finest}})|$")
    ax.set_title("gap vs. covering radius")
    ax.invert_xaxis()

    fig.tight_layout()
    fig_path = os.path.join(out_dir, "nres_sweep.png")
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)
    print(f"  wrote {fig_path}")


# ============================================================
# (4) map-belief convergence experiment
# ============================================================

def run_convergence(config, mdp=None, policies=("optimal", "greedy", "random"),
                    num_episodes=30, horizon=40, seed=0, out_dir=RESULTS_DIR,
                    plot=True, verbose=True, cache=True, checkpoint_seconds=60):
    """Track how fast the map belief concentrates on the true map.

    Rolls out each policy on identical environments (shared env seeds) and
    records, at every step, pi_t^map(M*), the expected Hamming error,
    H_fact(pi_t), and H_pos(pi_t). Also reports the sensor KL divergences,
    which are the theoretical per-observation decay rates of the posterior
    odds of a wrong label, and the empirical decay slope of
    ln E[1 - pi_t^map(M*)].
    """
    os.makedirs(out_dir, exist_ok=True)
    if mdp is None:
        mdp = build_and_solve(config, verbose=verbose, cache=cache,
                              ckpt_dir=os.path.join(out_dir, "checkpoints"),
                              checkpoint_seconds=checkpoint_seconds)

    T = horizon + 1
    keys = ("p_true_map", "hamming", "H_fact", "H_pos")
    curves = {}
    for name in policies:
        pol = POLICIES[name]
        data = {k: np.zeros((num_episodes, T)) for k in keys}
        for e in range(num_episodes):
            env_rng = np.random.default_rng(seed + e)
            policy_rng = np.random.default_rng(seed + e + 1_000_000)
            res = simulate(mdp, config, pol, horizon, env_rng, policy_rng)
            for k in keys:
                data[k][e] = res["metrics"][k]
        curves[name] = data
        if verbose:
            print(f"  {name}: final pi^map(M*) = "
                  f"{data['p_true_map'][:, -1].mean():.4f}, "
                  f"final Hamming = {data['hamming'][:, -1].mean():.4f}")

    # theoretical per-observation rates from the confusion model
    kls = confusion_kls(mdp.ss)
    finite = [x["kl"] for x in kls if np.isfinite(x["kl"])]
    kl_min = min(finite) if finite else float("nan")

    # empirical decay slope of ln E[1 - pi_t^map(M*)]
    slopes = {}
    ts = np.arange(T)
    for name in policies:
        err = np.clip(1.0 - curves[name]["p_true_map"].mean(axis=0), 1e-16, None)
        mask = (ts >= 1) & (err > 1e-8)
        slopes[name] = (float(np.polyfit(ts[mask], np.log(err[mask]), 1)[0])
                        if mask.sum() >= 2 else float("nan"))

    if verbose:
        print("\n=== convergence rates (nats per step) ===")
        print(f"  slowest informative sensor KL (min over pairs/distances): "
              f"{kl_min:.4f}")
        for x in kls:
            print(f"    dist={x['distance']:.2f}  "
                  f"{x['true_label']}->{x['wrong_label']}: KL={x['kl']:.4f}")
        for name in policies:
            print(f"  fitted slope of ln E[1 - pi^map(M*)], {name}: "
                  f"{slopes[name]:+.4f}")

    # persist: long-format CSV + JSON with everything
    rows = []
    for name in policies:
        for t in range(T):
            row = {"policy": name, "t": t}
            for k in keys:
                row[f"{k}_mean"] = float(curves[name][k][:, t].mean())
                row[f"{k}_std"] = float(curves[name][k][:, t].std())
            rows.append(row)
    fields = ["policy", "t"] + [f"{k}_{s}" for k in keys for s in ("mean", "std")]
    _write_csv(rows, fields, os.path.join(out_dir, "convergence.csv"))
    _write_json({
        "config": {"n": config.n, "detection_radius": config.detection_radius,
                   "num_objects": config.num_objects, "N_res": config.N_res,
                   "epsilon": config.epsilon, "q_mine": config.q_mine,
                   "lambda_exp": config.lambda_exp, "beta": config.beta,
                   "num_episodes": num_episodes, "horizon": horizon,
                   "seed": seed},
        "sensor_kls": kls, "kl_min": kl_min, "fitted_slopes": slopes,
        "curves": {name: {k: curves[name][k].mean(axis=0)
                          for k in keys} for name in policies},
    }, os.path.join(out_dir, "convergence.json"))

    if plot:
        _plot_convergence(curves, kl_min, num_episodes, out_dir)
    return curves, kls, slopes


def _plot_convergence(curves, kl_min, num_episodes, out_dir):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("  (matplotlib not available; skipping plots)")
        return

    colors = {"optimal": "C0", "greedy": "C1", "random": "C2"}

    def _band(ax, ts, series, color, label, logy=False):
        mean = series.mean(axis=0)
        se = series.std(axis=0) / np.sqrt(num_episodes)
        lo = np.maximum(mean - se, 1e-16) if logy else mean - se
        ax.plot(ts, mean, color=color, label=label)
        ax.fill_between(ts, lo, mean + se, color=color, alpha=0.2)

    # figure 1: belief mass on the true map + expected Hamming error
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for name, data in curves.items():
        ts = np.arange(data["p_true_map"].shape[1])
        c = colors.get(name)
        _band(axes[0], ts, data["p_true_map"], c, name)
        _band(axes[1], ts, data["hamming"], c, name, logy=True)

    axes[0].set_xlabel("$t$")
    axes[0].set_ylabel(r"$\pi_t^{\mathrm{map}}(M^*)$")
    axes[0].set_title("belief mass on the true map")
    axes[0].legend()
    axes[1].set_yscale("log")
    axes[1].set_xlabel("$t$")
    axes[1].set_ylabel(r"$\mathbb{E}[d_M(M, M^*)]$")
    axes[1].set_title("expected Hamming error")
    axes[1].legend()
    fig.tight_layout()
    path = os.path.join(out_dir, "convergence.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  wrote {path}")

    # figure 2: decay rate of the residual error vs the theoretical KL slope
    fig, ax = plt.subplots(figsize=(6.5, 4.4))
    anchor = None
    for name, data in curves.items():
        ts = np.arange(data["p_true_map"].shape[1])
        err = np.clip(1.0 - data["p_true_map"].mean(axis=0), 1e-16, None)
        ax.plot(ts, np.log(err), color=colors.get(name), label=name)
        if name == "optimal":
            anchor = np.log(err[1])
    if anchor is not None and np.isfinite(kl_min):
        ts = np.arange(curves["optimal"]["p_true_map"].shape[1])
        ax.plot(ts, anchor - kl_min * (ts - 1), "k--", alpha=0.7,
                label=rf"slope $-\mathrm{{KL}}_{{\min}} = {-kl_min:.3f}$")
    ax.set_xlabel("$t$")
    ax.set_ylabel(r"$\ln \mathbb{E}[1 - \pi_t^{\mathrm{map}}(M^*)]$")
    ax.set_title("map-belief convergence rate")
    ax.legend()
    fig.tight_layout()
    path = os.path.join(out_dir, "convergence_rate.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  wrote {path}")

    # figure 3: factorized entropy and position entropy vs time
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for name, data in curves.items():
        ts = np.arange(data["H_fact"].shape[1])
        c = colors.get(name)
        _band(axes[0], ts, data["H_fact"], c, name)
        _band(axes[1], ts, data["H_pos"], c, name)

    axes[0].set_xlabel("$t$")
    axes[0].set_ylabel(r"$H_{\mathrm{fact}}(\pi_t)$")
    axes[0].set_title("factorized entropy")
    axes[0].legend()
    axes[1].set_xlabel("$t$")
    axes[1].set_ylabel(r"$H(\pi_t^{\mathrm{pos}})$")
    axes[1].set_title("position entropy")
    axes[1].legend()
    fig.tight_layout()
    path = os.path.join(out_dir, "convergence_entropy.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  wrote {path}")


# ============================================================
# CLI
# ============================================================

def _add_checkpoint_args(p):
    p.add_argument("--no-cache", action="store_true",
                   help="disable build/VI checkpointing (recompute from scratch)")
    p.add_argument("--checkpoint-seconds", type=int, default=60,
                   help="wall-clock seconds between value-iteration checkpoints")


def _add_common(p):
    p.add_argument("--n", type=int, default=2)
    p.add_argument("--detection-radius", type=int, default=1)
    p.add_argument("--num-objects", type=int, default=2)
    p.add_argument("--n-res", type=int, default=3)
    p.add_argument("--horizon", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out-dir", type=str, default=RESULTS_DIR)
    _add_checkpoint_args(p)


def main(argv=None):
    parser = argparse.ArgumentParser(description="UUV belief-MDP driver.")
    sub = parser.add_subparsers(dest="command")

    ps = sub.add_parser("solve", help="solve + visualize one rollout")
    _add_common(ps)

    pe = sub.add_parser("eval", help="Monte-Carlo evaluation vs. baselines")
    _add_common(pe)
    pe.add_argument("--episodes", type=int, default=50)

    pw = sub.add_parser("sweep", help="N_res near-optimality sweep")
    pw.add_argument("--n", type=int, default=2)
    pw.add_argument("--detection-radius", type=int, default=1)
    pw.add_argument("--num-objects", type=int, default=2)
    pw.add_argument("--n-values", type=int, nargs="+", default=[1, 2, 3])
    pw.add_argument("--episodes", type=int, default=30)
    pw.add_argument("--horizon", type=int, default=5)
    pw.add_argument("--seed", type=int, default=0)
    pw.add_argument("--out-dir", type=str, default=RESULTS_DIR)
    _add_checkpoint_args(pw)

    pc = sub.add_parser("convergence", help="map-belief convergence experiment")
    pc.add_argument("--n", type=int, default=2)
    pc.add_argument("--detection-radius", type=int, default=1)
    pc.add_argument("--num-objects", type=int, default=2)
    pc.add_argument("--n-res", type=int, default=3)
    pc.add_argument("--episodes", type=int, default=30)
    pc.add_argument("--horizon", type=int, default=40)
    pc.add_argument("--epsilon", type=float, default=None,
                    help="sensor noise override (default: config value)")
    pc.add_argument("--seed", type=int, default=0)
    pc.add_argument("--out-dir", type=str, default=RESULTS_DIR)
    _add_checkpoint_args(pc)

    pa = sub.add_parser("all", help="solve + eval + sweep + convergence (default)")
    _add_common(pa)
    pa.add_argument("--episodes", type=int, default=50)
    pa.add_argument("--n-values", type=int, nargs="+", default=[1, 2, 3])
    pa.add_argument("--conv-horizon", type=int, default=40,
                    help="horizon for the convergence experiment (default: 40)")
    pa.add_argument("--conv-episodes", type=int, default=None,
                    help="episodes for convergence (default: max(10, episodes//2))")

    # default to the "all" subcommand when none is given (also for flags-only)
    if argv is None:
        argv = sys.argv[1:]
    commands = {"solve", "eval", "sweep", "convergence", "all"}
    if not argv or argv[0] not in commands:
        argv = ["all"] + list(argv)

    args = parser.parse_args(argv)
    command = args.command
    cache = not args.no_cache
    ckpt_s = args.checkpoint_seconds

    if command == "solve":
        cfg = POMDPConfig(n=args.n, detection_radius=args.detection_radius,
                          num_objects=args.num_objects, N_res=args.n_res)
        run_solve(cfg, horizon=args.horizon, seed=args.seed, out_dir=args.out_dir,
                  cache=cache, checkpoint_seconds=ckpt_s)

    elif command == "eval":
        cfg = POMDPConfig(n=args.n, detection_radius=args.detection_radius,
                          num_objects=args.num_objects, N_res=args.n_res)
        run_eval(cfg, num_episodes=args.episodes, horizon=args.horizon,
                 seed=args.seed, out_dir=args.out_dir,
                 cache=cache, checkpoint_seconds=ckpt_s)

    elif command == "sweep":
        run_sweep(n=args.n, detection_radius=args.detection_radius,
                  num_objects=args.num_objects, N_values=tuple(args.n_values),
                  num_episodes=args.episodes, horizon=args.horizon,
                  seed=args.seed, out_dir=args.out_dir,
                  cache=cache, checkpoint_seconds=ckpt_s)

    elif command == "convergence":
        kwargs = dict(n=args.n, detection_radius=args.detection_radius,
                      num_objects=args.num_objects, N_res=args.n_res)
        if args.epsilon is not None:
            kwargs["epsilon"] = args.epsilon
        cfg = POMDPConfig(**kwargs)
        run_convergence(cfg, num_episodes=args.episodes, horizon=args.horizon,
                        seed=args.seed, out_dir=args.out_dir,
                        cache=cache, checkpoint_seconds=ckpt_s)

    elif command == "all":
        cfg = POMDPConfig(n=args.n, detection_radius=args.detection_radius,
                          num_objects=args.num_objects, N_res=args.n_res)
        mdp, _ = run_solve(cfg, horizon=args.horizon, seed=args.seed,
                           out_dir=args.out_dir, cache=cache,
                           checkpoint_seconds=ckpt_s)
        run_eval(cfg, mdp=mdp, num_episodes=args.episodes, horizon=args.horizon,
                 seed=args.seed, out_dir=args.out_dir,
                 cache=cache, checkpoint_seconds=ckpt_s)
        run_sweep(n=args.n, detection_radius=args.detection_radius,
                  num_objects=args.num_objects, N_values=tuple(args.n_values),
                  num_episodes=max(10, args.episodes // 2), horizon=args.horizon,
                  seed=args.seed, out_dir=args.out_dir,
                  cache=cache, checkpoint_seconds=ckpt_s)
        conv_eps = (args.conv_episodes if args.conv_episodes is not None
                    else max(10, args.episodes // 2))
        run_convergence(cfg, mdp=mdp, num_episodes=conv_eps,
                        horizon=args.conv_horizon, seed=args.seed,
                        out_dir=args.out_dir, cache=cache,
                        checkpoint_seconds=ckpt_s)


if __name__ == "__main__":
    main()
