"""solve.py -- build, solve, simulate, and plot the UUV belief-MDP.

Single entry point:
    solver = build_and_solve(config)   # ExactVI or PerseusPBVI via config.use_pbvi

Paper experiment phases live under tests/ (run from reference/):
    python -m tests.solver_validation
    python -m tests.policy_comparison
    python -m tests.noise_sensitivity
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import pickle
import tempfile
import time

import numpy as np

from belief_mdp import ExactVI


# human-readable names for the 9 grid actions u = (di, dj)
ACTION_NAMES = {
    (0, 0): "stay",
    (1, 0): "down", (-1, 0): "up",
    (0, 1): "right", (0, -1): "left",
    (1, 1): "down-right", (1, -1): "down-left",
    (-1, 1): "up-right", (-1, -1): "up-left",
}

LABEL_CHARS = {0: ".", 1: "M", 2: "O"}
RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")  # <repo root>/results


# ============================================================
# checkpointing (survive laptop sleep / shutdown)
# ============================================================

def _cache_key(config):
    """Artifact-name key identifying a build/solve by its config.

    Includes every parameter that affects C / eta_n / V so flipping e.g.
    use_rao or lambda_mine cannot silently reuse a stale artifact.
    """
    params = (
        config.q_mine, config.q_obj, config.slip_prob, config.epsilon,
        config.d_min, config.beta, config.lambda_exp,
        config.lambda_mine, config.lambda_obj, config.use_rao,
        config.vi_tol, config.vi_max_iter,
    )
    tag = hashlib.md5(repr(params).encode()).hexdigest()[:8]
    water = ("_water" if getattr(config, "open_water", False) else "") + \
            ("_block" if getattr(config, "objects_block", False) else "")
    return (f"n{config.n}_r{config.detection_radius}"
            f"_L{config.num_objects}_N{config.N_res}{water}_{tag}")


def _wandb_run():
    """Active wandb run, or None if wandb is unused / not initialized."""
    try:
        import wandb
    except ImportError:
        return None
    return wandb.run


def _artifact_name(kind: str, key: str) -> str:
    # wandb artifact names: letters, digits, _, -, .
    return f"uuv-{kind}-{key}"


def _save_build_artifact(mdp, key, verbose=True):
    """Log Exact-VI build tables (points, C, eta_n) as a wandb artifact."""
    run = _wandb_run()
    if run is None:
        return
    import wandb

    with tempfile.TemporaryDirectory() as td:
        path = os.path.join(td, "build.pkl")
        with open(path, "wb") as f:
            pickle.dump({"points": np.stack(mdp.points), "C": mdp.C,
                         "eta_n": mdp.eta_n}, f)
        art = wandb.Artifact(_artifact_name("build", key), type="build")
        art.add_file(path, name="build.pkl")
        run.log_artifact(art, aliases=["latest"])
    if verbose:
        print(f"  logged build artifact {_artifact_name('build', key)}:latest")


def _load_build_artifact(mdp, key, verbose=True) -> bool:
    """Restore build tables from wandb; return True on success."""
    run = _wandb_run()
    if run is None:
        return False
    import wandb

    name = f"{_artifact_name('build', key)}:latest"
    try:
        art = run.use_artifact(name)
        root = art.download()
    except Exception as exc:  # noqa: BLE001 -- missing artifact is expected
        if verbose:
            print(f"  no build artifact {name} ({exc.__class__.__name__})")
        return False

    with open(os.path.join(root, "build.pkl"), "rb") as f:
        d = pickle.load(f)
    mdp.points = [row for row in d["points"]]
    mdp.index = {mdp._key(pt): i for i, pt in enumerate(mdp.points)}
    mdp.C = d["C"]
    mdp.eta_n = d["eta_n"]
    mdp.P_action = None
    if verbose:
        print(f"  loaded build artifact {name}")
    return True


def _save_vi_artifact(key, V, policy, sweep, diff, verbose=True):
    """Log VI progress (like an ML epoch checkpoint)."""
    run = _wandb_run()
    if run is None:
        return
    import wandb

    with tempfile.TemporaryDirectory() as td:
        path = os.path.join(td, "vi.npz")
        np.savez(path, V=V, policy=policy, sweep=sweep, diff=diff)
        art = wandb.Artifact(_artifact_name("vi", key), type="checkpoint")
        art.add_file(path, name="vi.npz")
        run.log_artifact(art, aliases=["latest", f"sweep-{sweep}"])
    run.log({"vi/sweep": sweep, "vi/delta": float(diff)})
    if verbose:
        print(f"  [checkpoint] sweep {sweep}, delta={diff:.2e} "
              f"-> {_artifact_name('vi', key)}:latest")


def _load_vi_artifact(key, verbose=True):
    """Load latest VI checkpoint from wandb, or None."""
    run = _wandb_run()
    if run is None:
        return None
    name = f"{_artifact_name('vi', key)}:latest"
    try:
        art = run.use_artifact(name)
        root = art.download()
    except Exception as exc:  # noqa: BLE001
        if verbose:
            print(f"  no VI artifact {name} ({exc.__class__.__name__})")
        return None
    data = np.load(os.path.join(root, "vi.npz"))
    if verbose:
        print(f"  loaded VI artifact {name} at sweep {int(data['sweep'])}")
    return data


def checkpointed_value_iteration(mdp, key, checkpoint_every=50,
                                 resume=True, verbose=True):
    """Value iteration with wandb artifacts every `checkpoint_every` sweeps.

    Mirrors FiniteBeliefMDP.value_iteration, but can resume from the latest
    VI artifact when a wandb run is active. Without a run, behaves like plain VI.
    """
    num_points = len(mdp.points)
    start_sweep = 0
    V = np.zeros(num_points)
    policy = np.zeros(num_points, dtype=int)
    diff = np.inf

    if resume:
        data = _load_vi_artifact(key, verbose=verbose)
        if data is not None:
            V = data["V"]
            policy = data["policy"].astype(int)
            start_sweep = int(data["sweep"])
            prev_diff = float(data["diff"])
            if prev_diff < mdp.config.vi_tol:
                mdp.V, mdp.policy, mdp.iterations = V, policy, start_sweep
                if verbose:
                    print("  VI already converged (wandb checkpoint); loaded.")
                return V, policy
            if verbose:
                print(f"  resuming VI at sweep {start_sweep} "
                      f"(delta={prev_diff:.2e})")

    mdp.transition_matrices()
    sweep = start_sweep
    try:
        for sweep in range(start_sweep, mdp.config.vi_max_iter):
            _, V_new, policy = mdp.bellman_backup(V)
            diff = np.max(np.abs(V_new - V))
            V = V_new

            if (sweep + 1) % checkpoint_every == 0:
                _save_vi_artifact(key, V, policy, sweep + 1, diff,
                                  verbose=verbose)

            if diff < mdp.config.vi_tol:
                break
    except KeyboardInterrupt:
        _save_vi_artifact(key, V, policy, sweep + 1, diff, verbose=True)
        print(f"\n  interrupted; saved VI checkpoint at sweep {sweep + 1}. "
              f"Re-run under the same wandb project to resume.")
        raise

    mdp.V = V
    mdp.policy = policy
    mdp.iterations = sweep + 1
    _save_vi_artifact(key, V, policy, sweep + 1, diff, verbose=verbose)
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


def build_and_solve(config, verbose=True, checkpoint=True,
                    checkpoint_every=50):
    """Solve via Exact VI or Perseus PBVI according to config.use_pbvi.

    Exact VI (use_pbvi=False):
        Builds the finite belief-MDP and runs value iteration. With
        checkpoint=True and an active wandb.run, build tables and VI sweeps
        are logged/resumed as artifacts (ML-epoch style).

    PBVI (use_pbvi=True):
        Runs Perseus with config.pbvi_* hyperparameters.
    """
    t0 = time.time()

    if config.use_pbvi:
        from solve_pbvi import PerseusPBVI
        solver = PerseusPBVI(config)
        solver.solve(verbose=verbose)
        if verbose:
            print(f"  PBVI |X|=m={solver.ss.m}, |B|={len(solver.B)}")
        return solver

    # ---- Exact VI ----
    mdp = ExactVI(config)
    key = _cache_key(config)

    if not checkpoint or _wandb_run() is None:
        if checkpoint and verbose and _wandb_run() is None:
            print("  (no active wandb run; solving without checkpoints)")
        mdp.solve(verbose=verbose)
    else:
        if not _load_build_artifact(mdp, key, verbose=verbose):
            mdp.build(verbose=verbose)
            _save_build_artifact(mdp, key, verbose=verbose)
        checkpointed_value_iteration(
            mdp, key, checkpoint_every=checkpoint_every,
            resume=True, verbose=verbose,
        )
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
    """MAP position, MAP map, and config-aware uncertainty I(belief)."""
    ss = mdp.ss
    B = belief.reshape(ss.num_maps, ss.num_positions)
    pos_hat = ss.all_positions[int(B.sum(axis=0).argmax())]
    map_hat = ss.maps[int(B.sum(axis=1).argmax())]
    I = mdp.costs.I(belief)
    return pos_hat, map_hat, I


def _map_id(ss, M):
    """Index of map M in ss.maps (base-L, first cell most significant)."""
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
    """KL(rho_d(.|l) || rho_d(.|l')) per label pair and in-range distance."""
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
# policies: optimal + baselines
# ============================================================

def policy_optimal(mdp, belief, rng):
    """Solved policy: look up the VI / PBVI action at this belief."""
    return mdp.action_for(belief)


def policy_random(mdp, belief, rng):
    """Uniform random walk baseline."""
    return mdp.actions[rng.integers(len(mdp.actions))]


def policy_greedy(mdp, belief, rng):
    """Greedy baseline: minimise the one-step stage cost c(pi,u)."""
    costs = [mdp.costs.stage_cost(belief, u) for u in mdp.actions]
    return mdp.actions[int(np.argmin(costs))]


POLICIES = {
    "optimal": policy_optimal,
    "random": policy_random,
    "greedy": policy_greedy,
}


# ============================================================
# simulation
# ============================================================

def simulate(mdp, config, policy, horizon, env_rng, policy_rng=None, p0=None):
    """Roll out `policy` for one episode in the exact model.

    `env_rng` drives the environment; `policy_rng` drives the policy (random
    baseline). Splitting streams lets different policies share an environment.
    Stage cost uses CostModel.c_exp (respects config.use_rao) + c_safe.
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

        c_exp = mdp.costs.c_exp(belief, u)   # respects config.use_rao
        c_safe = mdp.costs.c_safe(belief, u)
        cost = config.lambda_exp * c_exp + c_safe
        step_costs.append(cost)
        cost_exp_steps.append(config.lambda_exp * c_exp)
        cost_safe_steps.append(c_safe)
        disc_cost += discount * cost
        disc_exp += discount * config.lambda_exp * c_exp
        disc_safe += discount * c_safe
        discount *= config.beta

        trans = ss.state_transition_kernel(true_pos, u)
        cells = list(trans.keys())
        probs = list(trans.values())
        true_pos = np.array(cells[env_rng.choice(len(cells), p=probs)])
        path.append(tuple(int(x) for x in true_pos))

        for mc in mine_cells:
            if np.linalg.norm(true_pos - np.array(mc)) <= config.d_min:
                mine_exposure += 1
                break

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
# terminal visualization
# ============================================================

def _render_grid(cell_strings, n):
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
    n = true_map.shape[0]
    print("path taken (X = UUV, over the true map):")
    for t, pos in enumerate(path):
        print(f"  t = {t}:")
        cells = [[LABEL_CHARS.get(int(true_map[i, j]), "?") for j in range(n)]
                 for i in range(n)]
        cells[pos[0]][pos[1]] = "X"
        _render_grid(cells, n)


def render_path_overlay(true_map, path):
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
    parts = [str(path[0])]
    for u, nxt in zip(actions, path[1:]):
        parts.append(f" --{ACTION_NAMES.get(u, u)}--> {nxt}")
    print("trajectory: " + "".join(parts))


def visualize_run(mdp, config, result, V0):
    """Full terminal report for a single rollout."""
    print("\n" + "=" * 52)
    print(f" UUV rollout  (n={config.n}, N_res={config.N_res}, "
          f"r={config.detection_radius}, "
          f"{'PBVI' if config.use_pbvi else 'ExactVI'}, "
          f"{'Rao' if config.use_rao else 'Shannon'})")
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
# plots (used by tests / notebooks)
# ============================================================

def plot_msee_trajectories(trials, out_dir, ci=0.95, filename="msee_trajectories.png",
                           title=None):
    """Paper-style mean MSEE vs t with confidence bands (Fig. 1a).

    Left: map MSEE (expected Hamming under the map marginal).
    Right: position MSEE (E[||p - p*||] under the position marginal).
    One curve per policy in `trials`; band is mean ± z_{ci} * stderr.
    """
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from scipy.stats import norm
    except ImportError:
        print("  (matplotlib/scipy not available; skipping MSEE plot)")
        return None

    z = float(norm.ppf(0.5 + ci / 2.0))
    # stable colors for short names and exp-prefixed labels
    colors = {
        "optimal": "C0", "greedy": "C1", "random": "C2",
        "optimal-shannon": "C0", "greedy-shannon": "C1",
        "optimal-rao": "C3", "greedy-rao": "C4",
        "shannon": "C3", "rao": "C4",
    }

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    if title:
        fig.suptitle(title)
    for name, runs in trials.items():
        n = len(runs)
        if n == 0:
            continue
        map_mat = np.stack([r["metrics"]["hamming"] for r in runs], axis=0)
        pos_mat = np.stack([r["metrics"]["msee_pos"] for r in runs], axis=0)
        ts = np.arange(map_mat.shape[1])
        c = colors.get(name, None)

        for ax, mat in ((axes[0], map_mat), (axes[1], pos_mat)):
            mean = mat.mean(axis=0)
            se = mat.std(axis=0) / max(np.sqrt(n), 1.0)
            ax.plot(ts, mean, color=c, label=name)
            ax.fill_between(ts, mean - z * se, mean + z * se,
                            color=c, alpha=0.2)

    axes[0].set_xlabel("$t$")
    axes[0].set_ylabel(r"$\mathrm{MSEE}_{\mathrm{map}}(t)$")
    axes[0].set_title("map MSEE (expected Hamming)")
    axes[0].legend()
    axes[1].set_xlabel("$t$")
    axes[1].set_ylabel(r"$\mathrm{MSEE}_{\mathrm{pos}}(t)$")
    axes[1].set_title("position MSEE")
    axes[1].legend()

    fig.tight_layout()
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, filename)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  wrote {path}")
    return path


def plot_nres_sweep(rows, out_dir, n, num_objects):
    """Near-optimality sweep: J(gamma_n) and gap vs covering radius."""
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


def plot_convergence(curves, kl_min, num_episodes, out_dir):
    """Map-belief convergence: mass on M*, Hamming, rate, entropies."""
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

    fig, ax = plt.subplots(figsize=(6.5, 4.4))
    anchor = None
    for name, data in curves.items():
        ts = np.arange(data["p_true_map"].shape[1])
        err = np.clip(1.0 - data["p_true_map"].mean(axis=0), 1e-16, None)
        ax.plot(ts, np.log(err), color=colors.get(name), label=name)
        if name == "optimal":
            anchor = np.log(err[1]) if len(err) > 1 else np.log(err[0])
    if anchor is not None and np.isfinite(kl_min):
        ts = np.arange(next(iter(curves.values()))["p_true_map"].shape[1])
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
