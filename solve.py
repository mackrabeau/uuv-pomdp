"""Build the exact belief-MDP, solve it with value iteration,
simulate the resulting policy, and log metrics.

This is the ground-truth path used to (a) produce the n=2 exact solution and
(b) run the N_res near-optimality sweep that numerically validates the
Saldi/Kara quantization theorem (J(gamma_n) -> J* as the covering radius
b_2 -> 0).

Usage:
    python solve.py solve            # build + solve + simulate one tiny grid
    python solve.py sweep            # N_res near-optimality sweep on n=2
"""

import argparse
import csv
import json
import os
import time

import numpy as np

from config import POMDPConfig
from belief_mdp import BeliefMDP


# ==== priors / initial belief ====

def prior_from_config(config):
    """Per-cell label prior q over {0,...,num_objects-1}.

    q = [1 - rho_mine - rho_obj, rho_mine, rho_obj] truncated/renormalised to
    the actual label count so num_objects=2 gives [1 - rho_mine, rho_mine].
    """
    if config.num_objects == 1:
        return np.array([1.0])
    if config.num_objects == 2:
        return np.array([1.0 - config.rho_mine, config.rho_mine])
    q = np.zeros(config.num_objects)
    q[0] = 1.0 - config.rho_mine - config.rho_obj
    q[1] = config.rho_mine
    q[2] = config.rho_obj
    return q


def initial_belief(mdp, config, p0=None):
    """Initial joint belief pi_0 = delta_{p0} * prod_k q(M^k)."""
    ss = mdp.ss
    if p0 is None:
        p0 = ss.all_positions[0]
    q = prior_from_config(config)
    return mdp.filter.initial_belief(tuple(p0), q)


# ==== build + solve ====

def build_and_solve(config, verbose=True):
    """Build the finite belief-MDP and run value iteration.

    Returns (mdp, info) where info records sizes, timings and VI diagnostics.
    """
    mdp = BeliefMDP(config)

    t0 = time.time()
    mdp.build(verbose=verbose)
    build_time = time.time() - t0

    t1 = time.time()
    V, policy = mdp.value_iteration(verbose=verbose)
    vi_time = time.time() - t1

    info = {
        "n": config.n,
        "num_objects": config.num_objects,
        "N_res": config.N_res,
        "m": mdp.ss.m,
        "num_lattice_points": len(mdp.points),
        "num_actions": len(mdp.actions),
        "covering_radius_b2": mdp.lattice.covering_radius(),
        "build_time_s": build_time,
        "vi_time_s": vi_time,
        "vi_iterations": mdp.iterations,
        "V_min": float(V.min()),
        "V_max": float(V.max()),
    }
    return mdp, info


def value_at_initial_belief(mdp, config, p0=None):
    """J(gamma_n) = V_N(Q_N(pi_0)): finite-MDP optimal cost at the start belief."""
    pi0 = initial_belief(mdp, config, p0)
    i = mdp.index[mdp._key(mdp.lattice.quantize(pi0))]
    return float(mdp.V[i])


# ==== simulate the policy in the exact model ====

def simulate_policy(mdp, config, num_episodes=50, horizon=30, seed=0, p0=None):
    """Monte-Carlo rollout of gamma_n in the exact (unquantized) belief-MDP.

    At each step the true position/observation are sampled from the exact
    kernels, the belief is updated by the exact filter, and the action is the
    quantized-policy lookup. Returns aggregate metrics: empirical discounted
    cost, final map-reconstruction error, and safety exposure to mines.
    """
    ss = mdp.ss
    rng = np.random.default_rng(seed)
    q = prior_from_config(config)
    if p0 is None:
        p0 = ss.all_positions[0]

    disc_costs = []
    map_errors = []
    mine_exposures = []

    for _ in range(num_episodes):
        true_map = rng.choice(config.num_objects, size=(config.n, config.n), p=q)
        true_pos = np.array(p0)
        belief = mdp.filter.initial_belief(tuple(true_pos), q)

        # cells that carry a mine (label 1); used for safety exposure
        mine_cells = list(zip(*np.where(true_map == 1)))

        disc_cost = 0.0
        mine_exposure = 0
        discount = 1.0

        for _t in range(horizon):
            u = mdp.action_for(belief)

            # exact stage cost of taking u at the current (unquantized) belief
            disc_cost += discount * mdp.stage_cost(belief, u)
            discount *= config.beta

            # advance the true position under P(p'|p,u)
            trans = ss.state_transition_kernel(true_pos, u)
            cells = list(trans.keys())
            probs = list(trans.values())
            true_pos = np.array(cells[rng.choice(len(cells), p=probs)])

            # safety exposure: within d_min of any true mine
            for mc in mine_cells:
                if np.linalg.norm(true_pos - np.array(mc)) <= config.d_min:
                    mine_exposure += 1
                    break

            # observe + exact filter update
            y = ss.sample_observation(true_map, true_pos, rng)
            belief = mdp.filter.F(belief, y, u)

        # final MAP map estimate vs. truth
        B = belief.reshape(ss.num_maps, ss.num_positions)
        map_hat = ss.maps[int(B.sum(axis=1).argmax())]
        map_errors.append(int((map_hat != true_map).sum()))

        disc_costs.append(disc_cost)
        mine_exposures.append(mine_exposure)

    num_cells = config.n * config.n
    return {
        "num_episodes": num_episodes,
        "horizon": horizon,
        "sim_discounted_cost_mean": float(np.mean(disc_costs)),
        "sim_discounted_cost_std": float(np.std(disc_costs)),
        "final_map_error_mean": float(np.mean(map_errors)),
        "final_map_accuracy": 1.0 - float(np.mean(map_errors)) / num_cells,
        "mine_exposure_mean": float(np.mean(mine_exposures)),
    }


# ==== orchestration ====

def solve_and_report(config, simulate=True, num_episodes=50, horizon=30,
                     seed=0, verbose=True):
    """Full Tier-0 pipeline for one config: build, solve, evaluate, simulate."""
    if verbose:
        print(f"=== exact solve: n={config.n}, num_objects={config.num_objects}, "
              f"N_res={config.N_res} ===")

    mdp, info = build_and_solve(config, verbose=verbose)

    # finite-model value at the start belief (collapses to a vertex at coarse N)
    info["V_N_pi0"] = value_at_initial_belief(mdp, config)

    if simulate:
        sim = simulate_policy(mdp, config, num_episodes=num_episodes,
                              horizon=horizon, seed=seed)
        info.update(sim)
        # empirical performance of the policy = the J(gamma_n) the theorem is about
        info["J_gamma_n"] = info["sim_discounted_cost_mean"]
    else:
        info["J_gamma_n"] = info["V_N_pi0"]

    # policy action distribution (sanity diagnostic)
    counts = {}
    for a in mdp.policy:
        counts[tuple(mdp.actions[a])] = counts.get(tuple(mdp.actions[a]), 0) + 1
    info["policy_action_counts"] = {str(k): v for k, v in counts.items()}

    if verbose:
        print(f"  |Pi_N|={info['num_lattice_points']}, b_2={info['covering_radius_b2']:.5f}")
        print(f"  V_N(pi_0)={info['V_N_pi0']:.5f}")
        if simulate:
            print(f"  J(gamma_n)=sim discounted cost={info['sim_discounted_cost_mean']:.5f} "
                  f"+/- {info['sim_discounted_cost_std']:.5f}")
            print(f"  final map accuracy={info['final_map_accuracy']:.4f}, "
                  f"mine exposure/episode={info['mine_exposure_mean']:.3f}")

    return mdp, info


# ==== N_res near-optimality sweep ====

def nres_sweep(n=2, num_objects=2, detection_radius=1, N_values=(1, 2, 3),
               simulate=True, num_episodes=50, horizon=30, seed=0,
               out_dir="results", plot=True, verbose=True):
    """Sweep the type-lattice resolution N_res and record convergence.

    For each N in N_values, records J(gamma_n)=V_N(pi_0) and the covering
    radius b_2, plus the empirical gap to the finest resolution. Writes a CSV
    and (optionally) a convergence plot of J(gamma_n) and b_2 vs N.
    """
    os.makedirs(out_dir, exist_ok=True)
    rows = []

    for N in N_values:
        cfg = POMDPConfig(n=n, detection_radius=detection_radius,
                          num_objects=num_objects, N_res=N)
        _, info = solve_and_report(cfg, simulate=simulate,
                                   num_episodes=num_episodes, horizon=horizon,
                                   seed=seed, verbose=verbose)
        rows.append(info)

    # empirical gap vs the finest resolution (largest N)
    finest_J = rows[-1]["J_gamma_n"]
    for r in rows:
        r["gap_to_finest"] = abs(r["J_gamma_n"] - finest_J)

    # ---- persist raw data ----
    csv_path = os.path.join(out_dir, "nres_sweep.csv")
    fields = ["N_res", "m", "num_lattice_points", "covering_radius_b2",
              "J_gamma_n", "gap_to_finest", "V_N_pi0", "build_time_s",
              "vi_time_s", "vi_iterations"]
    if simulate:
        fields += ["sim_discounted_cost_mean", "sim_discounted_cost_std",
                   "final_map_accuracy", "mine_exposure_mean"]
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for r in rows:
            writer.writerow(r)

    json_path = os.path.join(out_dir, "nres_sweep.json")
    with open(json_path, "w") as f:
        json.dump(rows, f, indent=2)

    if verbose:
        print(f"\nsweep summary (n={n}, num_objects={num_objects}, m={rows[0]['m']}):")
        print(f"  {'N':>3} {'|Pi_N|':>10} {'b_2':>10} {'J(gamma_n)':>12} "
              f"{'gap':>10} {'build(s)':>10}")
        for r in rows:
            print(f"  {r['N_res']:>3} {r['num_lattice_points']:>10} "
                  f"{r['covering_radius_b2']:>10.5f} {r['J_gamma_n']:>12.5f} "
                  f"{r['gap_to_finest']:>10.5f} {r['build_time_s']:>10.2f}")
        print(f"  wrote {csv_path} and {json_path}")

    if plot:
        _plot_sweep(rows, out_dir, n, num_objects)

    return rows


def _plot_sweep(rows, out_dir, n, num_objects):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    Ns = [r["N_res"] for r in rows]
    b2 = [r["covering_radius_b2"] for r in rows]
    J = [r["J_gamma_n"] for r in rows]
    Jerr = [r.get("sim_discounted_cost_std", 0.0) for r in rows]
    gap = [r["gap_to_finest"] for r in rows]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

    # left: empirical J(gamma_n) and covering radius vs N (shared x = resolution)
    ax = axes[0]
    ax.errorbar(Ns, J, yerr=Jerr, fmt="o-", color="C0", capsize=3,
                label=r"$J(\gamma_n)$ (simulated)")
    ax.set_xlabel("type-lattice resolution $N$")
    ax.set_ylabel(r"$J(\gamma_n)$", color="C0")
    ax.tick_params(axis="y", labelcolor="C0")
    ax.set_xticks(Ns)
    ax2 = ax.twinx()
    ax2.plot(Ns, b2, "s--", color="C3", label=r"covering radius $b_2$")
    ax2.set_ylabel(r"covering radius $b_2$", color="C3")
    ax2.tick_params(axis="y", labelcolor="C3")
    ax.set_title(f"near-optimality convergence (n={n}, L={num_objects})")

    # right: empirical gap vs covering radius (the theorem's driving quantity)
    ax = axes[1]
    ax.plot(b2, gap, "o-", color="C2")
    ax.set_xlabel(r"covering radius $b_2$")
    ax.set_ylabel(r"$|J(\gamma_n) - J(\gamma_{\mathrm{finest}})|$")
    ax.set_title("gap vs. covering radius")
    ax.invert_xaxis()  # finer lattice (smaller b_2) to the right

    fig.tight_layout()
    fig_path = os.path.join(out_dir, "nres_sweep.png")
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)
    print(f"  wrote {fig_path}")


# ==== CLI ====

def _build_argparser():
    p = argparse.ArgumentParser(description="Tier-0 exact belief-MDP driver.")
    sub = p.add_subparsers(dest="command", required=True)

    ps = sub.add_parser("solve", help="build + solve + simulate one grid")
    ps.add_argument("--n", type=int, default=2)
    ps.add_argument("--num-objects", type=int, default=2)
    ps.add_argument("--detection-radius", type=int, default=1)
    ps.add_argument("--n-res", type=int, default=2)
    ps.add_argument("--episodes", type=int, default=50)
    ps.add_argument("--horizon", type=int, default=30)
    ps.add_argument("--seed", type=int, default=0)
    ps.add_argument("--no-sim", action="store_true")

    pw = sub.add_parser("sweep", help="N_res near-optimality sweep")
    pw.add_argument("--n", type=int, default=2)
    pw.add_argument("--num-objects", type=int, default=2)
    pw.add_argument("--detection-radius", type=int, default=1)
    pw.add_argument("--n-values", type=int, nargs="+", default=[1, 2, 3])
    pw.add_argument("--episodes", type=int, default=50)
    pw.add_argument("--horizon", type=int, default=30)
    pw.add_argument("--seed", type=int, default=0)
    pw.add_argument("--no-sim", action="store_true")
    pw.add_argument("--no-plot", action="store_true")
    pw.add_argument("--out-dir", type=str, default="results")
    return p


def main(argv=None):
    args = _build_argparser().parse_args(argv)

    if args.command == "solve":
        cfg = POMDPConfig(n=args.n, detection_radius=args.detection_radius,
                          num_objects=args.num_objects, N_res=args.n_res)
        solve_and_report(cfg, simulate=not args.no_sim,
                         num_episodes=args.episodes, horizon=args.horizon,
                         seed=args.seed)

    elif args.command == "sweep":
        nres_sweep(n=args.n, num_objects=args.num_objects,
                   detection_radius=args.detection_radius,
                   N_values=tuple(args.n_values), simulate=not args.no_sim,
                   num_episodes=args.episodes, horizon=args.horizon,
                   seed=args.seed, out_dir=args.out_dir, plot=not args.no_plot)


if __name__ == "__main__":
    main()
