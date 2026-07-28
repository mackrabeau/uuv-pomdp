"""solve_pbvi.py -- Perseus randomized point-based value iteration for the UUV POMDP.

Implements the randomized PBVI scheme of

    M. T. J. Spaan and N. Vlassis, "Perseus: Randomized Point-based Value
    Iteration for POMDPs", JAIR 24 (2005), 195-220,

and compares it against the exact belief-MDP value iteration in belief_mdp.py.

Adaptation for nonlinear stage cost
-----------------------------------
Classic Perseus stores V as a set of alpha-vectors, which is exact when the
stage cost is linear in the belief. Here c_safe is linear, but c_exp is an
entropy information-gain term (a rho-POMDP). Alpha-vector tangents are
numerically unstable for entropy, so we keep Perseus's *randomized backup
schedule* and apply the *exact nonlinear* Bellman backup on a finite set B of
sampled beliefs:

    V(b) = min_u  c(b,u) + beta * sum_y G(y|b,u) V( NN_B( F(b,y,u) ) )

where NN_B is nearest-neighbour interpolation onto B. The policy is the
greedy one-step lookahead under the same backup. This matches exact VI on the
type lattice when B covers the reachable beliefs, and scales past the lattice
to larger grids where |Pi_N| is infeasible.

CLI:
    python solve_pbvi.py compare   # exact VI vs Perseus (default, small n)
    python solve_pbvi.py pbvi      # Perseus only + one rollout
    python solve_pbvi.py scale     # Perseus on larger grids (exact VI skipped)
"""

import argparse
import os
import sys
import time

import numpy as np

from config import POMDPConfig
from state_space import StateSpace
from filter_exact import NonlinearFilter
from costs import CostModel

import solve  # reuse make_prior, simulate, build_and_solve, visualize helpers


# ============================================================
# Perseus PBVI solver (nonlinear point-based)
# ============================================================

class PerseusPBVI:
    """Perseus randomized point-based VI on the (rho-)POMDP.

    Value function: a table self.V over the sampled belief set self.B.
    Action at an arbitrary belief: greedy one-step lookahead using NN
    interpolation of V onto B.
    """

    def __init__(self, config):
        self.config = config
        self.beta = config.beta

        self.ss = StateSpace(config)
        self.filter = NonlinearFilter(self.ss)
        self.costs = CostModel(self.ss, self.filter, config)
        self.actions = self.ss.actions

        self.num_maps = self.ss.num_maps
        self.num_pos = self.ss.num_positions
        self.m = self.ss.m

        # filled by solve()
        self.B = None            # (nB, m) belief points
        self.V = None            # (nB,) values
        self.policy = None       # (nB,) greedy action indices on B
        self.iterations = None
        self.solve_time = None

    def _successors(self, pi, u):
        """(probs, next_beliefs) as flat rows, for every y with G(y|pi,u) > 0."""
        probs, next_beliefs = self.filter.successors(pi, u)
        return probs, next_beliefs.reshape(len(probs), -1)

    # ---- belief-point sampling ----

    def _bkey(self, b):
        return np.round(b, 6).tobytes()

    def collect_beliefs(self, num_beliefs=250, seed=0, p0=None, q=None,
                        restart_prob=0.1, verbose=True):
        """Sample reachable beliefs by simulating random-action trajectories."""
        ss = self.ss
        rng = np.random.default_rng(seed)
        if p0 is None:
            p0 = ss.all_positions[0]
        if q is None:
            q = solve.make_prior(self.config)

        b0 = self.filter.initial_belief(tuple(p0), q)
        beliefs = [b0]
        seen = {self._bkey(b0)}
        b = b0
        stall = 0
        while len(beliefs) < num_beliefs and stall < num_beliefs * 50:
            if rng.random() < restart_prob:
                b = b0
            u = self.actions[rng.integers(len(self.actions))]
            probs, nexts = self._successors(b, u)
            if len(probs) == 0:
                b = b0
                stall += 1
                continue
            probs = probs / probs.sum()
            b = nexts[rng.choice(len(probs), p=probs)]
            k = self._bkey(b)
            if k not in seen:
                seen.add(k)
                beliefs.append(b)
                stall = 0
            else:
                stall += 1
        if verbose:
            print(f"  collected {len(beliefs)} belief points "
                  f"(requested {num_beliefs})")
        return np.stack(beliefs)

    # ---- NN interpolation of V onto B ----

    def _nn_index(self, pi):
        """Index of the nearest belief in B (Euclidean)."""
        d2 = np.sum((self.B - np.asarray(pi).reshape(1, -1)) ** 2, axis=1)
        return int(d2.argmin())

    def _nn_value(self, pi):
        return float(self.V[self._nn_index(pi)])

    @staticmethod
    def _nn_indices(points, B):
        """NN index into B for every row of points, via ||x-y||^2 expansion."""
        # (n,1) + (1,nB) - 2 (n,nB)  -- avoids a (n, nB, m) temporary
        p_norm = np.einsum("ij,ij->i", points, points)[:, None]
        b_norm = np.einsum("ij,ij->i", B, B)[None, :]
        d2 = p_norm + b_norm - 2.0 * (points @ B.T)
        return d2.argmin(axis=1)

    def _nn_values_batch(self, Pmat):
        idx = self._nn_indices(np.asarray(Pmat, dtype=float), self.B)
        return self.V[idx]

    # ---- cached transitions on B + Bellman backup ----

    def _build_cache(self, verbose=True):
        """Precompute stage costs and NN-projected successors for every (b,u).

        For each belief b in B and action u we store:
            C[i,a]              = c(B[i], u_a)
            succ_idx[i][a]     = array of NN indices into B for each next belief
            succ_prob[i][a]    = corresponding G(y|b,u) probabilities
        so each backup is a cheap weighted sum over cached indices.
        """
        nB = len(self.B)
        nA = len(self.actions)
        t0 = time.time()
        self.C = np.zeros((nB, nA))
        self.succ_idx = [[[] for _ in range(nA)] for _ in range(nB)]
        self.succ_prob = [[[] for _ in range(nA)] for _ in range(nB)]

        for i in range(nB):
            for a, u in enumerate(self.actions):
                self.C[i, a] = self.costs.stage_cost(self.B[i], u)
                probs, nexts = self._successors(self.B[i], u)
                if len(probs) == 0:
                    continue
                # NN projection of every successor onto B
                idx = self._nn_indices(nexts, self.B)
                # aggregate probability mass that lands on the same NN
                agg = {}
                for k, j in enumerate(idx):
                    j = int(j)
                    agg[j] = agg.get(j, 0.0) + float(probs[k])
                js, ps = zip(*agg.items())
                self.succ_idx[i][a] = np.array(js, dtype=int)
                self.succ_prob[i][a] = np.array(ps, dtype=float)
            if verbose and (i + 1) % max(1, nB // 5) == 0:
                print(f"  cached transitions {i + 1}/{nB}")
        if verbose:
            print(f"  transition cache done ({time.time() - t0:.2f}s)")

    def _backup_point(self, b_idx, V):
        """Bellman backup at B[b_idx] under value table V (uses cache)."""
        best_q = np.inf
        best_a = 0
        for a in range(len(self.actions)):
            q = self.C[b_idx, a]
            js = self.succ_idx[b_idx][a]
            if len(js):
                q += self.beta * float(self.succ_prob[b_idx][a] @ V[js])
            if q < best_q:
                best_q = q
                best_a = a
        return best_q, best_a

    def _q_values_uncached(self, pi):
        """Q(pi, u) for an arbitrary belief (NN lookup into self.V)."""
        qs = np.empty(len(self.actions))
        for a, u in enumerate(self.actions):
            c = self.costs.stage_cost(pi, u)
            probs, nexts = self._successors(pi, u)
            if len(probs) == 0:
                qs[a] = c
                continue
            idx = self._nn_indices(nexts, self.B)
            qs[a] = c + self.beta * float(probs @ self.V[idx])
        return qs

    # ---- Perseus value iteration ----

    def solve(self, B=None, num_beliefs=250, max_iter=100, tol=1e-4, seed=0,
              verbose=True):
        """Perseus randomized point-based backups until max |Delta V| < tol.

        Each backup stage (Spaan & Vlassis Fig. 3, cost-minimisation form):
            B~ <- B
            while B~ nonempty:
                sample b uniformly from B~
                compute backup(b) under the *current-stage* V_n
                if backup improves b: record it in V_{n+1}
                B~ <- {b' in B~ : V_{n+1}(b') > V_n(b')}
        Without alpha-vectors a backup only updates its own point, so the
        inner loop visits every point once per stage (random order). The
        belief-set sampling and staged improvement are as in Perseus.
        """
        t0 = time.time()
        if B is None:
            B = self.collect_beliefs(num_beliefs=num_beliefs, seed=seed,
                                     verbose=verbose)
        self.B = np.asarray(B, dtype=float)
        nB = self.B.shape[0]
        rng = np.random.default_rng(seed + 1)

        self._build_cache(verbose=verbose)

        # global upper bound init (required for monotone cost-minimisation
        # Perseus: every V_i must start >= V*(b_i), else "improve-only" stalls)
        V = np.full(nB, float(self.C.max()) / (1.0 - self.beta))
        policy = self.C.argmin(axis=1).astype(int)

        for it in range(max_iter):
            todo = list(range(nB))
            rng.shuffle(todo)
            todo = set(todo)

            V_new = np.full(nB, np.inf)
            policy_new = policy.copy()

            # backups use V_n (Jacobi-style within a stage), matching Perseus
            while todo:
                b_idx = int(rng.choice(list(todo)))
                v_b, a_b = self._backup_point(b_idx, V)

                if v_b <= V[b_idx] + 1e-12:
                    V_new[b_idx] = v_b
                    policy_new[b_idx] = a_b
                else:
                    # should not happen with a true upper-bound init; keep old
                    V_new[b_idx] = V[b_idx]
                    policy_new[b_idx] = policy[b_idx]

                todo = {i for i in todo if V_new[i] > V[i] + 1e-12}

            unset = np.isinf(V_new)
            V_new[unset] = V[unset]

            delta = float(np.max(np.abs(V - V_new)))
            V = V_new
            policy = policy_new
            if verbose and ((it + 1) % 25 == 0 or delta < tol or it == 0):
                print(f"  [perseus] iter {it + 1:>3}: delta={delta:.3e}, "
                      f"V[B]=[{V.min():+.4f}, {V.max():+.4f}]")
            if delta < tol:
                if verbose and (it + 1) % 25 != 0:
                    print(f"  [perseus] iter {it + 1:>3}: delta={delta:.3e}, "
                          f"V[B]=[{V.min():+.4f}, {V.max():+.4f}]")
                break

        self.V = V
        self.policy = policy
        self.iterations = it + 1
        self.solve_time = time.time() - t0
        if verbose:
            print(f"perseus done: {self.iterations} iters, |B|={nB}, "
                  f"{self.solve_time:.2f}s")
        return V, policy

    # ---- using the value function / policy ----

    def value(self, pi):
        """V(pi) via NN interpolation onto B."""
        return self._nn_value(pi)

    def action_for(self, pi):
        """Greedy one-step lookahead at an arbitrary belief."""
        # fast path: if pi is (nearly) a stored belief, use the cached policy
        j = self._nn_index(pi)
        if np.linalg.norm(self.B[j] - np.asarray(pi).reshape(-1)) < 1e-9:
            return self.actions[self.policy[j]]
        qs = self._q_values_uncached(pi)
        return self.actions[int(qs.argmin())]

    def values_batch(self, Pmat):
        return self._nn_values_batch(np.asarray(Pmat, dtype=float))

    def action_indices_batch(self, Pmat):
        """Greedy action index for each belief row."""
        out = np.empty(len(Pmat), dtype=int)
        for i, pi in enumerate(Pmat):
            j = self._nn_index(pi)
            if np.linalg.norm(self.B[j] - pi) < 1e-9:
                out[i] = self.policy[j]
            else:
                out[i] = int(self._q_values_uncached(pi).argmin())
        return out


# ============================================================
# exact VI vs Perseus comparison
# ============================================================

def run_compare(config, num_beliefs=250, max_iter=100, tol=1e-4,
                num_episodes=30, horizon=5, seed=0, out_dir=solve.RESULTS_DIR,
                cache=True, verbose=True):
    os.makedirs(out_dir, exist_ok=True)

    # ---- exact belief-MDP value iteration ----
    if verbose:
        print("=" * 60)
        print(f" EXACT belief-MDP value iteration "
              f"(n={config.n}, L={config.num_objects}, N_res={config.N_res})")
        print("=" * 60)
    t0 = time.time()
    mdp = solve.build_and_solve(config, verbose=verbose, cache=cache,
                                ckpt_dir=os.path.join(out_dir, "checkpoints"))
    exact_time = time.time() - t0
    V0_exact = solve.value_at_initial_belief(mdp, config)

    # ---- Perseus PBVI ----
    if verbose:
        print("\n" + "=" * 60)
        print(f" PERSEUS point-based value iteration "
              f"(|B|<={num_beliefs})")
        print("=" * 60)
    pbvi = PerseusPBVI(config)
    pbvi.solve(num_beliefs=num_beliefs, max_iter=max_iter, tol=tol, seed=seed,
               verbose=verbose)

    q = solve.make_prior(config)
    p0 = pbvi.ss.all_positions[0]
    b0 = pbvi.filter.initial_belief(tuple(p0), q)
    V0_pbvi = pbvi.value(b0)

    # ---- value / policy agreement on the Perseus belief set ----
    # (comparing over all of Pi_N is misleading: most lattice points are
    # unreachable and Perseus never saw them)
    v_pbvi_B = pbvi.V
    # exact value at the quantized versions of the same beliefs
    v_exact_B = np.empty(len(pbvi.B))
    a_exact_B = np.empty(len(pbvi.B), dtype=int)
    for i, b in enumerate(pbvi.B):
        qi = mdp.index[mdp._key(mdp.lattice.quantize(b))]
        v_exact_B[i] = mdp.V[qi]
        a_exact_B[i] = mdp.policy[qi]
    abs_diff = np.abs(v_exact_B - v_pbvi_B)
    a_pbvi_B = pbvi.policy
    policy_agree = float(np.mean(a_exact_B == a_pbvi_B))

    # ---- simulate both policies on identical environments ----
    def _sim(owner):
        costs, accs, exps = [], [], []
        for e in range(num_episodes):
            env_rng = np.random.default_rng(seed + e)
            pol_rng = np.random.default_rng(seed + e + 1_000_000)
            res = solve.simulate(owner, config, solve.policy_optimal, horizon,
                                 env_rng, pol_rng, p0=p0)
            costs.append(res["discounted_cost"])
            accs.append(res["map_accuracy"])
            exps.append(res["mine_exposure"])
        return (float(np.mean(costs)), float(np.std(costs)),
                float(np.mean(accs)), float(np.mean(exps)))

    exact_sim = _sim(mdp)
    pbvi_sim = _sim(pbvi)

    if verbose:
        print("\n" + "=" * 60)
        print(" COMPARISON: exact VI vs Perseus PBVI")
        print("=" * 60)
        print(f"  {'metric':<32}{'exact':>13}{'perseus':>13}")
        print(f"  {'-' * 58}")
        print(f"  {'V at initial belief':<32}{V0_exact:>13.5f}{V0_pbvi:>13.5f}")
        print(f"  {'solve time (s)':<32}{exact_time:>13.2f}{pbvi.solve_time:>13.2f}")
        print(f"  {'# value carriers':<32}{len(mdp.points):>13}"
              f"{len(pbvi.B):>13}")
        print(f"  {'sim discounted cost (mean)':<32}{exact_sim[0]:>13.4f}"
              f"{pbvi_sim[0]:>13.4f}")
        print(f"  {'sim map accuracy':<32}{100 * exact_sim[2]:>12.1f}%"
              f"{100 * pbvi_sim[2]:>12.1f}%")
        print(f"  {'sim mine exposure':<32}{exact_sim[3]:>13.3f}"
              f"{pbvi_sim[3]:>13.3f}")
        print(f"  {'-' * 58}")
        print(f"  value gap over B (vs Q_N(b)): mean={abs_diff.mean():.4f}  "
              f"max={abs_diff.max():.4f}")
        print(f"  policy agreement over B: {100 * policy_agree:.1f}%")

    record = {
        "config": {"n": config.n, "detection_radius": config.detection_radius,
                   "num_objects": config.num_objects, "N_res": config.N_res,
                   "beta": config.beta, "num_beliefs": int(pbvi.B.shape[0]),
                   "horizon": horizon, "num_episodes": num_episodes},
        "V0_exact": V0_exact, "V0_pbvi": V0_pbvi,
        "exact_time_s": exact_time, "pbvi_time_s": pbvi.solve_time,
        "num_lattice_points": len(mdp.points), "num_beliefs": len(pbvi.B),
        "value_gap_mean": float(abs_diff.mean()),
        "value_gap_max": float(abs_diff.max()),
        "policy_agreement": policy_agree,
        "exact_sim_cost_mean": exact_sim[0], "exact_sim_cost_std": exact_sim[1],
        "pbvi_sim_cost_mean": pbvi_sim[0], "pbvi_sim_cost_std": pbvi_sim[1],
        "exact_sim_map_acc": exact_sim[2], "pbvi_sim_map_acc": pbvi_sim[2],
        "exact_sim_mine_exp": exact_sim[3], "pbvi_sim_mine_exp": pbvi_sim[3],
    }
    solve._write_json(record, os.path.join(out_dir, "pbvi_vs_exact.json"))
    return mdp, pbvi, record


# ============================================================
# Perseus-only solve (+ optional rollout)
# ============================================================

def run_pbvi(config, num_beliefs=250, max_iter=100, tol=1e-4,
             horizon=5, seed=0, out_dir=solve.RESULTS_DIR, verbose=True):
    """Solve with Perseus, report V(pi_0), and visualise one rollout."""
    os.makedirs(out_dir, exist_ok=True)
    m = (config.num_objects ** (config.n * config.n)) * (config.n * config.n)
    if verbose:
        print("=" * 60)
        print(f" PERSEUS  (n={config.n}, L={config.num_objects}, |X|={m})")
        print("=" * 60)

    pbvi = PerseusPBVI(config)
    if verbose:
        print(f"  |X| = m = {pbvi.m}, |A| = {len(pbvi.actions)}, "
              f"|Y| (cached) = {pbvi.filter.obs_stack().shape[0]}")
    pbvi.solve(num_beliefs=num_beliefs, max_iter=max_iter, tol=tol,
               seed=seed, verbose=verbose)

    q = solve.make_prior(config)
    p0 = pbvi.ss.all_positions[0]
    b0 = pbvi.filter.initial_belief(tuple(p0), q)
    V0 = pbvi.value(b0)

    env_rng = np.random.default_rng(seed)
    pol_rng = np.random.default_rng(seed + 10_000)
    result = solve.simulate(pbvi, config, solve.policy_optimal, horizon,
                            env_rng, pol_rng, p0=p0)
    if verbose:
        solve.visualize_run(pbvi, config, result, V0)

    record = {
        "config": {"n": config.n, "detection_radius": config.detection_radius,
                   "num_objects": config.num_objects, "beta": config.beta,
                   "num_beliefs": int(pbvi.B.shape[0]), "horizon": horizon,
                   "seed": seed},
        "V_pi0": V0,
        "num_beliefs": len(pbvi.B),
        "solve_time_s": pbvi.solve_time,
        "iterations": pbvi.iterations,
        "discounted_cost": result["discounted_cost"],
        "map_accuracy": result["map_accuracy"],
        "mine_exposure": result["mine_exposure"],
    }
    solve._write_json(record, os.path.join(out_dir, "pbvi_run.json"))
    return pbvi, result


# ============================================================
# larger-grid scale run (exact VI infeasible; Perseus only)
# ============================================================

def run_scale(n_values=(2, 3), detection_radius=1, num_objects=2,
              num_beliefs=400, max_iter=80, tol=1e-3,
              num_episodes=20, horizon=8, seed=0,
              out_dir=solve.RESULTS_DIR, verbose=True):
    """Sweep grid size n with Perseus (no exact VI -- lattice explodes)."""
    os.makedirs(out_dir, exist_ok=True)
    rows = []
    for n in n_values:
        cfg = POMDPConfig(n=n, detection_radius=detection_radius,
                          num_objects=num_objects)
        m = (num_objects ** (n * n)) * (n * n)
        if verbose:
            print("\n" + "=" * 60)
            print(f" SCALE n={n}: |X| = {m}")
            print("=" * 60)

        t0 = time.time()
        pbvi = PerseusPBVI(cfg)
        nB = num_beliefs if n > 2 else min(num_beliefs, 200)
        pbvi.solve(num_beliefs=nB, max_iter=max_iter, tol=tol,
                   seed=seed, verbose=verbose)
        solve_time = time.time() - t0

        q = solve.make_prior(cfg)
        p0 = pbvi.ss.all_positions[0]
        b0 = pbvi.filter.initial_belief(tuple(p0), q)
        V0 = pbvi.value(b0)

        costs, accs, exps = [], [], []
        for e in range(num_episodes):
            env_rng = np.random.default_rng(seed + e)
            pol_rng = np.random.default_rng(seed + e + 1_000_000)
            res = solve.simulate(pbvi, cfg, solve.policy_optimal, horizon,
                                 env_rng, pol_rng, p0=p0)
            costs.append(res["discounted_cost"])
            accs.append(res["map_accuracy"])
            exps.append(res["mine_exposure"])

        row = {
            "n": n, "m": m, "num_beliefs": int(pbvi.B.shape[0]),
            "iterations": pbvi.iterations,
            "solve_time_s": solve_time, "V_pi0": V0,
            "sim_cost_mean": float(np.mean(costs)),
            "sim_cost_std": float(np.std(costs)),
            "sim_map_acc": float(np.mean(accs)),
            "sim_mine_exp": float(np.mean(exps)),
        }
        rows.append(row)
        if verbose:
            print(f"  n={n}: |B|={row['num_beliefs']}, "
                  f"time={solve_time:.1f}s, V0={V0:.4f}, "
                  f"sim cost={row['sim_cost_mean']:.4f}")

    fields = ["n", "m", "num_beliefs", "iterations",
              "solve_time_s", "V_pi0", "sim_cost_mean", "sim_cost_std",
              "sim_map_acc", "sim_mine_exp"]
    solve._write_csv(rows, fields, os.path.join(out_dir, "pbvi_scale.csv"))
    solve._write_json(rows, os.path.join(out_dir, "pbvi_scale.json"))
    return rows


# ============================================================
# CLI
# ============================================================

def _add_common(p):
    p.add_argument("--n", type=int, default=2)
    p.add_argument("--detection-radius", type=int, default=1)
    p.add_argument("--num-objects", type=int, default=2)
    p.add_argument("--n-res", type=int, default=3,
                   help="only used by 'compare' (exact lattice VI)")
    p.add_argument("--num-beliefs", type=int, default=250)
    p.add_argument("--max-iter", type=int, default=500)
    p.add_argument("--tol", type=float, default=1e-4)
    p.add_argument("--horizon", type=int, default=5)
    p.add_argument("--episodes", type=int, default=30)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out-dir", type=str, default=solve.RESULTS_DIR)
    p.add_argument("--no-cache", action="store_true")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Perseus PBVI for the UUV POMDP.")
    sub = parser.add_subparsers(dest="command")

    pc = sub.add_parser("compare", help="exact VI vs Perseus PBVI (default)")
    _add_common(pc)

    pp = sub.add_parser("pbvi", help="solve with Perseus only + one rollout")
    _add_common(pp)

    ps = sub.add_parser("scale", help="Perseus on larger grids (skip exact VI)")
    ps.add_argument("--n-values", type=int, nargs="+", default=[2, 3])
    ps.add_argument("--detection-radius", type=int, default=1)
    ps.add_argument("--num-objects", type=int, default=2)
    ps.add_argument("--num-beliefs", type=int, default=400)
    ps.add_argument("--max-iter", type=int, default=80)
    ps.add_argument("--tol", type=float, default=1e-3)
    ps.add_argument("--horizon", type=int, default=8)
    ps.add_argument("--episodes", type=int, default=20)
    ps.add_argument("--seed", type=int, default=0)
    ps.add_argument("--out-dir", type=str, default=solve.RESULTS_DIR)

    if argv is None:
        argv = sys.argv[1:]
    commands = {"compare", "pbvi", "scale"}
    if not argv or argv[0] not in commands:
        argv = ["compare"] + list(argv)
    args = parser.parse_args(argv)

    if args.command == "scale":
        run_scale(n_values=tuple(args.n_values),
                  detection_radius=args.detection_radius,
                  num_objects=args.num_objects,
                  num_beliefs=args.num_beliefs, max_iter=args.max_iter,
                  tol=args.tol, num_episodes=args.episodes,
                  horizon=args.horizon, seed=args.seed, out_dir=args.out_dir)
        return

    cfg = POMDPConfig(n=args.n, detection_radius=args.detection_radius,
                      num_objects=args.num_objects, N_res=args.n_res)

    if args.command == "pbvi":
        run_pbvi(cfg, num_beliefs=args.num_beliefs, max_iter=args.max_iter,
                 tol=args.tol, horizon=args.horizon, seed=args.seed,
                 out_dir=args.out_dir)
    else:
        run_compare(cfg, num_beliefs=args.num_beliefs, max_iter=args.max_iter,
                    tol=args.tol, num_episodes=args.episodes, horizon=args.horizon,
                    seed=args.seed, out_dir=args.out_dir, cache=not args.no_cache)


if __name__ == "__main__":
    main()
