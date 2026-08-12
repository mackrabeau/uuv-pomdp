"""solve_pbvi.py -- Perseus randomized point-based value iteration.

Implements the randomized PBVI scheme of

    M. T. J. Spaan and N. Vlassis, "Perseus: Randomized Point-based Value
    Iteration for POMDPs", JAIR 24 (2005), 195-220,

Peer of ExactVI / FiniteBeliefMDP in belief_mdp.py: both expose
    Solver(config).solve(...) -> .V / .policy / .action_for / .value

Prefer solve.build_and_solve(config) with config.use_pbvi=True.
Phase 1 (Exact VI vs PBVI) lives in tests.solver_validation.
"""

import time

import numpy as np

from state_space import StateSpace
from filter_exact import NonlinearFilter
from costs import CostModel
import solve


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
        p_norm = np.einsum("ij,ij->i", points, points)[:, None]
        b_norm = np.einsum("ij,ij->i", B, B)[None, :]
        d2 = p_norm + b_norm - 2.0 * (points @ B.T)
        return d2.argmin(axis=1)

    def _nn_values_batch(self, Pmat):
        idx = self._nn_indices(np.asarray(Pmat, dtype=float), self.B)
        return self.V[idx]

    # ---- cached transitions on B + Bellman backup ----

    def _build_cache(self, verbose=True):
        """Precompute stage costs and NN-projected successors for every (b,u)."""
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
                idx = self._nn_indices(nexts, self.B)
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

    def solve(self, B=None, num_beliefs=None, max_iter=None, tol=None,
              seed=None, verbose=True):
        """Perseus randomized point-based backups until max |Delta V| < tol.

        Defaults come from config.pbvi_* when arguments are omitted.
        """
        cfg = self.config
        if num_beliefs is None:
            num_beliefs = cfg.pbvi_num_beliefs
        if max_iter is None:
            max_iter = cfg.pbvi_max_iter
        if tol is None:
            tol = cfg.pbvi_tol
        if seed is None:
            seed = cfg.pbvi_seed

        t0 = time.time()
        if B is None:
            B = self.collect_beliefs(num_beliefs=num_beliefs, seed=seed,
                                     verbose=verbose)
        self.B = np.asarray(B, dtype=float)
        nB = self.B.shape[0]
        rng = np.random.default_rng(seed + 1)

        self._build_cache(verbose=verbose)

        # global upper bound init (required for monotone cost-minimisation)
        V = np.full(nB, float(self.C.max()) / (1.0 - self.beta))
        policy = self.C.argmin(axis=1).astype(int)

        for it in range(max_iter):
            todo = list(range(nB))
            rng.shuffle(todo)
            todo = set(todo)

            V_new = np.full(nB, np.inf)
            policy_new = policy.copy()

            while todo:
                b_idx = int(rng.choice(list(todo)))
                v_b, a_b = self._backup_point(b_idx, V)

                if v_b <= V[b_idx] + 1e-12:
                    V_new[b_idx] = v_b
                    policy_new[b_idx] = a_b
                else:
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
