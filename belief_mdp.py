from config import POMDPConfig
from state_space import StateSpace
from filter_exact import NonlinearFilter
from costs import CostModel
from quantization import TypeLattice
import numpy as np
import scipy.sparse as sp
import time


class FiniteBeliefMDP:
    """Finite belief-MDP (Pi_N, U, eta_N, c_N, beta) solved by value iteration.

    States are the type-lattice points Pi_N. For each (pi, u) the quantized
    kernel is eta_N(.|pi,u) = sum_y G(y|pi,u) delta_{Q_N(F(pi,y,u))}, and the
    stage cost is c_N(pi,u) = lambda_exp c_exp + c_safe (restricted to Pi_N).
    """

    def __init__(self, config):
        self.config = config
        self.beta = config.beta

        self.ss = StateSpace(config)
        self.filter = NonlinearFilter(self.ss)
        self.costs = CostModel(self.ss, self.filter, config)
        self.lattice = TypeLattice(self.ss.m, config.N_res)

        self.actions = self.ss.actions

        # filled by build()
        self.points = None       # list of lattice points (probability vectors)
        self.index = None        # lattice-point key -> row index
        self.C = None            # stage costs, shape (num_points, num_actions)
        self.eta_n = None         # eta_n[i][a] = list of (j, prob)

        # filled lazily by transition_matrices() (one sparse kernel per action)
        self.P_action = None

        # filled by value_iteration() / solve()
        self.V = None
        self.policy = None
        self.iterations = None
        self.solve_time = None

    # ==== helpers ====

    def _key(self, point):
        """Canonical integer-count key for a lattice point (for dict lookup)."""
        return np.rint(np.asarray(point) * self.lattice.N).astype(np.int64).tobytes()

    # ==== build the finite MDP ====

    def build(self, verbose=True):
        t0 = time.time()

        self.points = list(self.lattice.enumerate_lattice())
        self.index = {self._key(pt): i for i, pt in enumerate(self.points)}
        num_points = len(self.points)
        num_actions = len(self.actions)

        self.C = np.zeros((num_points, num_actions))
        self.eta_n = [[[] for _ in range(num_actions)] for _ in range(num_points)]

        for i, pi in enumerate(self.points):
            H_pi = self.costs.H_fact(pi)

            for a, u in enumerate(self.actions):
                # F(pi,y,u) and G(y|pi,u) for every reachable observation y
                pv, Bnext = self.filter.successors(pi, u)

                expected_H = float(pv @ self.costs.H_fact_batch(Bnext))

                k = self.lattice.quantize_batch(Bnext.reshape(len(pv), -1))
                trans = {}
                for r in range(len(pv)):
                    j = self.index[k[r].tobytes()]
                    trans[j] = trans.get(j, 0.0) + float(pv[r])

                c_exp = expected_H - H_pi
                c_safe = self.costs.c_safe(pi, u)
                self.C[i, a] = self.config.lambda_exp * c_exp + c_safe
                self.eta_n[i][a] = list(trans.items())

            if verbose and (i + 1) % max(1, num_points // 10) == 0:
                print(f"  built {i + 1}/{num_points} lattice points")

        if verbose:
            print(f"build done: |Pi_N|={num_points}, "
                  f"covering_radius={self.lattice.covering_radius():.4f}, "
                  f"{time.time() - t0:.2f}s")
        return self

    # ==== value iteration ====

    def transition_matrices(self):
        """Per-action sparse kernels P_a with P_a[i,j] = eta_N(j | pi_i, u_a).

        Assembling eta_n once as num_actions CSR matrices turns the Bellman
        backup into vectorised matrix-vector products: the Q-value column for
        action a is C[:,a] + beta * (P_a @ V). Cached on first use (also valid
        after a build is restored from a checkpoint, since it reads eta_n).
        """
        if self.P_action is not None:
            return self.P_action

        num_points = len(self.points)
        mats = []
        for a in range(len(self.actions)):
            rows, cols, data = [], [], []
            for i in range(num_points):
                for j, prob in self.eta_n[i][a]:
                    rows.append(i)
                    cols.append(j)
                    data.append(prob)
            mats.append(sp.csr_matrix((data, (rows, cols)),
                                      shape=(num_points, num_points)))
        self.P_action = mats
        return mats

    def bellman_backup(self, V):
        """One vectorised backup: return (Q, V_new, policy) for value vector V."""
        num_points = len(self.points)
        num_actions = len(self.actions)
        P = self.transition_matrices()

        Q = np.empty((num_points, num_actions))
        for a in range(num_actions):
            Q[:, a] = self.C[:, a] + self.beta * (P[a] @ V)
        return Q, Q.min(axis=1), Q.argmin(axis=1).astype(int)

    def value_iteration(self, verbose=True):
        num_points = len(self.points)
        t0 = time.time()

        V = np.zeros(num_points)
        policy = np.zeros(num_points, dtype=int)
        diff = np.inf

        for sweep in range(self.config.vi_max_iter):
            _, V_new, policy = self.bellman_backup(V)
            diff = np.max(np.abs(V_new - V))
            V = V_new
            if diff < self.config.vi_tol:
                break

        self.V = V
        self.policy = policy
        self.iterations = sweep + 1
        if verbose:
            print(f"value iteration: {self.iterations} sweeps, final delta={diff:.2e}, "
                  f"V in [{V.min():.3f}, {V.max():.3f}], {time.time() - t0:.2f}s")
        return V, policy

    # ==== solve (same entry point as PerseusPBVI.solve) ====

    def solve(self, verbose=True):
        """Build the finite MDP (if needed) and run value iteration.

        Mirrors PerseusPBVI.solve(): after this call, .V / .policy / .action_for /
        .value are ready for simulation.
        """
        t0 = time.time()
        if self.points is None:
            self.build(verbose=verbose)
        self.value_iteration(verbose=verbose)
        self.solve_time = time.time() - t0
        return self.V, self.policy

    # ==== using the value function / policy ====

    def value(self, pi):
        """V(Q_N(pi)): optimal cost-to-go at the quantized belief."""
        i = self.index[self._key(self.lattice.quantize(pi))]
        return float(self.V[i])

    def action_for(self, pi):
        """Greedy action for an arbitrary belief: quantize, then look up policy."""
        i = self.index[self._key(self.lattice.quantize(pi))]
        return self.actions[self.policy[i]]


# Alias so Exact VI and Perseus PBVI read as peer solvers.
ExactVI = FiniteBeliefMDP

