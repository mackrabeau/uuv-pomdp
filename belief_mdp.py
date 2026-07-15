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

        # filled by value_iteration()
        self.V = None
        self.policy = None
        self.iterations = None

    # ==== helpers ====

    def _key(self, point):
        """Canonical integer-count key for a lattice point (for dict lookup)."""
        return np.rint(np.asarray(point) * self.lattice.N).astype(np.int64).tobytes()

    def _predict(self, pi, u):
        """Predicted joint belief (num_maps, num_positions) before observing."""
        ss = self.ss
        B = pi.reshape(ss.num_maps, ss.num_positions)
        return B @ ss.P_pos[tuple(u)].T

    def _precompute_observations(self):
        """Cache the O(y|.) matrix and candidate y's per position (belief-free).

        Also stacks every distinct observation matrix into O_stack (shape
        (num_obs, num_maps, num_positions)) so the build can process all
        observations for a (point, action) pair as batched array ops. Each
        distinct reading array is possible from exactly one position (its
        likelihood is 0 elsewhere), so the stack covers Y without duplication.
        """
        ss = self.ss
        self.O_cache = {}
        self.candidate_obs = {}
        for pos_id, p in enumerate(ss.all_positions):
            lst = []
            for y in ss.enumerate_observations(p):
                key = y.tobytes()
                if key not in self.O_cache:
                    self.O_cache[key] = self.filter._obs_matrix(y)
                lst.append(key)
            self.candidate_obs[pos_id] = lst

        self.O_stack = np.stack(list(self.O_cache.values()))   # (K, num_maps, num_pos)

        # per-label map masks for the vectorised factorized entropy H_fact
        label_map = self.costs.label_map                       # (num_maps, num_cells)
        self._cell_masks = [ (label_map == l).astype(float) for l in range(ss.num_objects) ]

    # ==== vectorized helpers used by build ====

    @staticmethod
    def _xlogx(a):
        """Elementwise a*log(a) with the convention 0*log 0 = 0."""
        a = np.asarray(a, dtype=float)
        out = np.zeros_like(a)
        nz = a > 0
        out[nz] = a[nz] * np.log(a[nz])
        return out

    def _H_fact_batch(self, B_batch):
        """H_fact for a batch of beliefs B_batch of shape (K, num_maps, num_pos)."""
        pos_marg = B_batch.sum(axis=1)                     # (K, num_pos)
        map_marg = B_batch.sum(axis=2)                     # (K, num_maps)

        H = -self._xlogx(pos_marg).sum(axis=1)             # position-marginal entropy
        for mask in self._cell_masks:                      # per-cell map-marginal entropy
            cell_marg_l = map_marg @ mask                  # (K, num_cells) for label l
            H -= self._xlogx(cell_marg_l).sum(axis=1)
        return H

    def _quantize_batch(self, pi_batch):
        """Q_N for a batch of beliefs, returning integer counts k (K, m).

        Largest-remainder rounding vectorised over rows: floor(N*pi), then give
        the leftover units to the largest fractional parts. Beliefs sum to 1 so
        the deficit is always non-negative.
        """
        N = self.lattice.N
        x = np.asarray(pi_batch, dtype=float) * N
        k = np.floor(x).astype(np.int64)
        frac = x - k
        deficit = N - k.sum(axis=1)                        # (K,), >= 0
        if np.any(deficit > 0):
            ranks = np.argsort(np.argsort(-frac, axis=1), axis=1)
            k += (ranks < deficit[:, None]).astype(np.int64)
        return k

    # ==== build the finite MDP ====

    def build(self, verbose=True):
        ss = self.ss
        t0 = time.time()

        self.points = list(self.lattice.enumerate_lattice())
        self.index = {self._key(pt): i for i, pt in enumerate(self.points)}
        num_points = len(self.points)
        num_actions = len(self.actions)

        self._precompute_observations()

        self.C = np.zeros((num_points, num_actions))
        self.eta_n = [[[] for _ in range(num_actions)] for _ in range(num_points)]

        P_T = {tuple(u): ss.P_pos[tuple(u)].T for u in self.actions}

        for i, pi in enumerate(self.points):
            B = pi.reshape(ss.num_maps, ss.num_positions)
            H_pi = self.costs.H_fact(pi)

            for a, u in enumerate(self.actions):
                predicted = B @ P_T[tuple(u)]                  # (num_maps, num_pos)

                joint_all = predicted[None] * self.O_stack     # (K, num_maps, num_pos)
                prob_all = joint_all.sum(axis=(1, 2))          # G(y|pi,u) for each y
                valid = prob_all > 0
                pv = prob_all[valid]
                Bnext = joint_all[valid] / pv[:, None, None]   # F(pi,y,u), (Kv,nm,npos)

                expected_H = float((pv * self._H_fact_batch(Bnext)).sum())

                k = self._quantize_batch(Bnext.reshape(len(pv), -1))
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

    # ==== using the policy ====

    def action_for(self, pi):
        """Greedy action for an arbitrary belief: quantize, then look up policy."""
        i = self.index[self._key(self.lattice.quantize(pi))]
        return self.actions[self.policy[i]]

    def stage_cost(self, pi, u):
        """Exact stage cost c(pi,u) for an arbitrary belief via the vectorised
        observation path. Mathematically identical to CostModel.stage_cost but
        avoids rebuilding the O(y|.) matrices, so it is fast enough for rollouts.
        Requires build() (which populates O_stack / the entropy masks) to have run.
        """
        ss = self.ss
        B = np.asarray(pi).reshape(ss.num_maps, ss.num_positions)
        predicted = B @ ss.P_pos[tuple(u)].T

        joint_all = predicted[None] * self.O_stack
        prob_all = joint_all.sum(axis=(1, 2))
        valid = prob_all > 0
        pv = prob_all[valid]
        Bnext = joint_all[valid] / pv[:, None, None]

        expected_H = float((pv * self._H_fact_batch(Bnext)).sum())
        c_exp = expected_H - self.costs.H_fact(pi)
        c_safe = self.costs.c_safe(pi, u)
        return self.config.lambda_exp * c_exp + c_safe

