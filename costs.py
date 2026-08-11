from config import POMDPConfig
from state_space import StateSpace
from filter_exact import NonlinearFilter
import numpy as np


class CostModel:
    """Stage cost c(pi,u) = lambda_exp * c_exp(pi,u) + c_safe(pi,u).

    Exploration uses the factorized Shannon entropy surrogate; safety uses the
    full lifted formula with per-label weights and the transition expectation.
    Beliefs are flat vectors of length m, reshaped to (num_maps, num_positions).
    """

    def __init__(self, state_space, exact_filter, config):
        self.ss = state_space
        self.filt = exact_filter

        self.lambda_exp = config.lambda_exp
        self.d_min = config.d_min

        ss = self.ss
        self.num_cells = ss.n * ss.n

        # per-label safety weights: lambda_0 = 0 (empty), lambda_1 = mine, lambda_2 = obj
        self.lam = np.zeros(ss.num_objects)
        if ss.num_objects > 1:
            self.lam[1] = config.lambda_mine
        if ss.num_objects > 2:
            self.lam[2] = config.lambda_obj

        # label at each cell for every map: (num_maps, num_cells), flat cell index i*n+j
        self.label_map = ss.maps.reshape(ss.num_maps, self.num_cells)

        # per-label masks for the vectorised factorized entropy H_fact
        self._cell_masks = [(self.label_map == l).astype(float)
                            for l in range(ss.num_objects)]

        # safety weight of each (map, cell): lambda_{M^k}  -> (num_maps, num_cells)
        self.lam_mc = self.lam[self.label_map]

        # proximity mask: prox[k, p'] = 1 if ||p' - k|| <= d_min (cells and positions
        # share the grid, so this is num_cells x num_positions)
        self.prox = np.zeros((self.num_cells, ss.num_positions))
        for k_id, k in enumerate(ss.all_positions):
            for p_id, p in enumerate(ss.all_positions):
                if np.linalg.norm(np.array(p) - np.array(k)) <= self.d_min:
                    self.prox[k_id, p_id] = 1.0

    # ==== factorized Shannon entropy ====

    @staticmethod
    def _xlogx(a):
        """Elementwise a*log(a) with the convention 0*log 0 = 0."""
        a = np.asarray(a, dtype=float)
        out = np.zeros_like(a)
        nz = a > 0
        out[nz] = a[nz] * np.log(a[nz])
        return out

    def H_fact_batch(self, B_batch):
        """H_fact for a batch of beliefs, shape (K, num_maps, num_positions)."""
        pos_marg = B_batch.sum(axis=1)                 # (K, num_positions)
        map_marg = B_batch.sum(axis=2)                 # (K, num_maps)

        H = -self._xlogx(pos_marg).sum(axis=1)         # position-marginal entropy
        for mask in self._cell_masks:                  # per-cell map-marginal entropy
            H -= self._xlogx(map_marg @ mask).sum(axis=1)
        return H

    def H_fact(self, pi):
        """H_fact(pi) = H(pi^pos) + sum_k H(pi^k)."""
        ss = self.ss
        B = np.asarray(pi).reshape(1, ss.num_maps, ss.num_positions)
        return float(self.H_fact_batch(B)[0])

    def H_pos(self, pi):
        """H(pi^pos): Shannon entropy of the position marginal only."""
        ss = self.ss
        pos_marg = np.asarray(pi).reshape(ss.num_maps, ss.num_positions).sum(axis=0)
        return float(-self._xlogx(pos_marg).sum())

    # ==== exploration cost (expected one-step info gain) ====

    def c_exp(self, pi, u):
        """c_exp = E_{y~G}[H_fact(F(pi,y,u))] - H_fact(pi)  (eq. c-exp)."""
        probs, next_beliefs = self.filt.successors(pi, u)
        expected_H = float(probs @ self.H_fact_batch(next_beliefs))
        return expected_H - self.H_fact(pi)

    # ==== Rao exploration surrogate (map Hamming diversity) ====

    def I_rao(self, pi):
        """Expected pairwise Hamming distance under the map marginal.

        For each cell k, if p_l = pi^k(l), the collision probability is
        sum_l p_l^2 and the expected Hamming contribution is 1 - sum_l p_l^2.
        This is a metric-style map uncertainty (vs Shannon entropy); see the
        note in quantization.py.
        """
        ss = self.ss
        map_marg = np.asarray(pi).reshape(ss.num_maps, ss.num_positions).sum(axis=1)
        total = 0.0
        for mask in self._cell_masks:
            p = map_marg @ mask          # per-cell label mass, shape (num_cells,)
            total += float(np.sum(1.0 - p * p))
        return total

    def I_rao_batch(self, B_batch):
        """I_rao for a batch of beliefs, shape (K, num_maps, num_positions)."""
        map_marg = B_batch.sum(axis=2)   # (K, num_maps)
        total = np.zeros(B_batch.shape[0])
        for mask in self._cell_masks:
            p = map_marg @ mask          # (K, num_cells)
            total += np.sum(1.0 - p * p, axis=1)
        return total

    def c_rao(self, pi, u):
        """c_rao = E_y[I_rao(F(pi,y,u))] - I_rao(pi)  (myopic Rao info-gain)."""
        probs, next_beliefs = self.filt.successors(pi, u)
        expected = float(probs @ self.I_rao_batch(next_beliefs))
        return expected - self.I_rao(pi)

    # ==== safety cost ====

    def c_safe(self, pi, u):
        """c_safe(pi,u) = sum_k sum_{p'} 1_{||p'-k||<=d_min} E_pi[T(p'|p,u) lambda_{M^k}].

        Reorganised as (prox * (G_mat @ P^T)).sum(), where
        G_mat[k, p] = sum_M pi(M,p) lambda_{M^k}.
        """
        ss = self.ss
        B = pi.reshape(ss.num_maps, ss.num_positions)

        # G_mat[k, p] = sum_M pi(M,p) lambda_{M^k}
        G_mat = self.lam_mc.T @ B                    # (num_cells, num_positions)

        # push through the transition to the reached position p'
        reached = G_mat @ ss.P_pos[tuple(u)].T       # (num_cells, num_positions)

        return float((self.prox * reached).sum())

    # ==== full stage cost ====

    def stage_cost(self, pi, u):
        return self.lambda_exp * self.c_exp(pi, u) + self.c_safe(pi, u)

