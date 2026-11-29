import numpy as np


class CostModel:
    """Stage cost c(pi,u) = lambda_exp * c_exp(pi,u) + c_safe(pi,u).

    Exploration: c_exp(pi,u) = E_y[I(F(pi,y,u))] - I(pi), where I is H_fact
    (Shannon, use_rao=False) or I_rao (Rao / quadratic map diversity, use_rao=True).
    Safety uses the lifted formula with per-label weights and the transition
    expectation. Beliefs are flat length-m vectors, reshaped to
    (num_maps, num_positions).
    """

    def __init__(self, state_space, exact_filter, config):
        self.ss = state_space
        self.filt = exact_filter
        self.lambda_exp = config.lambda_exp
        self.d_min = config.d_min
        self.use_rao = config.use_rao

        ss = self.ss
        self.num_cells = ss.n * ss.n

        # per-label safety weights: lambda_0 = 0, lambda_1 = mine, lambda_2 = obj
        self.lam = np.zeros(ss.num_objects)
        if ss.num_objects > 1:
            self.lam[1] = config.lambda_mine
        if ss.num_objects > 2:
            self.lam[2] = config.lambda_obj

        # label at each cell for every map: (num_maps, num_cells)
        self.label_map = ss.maps.reshape(ss.num_maps, self.num_cells)
        self._cell_masks = [(self.label_map == l).astype(float)
                            for l in range(ss.num_objects)]

        # safety weight of each (map, cell): (num_maps, num_cells)
        self.lam_mc = self.lam[self.label_map]

        # prox[k, p'] = 1 if ||p' - k|| <= d_min
        self.prox = np.zeros((self.num_cells, ss.num_positions))
        for k_id, k in enumerate(ss.all_positions):
            for p_id, p in enumerate(ss.all_positions):
                if np.linalg.norm(np.array(p) - np.array(k)) <= self.d_min:
                    self.prox[k_id, p_id] = 1.0

    def _as_batch(self, pi):
        """Reshape a flat belief to (1, num_maps, num_positions)."""
        return np.asarray(pi, dtype=float).reshape(
            1, self.ss.num_maps, self.ss.num_positions)

    @staticmethod
    def _xlogx(a):
        """Elementwise a*log(a) with the convention 0*log 0 = 0."""
        a = np.asarray(a, dtype=float)
        out = np.zeros_like(a)
        nz = a > 0
        out[nz] = a[nz] * np.log(a[nz])
        return out

    # ==== uncertainty functionals I(·) ====

    def H_fact_batch(self, B_batch):
        """H_fact = H(pi^pos) + sum_k H(pi^k), shape (K,)."""
        pos_marg = B_batch.sum(axis=1)
        map_marg = B_batch.sum(axis=2)
        H = -self._xlogx(pos_marg).sum(axis=1)
        for mask in self._cell_masks:
            H -= self._xlogx(map_marg @ mask).sum(axis=1)
        return H

    def H_fact(self, pi):
        return float(self.H_fact_batch(self._as_batch(pi))[0])

    def H_pos(self, pi):
        """H(pi^pos): Shannon entropy of the position marginal only."""
        pos_marg = self._as_batch(pi)[0].sum(axis=0)
        return float(-self._xlogx(pos_marg).sum())

    def I_rao_batch(self, B_batch):
        """Expected pairwise Hamming diversity on map marginals, shape (K,)."""
        map_marg = B_batch.sum(axis=2)
        total = np.zeros(B_batch.shape[0])
        for mask in self._cell_masks:
            p = map_marg @ mask
            total += np.sum(1.0 - p * p, axis=1)
        return total

    def I_rao(self, pi):
        return float(self.I_rao_batch(self._as_batch(pi))[0])

    def I_batch(self, B_batch):
        """Batch I under Shannon (H_fact) or Rao (I_rao) per config.use_rao."""
        if self.use_rao:
            return self.I_rao_batch(B_batch)
        return self.H_fact_batch(B_batch)

    def I(self, pi):
        return float(self.I_batch(self._as_batch(pi))[0])

    # ==== exploration / safety / stage cost ====

    def c_exp(self, pi, u):
        """c_exp(pi,u) = E_y[I(F(pi,y,u))] - I(pi)."""
        probs, next_beliefs = self.filt.successors(pi, u)
        expected_I = float(probs @ self.I_batch(next_beliefs))
        return expected_I - self.I(pi)

    def c_safe(self, pi, u):
        """c_safe(pi,u) = sum_k sum_{p'} 1_{||p'-k||<=d_min}
        E_pi[T(p'|p,u) lambda_{M^k}].
        """
        B = pi.reshape(self.ss.num_maps, self.ss.num_positions)
        G_mat = self.lam_mc.T @ B
        reached = G_mat @ self.ss.P_pos[tuple(u)].T
        return float((self.prox * reached).sum())

    def stage_cost(self, pi, u):
        return self.lambda_exp * self.c_exp(pi, u) + self.c_safe(pi, u)
