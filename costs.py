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
    def entropy(mu):
        """H(mu) = -sum_a mu(a) log mu(a), with 0 log 0 = 0 (natural log)."""
        mu = np.asarray(mu, dtype=float)
        nz = mu[mu > 0]
        return float(-np.sum(nz * np.log(nz)))

    def H_fact(self, pi):
        """H_fact(pi) = H(pi^pos) + sum_k H(pi^k)."""
        ss = self.ss
        B = pi.reshape(ss.num_maps, ss.num_positions)

        # position marginal
        pos_marginal = B.sum(axis=0)

        # map cell marginals: cell_marginal[k, l] = P(M^k = l)
        map_marginal = B.sum(axis=1)                 # over positions -> (num_maps,)
        cell_marginal = np.zeros((self.num_cells, ss.num_objects))
        for l in range(ss.num_objects):
            mask = (self.label_map == l)             # (num_maps, num_cells)
            cell_marginal[:, l] = mask.T @ map_marginal

        h = self.entropy(pos_marginal)
        for k in range(self.num_cells):
            h += self.entropy(cell_marginal[k])
        return h

    # ==== exploration cost (expected one-step info gain) ====

    # check if this is eqivalent to self.H_fact(pi), instead of taking the expected value 
    # this is very expensive 

    def c_exp(self, pi, u):
        """c_exp = E_{y~G}[H_fact(F(pi,y,u))] - H_fact(pi)  (eq. c-exp)."""
        expected_H = 0.0
        for y, prob in self.filt.G(pi, u):
            expected_H += prob * self.H_fact(self.filt.F(pi, y, u))
        return expected_H - self.H_fact(pi)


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

