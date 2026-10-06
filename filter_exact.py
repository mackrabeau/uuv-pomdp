from config import POMDPConfig
from state_space import StateSpace
import numpy as np


class NonlinearFilter:
    """Exact nonlinear filter on the full joint belief pi over X = M x G.

    Beliefs are flat vectors of length m indexed by state_id. Internally we
    reshape to (num_maps, num_positions) since state_id = map_id * num_pos +
    pos_id, which lets us apply the position kernel per map (the map never
    changes: T(x'|x,u) = 1_{M=M'} P(p'|p,u)).
    """
 
    def __init__(self, state_space):
        self.ss = state_space
        self._O_stack = None

    # ==== building blocks ====

    def _predict(self, pi, u):
        """Predicted belief before the observation: sum_{p'} P(p|p',u) pi(M,p').

        Returns a (num_maps, num_positions) array.
        """
        ss = self.ss
        B = pi.reshape(ss.num_maps, ss.num_positions)
        mat = ss.P_pos[tuple(u)]          # mat[next, current]
        if not getattr(ss, "objects_block", False):
            return B @ mat.T              # predicted[M, next]
        # objects block motion: an attempt into an object cell leaves the
        # agent where it was. mat[c, p] is the attempt distribution;
        # predicted = (B mat^T) * (1 - obj) + B * (obj mat)
        obj = (ss.maps.reshape(ss.num_maps, -1) == 2).astype(float)
        return (B @ mat.T) * (1.0 - obj) + B * (obj @ mat)

    def _obs_matrix(self, y):
        """O(y|x) laid out as (num_maps, num_positions)."""
        ss = self.ss
        O = np.zeros((ss.num_maps, ss.num_positions))
        for pos_id, p in enumerate(ss.all_positions):
            for map_id in range(ss.num_maps):
                O[map_id, pos_id] = ss.observation_likelihood(y, ss.maps[map_id], p)
        return O

    # ==== filter F and predictive law G ====

    def F(self, pi, y, u):
        """Posterior belief after action u then observation y (eq. nonlinear-filtering).

        pi_t(x) prop-to O(y|x) sum_{x'} T(x|x',u) pi_{t-1}(x').
        """
        predicted = self._predict(pi, u)
        posterior = predicted * self._obs_matrix(y)

        total = posterior.sum()
        if total == 0:
            return pi
        return (posterior / total).flatten()

    def predictive_obs_prob(self, pi, y, u):
        """G(y|pi,u): predictive probability of a single observation y."""
        predicted = self._predict(pi, u)
        return float((predicted * self._obs_matrix(y)).sum())

    def obs_stack(self):
        """O(y|.) matrices for every distinct observation, stacked as
        (|Y|, num_maps, num_positions). Observations are enumerated per
        position and de-duplicated: positions with the same clipping pattern
        Delta(p) share observations, and each shared y gets one matrix with
        positive likelihood at every compatible position. Built once on
        first use.
        """
        if self._O_stack is None:
            ss = self.ss
            cache = {}
            for p in ss.all_positions:
                for y in ss.enumerate_observations(p):
                    key = y.tobytes()
                    if key not in cache:
                        cache[key] = self._obs_matrix(y)
            self._O_stack = np.stack(list(cache.values()))
        return self._O_stack

    def successors(self, pi, u):
        """All positive-probability belief updates after action u, vectorised.

        Returns (probs, next_beliefs) where probs[i] = G(y_i | pi, u) and
        next_beliefs[i] = F(pi, y_i, u) as a (num_maps, num_positions) array,
        over every observation y_i with G(y_i | pi, u) > 0.
        """
        predicted = self._predict(pi, u)
        joint = predicted[None] * self.obs_stack()   # (|Y|, num_maps, num_pos)
        prob = joint.sum(axis=(1, 2))
        valid = prob > 0
        pv = prob[valid]
        return pv, joint[valid] / pv[:, None, None]

    def G(self, pi, u):
        """Predictive observation law (eq. predictive-observation).

        Returns a list of (y, prob) for every reachable observation with
        positive probability. Only positions in the support of the predicted
        belief can generate readings, so we enumerate observations per such
        position and de-duplicate by the canonical array.
        """
        ss = self.ss
        predicted = self._predict(pi, u)
        pos_marginal = predicted.sum(axis=0)   # per-position mass

        seen = set()
        result = []
        for pos_id, p in enumerate(ss.all_positions):
            if pos_marginal[pos_id] <= 0:
                continue
            for y in ss.enumerate_observations(p):
                key = y.tobytes()
                if key in seen:
                    continue
                seen.add(key)
                prob = float((predicted * self._obs_matrix(y)).sum())
                if prob > 0:
                    result.append((y, prob))
        return result

    # ==== initial belief ====

    def initial_belief(self, p0, q):
        """Initial joint belief pi_0(M,p) = delta_{p0}(p) * prod_k q(M^k).

        q is the per-label prior over {0,...,L-1} (e.g. [1-qm-qo, qm, qo]).
        """
        ss = self.ss
        q = np.asarray(q, dtype=float)

        B = np.zeros((ss.num_maps, ss.num_positions))
        p0_id = ss.pos_index[tuple(p0)]

        # prior over a full map = product of its per-cell label priors
        map_priors = np.array([ np.prod(q[ss.maps[map_id].reshape(-1)]) for map_id in range(ss.num_maps) ])
        B[:, p0_id] = map_priors
        return B.flatten()

