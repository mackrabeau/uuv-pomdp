from config import POMDPConfig
import numpy as np
import itertools as it

class StateSpace:

    # sentinel for offsets that are out of range/bounds (produce no reading)
    OUT_OF_RANGE = -1

    def __init__(self, config):

        self.n = config.n
        self.num_objects = config.num_objects
        self.detection_radius = config.detection_radius
        self.slip_prob = config.slip_prob
        self.epsilon = config.epsilon
        self.actions = config.actions
        self.open_water = getattr(config, "open_water", False)
        self.objects_block = getattr(config, "objects_block", False) and self.num_objects > 2

        # enumerate the state space X = M x G
        self.maps = self.enumerate_maps()
        self.all_positions = self.list_all_positions()

        # sizes: |X| = m = num_maps * num_positions
        self.num_maps = len(self.maps)
        self.num_positions = len(self.all_positions)
        self.m = self.num_maps * self.num_positions

        # reverse lookup: position tuple (i,j) -> pos_id
        self.pos_index = {p: i for i, p in enumerate(self.all_positions)}

        # sensor offsets: all displacements with ||delta|| <= r, in a fixed
        # canonical order. Observations are vectors over this list.
        self.all_offsets = self.build_offsets()
        self.obs_len = len(self.all_offsets)

        # Delta(p): per-position indices (into all_offsets) of in-bounds offsets
        self.delta_p = self.delta()

        # precompute P(p'|p,u) as a (num_positions, num_positions) matrix per action
        self.P_pos = self.build_position_transitions()

    # ==== enumeration ====

    def enumerate_maps(self):
        """All maps M in {0,...,num_objects-1}^{|G|}, as (num_objects**(n*n), n, n) int array."""

        n_cells = self.n * self.n
        maps = np.array(list(it.product(range(self.num_objects), repeat=n_cells)), dtype=np.int8)
        return maps.reshape(-1, self.n, self.n)

    def list_all_positions(self):
        """All positions p = (i, j) in the n x n grid."""
        return [(i, j) for i in range(self.n) for j in range(self.n)]

    # ==== state index bijection ====

    def state_id(self, map_id, pos_id):
        """Encode (map_id, pos_id) -> state_id in {0,...,m-1}."""
        return map_id * self.num_positions + pos_id

    def decode(self, state_id):
        """Decode state_id -> (map_id, pos_id)."""
        map_id = state_id // self.num_positions
        pos_id = state_id % self.num_positions
        return map_id, pos_id

    # ==== geometry helpers ====

    def tau(self, p, u):
        intented_move = p + u
        if intented_move[0] >= self.n or intented_move[0] < 0 or intented_move[1] >= self.n or intented_move[1] < 0:
            intented_move = p
        return intented_move

    def neighbourhood(self, p):
        neighbours = []
        for u in self.actions:
            cell = self.tau(p, u)
            if not np.array_equal(p, cell):
                neighbours.append(cell)
        return neighbours

    def build_offsets(self):
        """All sensor displacements delta with ||delta|| <= r, in a fixed order.

        Observations are indexed by this list: y[i] is the reading at relative
        offset all_offsets[i], or OUT_OF_RANGE if that offset is out of bounds.
        """
        r = self.detection_radius
        return [(di, dj)
                for di in range(-r, r + 1) for dj in range(-r, r + 1)
                if np.linalg.norm((di, dj)) <= r]

    def delta(self):
        """Delta(p) = {delta : ||delta|| <= r, p + delta in G} per position,
        stored as indices into all_offsets. With open_water every offset
        produces a reading (cells beyond the grid are empty water)."""

        delta_p = {}
        for i in range(self.n):
            for j in range(self.n):
                delta_p[(i, j)] = [
                    idx for idx, (di, dj) in enumerate(self.all_offsets)
                    if self.open_water or (0 <= i + di < self.n and 0 <= j + dj < self.n)
                ]
        return delta_p

    def label_at(self, M, i, j):
        """True label of cell (i, j); 0 (water) beyond the grid."""
        if 0 <= i < self.n and 0 <= j < self.n:
            return M[i, j]
        return 0

    # ==== transition kernel ====

    def state_transition_kernel(self, p, u):
        """T(x'|x,u) = 1_{M=M'} P(p'|p,u) --> only worry about P(p'|p,u).

        Returns P(p'|p,u) as a dict {position_tuple: prob}: mass 1-slip on the
        intended cell tau(p,u), and slip spread over its in-bounds neighbours.
        """

        slip = self.slip_prob
        center = self.tau(p, u)
        neighbours = self.neighbourhood(center)

        probs = {}

        # if boxed in with no neighbours (e.g. n=1), keep all mass on center
        if len(neighbours) == 0:
            probs[tuple(center)] = 1.0
            return probs

        probs[tuple(center)] = 1 - slip
        share = slip / len(neighbours)
        for cell in neighbours:
            probs[tuple(cell)] = probs.get(tuple(cell), 0.0) + share

        return probs

    def build_position_transitions(self):
        """P(p'|p,u) as a (num_positions, num_positions) matrix per action.

        Indexed mat[next_pos_id, current_pos_id], so mat @ position_belief
        gives the predicted position belief. Keyed by the action tuple.
        """

        P = {}
        for u in self.actions:
            mat = np.zeros((self.num_positions, self.num_positions))

            for pos_id, p in enumerate(self.all_positions):
                probs = self.state_transition_kernel(np.array(p), u)
                for cell, prob in probs.items():
                    mat[self.pos_index[cell], pos_id] += prob

            P[tuple(u)] = mat
        return P

    # ==== observation model ====

    def d_ratio(self, delta):
        """Distance helper d(delta) = 1 - ||delta|| / r, used by the confusion matrix."""
        return 1 - np.linalg.norm(delta) / self.detection_radius

    def confusion(self, obs, true_class, d):
        """Sensor confusion model rho_delta(obs | true_class), from the paper's table.

        The table is written for 3 labels {empty, mine, object}. When the model
        uses fewer labels (e.g. num_objects=2 -> {empty, mine}), the 3-vector is
        truncated to the active labels and renormalised so it stays a proper
        distribution (a no-op for num_objects=3, whose rows already sum to 1).
        """
        eps = self.epsilon
        if true_class == 0:
            probs = [eps * d + (1 - eps), (eps / 2) * (1 - d), (eps / 2) * (1 - d)]
        elif true_class == 1:
            probs = [eps * (1 - d), ((1 + eps) / 2) * d + (1 - eps) / 2, ((1 - eps) / 2) * (1 - d)]
        else:
            probs = [eps * (1 - d), ((1 - eps) / 2) * (1 - d), ((1 + eps) / 2) * d + (1 - eps) / 2]
            
        probs = probs[:self.num_objects]
        total = sum(probs)
        return probs[obs] / total

    def sample_observation(self, M, p, rng):
        """Sample one observation y from O(.|x) for the true state x = (M, p).

        y_t = {y^delta : delta in Delta(p_t)} from the paper: a vector of
        length |all_offsets| where y[i] is the class reading at relative offset
        all_offsets[i], and OUT_OF_RANGE for offsets outside Delta(p). Readings
        are indexed relative to the agent's (unknown) true position, so y only
        reveals p through the boundary clipping pattern of Delta(p).
        """

        y = np.full(self.obs_len, self.OUT_OF_RANGE, dtype=np.int8)

        for idx in self.delta_p[tuple(p)]:
            di, dj = self.all_offsets[idx]
            d = self.d_ratio((di, dj))
            true_class = self.label_at(M, p[0] + di, p[1] + dj)
            probs = [self.confusion(l, true_class, d) for l in range(self.num_objects)]
            y[idx] = rng.choice(self.num_objects, p=probs)

        return y

    def enumerate_observations(self, p):
        """All observations y possible from position p.

        There are num_objects**|Delta(p)| of them: every offset in Delta(p)
        takes a label in {0,...,num_objects-1}, every other offset is
        OUT_OF_RANGE. Used to build G.
        """

        idxs = self.delta_p[tuple(p)]

        obs_list = []
        for combo in it.product(range(self.num_objects), repeat=len(idxs)):
            y = np.full(self.obs_len, self.OUT_OF_RANGE, dtype=np.int8)
            y[idxs] = combo
            obs_list.append(y)
        return obs_list

    def observation_likelihood(self, y, M, p):
        """O(y|x) = prod_{delta in Delta(p)} rho_delta(y^delta | M^{p+delta}).

        Returns 0 if the offsets carrying readings don't match Delta(p): a
        position whose boundary clipping pattern differs cannot have produced
        y. Interior positions share the same (full-disk) Delta, so there the
        reading pattern alone does not identify the position -- localization
        must come from the map content. This is the SLAM coupling.
        """

        idxs = self.delta_p[tuple(p)]

        observed = np.flatnonzero(y != self.OUT_OF_RANGE)
        if len(observed) != len(idxs) or not np.array_equal(observed, idxs):
            return 0.0

        prob = 1.0
        for idx in idxs:
            di, dj = self.all_offsets[idx]
            d = self.d_ratio((di, dj))
            prob *= self.confusion(int(y[idx]), self.label_at(M, p[0] + di, p[1] + dj), d)
        return prob

