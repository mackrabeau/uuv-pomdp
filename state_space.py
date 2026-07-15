from config import POMDPConfig
import numpy as np
import itertools as it

class StateSpace:

    # sentinel for cells that are out of sensor range (produce no reading)
    OUT_OF_RANGE = -1

    def __init__(self, config):

        self.n = config.n
        self.num_objects = config.num_objects
        self.detection_radius = config.detection_radius
        self.slip_prob = config.slip_prob
        self.epsilon = config.epsilon
        self.actions = config.actions

        # enumerate the state space X = M x G
        self.maps = self.enumerate_maps()
        self.all_positions = self.list_all_positions()

        # sizes: |X| = m = num_maps * num_positions
        self.num_maps = len(self.maps)
        self.num_positions = len(self.all_positions)
        self.m = self.num_maps * self.num_positions

        # reverse lookup: position tuple (i,j) -> pos_id
        self.pos_index = {p: i for i, p in enumerate(self.all_positions)}

        # in-range offsets delta for each position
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

    def delta(self):
        """Dictionary of a cells adjacent to a position p = (i,j)."""

        delta_p = {}
        for i in range(self.n):
            for j in range(self.n):

                delta_p[(i, j)] = []
                pos = np.array([i, j])

                for row in range(-self.detection_radius, self.detection_radius + 1):
                    for col in range(-self.detection_radius, self.detection_radius + 1):

                        delta = np.array([row, col])
                        if np.linalg.norm(delta) > self.detection_radius:
                            continue
                        k = pos + delta
                        # make sure object is in the grid
                        if k[0] >= self.n or k[0] < 0 or k[1] >= self.n or k[1] < 0:
                            continue
                        delta_p[(i, j)].append(delta)
        return delta_p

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

        Canonical representation: an (n, n) array of readings, with OUT_OF_RANGE
        on every cell outside the sensor range Delta(p). Used by the Environment.
        """

        y = np.full((self.n, self.n), self.OUT_OF_RANGE, dtype=np.int8)

        for delta in self.delta_p[tuple(p)]:
            k = (p[0] + delta[0], p[1] + delta[1])
            d = self.d_ratio(delta)
            probs = [self.confusion(l, M[k[0], k[1]], d) for l in range(self.num_objects)]
            y[k[0], k[1]] = rng.choice(self.num_objects, p=probs)

        return y

    def enumerate_observations(self, p):
        """All canonical observations y reachable from position p.

        There are num_objects**|Delta(p)| of them: every in-range cell takes a label
        in {0,...,num_objects-1}, every out-of-range cell is OUT_OF_RANGE. Used to build G.
        """

        cells = [(p[0] + delta[0], p[1] + delta[1]) for delta in self.delta_p[tuple(p)]]

        obs_list = []
        for combo in it.product(range(self.num_objects), repeat=len(cells)):
            y = np.full((self.n, self.n), self.OUT_OF_RANGE, dtype=np.int8)
            for cell, reading in zip(cells, combo):
                y[cell[0], cell[1]] = reading
            obs_list.append(y)
        return obs_list

    def observation_likelihood(self, y, M, p):
        """O(y|x) = prod_{delta in Delta(p)} rho_delta(y^delta | M^{p+delta}).

        Returns 0 if y's observed cells don't match Delta(p) exactly, since such
        a reading is impossible from position p (this is what disambiguates
        position during filtering).
        """

        in_range = self.delta_p[tuple(p)]

        expected = set((p[0] + delta[0], p[1] + delta[1]) for delta in in_range)
        observed = set(zip(*np.where(y != self.OUT_OF_RANGE)))
        if expected != observed:
            return 0.0

        prob = 1.0
        for delta in in_range:
            k = (p[0] + delta[0], p[1] + delta[1])
            d = self.d_ratio(delta)
            prob *= self.confusion(int(y[k[0], k[1]]), M[k[0], k[1]], d)
        return prob


if __name__ == "__main__":
    # quick sanity checks on a tiny grid (n=2, num_objects=3) -- no heavy compute
    cfg = POMDPConfig(n=2, detection_radius=1, num_objects=3)
    ss = StateSpace(cfg)

    print(f"num_maps={ss.num_maps}, num_positions={ss.num_positions}, m={ss.m}")

    # 1) index bijection round-trips for every state
    bijection_ok = all(
        ss.decode(ss.state_id(mi, pi)) == (mi, pi)
        for mi in range(ss.num_maps)
        for pi in range(ss.num_positions)
    )
    print(f"bijection round-trip: {bijection_ok}")

    # 2) each action's position kernel is a valid distribution (columns sum to 1)
    trans_ok = all(
        np.allclose(ss.P_pos[tuple(u)].sum(axis=0), 1.0) for u in ss.actions
    )
    print(f"P(p'|p,u) columns sum to 1: {trans_ok}")

    # 3) O(.|M,p) is a valid distribution over enumerated observations
    M = ss.maps[7]
    p = ss.all_positions[0]
    ys = ss.enumerate_observations(p)
    total = sum(ss.observation_likelihood(y, M, p) for y in ys)
    print(f"|Y(p)|={len(ys)}, sum O(y|M,p)={total:.6f}")

    # 4) a sampled observation is possible at the true position, impossible elsewhere
    rng = np.random.default_rng(0)
    y = ss.sample_observation(M, np.array(p), rng)
    like_true = ss.observation_likelihood(y, M, p)
    like_wrong = ss.observation_likelihood(y, M, ss.all_positions[3])
    print(f"O(y|true pos)={like_true:.6f} > 0: {like_true > 0}")
    print(f"O(y|wrong pos)={like_wrong:.6f} == 0: {like_wrong == 0.0}")
