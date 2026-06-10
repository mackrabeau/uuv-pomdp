from dataclasses import dataclass, field
import numpy as np

def _default_actions():
    return np.array([(x, y) for x in [0, 1, -1] for y in [0, 1, -1]])

def _delta(n, r):
    """
    return a dictionary of a cells adjacent to the key, which is a position p = (i,j)
    """
    
    delta_p = {}

    for i in range(n):
        for j in range(n):

            delta_p[(i,j)] = []
            pos = np.array([i,j])
            for row in range(- r, r + 1):
                for col in range(-r, r + 1):

                    delta = np.array([row,col])

                    if np.linalg.norm(delta) > r:
                        continue

                    k = pos + delta

                    # make sure object is in the grid
                    if k[0] >= n or k[0] <  0 or k[1] >= n or k[1] <  0:
                        continue

                    delta_p[(i,j)].append(delta)
    return delta_p

@dataclass
class POMDPConfig:
    n: int
    r: int
    rho_mine: float = 0.1
    rho_obj: float = 0.1
    slip_prob: float = 0.01
    prob_thresh: float = 1e-10
    epsilon: float = 0.01
    actions: list = field(default_factory=_default_actions)
    observations_probs: dict = field(default_factory=dict)
    lambda_prox: float = 1.0
    d_min: float = 1.0
    max_depth: int = 5
    beta: float = 0.98
    delta_p: dict = field(default_factory=dict)
    seed: int =42
    use_pos_update: bool = True

    def __post_init__(self):
        self.delta_p = _delta(self.n, self.r)
