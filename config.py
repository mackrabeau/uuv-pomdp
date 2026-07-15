from dataclasses import dataclass, field
import numpy as np

def _default_actions():
    return np.array([(x, y) for x in [0, 1, -1] for y in [0, 1, -1]])

@dataclass
class POMDPConfig:
    n: int = 2
    detection_radius: int = 1
    num_objects: int = 3               # L from paper
    rho_mine: float = 0.1
    rho_obj: float = 0.1
    slip_prob: float = 0.01
    prob_thresh: float = 1e-10
    epsilon: float = 0.01
    actions: list = field(default_factory=_default_actions)
    observations_probs: dict = field(default_factory=dict)
    d_min: float = 1.0
    max_depth: int = 5
    beta: float = 0.98
    seed: int =42
    use_pos_update: bool = True

    # ==== belief-MDP stage cost ====
    lambda_exp: float = 1.0           # exploration vs safety trade-off
    lambda_mine: float = 10.0         # safety weight for mines (>> lambda_obj)
    lambda_obj: float = 1.0           # safety weight for non-mine objects

    # ==== belief quantization + value iteration ====
    N_res: int = 2                    # type-lattice resolution
    vi_tol: float = 1e-6              # value-iteration convergence tolerance
    vi_max_iter: int = 1000           # value-iteration iteration cap

