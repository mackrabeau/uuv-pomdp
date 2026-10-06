from dataclasses import dataclass, field
import numpy as np

def _default_actions():
    return np.array([(x, y) for x in [0, 1, -1] for y in [0, 1, -1]])

@dataclass
class POMDPConfig:
    # ==== environment ====
    n: int = 2                        # grid side length
    detection_radius: int = 1         # sensor range r
    num_objects: int = 3              # L: number of labels (0 = empty)
    q_mine: float = 1/3               # map prior q(1)
    q_obj: float = 1/3                # map prior q(2)
    slip_prob: float = 0.01           # zeta: transition slip probability
    epsilon: float = 0.01             # confusion-matrix noise
    actions: list = field(default_factory=_default_actions)
    objects_block: bool = False       # True: objects are obstacles (blocked move = stay)
    open_water: bool = False          # True: offsets beyond the grid read empty
                                      # water through the confusion model, so the
                                      # grid edge no longer reveals the position

    # ==== belief-MDP stage cost ====
    d_min: float = 1.0                # unsafe proximity distance
    lambda_exp: float = 5.0           # exploration vs safety trade-off
    lambda_mine: float = 3.0          # safety weight for mines (>> lambda_obj)
    lambda_obj: float = 1.0           # safety weight for non-mine objects
    beta: float = 0.98                # discount factor

    # ==== exploration cost ====
    use_rao: bool = False           # False -> c_exp: shannon entropy H_fact, 
                                    # True -> c_exp: rao quadratic entropy W_1

    # ==== belief quantization + value iteration ====
    N_res: int = 4                    # type-lattice resolution
    vi_tol: float = 1e-6              # value-iteration convergence tolerance
    vi_max_iter: int = 1000           # value-iteration iteration cap

    # ==== solver ====
    use_pbvi: bool = False
    pbvi_num_beliefs: int = 500
    pbvi_max_iter: int = 100
    pbvi_tol: float = 1e-4
    pbvi_seed: int = 0