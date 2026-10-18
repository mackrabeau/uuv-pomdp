"""uuvsim -- UUV mine-countermeasures POMDP simulator (C++ core + Python tools).

    import uuvsim
    cfg = uuvsim.Config(n=20, r=2, slip=0.1)
    ep = uuvsim.Episode(cfg, filter="rbpf", policy="mcts", seed=1)
    ep.run()
    log = ep.log()            # dict of numpy arrays over t = 0..T

    logs = uuvsim.run_batch(cfg, "rbpf", "rh", seeds=range(16), threads=4)
"""

from ._core import (  # noqa: F401
    FEATURE_CHANNELS,
    Belief,
    Config,
    Episode,
    InfoMeasure,
    Model,
    Planner,
    exact_state_count,
    net_forward,
    net_forward_heads,
    policy_kinds,
    run_batch,
    safe_distance_field,
)

METRICS = (
    "hamming", "msee_pos", "p_true_pos", "map_accuracy", "H_fact", "H_pos", "rao",
    "c_safe", "p_strike", "c_exp", "cost", "disc_cost", "mine_exposure", "obj_exposure", "mine_strikes", "obj_strikes", "mine_occupancy", "obj_occupancy",
    "plan_ms", "filter_ms", "cc_lambda", "cc_hat", "mines_found", "false_mines", "mines_total", "area_mines_found", "area_mines_total", "clearance", "c_clear", "c_term", "cleared", "in_home", "complete",
)
