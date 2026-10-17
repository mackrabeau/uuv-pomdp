"""Named experiment setups (--setup) shared by the training / diagnostic scripts.

    sparse        (default, agreed for value learning) iid prior q=(0.9,.05,.05),
                  objects passable, stay without slip, Shannon info, r=3, shield 0.02
                  (shield above slip/8 = 0.0125, paper.md §5k; r=3 from §5l)
    sparse-block  same, objects block motion
    uniform       uniform prior q=1/3 (paper's convergence theorems), same otherwise
    mission       sparse + clearance mission: start in a 3x3 home square (known
                  clear), clear the channel (rows n/2-2..n/2+1) to 95 %, return
                  home; effort 0.5 per move (paper.md §2g)
    hunt          mission + "inspect" action: identification sensor, radius 1,
                  99 % accurate (paper.md §2h)

Extra overrides: --set KEY=VALUE (any uuvsim.Config field).
"""

from __future__ import annotations

import uuvsim

COMMON = {"r": 3, "slip": 0.1, "stay_no_slip": True, "info": uuvsim.InfoMeasure.Shannon,
          "shield_delta": 0.02, "objects_block": False}

SETUPS = {
    "sparse": {**COMMON, "q": [0.9, 0.05, 0.05]},
    "sparse-block": {**COMMON, "q": [0.9, 0.05, 0.05], "objects_block": True},
    "uniform": {**COMMON, "q": []},
    "mission": {**COMMON, "q": [0.9, 0.05, 0.05], "mission": True, "lambda_move": 0.5},
    "hunt": {**COMMON, "q": [0.9, 0.05, 0.05], "mission": True, "lambda_move": 0.5, "inspect": True},
}


def parse_value(v: str):
    for cast in (int, float):
        try:
            return cast(v)
        except ValueError:
            pass
    low = v.lower()
    if low in ("true", "false"):
        return low == "true"
    if low in ("shannon", "rao"):
        return uuvsim.InfoMeasure.Shannon if low == "shannon" else uuvsim.InfoMeasure.Rao
    return v


def make_config(setup: str, overrides=(), **kw) -> "uuvsim.Config":
    """Config for a named setup, then keyword args, then 'KEY=VALUE' overrides."""
    cfg = uuvsim.Config(**{**SETUPS[setup], **kw})
    for kv in overrides:
        k, v = kv.split("=", 1)
        if not hasattr(cfg, k):
            raise ValueError(f"unknown Config field: {k}")
        setattr(cfg, k, [float(x) for x in v.split(",")] if k in ("q", "world_q") else parse_value(v))
    cfg.validate()
    return cfg
