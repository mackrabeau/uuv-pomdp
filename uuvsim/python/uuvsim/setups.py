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

Not in SETUPS (geometry depends on its arguments): make_z2(horizon, ...) builds
the infinite-grid setup (boundary="unknown", clearance mission, uniform agent
prior, sparse true world); see its docstring.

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


def make_z2(horizon, r=4, mine_density=0.02, object_density=0.02, area=(5, 12, -20, 20), home_size=3,
            max_n=None, overrides=(), **kw) -> "uuvsim.Config":
    """Infinite grid Z^2 as a window (boundary="unknown"), clearance mission.

    n = 2*(horizon + r) + 1 with the launch cell p0 at the centre: in `horizon`
    steps the vehicle (and any position hypothesis) stays more than r cells
    from the window edge, so the window is exact Z^2 for the whole episode.
    If max_n is given and smaller than that, n = max_n; exactness then has to be
    checked per run with edge_margin >= 0 in the log.

    area = (dr0, dr1, dc0, dc1): clearance area as OFFSETS from the launch cell
    (rows down, columns right), inclusive; translated to absolute area_r0..area_c1.
    The home square (home_size, centred on p0) must not overlap it.

    The agent keeps the UNIFORM prior (q=[], decision 2026-11-28); the true world
    is sparse: world_q = [1 - md - od, md, od].
    """
    n = 2 * (int(horizon) + r) + 1
    if max_n and n > max_n:
        n = int(max_n)
    c = n // 2
    h0 = c - home_size // 2
    dr0, dr1, dc0, dc1 = area
    ar0, ar1, ac0, ac1 = c + dr0, c + dr1, c + dc0, c + dc1
    if ar0 > ar1 or ac0 > ac1:
        raise ValueError("empty area")
    if min(ar0, ac0) < 0 or max(ar1, ac1) >= n:
        raise ValueError(f"area {area} outside the window (n={n}, centre {c})")
    if not (ar1 < h0 or ar0 > h0 + home_size - 1 or ac1 < h0 or ac0 > h0 + home_size - 1):
        raise ValueError("area overlaps the home square")
    kw = {**COMMON, "n": n, "p0": c * n + c, "horizon": int(horizon), "r": int(r), "q": [],
          "world_q": [1.0 - mine_density - object_density, mine_density, object_density],
          "boundary": "unknown", "mission": True, "lambda_move": 0.5, "home_size": home_size,
          "home_r0": h0, "home_c0": h0, "area_r0": ar0, "area_r1": ar1, "area_c0": ac0, "area_c1": ac1, **kw}
    cfg = uuvsim.Config(**kw)
    for kv in overrides:
        k, v = kv.split("=", 1)
        if not hasattr(cfg, k):
            raise ValueError(f"unknown Config field: {k}")
        setattr(cfg, k, [float(x) for x in v.split(",")] if k in ("q", "world_q") else parse_value(v))
    cfg.validate()
    return cfg
