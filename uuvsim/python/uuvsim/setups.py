"""Named experiment setups (--setup) shared by the training / diagnostic scripts.

    sparse        (default, agreed for value learning) iid prior q=(0.9,.05,.05),
                  objects passable, stay without slip, Shannon info, r=3, shield 0.02
                  (shield above slip/8 = 0.0125)
    sparse-block  same, objects block motion
    uniform       uniform prior q=1/3 (paper's convergence theorems), same otherwise
    mission       sparse + clearance mission: start in a 3x3 home square (known
                  clear), clear the area to 95 %, return home; effort 0.5 per
                  move. Area and true map: apply_mission_defaults
    mlo-over      mlo, but the UUV passes above mines and objects: a mine goes off
                  with probability 0.01 per step above it (placeholder), and
                  objects cost nothing to pass over
    hunt          mission + "inspect" action: identification sensor, radius 1,
                  99 % accurate
    mlo           mission at 5 m cells with separate sensor ranges, for the
                  magnetometer: the sonar finds contacts to 40 m but can't tell
                  mines from objects; dipoles count to 10 m. Same area as mission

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
    "mlo": {**COMMON, "q": [0.9, 0.05, 0.05], "mission": True, "lambda_move": 0.5, "cell_m": 5.0,
            "r": 8, "sonar_class": 0.0, "mag_range": 2,
            "area_r0": 13, "area_r1": 16, "area_c0": 3, "area_c1": 16},
    "hunt": {**COMMON, "q": [0.9, 0.05, 0.05], "mission": True, "lambda_move": 0.5, "inspect": True},
}
SETUPS["mlo-over"] = {**SETUPS["mlo"], "mine_trigger": 0.01, "strike_obj": 0.0}


# true map of the missions: exact counts, whatever the agent's prior q is
MISSION_MINES, MISSION_OBJECTS = 4, 8
AREA_FIELDS = ("area_r0", "area_r1", "area_c0", "area_c1")


def apply_mission_defaults(cfg, explicit=()):
    """Default layout of a clearance mission, for whatever was not set.

    * area: the bottom half of the grid, r cells in from all four of its sides
      (n=20, r=3: rows 13-16, columns 3-16);
    * true map: 4 mines, all inside the area, and 8 objects anywhere outside
      the home square. The agent's prior q does not change.

    explicit: names of the Config fields the caller set; they are kept. Call it
    last, because the area depends on n and r. No effect without a mission or
    with boundary="unknown" (make_z2 has its own layout).
    """
    if not cfg.mission or cfg.boundary == "unknown":
        return
    explicit = set(explicit)
    if not explicit & set(AREA_FIELDS):
        r0, r1, c0, c1 = cfg.n // 2 + cfg.r, cfg.n - 1 - cfg.r, cfg.r, cfg.n - 1 - cfg.r
        if r0 > r1 or c0 > c1:
            raise ValueError(f"no room for the default clearance area at n={cfg.n}, r={cfg.r} "
                             "(needs n >= 4r + 2): set area_r0, area_r1, area_c0 and area_c1")
        cfg.area_r0, cfg.area_r1, cfg.area_c0, cfg.area_c1 = r0, r1, c0, c1
    if not explicit & {"world_mines", "world_objects", "world_q"}:
        cfg.world_mines, cfg.world_objects = MISSION_MINES, MISSION_OBJECTS
    if "world_mines_in_area" not in explicit:
        cfg.world_mines_in_area = cfg.world_mines >= 0


def parse_value(v: str):
    for cast in (int, float):
        try:
            return cast(v)
        except ValueError:
            pass
    low = v.lower()
    if low in ("true", "false"):
        return low == "true"
    if low in ("shannon", "rao", "mine"):
        return {"shannon": uuvsim.InfoMeasure.Shannon, "rao": uuvsim.InfoMeasure.Rao,
                "mine": uuvsim.InfoMeasure.Mine}[low]
    return v


def make_config(setup: str, overrides=(), **kw) -> "uuvsim.Config":
    """Config for a named setup, then keyword args, then 'KEY=VALUE' overrides.
    Missions get apply_mission_defaults for the fields that are still unset."""
    given = {**SETUPS[setup], **kw}
    cfg = uuvsim.Config(**given)
    for kv in overrides:
        k, v = kv.split("=", 1)
        if not hasattr(cfg, k):
            raise ValueError(f"unknown Config field: {k}")
        setattr(cfg, k, [float(x) for x in v.split(",")] if k in ("q", "world_q") else parse_value(v))
    apply_mission_defaults(cfg, set(given) | {kv.split("=", 1)[0] for kv in overrides})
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
