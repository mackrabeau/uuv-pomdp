"""Tests of the default mission layout (needs `pip install ./uuvsim`).

    python uuvsim/tests/test_setups.py
"""

import sys
from pathlib import Path

import numpy as np

import uuvsim
from uuvsim.setups import SETUPS, make_config, make_z2

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from refine_runs import refined_config, success_diff  # noqa: E402

AREA = ("area_r0", "area_r1", "area_c0", "area_c1")


def area(cfg):
    return tuple(getattr(cfg, k) for k in AREA)


def check_world(cfg, seeds=range(30)):
    """4 mines, all in the area, 8 objects, home empty."""
    for seed in seeds:
        ep = uuvsim.Episode(cfg, "factored", "random", seed)
        m, mask = ep.true_map, ep.area_mask
        r0, r1, c0, c1 = area(cfg)
        want = np.zeros_like(mask)
        want[r0:r1 + 1, c0:c1 + 1] = True
        assert (mask == want).all()
        assert (m == 1).sum() == 4 and (m[mask] == 1).sum() == 4 and (m == 2).sum() == 8
        assert (m[:cfg.home_size, :cfg.home_size] == 0).all()


def test_default_layout():
    for setup in ("mission", "hunt"):
        cfg = make_config(setup, [], n=20, horizon=10)
        # bottom half = rows 10-19; r = 3 cells of padding on all four sides
        assert area(cfg) == (13, 16, 3, 16)
        assert (cfg.world_mines, cfg.world_objects, cfg.world_mines_in_area) == (4, 8, True)
        assert cfg.q == [0.9, 0.05, 0.05]
        check_world(cfg)
    for n, r in ((20, 2), (30, 3), (40, 6)):
        cfg = make_config("mission", [f"n={n}", f"r={r}"])  # after the overrides
        assert area(cfg) == (n // 2 + r, n - 1 - r, r, n - 1 - r)


def test_refined_layout():
    base = refined_config(1, 10)
    assert area(base) == (13, 16, 3, 16)
    for k in (1, 2, 3):
        cfg = refined_config(k, 10)
        n, r = 20 * k, 3 * k
        assert (cfg.n, cfg.r) == (n, r) and area(cfg) == (n // 2 + r, n - 1 - r, r, n - 1 - r)
        np.testing.assert_allclose(cfg.q, [1 - 0.1 / k**2, 0.05 / k**2, 0.05 / k**2])  # prior unchanged
        check_world(cfg, range(10))
        prior = refined_config(k, 10, world="prior")
        assert (prior.world_mines, prior.world_mines_in_area) == (-1, False)


def true_map(cfg, seed):
    return uuvsim.Episode(cfg, "factored", "random", seed).true_map


def test_refined_maps():
    """Scaled maps: the k = 1 map with every label in the centre cell of its block."""
    base = refined_config(1, 10)
    for k in (2, 3):
        cfg = refined_config(k, 10)
        other = refined_config(k, 10, maps="independent")
        assert (base.world_scale, cfg.world_scale, other.world_scale) == (1, k, 1)
        assert refined_config(k, 10, world="prior").world_scale == 1
        check_world(other, range(10))
        same = 0
        for seed in range(700000, 700016):
            want = np.zeros((20 * k, 20 * k), int)
            want[k // 2::k, k // 2::k] = true_map(base, seed)
            assert (true_map(cfg, seed) == want).all()
            same += (true_map(other, seed) == want).all()
        assert same == 0  # independent maps really are different


def test_paired_success_interval():
    # Newcombe (1998), paired differences, method 10: 36 both, 12 only a, 2 only b, 0 neither
    a = [1] * 36 + [1] * 12 + [0] * 2
    b = [1] * 36 + [0] * 12 + [1] * 2
    np.testing.assert_allclose(success_diff(a, b, True), (0.2, 0.0569, 0.3404), atol=2e-4)
    d, lo, hi = success_diff([1] * 16, [1] * 16, True)  # all pairs agree: still an interval
    assert d == 0 and lo < -0.1 and hi > 0.1


def test_explicit_settings_win():
    cfg = make_config("hunt", ["world_mines=6"], n=20, area_r0=12, area_r1=17, area_c0=2, area_c1=17)
    assert area(cfg) == (12, 17, 2, 17) and cfg.world_mines == 6 and cfg.world_mines_in_area
    assert not make_config("mission", ["world_mines_in_area=false"], n=20).world_mines_in_area
    cfg = make_config("mission", [], n=20, world_mines=-1, world_objects=-1)  # drawn from q
    assert (cfg.world_mines, cfg.world_objects, cfg.world_mines_in_area) == (-1, -1, False)
    assert make_config("mission", ["world_q=0.9,0.05,0.05"], n=20).world_mines == -1
    # the old channel across the middle can still be asked for (-1 = Config default)
    old = make_config("mission", [], n=20, **{k: -1 for k in AREA})
    assert area(old) == (-1, -1, -1, -1)


def test_other_setups_unchanged():
    for setup in set(SETUPS) - {"mission", "hunt"}:
        cfg = make_config(setup, [], n=12)
        assert area(cfg) == (-1, -1, -1, -1)
        assert (cfg.world_mines, cfg.world_objects, cfg.world_mines_in_area) == (-1, -1, False)
    z2 = make_z2(horizon=10, area=(5, 8, -5, 5))
    assert (z2.world_mines, z2.world_mines_in_area) == (-1, False)


def test_grid_too_small():
    try:
        make_config("mission", [], n=12)  # r = 3 leaves no rows
    except ValueError as e:
        assert "area_r0" in str(e)
    else:
        raise AssertionError("expected a ValueError")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
