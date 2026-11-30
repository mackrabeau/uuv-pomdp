"""Tests of uuvsim.metrics and the map sampling bindings (needs `pip install ./uuvsim`).

    python uuvsim/tests/test_metrics.py
"""

from itertools import combinations, permutations

import numpy as np

import uuvsim
from uuvsim._core import _gospa
from uuvsim.metrics import gospa, map_scores, pad_mask
from uuvsim.setups import make_config


def brute_force(x, y, c):
    """Proposition 1 by enumeration of every assignment set."""
    best = np.inf
    for m in range(min(len(x), len(y)) + 1):
        for i in combinations(range(len(x)), m):
            for j in permutations(range(len(y)), m):
                loc = sum(np.linalg.norm(x[a] - y[b]) for a, b in zip(i, j))
                best = min(best, loc + c / 2 * (len(x) + len(y) - 2 * m))
    return best


def test_gospa_cases():
    x = [[5, 5], [10, 10], [3, 15]]
    assert gospa(x, x, 2) == (0, 0, 0, 0)
    assert gospa([], [], 2) == (0, 0, 0, 0)
    # one match at distance 1, one exact match, one miss, one false
    assert gospa(x, [[5, 6], [10, 10], [18, 2]], 2) == (3, 1, 1, 1)
    # no true points: every false point adds c / 2 (Example 1: OSPA stays at c)
    assert [gospa([], [[i, 0] for i in range(j)], 2)[0] for j in (1, 2, 5)] == [1, 2, 5]
    # Example 2 with delta = 1, c = 8: delta + c with the false target, delta + c / 2 without
    truth = [[0, 0], [0, 2]]
    assert gospa(truth, [[1, 0], [100, 2]], 8)[0] == 1 + 8
    assert gospa(truth, [[1, 0]], 8)[0] == 1 + 4
    # at or beyond c a pair is not matched
    assert gospa([[0, 0]], [[0, 2]], 2) == (2, 0, 1, 1)


def test_gospa_against_brute_force():
    rng = np.random.default_rng(0)
    for _ in range(300):
        x, y = (rng.integers(0, 8, (rng.integers(0, 5), 2)).astype(float) for _ in range(2))
        c = float(rng.choice([1, 2, 4]))
        total, loc, missed, false = gospa(x, y, c)
        assert np.isclose(total, brute_force(x, y, c))
        assert np.isclose(total, loc + c / 2 * (missed + false))
        assert np.isclose(total, gospa(y, x, c)[0])


def test_map_scores():
    truth = np.zeros((9, 9), int)
    truth[4, 4], truth[7, 1] = 1, 2
    onehot = np.eye(3)[truth]
    s = map_scores(truth, truth[None], onehot, [2])
    assert s["map_c2"] == 0 and s["decl_c2_total"] == 0
    assert (s["n_mines"], s["n_expected"], s["n_declared"]) == (1, 1, 1)

    # k = 3, c = 2 old cells: half the maps have no mine, half have one on each side (1 fine cell away)
    none, two = truth.copy(), truth.copy()
    none[4, 4] = two[4, 4] = 0
    two[4, 3] = two[4, 5] = 1
    marg = (np.eye(3)[none] + np.eye(3)[two]) / 2
    s = map_scores(truth, np.stack([none, two]), marg, [2], scale=3.0)
    assert np.isclose(s["mine_c2_total"], 0.5 * 1 + 0.5 * (1 / 3 + 1))
    assert np.isclose(s["map_c2"], s["mine_c2_total"]) and s["obj_c2_total"] == 0
    assert np.isclose(s["n_expected"], 1) and s["n_declared"] == 0
    assert s["decl_c2_missed"] == 1 and s["decl_c2_false"] == 0

    # the same physical error scores the same at every k when c is 2k fine cells
    for k in (1, 2, 3):
        a, b = np.zeros((2, 12 * k, 12 * k), int)
        a[5 * k, 5 * k] = b[5 * k, 6 * k] = 1
        assert np.isclose(map_scores(a, b[None], np.eye(3)[b], [2], scale=k)["map_c2"], 1)
        assert np.isclose(gospa([[5 * k, 5 * k]], [[5 * k, 6 * k]], 2 * k)[0] / k, 1)

    mask = np.zeros((9, 9), bool)
    mask[:4] = True  # leaves out both items
    assert map_scores(truth, truth[None] * 0, onehot, [2], mask=mask)["map_c2"] == 0


def test_cpp_matches_python():
    rng = np.random.default_rng(1)
    for _ in range(300):
        x, y = (rng.integers(0, 15, (rng.integers(0, 25), 2)).astype(float) for _ in range(2))
        c = float(rng.choice([1, 2, 4, 6]))
        a, b = _gospa([tuple(p) for p in x], [tuple(p) for p in y], c), gospa(x, y, c)
        # the total is unique; with ties the split into parts may differ
        assert np.isclose(a[0], b[0]) and np.isclose(a[0], a[1] + c / 2 * (a[2] + a[3]))
    # tracked scores = map_scores on the same samples, whole map and padded area
    cfg = make_config("mission", [], n=20, horizon=12)
    for c, scale in ((2, 1), (4, 2)):
        ep = uuvsim.Episode(cfg, "rbpf", "lawnmower", 5)
        assert ep.track_gospa(c=c, scale=scale, every=4, samples=15)
        ep.run()
        t, full, area = ep.gospa_scores()[-1]
        assert [s[0] for s in ep.gospa_scores()] == [0, 4, 8, 12] and t == ep.t
        samples = ep.sample_maps(15, seed=5)
        for value, mask in ((full, None), (area, pad_mask(ep.area_mask, c))):
            s = map_scores(ep.true_map, samples, ep.cell_marginals(), [c / scale], mask=mask, scale=scale)
            assert np.isclose(value, s[f"map_c{c / scale:g}"])


def test_replay_saved_actions():
    """step_with rebuilds a run without planning (same code, config and seed)."""
    cfg = make_config("mission", [], n=20, horizon=25)
    ep = uuvsim.Episode(cfg, "rbpf", "dest", 4)
    ep.run()
    again = uuvsim.Episode(cfg, "rbpf", "lawnmower", 4)
    for a in ep.log()["action"][1:]:
        again.step_with(int(a))
    assert again.t == ep.t and (again.sample_maps(50, seed=3) == ep.sample_maps(50, seed=3)).all()
    assert (again.cell_marginals() == ep.cell_marginals()).all()


def test_pad_mask():
    mask = np.zeros((20, 20), bool)
    mask[13:17, 3:17] = True
    want = np.zeros_like(mask)
    want[11:19, 1:19] = True
    assert (pad_mask(mask, 2) == want).all()
    want[9:20, :] = True  # 4 cells: cut off by the walls
    assert (pad_mask(mask, 4) == want).all()


def test_episode_bindings():
    """Scoring between steps must not change the run."""
    cfg = make_config("mission", [], n=20, horizon=30)
    logs = []
    for scored in (False, True):
        ep = uuvsim.Episode(cfg, "rbpf", "dest", 3)
        if scored:
            for t in range(5, 31, 5):
                while not ep.done and ep.t < t:
                    ep.step()
                assert ep.done or ep.t == t
                a, b = ep.sample_maps(20, seed=1), ep.sample_maps(20, seed=1)
                assert a.shape == (20, 20, 20) and (a == b).all()
                s = map_scores(ep.true_map, a, ep.cell_marginals(), [1, 2], mask=ep.area_mask)
                assert s["n_mines"] == ep.last()["area_mines_total"]
        else:
            ep.run()
        logs.append(ep.log())
    for key in logs[0]:
        if key not in ("plan_ms", "filter_ms"):
            np.testing.assert_array_equal(logs[0][key], logs[1][key], err_msg=key)
    assert ep.area_mask.sum() == 4 * 14


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
