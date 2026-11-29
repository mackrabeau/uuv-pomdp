"""Check the C++ exact filter against the legacy Python NonlinearFilter.

Feeds both the same action/observation sequences (sampled with the legacy
StateSpace) and compares position and per-cell marginals.

    python uuvsim/scripts/validate_legacy.py
"""

import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "reference"))  # legacy Python modules

import uuvsim  # noqa: E402
from config import POMDPConfig  # noqa: E402  (legacy)
from filter_exact import NonlinearFilter  # noqa: E402
from solve import make_prior  # noqa: E402
from state_space import StateSpace  # noqa: E402


def legacy_marginals(ss, belief):
    B = belief.reshape(ss.num_maps, ss.num_positions)
    pos = B.sum(axis=0).reshape(ss.n, ss.n)
    map_marg = B.sum(axis=1)
    cells = np.zeros((ss.n * ss.n, ss.num_objects))
    flat = ss.maps.reshape(ss.num_maps, -1)
    for l in range(ss.num_objects):
        cells[:, l] = map_marg @ (flat == l)
    return pos, cells.reshape(ss.n, ss.n, ss.num_objects)


def run_case(n, L, r, slip, eps, steps=20, seed=0, water=False, block=False):
    lc = POMDPConfig(n=n, num_objects=L, detection_radius=r, slip_prob=slip, epsilon=eps,
                     q_mine=1 / L, q_obj=1 / L, open_water=water, objects_block=block)
    ss = StateSpace(lc)
    filt = NonlinearFilter(ss)
    q = make_prior(lc)
    p0 = (0, 0)
    b_py = filt.initial_belief(p0, q)

    cfg = uuvsim.Config(n=n, L=L, r=r, slip=slip, eps=eps, p0=0, q=list(q),
                        boundary="water" if water else "clip", objects_block=block)
    model = uuvsim.Model(cfg)
    assert model.offsets == [tuple(o) for o in ss.all_offsets], "offset order differs"
    assert model.actions == [tuple(int(v) for v in a) for a in ss.actions], "action order differs"
    b_cpp = uuvsim.Belief(model, "exact", 0)

    rng = np.random.default_rng(seed)
    true_map = rng.choice(L, size=(n, n), p=q)
    pos = np.array(p0)
    worst = 0.0
    for _ in range(steps):
        a = int(rng.integers(len(ss.actions)))
        u = ss.actions[a]
        trans = ss.state_transition_kernel(pos, u)
        cells_ = list(trans.keys())
        att = np.array(cells_[rng.choice(len(cells_), p=list(trans.values()))])
        if not (block and L > 2 and not np.array_equal(att, pos) and true_map[att[0], att[1]] == 2):
            pos = att
        y = ss.sample_observation(true_map, pos, rng)
        b_py = filt.F(b_py, y, u)
        b_cpp.update(a, y)
        pp, cp = legacy_marginals(ss, b_py)
        worst = max(worst, np.abs(pp - b_cpp.pos_marginal()).max(), np.abs(cp - b_cpp.cell_marginals()).max())
    return worst


def main():
    cases = [(2, 3, 1, 0.1, 0.1), (3, 2, 1, 0.2, 0.05), (3, 3, 1, 0.1, 0.01), (3, 2, 2, 0.3, 0.1)]
    ok = True
    for water, block in ((False, False), (True, False), (True, True), (False, True)):
        for n, L, r, slip, eps in cases:
            if block and L < 3:
                continue
            for seed in range(3):
                err = run_case(n, L, r, slip, eps, seed=seed, water=water, block=block)
                status = "ok" if err < 1e-9 else "MISMATCH"
                ok &= err < 1e-9
                print(f"{'water' if water else 'clip '}{' block' if block else '      '} n={n} L={L} r={r} "
                      f"slip={slip} eps={eps} seed={seed}: max |diff| = {err:.2e}  {status}")
    print("legacy agreement:", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
