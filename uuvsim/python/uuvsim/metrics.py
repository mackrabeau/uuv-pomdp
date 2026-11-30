"""Location-aware map error: GOSPA (evaluation only, no planner uses it).

GOSPA (Rahmathullah, Garcia-Fernandez & Svensson, "Generalized optimal
sub-pattern assignment metric", arXiv:1601.05585) with p = 1 and alpha = 2
(their Proposition 1) compares two finite point sets X and Y:

    min over assignments [ sum of matched distances + (c / 2) (missed + false) ]

Pairs at distance c or more are never matched: one miss plus one false costs c.

With d(M, M') = GOSPA(mines) + GOSPA(objects) as the distance between maps,
the W1 distance from the map belief to the true map M* is E[d(M, M*)],
because the target is a point mass. `map_scores` estimates it with maps drawn
from the joint belief (`Episode.sample_maps`), not from the cell marginals.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import maximum_filter
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

MINE, OBJECT = 1, 2
PARTS = ("total", "loc", "missed", "false")


def pad_mask(mask, c):
    """mask plus ceil(c) cells on every side (c in grid cells), so an item just
    outside the clearance area can still be matched with one just inside."""
    return maximum_filter(np.asarray(mask, bool), size=2 * int(np.ceil(c)) + 1, mode="constant", cval=False)


def _match(x, y, c):
    """Optimal one-to-one matching of x and y with cut-off c: (i, j, d) of the pairs closer than c."""
    d = np.minimum(cdist(x, y), c)  # the paper's cut-off metric (Definition 1)
    i, j = linear_sum_assignment(d)
    keep = d[i, j] < c
    return i[keep], j[keep], d[i, j][keep]


def gospa(x, y, c):
    """(total, loc, missed, false) between true points x and estimates y, each (N, 2).

    total = loc + c / 2 * (missed + false); missed and false are counts.
    """
    if c <= 0:
        raise ValueError("c must be > 0")
    x, y = np.asarray(x, dtype=float).reshape(-1, 2), np.asarray(y, dtype=float).reshape(-1, 2)
    loc, matched = 0.0, 0
    if len(x) and len(y):
        d = _match(x, y, c)[2]
        loc, matched = float(d.sum()), len(d)
    missed, false = len(x) - matched, len(y) - matched
    return loc + 0.5 * c * (missed + false), loc, missed, false


def map_scores(true_map, samples, marginals, cutoffs, declare_p=0.95, mask=None, scale=1.0):
    """GOSPA scores of a map belief against the true map, as a flat dict.

    samples    (S, n, n) maps drawn from the joint belief
    marginals  (n, n, L) cell marginals, used for declared mines and expected counts
    cutoffs    GOSPA cut-offs c, in the same units as the returned distances
    mask       (n, n) bool: score only these cells (no matches across the edge)
    scale      grid cells per distance unit (k on a k times finer grid, so
               distances and cutoffs are in k = 1 cells)

    For each cutoff c, "{kind}_c{c:g}_{part}" with part in PARTS:
      mine, obj   mean over the samples (expected GOSPA)
      decl        declared mines only: P(mine) >= declare_p
      and "map_c{c:g}" = mine total + obj total, the W1 estimate above.
    Also n_mines (true), n_expected (sum of P(mine)) and n_declared.
    """
    true_map, samples = np.asarray(true_map), np.asarray(samples)
    marginals = np.asarray(marginals)
    mask = np.ones(true_map.shape, bool) if mask is None else np.asarray(mask, bool)

    def points(where):
        return np.argwhere(where & mask) / scale

    labels = {"mine": MINE}
    if marginals.shape[-1] > OBJECT:
        labels["obj"] = OBJECT
    truth = {kind: points(true_map == label) for kind, label in labels.items()}
    drawn = {kind: [points(s == label) for s in samples] for kind, label in labels.items()}
    declared = points(marginals[..., MINE] >= declare_p)

    out = {"n_mines": len(truth["mine"]), "n_expected": float(marginals[..., MINE][mask].sum()),
           "n_declared": len(declared)}
    for c in cutoffs:
        total = 0.0
        for kind in labels:
            mean = np.mean([gospa(truth[kind], y, c) for y in drawn[kind]], axis=0)
            out.update({f"{kind}_c{c:g}_{part}": float(v) for part, v in zip(PARTS, mean)})
            total += float(mean[0])
        out[f"map_c{c:g}"] = total
        out.update({f"decl_c{c:g}_{part}": float(v) for part, v in zip(PARTS, gospa(truth["mine"], declared, c))})
    return out
