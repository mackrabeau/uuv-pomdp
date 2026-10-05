"""Paired statistics for common-random-number comparisons.

Every comparison runs all policies on the same seeds (same true map, same
per-step noise streams), so per-episode differences are paired. A paired CI
on the difference is much tighter than comparing two unpaired CIs.
"""

from __future__ import annotations

import numpy as np

Z95 = 1.959963984540054


def mean_ci(x, z: float = Z95):
    """Mean and half-width of the normal-approx CI."""
    x = np.asarray(x, dtype=float)
    if len(x) < 2:
        return float(x.mean()), 0.0
    return float(x.mean()), float(z * x.std(ddof=1) / np.sqrt(len(x)))


def paired_diff(a, b, z: float = Z95):
    """Mean of a - b over paired episodes, its CI half-width, and whether the
    CI excludes zero."""
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    m, h = mean_ci(d, z)
    return {"diff": m, "ci": h, "significant": bool(abs(m) > h)}
