"""Matplotlib figures for the paper (static, light background).

Colors follow the entity (policy / filter), never its rank: each name has a
fixed slot from the validated categorical palette, so a figure with fewer
series never repaints the survivors.
"""

from __future__ import annotations

import os

import numpy as np

# validated categorical palette (light mode), fixed order
PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"]

SERIES_COLORS = {
    # policies
    "mcts": PALETTE[0], "rh": PALETTE[1], "greedy": PALETTE[2], "lawnmower": PALETTE[3], "random": PALETTE[4],
    "dest": PALETTE[6],
    # filters
    "rbpf": PALETTE[0], "factored": PALETTE[1],
}

METRIC_LABELS = {
    "hamming": r"map MSEE  $\mathbb{E}[d_H(M, M^*)]$",
    "msee_pos": r"position MSEE  $\mathbb{E}\|p - p^*\|$",
    "map_accuracy": "map accuracy (argmax label)",
    "H_fact": r"$H_{\mathrm{fact}}(\pi_t)$",
    "rao": r"Rao $\tilde W_1(\pi_t)$",
    "disc_cost": r"discounted cost $\sum_s \beta^s \tilde c$",
    "mine_exposure": "mine exposure (cumulative steps)",
    "obj_exposure": "object exposure (cumulative steps)",
    "mine_strikes": "mine strikes (cumulative entries)",
    "H_pos": r"$H(\pi^{\mathrm{pos}}_t)$",
    "p_true_pos": r"$\pi^{\mathrm{pos}}_t(p^*)$",
}


# ordinal blue ramp (light -> dark) for an ordered parameter such as the
# particle count K; starts at step 250 so the lightest still clears 2:1
BLUE_RAMP = ["#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#104281", "#0d366b"]
# neutral ordinal ramp, for an ordered series shown next to categorical policies
GRAY_RAMP = ["#a3a29c", "#7d7c77", "#5b5a56", "#3d3c39", "#1f1f1d"]


def color_for(name: str, ordinal: dict | None = None) -> str:
    if ordinal and name in ordinal:
        return ordinal[name]
    base = name.split("-")[0].split("/")[0]
    if base in SERIES_COLORS:
        return SERIES_COLORS[base]
    return "#52514e"


def ordinal_colors(names, ramp=None):
    """Map an ordered list of names to evenly spaced steps of a ramp."""
    ramp = ramp or BLUE_RAMP
    names = list(names)
    if len(names) == 1:
        return {names[0]: ramp[len(ramp) // 2]}
    idx = np.linspace(0, len(ramp) - 1, len(names)).round().astype(int)
    return {n: ramp[i] for n, i in zip(names, idx)}


def _style(ax):
    ax.grid(True, color="#e6e5e0", linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#9a9994")
    ax.tick_params(colors="#52514e", labelsize=9)


def mean_ci(mat: np.ndarray, z: float = 1.96):
    mat = np.asarray(mat, dtype=float)
    mean = mat.mean(axis=0)
    se = mat.std(axis=0, ddof=1) / np.sqrt(mat.shape[0]) if mat.shape[0] > 1 else np.zeros_like(mean)
    return mean, mean - z * se, mean + z * se


def plot_curves(series: dict, metrics, out_path: str, title: str | None = None, xlabel: str = "$t$",
                labels: dict | None = None, ordinal: dict | None = None, nonneg=()):
    """Small multiples, one panel per metric; each series is mean +- 95% CI.

    series: {name: {metric: (episodes x T) array}}
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = {**METRIC_LABELS, **(labels or {})}
    k = len(metrics)
    cols = min(3, k)
    rows = int(np.ceil(k / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.6 * cols, 3.4 * rows), squeeze=False)
    for idx, metric in enumerate(metrics):
        ax = axes[idx // cols][idx % cols]
        _style(ax)
        for name, data in series.items():
            if metric not in data:
                continue
            mean, lo, hi = mean_ci(data[metric])
            if metric in nonneg:
                lo = np.maximum(lo, 0.0)
            ts = np.arange(len(mean))
            c = color_for(name, ordinal)
            ax.fill_between(ts, lo, hi, color=c, alpha=0.15, linewidth=0)
            ax.plot(ts, mean, color=c, linewidth=2, label=name)
        ax.set_title(labels.get(metric, metric), fontsize=10, color="#0b0b0b")
        ax.set_xlabel(xlabel, fontsize=9, color="#52514e")
    for idx in range(k, rows * cols):
        axes[idx // cols][idx % cols].axis("off")
    handles, names = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, names, loc="upper center", ncol=min(len(names), 6), frameon=False,
               bbox_to_anchor=(0.5, 1.0 if not title else 0.95))
    if title:
        fig.suptitle(title, y=1.0, fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {out_path}")
    return out_path


def stack_logs(logs, metrics):
    """list of per-episode dicts -> {metric: (episodes x T) array}"""
    return {m: np.stack([np.asarray(l[m]) for l in logs]) for m in metrics if m in logs[0]}
