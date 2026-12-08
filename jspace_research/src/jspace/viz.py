"""Static matplotlib figures (PNG). Methodology lives elsewhere; these only draw.

Colour rules: categorical hues assigned in a fixed order (never cycled by
rank), one-hue sequential colormap for magnitudes, recessive grid, legends for
>= 2 series, one y-axis per chart.
"""

from __future__ import annotations

import os
from collections.abc import Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 140, "font.size": 9, "axes.edgecolor": TEXT2,
    "axes.labelcolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "lines.linewidth": 2.0, "legend.frameon": False,
})


def color_map(keys: Sequence[str]) -> dict[str, str]:
    """Stable entity -> colour assignment (order of first appearance; max 8)."""
    keys = list(dict.fromkeys(keys))
    if len(keys) > len(SERIES):
        raise ValueError("more than 8 series: facet or fold into 'Other'")
    return {k: SERIES[i] for i, k in enumerate(keys)}


def _save(fig, path: str) -> str:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def _shade_band(ax, band: Sequence[int] | None) -> None:
    if band:
        ax.axvspan(band[0] - 0.5, band[-1] + 0.5, color="#000000", alpha=0.05, lw=0)
        ax.text(band[0] - 0.4, ax.get_ylim()[1], "workspace band", va="top", fontsize=7, color=TEXT2)


def token_heatmap(top1_tokens: Sequence[Sequence[str]], values: np.ndarray, x_labels: Sequence[str],
                  layers: Sequence[int], title: str, path: str, cbar_label: str = "top-1 log-prob") -> str:
    """Layer x position grid annotated with the top-1 token; colour = ``values``."""
    L, T = values.shape
    fig, ax = plt.subplots(figsize=(max(6, 0.75 * T + 2), max(4, 0.28 * L + 1.5)))
    im = ax.imshow(values, aspect="auto", cmap="Blues", origin="lower")
    for i in range(L):
        for j in range(T):
            s = top1_tokens[i][j].strip()[:8] or "␣"
            ax.text(j, i, s, ha="center", va="center", fontsize=6,
                    color="white" if values[i, j] > np.nanmean(values) + 0.5 * np.nanstd(values) else TEXT)
    ax.set_xticks(range(T), [x.strip()[:10] or "␣" for x in x_labels], rotation=60, ha="right", fontsize=7)
    ax.set_yticks(range(L), [str(l) for l in layers], fontsize=6)
    ax.set_xlabel("token position (input token shown)")
    ax.set_ylabel("layer")
    ax.grid(False)
    ax.set_title(title, color=TEXT)
    fig.colorbar(im, ax=ax, label=cbar_label, shrink=0.8)
    return _save(fig, path)


def lines_by_layer(series: dict[str, Sequence[float]], title: str, ylabel: str, path: str,
                   band: Sequence[int] | None = None, ci: dict[str, tuple[Sequence[float], Sequence[float]]] | None = None,
                   xs: Sequence[int] | None = None, logy: bool = False, colors: dict[str, str] | None = None) -> str:
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    cmap = colors or color_map(series)
    for name, ys in series.items():
        x = list(xs) if xs is not None else list(range(len(ys)))
        ax.plot(x, ys, label=name, color=cmap[name])
        if ci and name in ci:
            ax.fill_between(x, ci[name][0], ci[name][1], color=cmap[name], alpha=0.15, lw=0)
    if logy:
        ax.set_yscale("log")
    ax.set_xlabel("layer")
    ax.set_ylabel(ylabel)
    ax.set_title(title, color=TEXT)
    _shade_band(ax, band)
    if len(series) > 1:
        ax.legend(fontsize=8)
    return _save(fig, path)


def bar_ci(labels: Sequence[str], est: Sequence[float], lo: Sequence[float], hi: Sequence[float],
           title: str, ylabel: str, path: str, groups: Sequence[str] | None = None,
           hline: float | None = None) -> str:
    """Bars with bootstrap CI whiskers. ``groups`` colours bars by entity (fixed order)."""
    fig, ax = plt.subplots(figsize=(max(5, 0.6 * len(labels) + 2), 3.6))
    x = np.arange(len(labels))
    cols = [color_map(groups)[g] for g in groups] if groups else [SERIES[0]] * len(labels)
    est, lo, hi = (np.asarray(v, dtype=float) for v in (est, lo, hi))
    ax.bar(x, est, color=cols, width=0.7, edgecolor="white", linewidth=2)
    yerr = np.vstack([np.nan_to_num(est - lo), np.nan_to_num(hi - est)])
    ax.errorbar(x, est, yerr=yerr, fmt="none", ecolor=TEXT, elinewidth=1, capsize=3)
    if hline is not None:
        ax.axhline(hline, color=TEXT2, lw=1, ls="--")
    ax.set_xticks(x, labels, rotation=30, ha="right")
    ax.set_ylabel(ylabel)
    ax.set_title(title, color=TEXT)
    ax.grid(axis="x", visible=False)
    if groups and len(set(groups)) > 1:
        from matplotlib.patches import Patch

        cm = color_map(groups)
        ax.legend(handles=[Patch(color=c, label=g) for g, c in cm.items()], fontsize=8)
    return _save(fig, path)


def matrix(mat: np.ndarray, title: str, path: str, xlabel: str = "", ylabel: str = "",
           ticks: Sequence[str] | None = None, cbar: str = "", diverging: bool = False) -> str:
    fig, ax = plt.subplots(figsize=(5, 4.2))
    if diverging:
        v = np.nanmax(np.abs(mat))
        im = ax.imshow(mat, cmap="RdBu_r", vmin=-v, vmax=v, origin="lower")
    else:
        im = ax.imshow(mat, cmap="Blues", origin="lower")
    if ticks is not None:
        ax.set_xticks(range(len(ticks)), ticks, rotation=60, ha="right", fontsize=6)
        ax.set_yticks(range(len(ticks)), ticks, fontsize=6)
    ax.grid(False)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title, color=TEXT)
    fig.colorbar(im, ax=ax, label=cbar, shrink=0.8)
    return _save(fig, path)


def small_multiples(panels: dict[str, dict[str, Sequence[float]]], title: str, ylabel: str, path: str,
                    band: Sequence[int] | None = None, ncols: int = 3, logy: bool = False) -> str:
    """One panel per key; consistent colours per series across panels."""
    keys = list(panels)
    all_series = list(dict.fromkeys(s for p in panels.values() for s in p))
    cmap = color_map(all_series)
    nrows = int(np.ceil(len(keys) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.4 * ncols, 2.6 * nrows), squeeze=False, sharey=True)
    for ax, k in zip(axes.flat, keys):
        for s, ys in panels[k].items():
            ax.plot(range(len(ys)), ys, color=cmap[s], label=s)
        if logy:
            ax.set_yscale("log")
        ax.set_title(k, fontsize=8, color=TEXT)
        _shade_band(ax, band)
    for ax in list(axes.flat)[len(keys):]:
        ax.axis("off")
    axes[0][0].set_ylabel(ylabel)
    handles, labels = axes[0][0].get_legend_handles_labels()
    if len(all_series) > 1:
        fig.legend(handles, labels, loc="upper center", ncol=min(4, len(all_series)), fontsize=8,
                   bbox_to_anchor=(0.5, 1.02))
    fig.suptitle(title, y=1.06, color=TEXT)
    return _save(fig, path)


def grouped_bar_ci(groups: Sequence[str], series: Sequence[str], est: np.ndarray, lo: np.ndarray, hi: np.ndarray,
                   title: str, ylabel: str, path: str, hline: float | None = 0.0) -> str:
    """Grouped bars: ``est[g, s]`` for group g and series s, with CI whiskers."""
    G, S = len(groups), len(series)
    cm = color_map(series)
    fig, ax = plt.subplots(figsize=(max(6, 1.1 * G + 2), 3.8))
    w = 0.8 / S
    x = np.arange(G)
    for j, s in enumerate(series):
        xs = x - 0.4 + w / 2 + j * w
        e = np.asarray(est[:, j], dtype=float)
        ax.bar(xs, e, width=w, color=cm[s], label=s, edgecolor="white", linewidth=2)
        yerr = np.vstack([np.nan_to_num(e - lo[:, j]), np.nan_to_num(hi[:, j] - e)])
        ax.errorbar(xs, e, yerr=yerr, fmt="none", ecolor=TEXT, elinewidth=1, capsize=2)
    if hline is not None:
        ax.axhline(hline, color=TEXT2, lw=1)
    ax.set_xticks(x, [g.replace("_", " ") for g in groups], rotation=20, ha="right")
    ax.set_ylabel(ylabel)
    ax.set_title(title, color=TEXT)
    ax.grid(axis="x", visible=False)
    ax.legend(fontsize=8)
    return _save(fig, path)
