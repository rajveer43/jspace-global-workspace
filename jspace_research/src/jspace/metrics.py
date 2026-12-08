"""Metrics and statistics (pure functions; unit-tested)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import torch

from jspace.tokens import match_word


def precision_at_k(ranked: Sequence[str], relevant: Sequence[str], k: int) -> float:
    """Fraction of the top-k ranked items that match any relevant item."""
    top = list(ranked)[:k]
    if not top:
        return float("nan")
    return sum(any(match_word(r, g) for g in relevant) for r in top) / len(top)


def recall_at_k(ranked: Sequence[str], relevant: Sequence[str], k: int) -> float:
    """Fraction of relevant items matched within the top-k ranked items."""
    if not relevant:
        return float("nan")
    top = list(ranked)[:k]
    return sum(any(match_word(r, g) for r in top) for g in relevant) / len(relevant)


def overlap(a: Sequence[str], b: Sequence[str]) -> float:
    """Fraction of items in ``a`` matched by some item in ``b``."""
    if not a:
        return float("nan")
    return sum(any(match_word(x, y) for y in b) for x in a) / len(a)


def jaccard(a: Sequence[str], b: Sequence[str]) -> float:
    a, b = list(dict.fromkeys(a)), list(dict.fromkeys(b))
    if not a and not b:
        return float("nan")
    inter = sum(any(match_word(x, y) for y in b) for x in a)
    return inter / (len(a) + len(b) - inter)


def spearman(x: Sequence[float], y: Sequence[float]) -> float:
    """Spearman rank correlation (nan if < 3 points or constant input)."""
    from scipy.stats import spearmanr

    if len(x) < 3 or len(set(x)) < 2 or len(set(y)) < 2:
        return float("nan")
    return float(spearmanr(x, y).correlation)


def rank_agreement(ranked_a: Sequence[str], ranked_b: Sequence[str]) -> float:
    """Spearman correlation of ranks over the union (missing items get rank len+1)."""
    union = list(dict.fromkeys(list(ranked_a) + list(ranked_b)))

    def r(lst, w):
        for i, v in enumerate(lst):
            if match_word(v, w):
                return i + 1
        return len(lst) + 1
    return spearman([r(ranked_a, w) for w in union], [r(ranked_b, w) for w in union])


def entropy_from_logits(logits: torch.Tensor) -> torch.Tensor:
    lp = torch.log_softmax(logits.float(), -1)
    return -(lp.exp() * lp).sum(-1)


def kl_div(logp: torch.Tensor, logq: torch.Tensor) -> float:
    """KL(p || q) for log-prob vectors."""
    return float((logp.exp() * (logp - logq)).sum())


def reciprocal_rank(rank: float) -> float:
    return 1.0 / float(rank)


def linear_cka(X: torch.Tensor, Y: torch.Tensor) -> float:
    """Linear CKA between two ``[n, d]`` representations."""
    X = X.float() - X.float().mean(0)
    Y = Y.float() - Y.float().mean(0)
    hsic = (X.T @ Y).norm() ** 2
    return float(hsic / ((X.T @ X).norm() * (Y.T @ Y).norm()).clamp_min(1e-12))


def participation_ratio(x: Sequence[float]) -> float:
    """(sum x)^2 / sum x^2 — effective number of components carrying an effect."""
    a = np.abs(np.asarray(x, dtype=float))
    s2 = (a ** 2).sum()
    return float(a.sum() ** 2 / s2) if s2 > 0 else 0.0


# --------------------------------------------------------------------------- statistics
def bootstrap_ci(x: Sequence[float], *, n_boot: int = 2000, ci: float = 0.95, seed: int = 0,
                 stat=np.mean) -> tuple[float, float, float]:
    """Percentile bootstrap ``(estimate, lo, hi)``; nan-safe; nan if empty."""
    a = np.asarray([v for v in x if v == v], dtype=float)
    if a.size == 0:
        return (float("nan"),) * 3
    est = float(stat(a))
    if a.size == 1:
        return est, float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    boots = np.array([stat(a[rng.integers(0, a.size, a.size)]) for _ in range(n_boot)])
    lo, hi = np.quantile(boots, [(1 - ci) / 2, 1 - (1 - ci) / 2])
    return est, float(lo), float(hi)


def paired_diff_ci(a: Sequence[float], b: Sequence[float], **kw) -> tuple[float, float, float]:
    """Bootstrap CI of mean(a - b) over paired observations (pairs with nan dropped)."""
    d = [x - y for x, y in zip(a, b) if x == x and y == y]
    return bootstrap_ci(d, **kw)


def sign_test_p(a: Sequence[float], b: Sequence[float]) -> float:
    """Two-sided exact sign test p-value for paired a vs b (ties dropped)."""
    from scipy.stats import binomtest

    d = [x - y for x, y in zip(a, b) if x == x and y == y and x != y]
    if not d:
        return float("nan")
    k = sum(v > 0 for v in d)
    return float(binomtest(k, len(d), 0.5).pvalue)


def evidence_label(effect: tuple[float, float, float], n: int, *, min_n: int, min_effect: float,
                   secondary_ok: bool | None = None) -> tuple[str, str]:
    """Conservative, pre-specified evidence label from a (estimate, lo, hi) effect vs control.

    * ``Inconclusive``: n < min_n or CI undefined.
    * ``Supported``: CI lower bound > 0, estimate >= min_effect, and the
      secondary criterion (if given) holds.
    * ``Partially supported``: CI lower bound > 0 but effect small or secondary fails.
    * ``Not supported``: CI includes 0 (or is below it).
    """
    est, lo, hi = effect
    if n < min_n or lo != lo:
        return "Inconclusive", f"n={n} (< {min_n}) or undefined CI; estimate={est:.3f}"
    if lo > 0 and est >= min_effect and secondary_ok in (None, True):
        return "Supported", f"effect {est:.3f} [{lo:.3f}, {hi:.3f}] > 0, >= {min_effect}" + (
            ", secondary criterion met" if secondary_ok else "")
    if lo > 0:
        why = "effect below threshold" if est < min_effect else "secondary criterion not met"
        return "Partially supported", f"effect {est:.3f} [{lo:.3f}, {hi:.3f}] > 0 but {why}"
    return "Not supported", f"effect {est:.3f} [{lo:.3f}, {hi:.3f}] includes or is below 0"


def summarize(df, group: str | list[str], cols: list[str], n_boot: int = 1000, seed: int = 0):
    """Group-wise mean with bootstrap CI for each column -> tidy DataFrame."""
    import pandas as pd

    rows = []
    for key, g in df.groupby(group):
        row: dict[str, Any] = dict(zip([group] if isinstance(group, str) else group,
                                       [key] if isinstance(group, str) else key))
        row["n"] = len(g)
        for c in cols:
            est, lo, hi = bootstrap_ci(g[c].astype(float).tolist(), n_boot=n_boot, seed=seed)
            row[c], row[c + "_lo"], row[c + "_hi"] = est, lo, hi
        rows.append(row)
    return pd.DataFrame(rows)
