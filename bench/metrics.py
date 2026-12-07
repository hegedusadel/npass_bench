"""Thresholds (fixed / Otsu) and evaluation metrics, numpy only."""

from __future__ import annotations

import numpy as np


def otsu_threshold(scores, bins: int = 256) -> float:
    """Otsu's method on a 1-D score distribution.

    Picks the threshold that maximises the between-class variance of the
    scores, without using any labels. Here it turns a continuous pain score
    into pain / calm decisions automatically.
    """
    x = np.asarray(scores, dtype=float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return float("nan")
    lo, hi = float(x.min()), float(x.max())
    if hi - lo < 1e-12:
        return lo
    hist, edges = np.histogram(x, bins=bins, range=(lo, hi))
    centers = (edges[:-1] + edges[1:]) / 2
    w0 = np.cumsum(hist)
    w1 = w0[-1] - w0
    s0 = np.cumsum(hist * centers)
    m0 = s0 / np.maximum(w0, 1)
    m1 = (s0[-1] - s0) / np.maximum(w1, 1)
    between = w0 * w1 * (m0 - m1) ** 2
    between[(w0 == 0) | (w1 == 0)] = -1
    # Every threshold inside an empty gap between the modes is equally good:
    # take the middle of that plateau instead of its first bin.
    best = np.flatnonzero(between >= between.max() * (1 - 1e-9))
    return float(edges[int(round((best[0] + best[-1]) / 2)) + 1])


def roc_auc(y_true, scores) -> float:
    """ROC-AUC via the Mann–Whitney U statistic (ties count half)."""
    y = np.asarray(y_true, dtype=bool)
    s = np.asarray(scores, dtype=float)
    ok = np.isfinite(s)
    y, s = y[ok], s[ok]
    n_pos, n_neg = int(y.sum()), int((~y).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s), dtype=float)
    sorted_s = s[order]
    i = 0
    while i < len(s):  # average ranks for ties
        j = i
        while j + 1 < len(s) and sorted_s[j + 1] == sorted_s[i]:
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return float((ranks[y].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def binary_report(y_true, y_pred) -> dict:
    """Confusion-matrix based metrics; pain is the positive class."""
    y = np.asarray(y_true, dtype=bool)
    p = np.asarray(y_pred, dtype=bool)
    tp, tn = int((y & p).sum()), int((~y & ~p).sum())
    fp, fn = int((~y & p).sum()), int((y & ~p).sum())
    recall = tp / (tp + fn) if tp + fn else float("nan")
    spec = tn / (tn + fp) if tn + fp else float("nan")
    precision = tp / (tp + fp) if tp + fp else float("nan")
    f1 = 2 * precision * recall / (precision + recall) if tp else 0.0
    return {
        "n": int(y.size),
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
        "precision": precision,
        "recall": recall,
        "specificity": spec,
        "f1": f1,
        "balanced_acc": float(np.mean([v for v in (recall, spec) if np.isfinite(v)])) if np.isfinite([recall, spec]).any() else float("nan"),
        "pred_pain_rate": float(p.mean()) if p.size else float("nan"),
    }
