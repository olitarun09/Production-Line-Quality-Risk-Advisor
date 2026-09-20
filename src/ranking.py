"""Risk-ranking layer: stable ranking, top-K selection, Precision@K and risk bands (PRD section 12)."""
from __future__ import annotations

import numpy as np

# Documented risk categories used on the Risk Prediction and Inspection pages.
RISK_BANDS = [
    ("High", 0.50, "Inspect now: failure probability of 50% or more."),
    ("Medium", 0.15, "Watch: probability between 15% and 50%, about 4 to 15 times the base failure rate."),
    ("Low", 0.0, "Normal: probability below 15%."),
]


def risk_band(p: float) -> str:
    return next(name for name, low, _ in RISK_BANDS if p >= low)


def rank_by_risk(scores) -> np.ndarray:
    """Indices from highest to lowest risk. A stable sort keeps ties in their original order."""
    return np.argsort(-np.asarray(scores, dtype=float), kind="stable")


def clamp_k(k: int, n: int) -> int:
    return int(max(1, min(int(k), n)))


def precision_at_k(y_true, scores, k: int) -> dict:
    """Precision@K = actual failures among the top K ranked observations / K (PRD 12.3)."""
    y = np.asarray(y_true)
    k = clamp_k(k, len(y))
    top = rank_by_risk(scores)[:k]
    hits = int(y[top].sum())
    total = int(y.sum())
    return {"k": k, "hits": hits, "precision": hits / k, "recall": hits / total if total else 0.0}


def precision_at_k_curve(y_true, scores, k_max: int = 200) -> list[float]:
    y = np.asarray(y_true)[rank_by_risk(scores)]
    hits = np.cumsum(y[:k_max])
    return list(hits / np.arange(1, len(hits) + 1))
