"""Evaluation helpers - CSAT is ordinal, so QWK and MAE matter as much as accuracy."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (accuracy_score, cohen_kappa_score, f1_score,
                             mean_absolute_error, roc_auc_score)


def evaluate_probs(y_true: np.ndarray, proba: np.ndarray) -> dict:
    """y_true in 0..4, proba (n, 5)."""
    pred = proba.argmax(1)
    expected = (proba * np.arange(1, 6)).sum(1)          # expected CSAT score
    dissat_true = (y_true <= 1).astype(int)              # CSAT 1-2 = detractor
    dissat_score = proba[:, :2].sum(1)
    return {
        "accuracy": accuracy_score(y_true, pred),
        "macro_f1": f1_score(y_true, pred, average="macro"),
        "weighted_f1": f1_score(y_true, pred, average="weighted"),
        "qwk": cohen_kappa_score(y_true, pred, weights="quadratic"),
        "mae_expected": mean_absolute_error(y_true + 1, expected),
        "dissat_auc": roc_auc_score(dissat_true, dissat_score),
    }
