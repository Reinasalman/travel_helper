"""Missing-item metrics and validation-only threshold tuning.

Definitions (from the course rubric)
------------------------------------
An item is *missing* when it is on the packing list but not present in the photo::

    predicted_missing = packing_list & (1 - y_pred)
    actual_missing    = packing_list & (1 - y_true)

Precision and recall are computed directly from those two masks.
"""

from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np


def _as_2d(array, *, dtype=bool) -> np.ndarray:
    values = np.asarray(array, dtype=dtype)
    if values.ndim == 1:
        values = values[None, :]
    if values.ndim != 2:
        raise ValueError("expected a 1-D or 2-D array")
    return values


def missing_item_confusion(
    packing_list, y_true, y_pred
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(tp, fp, fn)`` integer arrays, one entry per class.

    Counts are aggregated over the sample ("N") axis. ``packing_list`` may be a
    single ``(C,)`` vector, which is broadcast across samples.
    """
    truth = _as_2d(y_true)
    prediction = _as_2d(y_pred)
    if truth.shape != prediction.shape:
        raise ValueError("y_true and y_pred must share the same shape")
    packing = np.broadcast_to(_as_2d(packing_list), truth.shape)

    predicted_missing = packing & ~prediction
    actual_missing = packing & ~truth
    tp = np.sum(predicted_missing & actual_missing, axis=0).astype(np.int64)
    fp = np.sum(predicted_missing & ~actual_missing, axis=0).astype(np.int64)
    fn = np.sum(actual_missing & ~predicted_missing, axis=0).astype(np.int64)
    return tp, fp, fn


def _safe_divide(numerator, denominator) -> np.ndarray:
    numerator = np.asarray(numerator, dtype=np.float64)
    denominator = np.asarray(denominator, dtype=np.float64)
    return np.divide(
        numerator, denominator, out=np.zeros_like(numerator), where=denominator != 0
    )


def _class_prf(packing, truth, predicted_present) -> tuple[float, float, float]:
    """Precision/recall/F1 for a single class (1-D boolean arrays)."""
    predicted_missing = packing & ~predicted_present
    actual_missing = packing & ~truth
    tp = int(np.sum(predicted_missing & actual_missing))
    fp = int(np.sum(predicted_missing & ~actual_missing))
    fn = int(np.sum(actual_missing & ~predicted_missing))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def missing_item_metrics(
    packing_list, y_true, y_pred, *, class_names: Sequence[str] | None = None
) -> dict:
    """Compute missing-item precision/recall/F1 for every class and in aggregate.

    Returns
    -------
    dict
        ``{"micro": {...}, "macro": {...}, "support": int}`` and, when
        ``class_names`` is given, ``"per_class": {name: {...}}``. ``0`` is
        reported wherever a denominator is zero.
    """
    tp, fp, fn = missing_item_confusion(packing_list, y_true, y_pred)
    precision = _safe_divide(tp, tp + fp)
    recall = _safe_divide(tp, tp + fn)
    f1 = _safe_divide(2 * precision * recall, precision + recall)

    total_tp, total_fp, total_fn = int(tp.sum()), int(fp.sum()), int(fn.sum())
    metrics: dict = {
        "micro": {
            "precision": float(_safe_divide(total_tp, total_tp + total_fp)),
            "recall": float(_safe_divide(total_tp, total_tp + total_fn)),
            "f1": float(_safe_divide(2 * total_tp, 2 * total_tp + total_fp + total_fn)),
        },
        "macro": {
            "precision": float(precision.mean()),
            "recall": float(recall.mean()),
            "f1": float(f1.mean()),
        },
        "support": total_tp + total_fn,  # number of truly-missing items
    }
    if class_names is not None:
        metrics["per_class"] = {
            name: {
                "precision": float(precision[index]),
                "recall": float(recall[index]),
                "f1": float(f1[index]),
                "tp": int(tp[index]),
                "fp": int(fp[index]),
                "fn": int(fn[index]),
            }
            for index, name in enumerate(class_names)
        }
    return metrics


def tune_thresholds(
    packing_list,
    y_true,
    val_proba,
    *,
    grid: Sequence[float] | None = None,
    metric: str = "f1",
) -> np.ndarray:
    """Choose a per-class decision threshold using the *validation* split.

    For each class, the threshold in ``grid`` that maximises ``metric`` on the
    validation predictions is selected. Ties are broken in favour of the higher
    recall, then the lower threshold (a conservative choice that flags more items
    as missing).

    Returns
    -------
    np.ndarray
        ``(num_classes,)`` thresholds.
    """
    if metric not in {"precision", "recall", "f1"}:
        raise ValueError("metric must be one of {'precision', 'recall', 'f1'}")
    if grid is None:
        grid = np.linspace(0.05, 0.95, 19)

    truth = _as_2d(y_true)
    probabilities = np.asarray(val_proba, dtype=np.float64)
    if probabilities.ndim == 1:
        probabilities = probabilities[None, :]
    if truth.shape != probabilities.shape:
        raise ValueError("y_true and val_proba must share shape (N, C)")
    packing = np.broadcast_to(_as_2d(packing_list), truth.shape)

    thresholds = np.empty(probabilities.shape[1], dtype=np.float64)
    for item in range(probabilities.shape[1]):
        best_key = (-np.inf, -np.inf)  # (metric, recall)
        chosen = float(np.median(grid))
        for threshold in np.asarray(grid, dtype=np.float64):
            predicted_present = probabilities[:, item] >= threshold
            precision, recall, f1 = _class_prf(
                packing[:, item], truth[:, item], predicted_present
            )
            score = {"precision": precision, "recall": recall, "f1": f1}[metric]
            key = (score, recall)
            if key > best_key:  # strict '>' keeps the lowest threshold on ties
                best_key = key
                chosen = float(threshold)
        thresholds[item] = chosen
    return thresholds


def aggregate_seeds(
    seed_metrics: Sequence[Mapping[str, float]],
) -> dict[str, dict[str, float]]:
    """Return ``{"mean": {...}, "std": {...}}`` across a list of scalar metric dicts."""
    if not seed_metrics:
        return {"mean": {}, "std": {}}
    keys = list(seed_metrics[0].keys())
    stacked = {key: np.asarray([float(m[key]) for m in seed_metrics]) for key in keys}
    return {
        "mean": {key: float(values.mean()) for key, values in stacked.items()},
        "std": {key: float(values.std(ddof=0)) for key, values in stacked.items()},
    }
