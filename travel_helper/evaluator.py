"""Missing-item metrics and validation-only threshold tuning.

Definitions (from the course rubric)
------------------------------------
An item is *missing* when it is on the packing list but not present in the photo::

    predicted_missing = packing_list & (1 - y_pred)
    actual_missing    = packing_list & (1 - y_true)

Precision and recall are computed directly from those two masks. Recall alone is
easy to game (calling everything missing scores 1.0), so it is always reported
with the *false-missing rate* -- the share of present items wrongly flagged --
and with balanced accuracy, the mean of recall and ``1 - false-missing rate``.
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

    packing = np.broadcast_to(_as_2d(packing_list), _as_2d(y_true).shape)
    n_present = np.sum(packing & _as_2d(y_true), axis=0)
    false_missing = _safe_divide(fp, n_present)

    total_tp, total_fp, total_fn = int(tp.sum()), int(fp.sum()), int(fn.sum())
    metrics: dict = {
        "micro": {
            "precision": float(_safe_divide(total_tp, total_tp + total_fp)),
            "recall": float(_safe_divide(total_tp, total_tp + total_fn)),
            "f1": float(_safe_divide(2 * total_tp, 2 * total_tp + total_fp + total_fn)),
            "false_missing_rate": float(_safe_divide(total_fp, n_present.sum())),
        },
        "macro": {
            "precision": float(precision.mean()),
            "recall": float(recall.mean()),
            "f1": float(f1.mean()),
            "false_missing_rate": float(false_missing.mean()),
        },
        "support": total_tp + total_fn,  # number of truly-missing items
    }
    for scores in (metrics["micro"], metrics["macro"]):
        scores["balanced_accuracy"] = (scores["recall"] + 1.0 - scores["false_missing_rate"]) / 2
    if class_names is not None:
        metrics["per_class"] = {
            name: {
                "precision": float(precision[index]),
                "recall": float(recall[index]),
                "f1": float(f1[index]),
                "false_missing_rate": float(false_missing[index]),
                "balanced_accuracy": float((recall[index] + 1 - false_missing[index]) / 2),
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
    metric: str = "balanced_accuracy",
    shared: bool = False,
) -> np.ndarray:
    """Choose decision thresholds on the *validation* split.

    For each item, the threshold in ``grid`` with the best ``metric`` is kept.
    Several thresholds often tie on a small validation set; the middle one is
    used because it is the least sensitive to small probability changes. With
    ``shared=True`` a single threshold is tuned on the mean over items, which is
    safer when the validation set holds only one garment per item.

    Returns
    -------
    np.ndarray
        ``(num_classes,)`` thresholds.
    """
    if metric not in {"precision", "recall", "f1", "balanced_accuracy"}:
        raise ValueError(f"unknown tuning metric: {metric!r}")
    grid = np.linspace(0.05, 0.95, 19) if grid is None else np.asarray(grid, dtype=np.float64)
    truth = _as_2d(y_true)
    probabilities = np.atleast_2d(np.asarray(val_proba, dtype=np.float64))
    if truth.shape != probabilities.shape:
        raise ValueError("y_true and val_proba must share shape (N, C)")

    names = [str(item) for item in range(truth.shape[1])]
    scores = np.empty((len(grid), truth.shape[1]))
    for row, threshold in enumerate(grid):
        per_class = missing_item_metrics(
            packing_list, truth, probabilities >= threshold, class_names=names
        )["per_class"]
        scores[row] = [per_class[name][metric] for name in names]
    if shared:
        scores = np.repeat(scores.mean(axis=1, keepdims=True), truth.shape[1], axis=1)

    chosen = []
    for column in scores.T:
        tied = np.flatnonzero(np.isclose(column, column.max()))
        chosen.append(grid[tied[(len(tied) - 1) // 2]])
    return np.array(chosen, dtype=np.float64)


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
