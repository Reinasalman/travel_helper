"""Config-driven experiment runner.

All experiment logic lives here, never in the CLI entrypoint: the entrypoint
only parses ``--config`` and calls :func:`run`. A run

1. seeds Python/NumPy/PyTorch,
2. builds the dataset and a deterministic train/val/test split,
3. trains each detector listed in the config,
4. tunes per-item thresholds on the *validation* split only,
5. evaluates once on the held-out *test* split,
6. repeats for every configured seed and reports mean +/- std.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .dataset import (
    CLASS_NAMES,
    NUM_ITEMS,
    PackedClothesDataset,
    generate_smoke_data,
    load_manifest,
)
from .detector import ClothingDetector, ColorHistogramDetector, PackedClothesCNN
from .evaluator import aggregate_seeds, missing_item_metrics, tune_thresholds
from .utils import set_seed

#: Paths in a config are resolved against the repository root.
PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_config(path: str | Path) -> dict:
    """Read a JSON experiment config."""
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def _resolve(path: str | Path) -> Path:
    """Resolve a config path against the project root when it is relative."""
    path = Path(path)
    return path if path.is_absolute() else PROJECT_ROOT / path


def _split_indices(
    n: int, *, val_frac: float, test_frac: float, seed: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Deterministic train/val/test index split (val and test are disjoint)."""
    if val_frac + test_frac >= 1.0:
        raise ValueError("val_frac + test_frac must be < 1.0")
    order = np.random.default_rng(seed).permutation(n)
    n_val = int(round(n * val_frac))
    n_test = int(round(n * test_frac))
    val = order[:n_val]
    test = order[n_val : n_val + n_test]
    train = order[n_val + n_test :]
    return train, val, test


def build_data(config: dict) -> PackedClothesDataset:
    """Materialise the dataset referenced by ``config["dataset"]``."""
    spec = config["dataset"]
    mode = spec.get("mode", "smoke")
    root = _resolve(spec["root"])
    image_size = int(spec.get("image_size", 32))

    if mode == "smoke":
        manifest_path = root / "index.csv"
        if not manifest_path.exists():
            generate_smoke_data(
                root,
                num_samples=int(spec.get("num_samples", 120)),
                image_size=image_size,
                seed=int(config.get("seed", 0)),
            )
    elif mode == "csv":
        manifest_path = _resolve(spec["manifest"])
    else:
        raise ValueError(f"unknown dataset mode: {mode!r}")

    return PackedClothesDataset(
        load_manifest(manifest_path), root=root, image_size=image_size
    )


def build_detector(
    spec: dict,
    *,
    seed: int,
    checkpoint_dir: Path | None,
    image_size: int,
) -> ClothingDetector:
    """Instantiate a detector from a config entry."""
    name = spec["name"]
    if name == "color_histogram":
        return ColorHistogramDetector(
            num_classes=NUM_ITEMS,
            bins=int(spec.get("bins", 8)),
            hsv_bins=int(spec.get("hsv_bins", 8)),
            C=float(spec.get("C", 1.0)),
        )
    if name == "packed_cnn":
        checkpoint_path = None
        if checkpoint_dir is not None and spec.get("save_checkpoint", True):
            checkpoint_path = checkpoint_dir / f"packed_cnn_s{seed}.pt"
        return PackedClothesCNN(
            num_classes=NUM_ITEMS,
            backbone=spec.get("backbone", "small_cnn"),
            image_size=image_size,
            epochs=int(spec.get("epochs", 5)),
            lr=float(spec.get("lr", 1e-3)),
            weight_decay=float(spec.get("weight_decay", 0.0)),
            batch_size=int(spec.get("batch_size", 16)),
            seed=seed,
            checkpoint_path=checkpoint_path,
            backbone_kwargs=spec.get("backbone_kwargs"),
        )
    raise ValueError(f"unknown detector: {name!r}")


def _packing_list(config: dict) -> np.ndarray:
    """The expected packing list: 1 for every item that should be present."""
    spec = config["dataset"]
    if "packing_list" in spec:
        return np.asarray(spec["packing_list"], dtype=np.int64)
    return np.ones(NUM_ITEMS, dtype=np.int64)


def run_single_seed(
    config: dict,
    model_spec: dict,
    images: np.ndarray,
    labels: np.ndarray,
    split: tuple[np.ndarray, np.ndarray, np.ndarray],
    seed: int,
    packing_list: np.ndarray,
) -> dict:
    """Train, tune and test one detector for one seed; return scalar test metrics."""
    set_seed(seed)
    train_idx, val_idx, test_idx = split

    checkpoint_dir = _resolve(config.get("output", "results/results.json")).parent / "checkpoints"
    detector = build_detector(
        model_spec,
        seed=seed,
        checkpoint_dir=checkpoint_dir,
        image_size=int(config["dataset"].get("image_size", 32)),
    )
    detector.fit(
        images[train_idx],
        labels[train_idx],
        val_images=images[val_idx],
        val_labels=labels[val_idx],
    )

    # Thresholds are tuned on the validation split only.
    eval_spec = config.get("eval", {})
    val_proba = detector.predict_proba(images[val_idx])
    thresholds = tune_thresholds(
        packing_list,
        labels[val_idx],
        val_proba,
        grid=eval_spec.get("threshold_grid"),
        metric=eval_spec.get("metric", "f1"),
    )
    detector.set_thresholds(thresholds)

    # Single final pass on the held-out test split.
    test_pred = detector.predict(images[test_idx])
    metrics = missing_item_metrics(
        packing_list, labels[test_idx], test_pred, class_names=CLASS_NAMES
    )
    return {
        "seed": seed,
        "thresholds": detector.thresholds.tolist(),
        "metrics": {
            "macro_precision": metrics["macro"]["precision"],
            "macro_recall": metrics["macro"]["recall"],
            "macro_f1": metrics["macro"]["f1"],
            "micro_precision": metrics["micro"]["precision"],
            "micro_recall": metrics["micro"]["recall"],
            "micro_f1": metrics["micro"]["f1"],
            "missing_support": metrics["support"],
        },
    }


def _log_summary(name: str, summary: dict[str, dict[str, float]]) -> None:
    mean, std = summary["mean"], summary["std"]
    print(
        f"[{name}] missing-item macro-F1 = {mean.get('macro_f1', float('nan')):.3f} "
        f"+/- {std.get('macro_f1', 0.0):.3f} | "
        f"macro-recall = {mean.get('macro_recall', float('nan')):.3f} | "
        f"macro-precision = {mean.get('macro_precision', float('nan')):.3f}"
    )


def run(config: dict) -> dict:
    """Execute a full experiment described by ``config``; persist and return it."""
    base_seed = int(config.get("seed", 0))
    set_seed(base_seed)

    dataset = build_data(config)
    images, labels = dataset.as_arrays()
    packing_list = _packing_list(config)
    spec = config["dataset"]
    seeds = [int(seed) for seed in config.get("seeds", [base_seed])]

    report: dict = {
        "config": config,
        "dataset": {
            "num_samples": len(dataset),
            "image_size": dataset.image_size,
            "items": list(CLASS_NAMES),
            "class_counts": labels.sum(axis=0).tolist(),
        },
        "results": {},
    }

    for model_spec in config["models"]:
        name = model_spec["name"]
        per_seed = []
        for seed in seeds:
            split = _split_indices(
                len(dataset),
                val_frac=float(spec.get("val_frac", 0.25)),
                test_frac=float(spec.get("test_frac", 0.25)),
                seed=seed,
            )
            per_seed.append(
                run_single_seed(config, model_spec, images, labels, split, seed, packing_list)
            )
        summary = aggregate_seeds([entry["metrics"] for entry in per_seed])
        report["results"][name] = {"seeds": per_seed, **summary}
        _log_summary(name, summary)

    output_path = _resolve(config.get("output", "results/results.json"))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    return report


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint: ``python -m travel_helper.runner --config configs/smoke.json``."""
    parser = argparse.ArgumentParser(
        description="Run a Travel Helper experiment from a JSON config."
    )
    parser.add_argument("--config", required=True, help="path to a JSON experiment config")
    args = parser.parse_args(argv)

    report = run(load_config(args.config))
    print(json.dumps({name: result["mean"] for name, result in report["results"].items()}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
