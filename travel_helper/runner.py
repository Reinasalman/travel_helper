"""Config-driven experiment runner.

All experiment logic lives here, never in the CLI entrypoint. A run

1. builds the dataset and one fixed train/val/test split,
2. trains every configured detector for every seed,
3. tunes its thresholds on the *validation* split and saves it,
4. only when asked for, evaluates all saved detectors once on the *test* split.

By default a config with ``"run_test": false`` stops after step 3, so settings
can be compared as often as needed without looking at the test photos. The final
evaluation is a separate, explicit command::

    python -m travel_helper.runner --config configs/real.json          # validation
    python -m travel_helper.runner --config configs/real.json --final  # test, once
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .dataset import (
    CLASS_NAMES,
    NUM_ITEMS,
    PackedClothesDataset,
    generate_smoke_data,
    load_manifest,
)
from .detector import (
    ClothingDetector,
    ColorHistogramDetector,
    FrozenFeatureDetector,
    PackedClothesCNN,
)
from .evaluator import aggregate_seeds, missing_item_metrics, tune_thresholds
from .splits import Split, make_split, select_training_rows
from .utils import set_seed

#: Paths in a config are resolved against the repository root.
PROJECT_ROOT = Path(__file__).resolve().parents[1]

#: Detector constructors by config name; extra config keys become arguments.
_DETECTORS = {
    "color_histogram": ColorHistogramDetector,
    "frozen_features": FrozenFeatureDetector,
    "packed_cnn": PackedClothesCNN,
}
#: Config keys that are about the experiment and not about the detector.
_EXPERIMENT_KEYS = {"name", "label", "train_subset", "save_checkpoint"}
_SCORES = ("precision", "recall", "f1", "false_missing_rate", "balanced_accuracy")


def load_config(path: str | Path) -> dict:
    """Read a JSON experiment config."""
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def _resolve(path: str | Path) -> Path:
    """Resolve a config path against the project root when it is relative."""
    path = Path(path)
    return path if path.is_absolute() else PROJECT_ROOT / path


def build_data(config: dict) -> PackedClothesDataset:
    """Materialise the dataset referenced by ``config["dataset"]``.

    A shot list names photos before they are taken, so rows without a photo are
    skipped.
    """
    spec = config["dataset"]
    mode = spec.get("mode", "smoke")
    root = _resolve(spec["root"])
    image_size = int(spec.get("image_size", 32))

    if mode == "smoke":
        manifest_path = generate_smoke_data(
            root,
            num_samples=int(spec.get("num_samples", 120)),
            image_size=image_size,
            seed=int(config.get("seed", 0)),
        )
        frame = load_manifest(manifest_path)
    elif mode == "csv":
        frame = load_manifest(_resolve(spec["manifest"]))
        # Extra photos (for example a public data set) only ever join the training split.
        for extra in spec.get("extra_train", []):
            more = load_manifest(_resolve(extra["manifest"]))
            more["image_path"] = [str(_resolve(extra["root"]) / p) for p in more["image_path"]]
            more["split"] = "train"
            frame = pd.concat([frame, more], ignore_index=True)
        taken = np.array([(root / path).exists() for path in frame["image_path"]], dtype=bool)
        if not taken.any():
            raise FileNotFoundError(f"none of the {len(frame)} listed photos are in {root}")
        frame = frame[taken].reset_index(drop=True)
    else:
        raise ValueError(f"unknown dataset mode: {mode!r}")
    return PackedClothesDataset(frame, root=root, image_size=image_size)


def _claim_test_set(config: dict) -> None:
    """Allow one final evaluation per photo set, whatever the config is called."""
    spec = config["dataset"]
    if spec.get("mode") != "csv":
        return
    manifest, root = _resolve(spec["manifest"]), _resolve(spec["root"])
    marker = manifest.with_name(f"{manifest.stem}.test_used.txt")
    if marker.exists():
        raise FileExistsError(f"{marker} exists: the test set has already been used")
    frame = load_manifest(manifest)
    if "split" in frame.columns:
        listed = frame.loc[frame["split"] == "test", "image_path"]
        absent = [path for path in listed if not (root / path).exists()]
        if absent:
            raise ValueError(
                f"{len(absent)} test photos are missing, such as {absent[0]}: take them, or "
                "delete their rows from the manifest and say so in the data sheet"
            )
    marker.write_text("The test photos were used for the final evaluation.\n", encoding="utf-8")


def build_detector(spec: dict, *, seed: int, image_size: int) -> ClothingDetector:
    """Instantiate a detector from a config entry."""
    name = spec["name"]
    if name not in _DETECTORS:
        raise ValueError(f"unknown detector: {name!r}")
    arguments = {key: value for key, value in spec.items() if key not in _EXPERIMENT_KEYS}
    return _DETECTORS[name](
        num_classes=NUM_ITEMS, image_size=image_size, seed=seed, **arguments
    )


def _packing_list(config: dict) -> np.ndarray:
    """The expected packing list: 1 for every item that should be present."""
    return np.asarray(config["dataset"].get("packing_list", [1] * NUM_ITEMS), dtype=np.int64)


def _load_rows(dataset: PackedClothesDataset, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Read only the requested photos, so unused test photos stay unopened."""
    images, labels = zip(*(dataset[int(row)] for row in rows))
    pixels = np.stack([np.rint(image.numpy() * 255) for image in images]).astype(np.uint8)
    return pixels.transpose(0, 2, 3, 1), np.stack([label.numpy() for label in labels]).astype(int)


def _flat_metrics(metrics: dict) -> dict[str, float]:
    flat = {f"macro_{name}": metrics["macro"][name] for name in _SCORES}
    flat.update({f"micro_{name}": metrics["micro"][name] for name in _SCORES})
    return flat


def evaluate(
    packing_list: np.ndarray, labels: np.ndarray, predictions: np.ndarray, frame: pd.DataFrame
) -> dict:
    """Overall, per-item, per-kit and per-arrangement scores of one prediction."""
    metrics = missing_item_metrics(packing_list, labels, predictions, class_names=CLASS_NAMES)
    result = {"metrics": _flat_metrics(metrics), "per_item": metrics["per_class"], "groups": {}}
    on_list = np.asarray(packing_list, dtype=bool)
    wrong = (labels != predictions) & on_list
    result["metrics"]["photos_all_correct"] = float(np.mean(~wrong.any(axis=1)))
    result["metrics"]["photos_with_false_alarm"] = float(
        np.mean((wrong & (labels == 1)).any(axis=1))
    )
    for column in ("kit_id", "arrangement"):
        if column not in frame.columns:
            continue
        values = frame[column].to_numpy()
        result["groups"][column] = {}
        for value in sorted(set(values)):
            rows = values == value
            scores = missing_item_metrics(
                packing_list, labels[rows], predictions[rows], class_names=CLASS_NAMES
            )
            result["groups"][column][str(value)] = {
                "photos": int(rows.sum()),
                **scores["micro"],
                "per_item": scores["per_class"],
            }
    return result


def _train_one(
    config: dict, spec: dict, seed: int, train: tuple, val: tuple, packing_list: np.ndarray
) -> ClothingDetector:
    """Train one detector and tune its thresholds on validation."""
    set_seed(seed)
    detector = build_detector(
        spec, seed=seed, image_size=int(config["dataset"].get("image_size", 32))
    )
    detector.fit(*train, val_images=val[0], val_labels=val[1])
    rule = config.get("eval", {})
    detector.set_thresholds(
        tune_thresholds(
            packing_list,
            val[1],
            detector.predict_proba(val[0]),
            grid=rule.get("threshold_grid"),
            metric=rule.get("metric", "balanced_accuracy"),
            shared=bool(rule.get("shared_threshold", False)),
        )
    )
    return detector


def _wrong_predictions(
    detector: ClothingDetector, images: np.ndarray, labels: np.ndarray, frame: pd.DataFrame
) -> pd.DataFrame:
    """Every wrong item, the most confident mistakes first."""
    probabilities = detector.predict_proba(images)
    thresholds = detector.thresholds
    rows = []
    for photo, item in np.argwhere((probabilities >= thresholds) != labels):
        score, threshold = float(probabilities[photo, item]), float(thresholds[item])
        rows.append(
            {
                "photo": frame["image_path"].iloc[photo],
                "item": CLASS_NAMES[item],
                "true": "present" if labels[photo, item] else "missing",
                "predicted": "present" if score >= threshold else "missing",
                "score": round(score, 3),
                "threshold": round(threshold, 3),
                "gap": round(abs(score - threshold), 3),
                "likely_cause": "",
            }
        )
    columns = ["photo", "item", "true", "predicted", "score", "threshold", "gap", "likely_cause"]
    return pd.DataFrame(rows, columns=columns).sort_values("gap", ascending=False, kind="stable")


def _log_summary(label: str, part: str, summary: dict) -> None:
    mean, std = summary["mean"], summary["std"]
    print(
        f"[{part}] {label}: "
        + " | ".join(
            f"{name.replace('_', ' ')} {mean[f'macro_{name}']:.3f} +/- {std[f'macro_{name}']:.3f}"
            for name in ("recall", "false_missing_rate", "balanced_accuracy", "f1")
        )
        + f" | photos all correct {mean['photos_all_correct']:.3f}"
        + f" | photos with a false alarm {mean['photos_with_false_alarm']:.3f}"
    )


def _evaluate_part(
    part: str,
    detectors: dict[str, list[tuple[int, ClothingDetector]]],
    data: tuple[np.ndarray, np.ndarray],
    frame: pd.DataFrame,
    packing_list: np.ndarray,
) -> dict:
    """Score every trained detector on one part of the split."""
    images, labels = data
    results = {}
    for label, trained in detectors.items():
        per_seed = [
            {"seed": seed, **evaluate(packing_list, labels, detector.predict(images), frame)}
            for seed, detector in trained
        ]
        summary = aggregate_seeds([entry["metrics"] for entry in per_seed])
        results[label] = {"seeds": per_seed, **summary}
        _log_summary(label, part, summary)
    everything_missing = evaluate(packing_list, labels, np.zeros_like(labels), frame)
    return {
        "photos": len(labels),
        "always_missing": everything_missing["metrics"],
        "results": results,
    }


def run(config: dict, *, final: bool | None = None) -> dict:
    """Execute the experiment described by ``config``; persist and return it.

    ``final`` overrides ``config["run_test"]`` (default ``True``). A final run of
    a validation-first config writes ``<output>_final.json`` and refuses to run
    twice, because the test photos may only be used once.
    """
    validation_first = not config.get("run_test", True)
    run_test = (not validation_first) if final is None else final
    output = _resolve(config.get("output", "results/results.json"))
    if validation_first and run_test:
        output = output.with_name(f"{output.stem}_final.json")
        if output.exists():
            raise FileExistsError(f"{output} exists: the test set has already been used")

    base_seed = int(config.get("seed", 0))
    seeds = [int(seed) for seed in config.get("seeds", [base_seed])]
    dataset = build_data(config)
    frame, packing_list = dataset.frame, _packing_list(config)
    split: Split = make_split(frame, config["dataset"], base_seed)
    if not len(split.train) or not len(split.val) or (run_test and not len(split.test)):
        raise ValueError("photos are missing from a part of the split that this run needs")
    val = _load_rows(dataset, split.val)

    detectors: dict[str, list[tuple[int, ClothingDetector]]] = {}
    training: dict[str, list[dict]] = {}
    for spec in config["models"]:
        label = spec.get("label", spec["name"])
        if label in detectors:
            raise ValueError(f"two models are labelled {label!r}")
        detectors[label], training[label] = [], []
        for seed in seeds:
            rows = select_training_rows(frame, split.train, spec.get("train_subset"), seed)
            detector = _train_one(
                config, spec, seed, _load_rows(dataset, rows), val, packing_list
            )
            if spec.get("save_checkpoint", True):
                detector.save(output.parent / "checkpoints" / f"{label}_s{seed}.pt")
            detectors[label].append((seed, detector))
            training[label].append(
                {
                    "seed": seed,
                    "photos": len(rows),
                    "thresholds": detector.thresholds.tolist(),
                    "history": detector.history,
                }
            )

    report: dict = {
        "config": config,
        "dataset": {
            "num_samples": len(dataset),
            "image_size": dataset.image_size,
            "items": list(CLASS_NAMES),
            "class_counts": dataset.labels.sum(axis=0).tolist(),
            "split_sizes": {name: len(rows) for name, rows in split._asdict().items()},
        },
        "training": training,
        "validation": _evaluate_part(
            "val", detectors, val, frame.iloc[split.val], packing_list
        ),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    if run_test:
        if validation_first:
            _claim_test_set(config)
        test, test_frame = _load_rows(dataset, split.test), frame.iloc[split.test]
        report["test"] = _evaluate_part("test", detectors, test, test_frame, packing_list)
        for label, trained in detectors.items():
            _wrong_predictions(trained[0][1], *test, test_frame).to_csv(
                output.with_name(f"{output.stem}_errors_{label}.csv"), index=False
            )

    with open(output, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    print(f"wrote {output}")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run a Travel Helper experiment from a JSON config."
    )
    parser.add_argument("--config", required=True, help="path to a JSON experiment config")
    parser.add_argument(
        "--final", action="store_true", default=None, help="also evaluate on the test split, once"
    )
    args = parser.parse_args(argv)
    run(load_config(args.config), final=args.final)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
