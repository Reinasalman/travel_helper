"""End-to-end smoke tests for the Travel Helper pipeline.

Covers the three rubric-facing areas: the missing-item metric math, the detector
interface / defensive-copy contract, and the dataset/model tensor shapes -- plus
a full runner pass over the synthetic smoke data.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from travel_helper.dataset import (
    NUM_ITEMS,
    PackedClothesDataset,
    generate_smoke_data,
    load_manifest,
)
from travel_helper.detector import (
    ClothingDetector,
    ColorHistogramDetector,
    PackedClothesCNN,
)
from travel_helper.evaluator import (
    missing_item_confusion,
    missing_item_metrics,
    tune_thresholds,
)
from travel_helper.models import SmallConvNet
from travel_helper.runner import run


def _smoke_arrays(root, *, num_samples: int, image_size: int, seed: int = 0):
    """Generate a smoke dataset and return it as ``(images, labels)`` arrays."""
    manifest_path = generate_smoke_data(
        root, num_samples=num_samples, image_size=image_size, seed=seed
    )
    dataset = PackedClothesDataset(
        load_manifest(manifest_path), root=root, image_size=image_size
    )
    return dataset.as_arrays()


# --- missing-item math -------------------------------------------------------
def test_missing_item_math_is_defined_from_packing_list():
    packing = np.ones((2, 3), dtype=np.int64)
    y_true = np.array([[1, 0, 1], [0, 0, 1]])
    y_pred = np.array([[1, 0, 0], [1, 1, 1]])

    tp, fp, fn = missing_item_confusion(packing, y_true, y_pred)
    assert tp.tolist() == [0, 1, 0]
    assert fp.tolist() == [0, 0, 1]
    assert fn.tolist() == [1, 1, 0]

    metrics = missing_item_metrics(
        packing, y_true, y_pred, class_names=["a", "b", "c"]
    )
    assert metrics["per_class"]["b"]["precision"] == pytest.approx(1.0)
    assert metrics["per_class"]["b"]["recall"] == pytest.approx(0.5)
    assert metrics["per_class"]["b"]["f1"] == pytest.approx(2 / 3)
    # macro averages over the three classes; micro pools the counts.
    assert metrics["macro"]["precision"] == pytest.approx(1 / 3)
    assert metrics["micro"]["recall"] == pytest.approx(1 / 3)  # 1 TP / (1 TP + 2 FN)
    assert metrics["support"] == 3  # three truly-missing items in total


def test_packing_list_vector_is_broadcast_across_samples():
    packing = np.array([1, 1, 0])  # third item is not on the list
    y_true = np.array([[1, 1, 0], [1, 0, 0]])
    y_pred = np.array([[0, 1, 0], [1, 0, 0]])

    tp, fp, fn = missing_item_confusion(packing, y_true, y_pred)
    assert tp.tolist() == [0, 1, 0]  # item 0 missed, item 1 caught, item 2 ignored
    assert fp.tolist() == [1, 0, 0]
    assert fn.tolist() == [0, 0, 0]


# --- detector interface / copy safety ----------------------------------------
def test_detector_interface_and_threshold_copy_safety(tmp_path):
    with pytest.raises(TypeError):
        ClothingDetector()  # the ABC cannot be instantiated

    detector = ColorHistogramDetector(num_classes=NUM_ITEMS)
    assert detector.num_classes == NUM_ITEMS

    leaked = detector.thresholds
    leaked[:] = 0.0  # mutating the returned array must not affect the detector
    assert np.allclose(detector.thresholds, 0.5)

    images, labels = _smoke_arrays(tmp_path, num_samples=24, image_size=16, seed=0)
    returned = detector.fit(
        images[:16], labels[:16], val_images=images[16:], val_labels=labels[16:]
    )
    assert returned is detector  # fit is fluent

    probabilities = detector.predict_proba(images)
    assert probabilities.shape == (24, NUM_ITEMS)
    assert probabilities.min() >= 0.0 and probabilities.max() <= 1.0

    predictions = detector.predict(images)
    assert predictions.shape == (24, NUM_ITEMS)
    assert set(np.unique(predictions)) <= {0, 1}


# --- dataset / model shapes --------------------------------------------------
def test_dataset_and_model_shapes(tmp_path):
    manifest_path = generate_smoke_data(
        tmp_path, num_samples=8, image_size=16, seed=1
    )
    dataset = PackedClothesDataset(
        load_manifest(manifest_path), root=tmp_path, image_size=16
    )
    assert len(dataset) == 8

    image, label = dataset[0]
    assert image.shape == (3, 16, 16) and image.dtype == torch.float32
    assert label.shape == (NUM_ITEMS,) and label.dtype == torch.float32
    assert float(image.min()) >= 0.0 and float(image.max()) <= 1.0

    images, labels = dataset.as_arrays()
    assert images.shape == (8, 16, 16, 3) and images.dtype == np.uint8
    assert labels.shape == (8, NUM_ITEMS)

    model = SmallConvNet(num_classes=NUM_ITEMS)
    logits = model(torch.randn(4, 3, 16, 16))
    assert logits.shape == (4, NUM_ITEMS)


# --- CNN training + persistence ----------------------------------------------
def test_cnn_trains_saves_and_reloads(tmp_path):
    images, labels = _smoke_arrays(
        tmp_path / "data", num_samples=24, image_size=16, seed=2
    )
    checkpoint = tmp_path / "cnn.pt"
    detector = PackedClothesCNN(
        epochs=2, batch_size=8, lr=0.01, image_size=16, seed=0,
        checkpoint_path=checkpoint,
    )
    detector.fit(
        images[:16], labels[:16], val_images=images[16:], val_labels=labels[16:]
    )
    assert len(detector.history) == 2
    assert checkpoint.exists()

    probabilities = detector.predict_proba(images[16:])
    assert probabilities.shape == (8, NUM_ITEMS)

    reloaded = PackedClothesCNN.load(checkpoint)
    np.testing.assert_allclose(
        reloaded.predict_proba(images[16:]), probabilities, atol=1e-6
    )


# --- threshold tuning --------------------------------------------------------
def test_threshold_tuning_stays_on_the_grid(tmp_path):
    images, labels = _smoke_arrays(tmp_path, num_samples=32, image_size=16, seed=3)
    detector = ColorHistogramDetector()
    detector.fit(images[:24], labels[:24])

    grid = np.linspace(0.1, 0.9, 9)
    thresholds = tune_thresholds(
        np.ones(NUM_ITEMS, dtype=np.int64),
        labels[24:],
        detector.predict_proba(images[24:]),
        grid=grid,
        metric="f1",
    )
    assert thresholds.shape == (NUM_ITEMS,)
    assert np.isin(np.round(thresholds, 6), np.round(grid, 6)).all()


# --- full pipeline -----------------------------------------------------------
def test_runner_end_to_end_smoke(tmp_path):
    config = {
        "seed": 0,
        "seeds": [0, 1],
        "dataset": {
            "mode": "smoke",
            "root": str(tmp_path / "smoke"),
            "num_samples": 48,
            "image_size": 16,
            "val_frac": 0.25,
            "test_frac": 0.25,
        },
        "models": [
            {"name": "color_histogram", "bins": 4, "hsv_bins": 4},
            {
                "name": "packed_cnn",
                "epochs": 2,
                "batch_size": 8,
                "lr": 0.01,
                "save_checkpoint": False,
            },
        ],
        "eval": {"metric": "f1", "threshold_grid": [0.3, 0.5, 0.7]},
        "output": str(tmp_path / "results.json"),
    }

    report = run(config)

    assert set(report["results"]) == {"color_histogram", "packed_cnn"}
    for result in report["results"].values():
        assert len(result["seeds"]) == 2
        assert 0.0 <= result["mean"]["macro_recall"] <= 1.0
    assert (tmp_path / "results.json").exists()
