"""Tests for the parts that real photos rely on.

No test downloads the pretrained weights: the ResNet is built untrained here.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from travel_helper.dataset import CLASS_NAMES, NUM_ITEMS, generate_smoke_data, load_manifest
from travel_helper.detector import (
    ClothingDetector,
    ColorHistogramDetector,
    FrozenFeatureDetector,
    PackedClothesCNN,
)
from travel_helper.evaluator import missing_item_metrics, tune_thresholds
from travel_helper.models import PretrainedResNet
from travel_helper.runner import build_data, run
from travel_helper.shotlist import (
    import_photos,
    make_shot_list,
    write_contact_sheet,
    write_shot_sheet,
)
from travel_helper.splits import make_split, select_training_rows

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from demo.app import main as demo_main, missing_items, parse_items  # noqa: E402


def _images(n: int, size: int = 32, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, 256, (n, size, size, 3), dtype=np.uint8)


def _labels(n: int, seed: int = 1) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, 2, (n, NUM_ITEMS))


def _smoke_config(tmp_path, **extra) -> dict:
    return {
        "seed": 0,
        "seeds": [0, 1],
        "dataset": {
            "mode": "smoke",
            "root": str(tmp_path / "smoke"),
            "num_samples": 48,
            "image_size": 16,
            "split": {"val_kits": 2, "test_kits": 2},
        },
        "models": [
            {"name": "color_histogram"},
            {"name": "packed_cnn", "label": "cnn", "epochs": 2, "lr": 0.01},
        ],
        "output": str(tmp_path / "out" / "results.json"),
        **extra,
    }


# --- split -------------------------------------------------------------------
def test_no_kit_is_shared_between_splits():
    frame = make_shot_list(known_kits=6, unseen_kits=2, photos_per_kit=30)
    split = make_split(frame, {}, seed=0)
    kits = [set(frame["kit_id"].iloc[rows]) for rows in split]
    assert [len(part) for part in kits] == [4, 2, 2]
    assert not (kits[0] & kits[1] or kits[0] & kits[2] or kits[1] & kits[2])
    assert set(frame.loc[frame["owner"] == "unseen", "split"]) == {"test"}

    frame.loc[0, "split"] = "test" if frame.loc[0, "split"] != "test" else "train"
    with pytest.raises(ValueError, match="is in both"):
        make_split(frame, {}, seed=0)


def test_split_does_not_depend_on_the_training_seed(tmp_path):
    report = run(_smoke_config(tmp_path))
    first, second = report["test"]["results"]["color_histogram"]["seeds"]
    assert first["metrics"] == second["metrics"]  # same photos, deterministic model


def test_ablation_arms_have_equal_size_per_kit():
    frame = make_shot_list()
    train = make_split(frame, {}, seed=0).train
    flat = select_training_rows(frame, train, "flat", seed=0)
    mixed = select_training_rows(frame, train, "mixed_same_size", seed=0)
    assert set(frame["arrangement"].iloc[flat]) == {"flat"}
    assert set(frame["arrangement"].iloc[mixed]) == {"flat", "overlap"}
    assert len(set(mixed)) == len(mixed)
    per_kit = [frame["kit_id"].iloc[rows].value_counts().to_dict() for rows in (flat, mixed)]
    assert per_kit[0] == per_kit[1]
    assert set(mixed) <= set(train)


# --- metrics and thresholds --------------------------------------------------
def test_calling_everything_missing_is_not_a_good_score():
    truth = _labels(40)
    macro = missing_item_metrics(np.ones(NUM_ITEMS), truth, np.zeros_like(truth))["macro"]
    assert macro["recall"] == 1.0
    assert macro["false_missing_rate"] == 1.0
    assert macro["balanced_accuracy"] == 0.5


def test_tuning_takes_the_middle_of_tied_thresholds():
    truth = np.tile([[1], [0]], (4, NUM_ITEMS))
    scores = np.where(truth == 1, 0.8, 0.2)
    grid = np.linspace(0.1, 0.9, 9)
    packing = np.ones(NUM_ITEMS)
    assert np.allclose(tune_thresholds(packing, truth, scores, grid=grid), 0.5)

    noisy = scores.astype(float)
    noisy[:, 0] = np.where(truth[:, 0] == 1, 0.35, 0.2)
    assert np.unique(tune_thresholds(packing, truth, noisy, grid=grid)).size == 2
    assert np.unique(tune_thresholds(packing, truth, noisy, grid=grid, shared=True)).size == 1


# --- detectors ---------------------------------------------------------------
@pytest.mark.parametrize(
    "detector",
    [
        ColorHistogramDetector(image_size=32),
        FrozenFeatureDetector(image_size=32, pretrained=False, device="cpu"),
        PackedClothesCNN(
            backbone="resnet18",
            backbone_kwargs={"pretrained": False},
            phases=[{"name": "head", "epochs": 1, "lr": 1e-3},
                    {"name": "last_block", "epochs": 1, "lr": 1e-4}],
            augment=True,
            image_size=32,
            device="cpu",
        ),
    ],
    ids=lambda detector: detector.KIND,
)
def test_reloaded_detector_is_identical(detector, tmp_path):
    images, labels = _images(12), _labels(12)
    detector.fit(images[:8], labels[:8], val_images=images[8:], val_labels=labels[8:])
    detector.set_thresholds(np.linspace(0.2, 0.9, NUM_ITEMS))
    loaded = ClothingDetector.load(detector.save(tmp_path / "model.pt"), device="cpu")
    assert type(loaded) is type(detector)
    np.testing.assert_array_equal(loaded.thresholds, detector.thresholds)
    np.testing.assert_allclose(
        loaded.predict_proba(images), detector.predict_proba(images), atol=1e-6
    )
    np.testing.assert_array_equal(loaded.predict(images), detector.predict(images))
    assert loaded.history == detector.history


def test_baseline_chooses_c_on_validation(tmp_path):
    images, labels = _images(24), _labels(24)
    options = dict(image_size=32, pretrained=False, device="cpu")
    detector = FrozenFeatureDetector(C=[1e-6, 1.0], **options)
    with pytest.raises(ValueError, match="validation"):
        detector.fit(images, labels)
    detector.fit(images, labels, val_images=images, val_labels=labels)
    expected = FrozenFeatureDetector(C=1.0, **options)
    expected._net.load_state_dict(detector._net.state_dict())
    np.testing.assert_allclose(
        detector.predict_proba(images), expected.fit(images, labels).predict_proba(images)
    )


def test_checkpoints_of_a_run_hold_the_tuned_thresholds(tmp_path):
    report = run(_smoke_config(tmp_path))
    for label, runs in report["training"].items():
        for entry in runs:
            path = tmp_path / "out" / "checkpoints" / f"{label}_s{entry['seed']}.pt"
            loaded = ClothingDetector.load(path)
            np.testing.assert_allclose(loaded.thresholds, entry["thresholds"])


def test_resnet_phases_train_only_their_layers():
    net = PretrainedResNet(pretrained=False)
    head = {name for name, p in net.named_parameters() if p.requires_grad}
    assert head and all(name.startswith("head") for name in head)
    net.set_phase("last_block")
    both = {name for name, p in net.named_parameters() if p.requires_grad}
    assert any(name.startswith("backbone.layer4") for name in both)
    assert all(name.startswith(("head", "backbone.layer4")) for name in both)

    before = net.backbone.bn1.running_mean.clone()
    net.train()(torch.rand(4, 3, 32, 32))
    assert torch.equal(before, net.backbone.bn1.running_mean)


# --- runner ------------------------------------------------------------------
def test_test_photos_are_used_only_on_request_and_once(tmp_path):
    config = _smoke_config(tmp_path, run_test=False)
    assert "test" not in run(config)
    assert "test" not in run(config)  # validation can be repeated
    final = run(config, final=True)
    assert set(final["test"]["results"]) == {"color_histogram", "cnn"}
    assert (tmp_path / "out" / "results_final_errors_cnn.csv").exists()
    with pytest.raises(FileExistsError):
        run(config, final=True)


def test_test_photos_are_locked_for_every_config(tmp_path):
    root = tmp_path / "photos"
    root.mkdir()
    frame = make_shot_list(photos_per_kit=6)
    frame.to_csv(root / "index.csv", index=False)
    for number, name in enumerate(frame["image_path"]):
        Image.fromarray(_images(1, 16, number)[0]).save(root / name)
    config = _smoke_config(tmp_path, run_test=False)
    config["models"] = config["models"][:1]
    config["dataset"] = {
        "mode": "csv", "root": str(root), "manifest": str(root / "index.csv"), "image_size": 16,
    }
    absent = root / frame.loc[frame["split"] == "test", "image_path"].iloc[0]
    content = absent.read_bytes()
    absent.unlink()
    with pytest.raises(ValueError, match="1 test photos are missing"):
        run(config, final=True)
    absent.write_bytes(content)
    run(config, final=True)
    renamed = {**config, "output": str(tmp_path / "out" / "other.json")}
    with pytest.raises(FileExistsError, match="already been used"):
        run(renamed, final=True)


def test_photos_not_taken_yet_are_skipped(tmp_path):
    manifest = generate_smoke_data(tmp_path, num_samples=16, image_size=16)
    (tmp_path / "images" / "0003.png").unlink()
    spec = {"mode": "csv", "root": str(tmp_path), "manifest": str(manifest), "image_size": 16}
    assert len(build_data({"dataset": spec})) == 15


# --- shot list ---------------------------------------------------------------
def test_shot_list_is_balanced_and_never_empty(tmp_path):
    frame = make_shot_list(photos_per_kit=30)
    assert len(frame) == 240 and frame["image_path"].is_unique
    assert frame[list(CLASS_NAMES)].sum(axis=1).min() >= 1
    kit = frame[frame["kit_id"] == "kit1"]
    assert set(kit.groupby(["background", "light"]).size()) == {5}
    assert (kit["arrangement"] == "flat").sum() == 10
    assert kit["light"].tolist() == ["daylight"] * 15 + ["lamp"] * 15
    write_shot_sheet(frame, tmp_path / "sheet.html")
    assert (tmp_path / "sheet.html").read_text(encoding="utf-8").count("checkbox") == 240


def test_import_orders_by_time_and_removes_metadata(tmp_path):
    manifest = tmp_path / "index.csv"
    make_shot_list(photos_per_kit=3).to_csv(manifest, index=False)
    phone = tmp_path / "phone"
    phone.mkdir()
    for name, minute, colour in (("a.jpg", 2, (0, 0, 255)), ("b.jpg", 1, (255, 0, 0))):
        exif = Image.Exif()
        exif[0x0112] = 6  # stored sideways
        exif.get_ifd(0x8769)[0x9003] = f"2026:12:21 10:0{minute}:00"
        exif.get_ifd(0x8825)[1] = "N"
        Image.new("RGB", (1600, 1200), colour).save(phone / name, exif=exif)

    with pytest.raises(ValueError, match="2 photos for 3 places"):
        import_photos(manifest, "kit1", phone)  # a skipped shot would shift the labels
    copied = import_photos(manifest, "kit1", phone, partial=True)
    assert [path.name for path in copied] == ["kit1_001.jpg", "kit1_002.jpg"]
    with Image.open(copied[0]) as first:
        assert first.size == (768, 1024)  # upright and smaller
        assert first.getpixel((0, 0))[0] > 200  # b.jpg was taken first
        assert len(first.getexif()) == 0
    with pytest.raises(FileExistsError):
        import_photos(manifest, "kit1", phone, partial=True)
    sheet = write_contact_sheet(manifest, "kit1").read_text(encoding="utf-8")
    assert sheet.count("<img") == 2
    assert len(load_manifest(manifest)) == 24


# --- demo --------------------------------------------------------------------
def test_missing_list_is_trip_list_minus_detected():
    present = np.array([name in {"t_shirt", "shoes"} for name in CLASS_NAMES])
    trip = parse_items("shoes, socks ,t_shirt,jacket")
    assert missing_items(trip, present) == ["jacket", "socks"]
    with pytest.raises(ValueError):
        parse_items("hat")


def test_demo_runs_on_a_saved_detector(tmp_path, capsys):
    run(_smoke_config(tmp_path))
    checkpoint = tmp_path / "out" / "checkpoints" / "cnn_s0.pt"
    picture = tmp_path / "answer.png"
    assert demo_main(["--checkpoint", str(checkpoint), "--save", str(picture)]) == 0
    assert "Missing:" in capsys.readouterr().out
    assert picture.exists()


def test_web_demo_answers_a_photo(tmp_path):
    import io as _io
    import threading
    import urllib.request

    from demo.web import make_handler
    from http.server import ThreadingHTTPServer

    run(_smoke_config(tmp_path))
    detector = ClothingDetector.load(tmp_path / "out" / "checkpoints" / "cnn_s0.pt")
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(detector, "cnn_s0.pt"))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        assert b"Travel Helper" in urllib.request.urlopen(base + "/").read()
        photo = _io.BytesIO()
        Image.fromarray(_images(1, 64)[0]).save(photo, format="JPEG")
        request = urllib.request.Request(
            base + "/predict?items=socks,shoes", data=photo.getvalue(), method="POST"
        )
        answer = json.loads(urllib.request.urlopen(request).read())
        assert len(answer["items"]) == NUM_ITEMS
        assert set(answer["missing"]) <= {"socks", "shoes"}
        assert sum(entry["on_list"] for entry in answer["items"]) == 2
        bad = urllib.request.Request(base + "/predict", data=b"not a photo", method="POST")
        with pytest.raises(urllib.error.HTTPError) as error:
            urllib.request.urlopen(bad)
        assert error.value.code == 400
    finally:
        server.shutdown()
