"""Extra test: the saved models on public photos they were never trained on.

    python -m travel_helper.extra_test --per-class 34 --out results/public_test.json

Photos are drawn, with a fixed seed, from the public data set's own test folder,
leaving out any photo used for training. Each shows one garment, so every other
item counts as missing. This measures single garments on plain backgrounds, not
packed bags, and is reported apart from the main test.
"""

from __future__ import annotations

import argparse
import json
import random
import zipfile
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

from .dataset import CLASS_NAMES
from .detector import ClothingDetector
from .evaluator import aggregate_seeds
from .runner import evaluate, load_config

#: Public class -> our item (None: matches no item).
PUBLIC_CLASSES = {
    "t-shirt": "t_shirt", "pants": "trousers", "shorts": "shorts", "longsleeve": "sweater",
    "outwear": "jacket", "shoes": "shoes", "dress": None, "skirt": None, "hat": None,
}


def pick_photos(archive: Path, used: set[str], per_class: dict[str, int], seed: int) -> pd.DataFrame:
    """Draw unused photos from the archive's test folder and label them."""
    with zipfile.ZipFile(archive) as zf:
        names = sorted(n for n in zf.namelist() if n.lower().endswith(".jpg") and "/test/" in n)
        rng = random.Random(seed)
        rows = []
        for cls, item in PUBLIC_CLASSES.items():
            pool = [n for n in names if n.split("/")[-2] == cls and n not in used]
            for name in rng.sample(pool, min(per_class[cls], len(pool))):
                with Image.open(BytesIO(zf.read(name))) as image:
                    pixels = ImageOps.exif_transpose(image).convert("RGB")
                rows.append({"source_file": name, "image": pixels,
                             **{c: int(c == item) for c in CLASS_NAMES}, "kit_id": cls})
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/real.json")
    parser.add_argument("--archive", default="data/external/clothing-small.zip")
    parser.add_argument("--used", default="data/external/subset/index.csv")
    parser.add_argument("--checkpoints", default="results/checkpoints")
    parser.add_argument("--total", type=int, default=200)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--out", default="results/public_test.json")
    args = parser.parse_args(argv)

    config = load_config(args.config)
    used = set(pd.read_csv(args.used)["source_file"])
    matching = [c for c, item in PUBLIC_CLASSES.items() if item]
    per_class = {c: 0 for c in PUBLIC_CLASSES}
    share = {c: (30 if c in matching else 6) for c in PUBLIC_CLASSES}  # 6 x 30 + 3 x 6 = 198
    per_class.update(share)
    per_class["t-shirt"] += args.total - sum(share.values())
    frame = pick_photos(Path(args.archive), used, per_class, args.seed)
    assert not set(frame["source_file"]) & used, "a training photo slipped into the test"

    packing = np.asarray(config["dataset"].get("packing_list", [1] * len(CLASS_NAMES)))
    labels = frame[list(CLASS_NAMES)].to_numpy()
    report = {"photos": len(frame), "classes": frame["kit_id"].value_counts().to_dict(), "results": {}}
    for spec in config["models"]:
        label = spec.get("label", spec["name"])
        per_seed = []
        for seed in config["seeds"]:
            detector = ClothingDetector.load(Path(args.checkpoints) / f"{label}_s{seed}.pt", device="cpu")
            size = detector.image_size
            pixels = np.stack([np.asarray(im.resize((size, size), Image.BILINEAR)) for im in frame["image"]])
            result = evaluate(packing, labels, detector.predict(pixels), frame[["kit_id"]].rename(columns={}))
            per_seed.append({"seed": seed, **result})
        report["results"][label] = {"seeds": per_seed, **aggregate_seeds([s["metrics"] for s in per_seed])}
        mean, std = report["results"][label]["mean"], report["results"][label]["std"]
        print(f"[public test] {label}: micro recall {mean['micro_recall']:.3f} +/- {std['micro_recall']:.3f} | "
              f"micro false missing {mean['micro_false_missing_rate']:.3f} | "
              f"micro balanced accuracy {mean['micro_balanced_accuracy']:.3f} +/- {std['micro_balanced_accuracy']:.3f}")
    Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
