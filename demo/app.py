"""Demo: load a trained checkpoint and print which packing-list items are missing.

Usage
-----
Inspect a real photo::

    python demo/app.py --checkpoint results/checkpoints/cnn_s0.pt --image photo.jpg

Fall back to a synthetic photo (no image argument)::

    python demo/app.py --checkpoint results/checkpoints/packed_cnn_s0.pt

The packing list defaults to all eight items; override it with, e.g.::

    python demo/app.py --checkpoint ... --items t_shirt,trousers,socks,shoes
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

# Allow running as a plain script (`python demo/app.py`) without installing the
# package: make the repository root importable.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from travel_helper.dataset import CLASS_NAMES, load_image, make_smoke_sample
from travel_helper.detector import ClothingDetector


def parse_items(text: str | None) -> list[str]:
    """Read a comma-separated packing list; every item when omitted."""
    if text is None:
        return list(CLASS_NAMES)
    requested = {token.strip() for token in text.split(",") if token.strip()}
    unknown = requested - set(CLASS_NAMES)
    if unknown:
        raise ValueError(f"unknown items {sorted(unknown)}; valid: {list(CLASS_NAMES)}")
    return [name for name in CLASS_NAMES if name in requested]


def missing_items(packing_list: list[str], present: np.ndarray) -> list[str]:
    """Items on the list that were not detected."""
    detected = {name for name, flag in zip(CLASS_NAMES, present) if flag}
    return [name for name in packing_list if name not in detected]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Predict missing packing-list items.")
    parser.add_argument("--checkpoint", required=True, help="path to a saved detector")
    parser.add_argument("--image", help="photo to inspect; a synthetic one is used if omitted")
    parser.add_argument("--items", help="comma-separated packing list (default: all items)")
    parser.add_argument("--device", default=None, help="'cpu' or 'cuda' (default: auto)")
    args = parser.parse_args(argv)

    packing_list = parse_items(args.items)
    detector = ClothingDetector.load(args.checkpoint, device=args.device)

    truth = None
    if args.image:
        image = load_image(args.image, detector.image_size)
        source = args.image
    else:
        image, truth = make_smoke_sample(seed=0, image_size=detector.image_size)
        source = "synthetic sample (seed=0)"

    start = time.perf_counter()
    scores = detector.predict_proba(image[None])[0]
    elapsed_ms = 1000 * (time.perf_counter() - start)
    present = scores >= detector.thresholds
    missing = missing_items(packing_list, present)

    print(f"Image: {source}")
    print(f"{'item':<10} {'score':>6} {'needed':>7}  result")
    for name, score, threshold, found in zip(CLASS_NAMES, scores, detector.thresholds, present):
        if name in packing_list:
            result = "present" if found else "MISSING"
            print(f"{name:<10} {score:>6.2f} {threshold:>7.2f}  {result}")
    print("Missing:", ", ".join(missing) if missing else "nothing")
    if truth is not None:
        print("Correct answer:", ", ".join(missing_items(packing_list, truth)) or "nothing")
    print(f"({elapsed_ms:.0f} ms)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
