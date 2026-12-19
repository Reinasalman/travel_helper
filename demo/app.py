"""Demo: load a trained checkpoint and print which packing-list items are missing.

Usage
-----
Inspect a real photo::

    python demo/app.py --checkpoint results/checkpoints/packed_cnn_s0.pt --image photo.jpg

Fall back to a synthetic photo (no image argument)::

    python demo/app.py --checkpoint results/checkpoints/packed_cnn_s0.pt

The packing list defaults to all eight items; override it with, e.g.::

    python demo/app.py --checkpoint ... --items t_shirt,trousers,socks,shoes
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

# Allow running as a plain script (`python demo/app.py`) without installing the
# package: make the repository root importable.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from travel_helper.dataset import CLASS_NAMES, NUM_ITEMS, load_image, make_smoke_sample
from travel_helper.detector import PackedClothesCNN


def parse_items(text: str | None) -> np.ndarray:
    """Build a 0/1 packing list from a comma-separated item selection."""
    if text is None:
        return np.ones(NUM_ITEMS, dtype=np.int64)
    requested = {token.strip() for token in text.split(",") if token.strip()}
    unknown = requested - set(CLASS_NAMES)
    if unknown:
        raise ValueError(f"unknown items {sorted(unknown)}; valid: {list(CLASS_NAMES)}")
    return np.array([1 if name in requested else 0 for name in CLASS_NAMES], dtype=np.int64)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Predict missing packing-list items.")
    parser.add_argument("--checkpoint", required=True, help="path to a PackedClothesCNN checkpoint")
    parser.add_argument("--image", help="photo to inspect; a synthetic one is used if omitted")
    parser.add_argument("--items", help="comma-separated packing list (default: all items)")
    parser.add_argument("--device", default=None, help="'cpu' or 'cuda' (default: auto)")
    args = parser.parse_args(argv)

    detector = PackedClothesCNN.load(args.checkpoint, device=args.device)
    packing_list = parse_items(args.items)

    if args.image:
        image = load_image(args.image, detector.image_size)
        source = args.image
    else:
        image, _ = make_smoke_sample(seed=0, image_size=detector.image_size)
        source = "synthetic sample (seed=0)"

    probabilities = detector.predict_proba(image[None])[0]      # (C,)
    present = (probabilities >= detector.thresholds).astype(np.int64)
    missing = [
        name
        for name, expected, is_present in zip(CLASS_NAMES, packing_list, present)
        if expected and not is_present
    ]

    print(f"Image: {source}")
    print("Packing list:", ", ".join(n for n, on in zip(CLASS_NAMES, packing_list) if on))
    print("Predicted present:", ", ".join(n for n, p in zip(CLASS_NAMES, present) if p) or "(none)")
    print("Missing:", ", ".join(missing) if missing else "(none)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
