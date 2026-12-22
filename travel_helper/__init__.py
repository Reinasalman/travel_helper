"""Travel Helper: predict which packing-list items are missing from a photo.

The package exposes the interchangeable detectors plus the dataset, so a
script only needs::

    from travel_helper import CLASS_NAMES, PackedClothesDataset, PackedClothesCNN
"""

from .dataset import CLASS_NAMES, NUM_ITEMS, PackedClothesDataset
from .detector import (
    ClothingDetector,
    ColorHistogramDetector,
    FrozenFeatureDetector,
    PackedClothesCNN,
)

__version__ = "0.1.0"

__all__ = [
    "CLASS_NAMES",
    "NUM_ITEMS",
    "ClothingDetector",
    "ColorHistogramDetector",
    "FrozenFeatureDetector",
    "PackedClothesCNN",
    "PackedClothesDataset",
]
