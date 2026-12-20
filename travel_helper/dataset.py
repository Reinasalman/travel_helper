"""Data loading and synthetic "smoke" data for the Travel Helper task.

Task: given a single photo of packed clothes, decide which items from a fixed
packing list are *missing* (on the list but not visible in the photo).

Two data sources are supported:

* ``smoke`` -- a tiny, fully synthetic image set generated on the fly so the
  whole pipeline can be exercised end-to-end before any real phone photos are
  collected. Each of the eight items is painted as one cell of a 4x2 grid, and
  the cell colour uniquely identifies the item, giving both the histogram
  baseline and the CNN a learnable signal.
* ``csv``   -- a manifest with one row per photo: the image path, the eight
  binary presence labels and the shooting conditions, as written by
  :mod:`travel_helper.shotlist`.

Images cross module boundaries as ``uint8`` arrays shaped ``(H, W, 3)`` (RGB).
:class:`PackedClothesDataset` additionally returns CHW ``float32`` tensors in
``[0, 1]``, matching what the convolution stack expects.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset

#: The packing list is fixed and ordered. The column order of every label vector
#: and manifest *must* match this tuple.
CLASS_NAMES: tuple[str, ...] = (
    "t_shirt",
    "trousers",
    "shorts",
    "sweater",
    "jacket",
    "socks",
    "underwear",
    "shoes",
)
NUM_ITEMS: int = len(CLASS_NAMES)

#: Distinct RGB colour per item, used only by the synthetic generator.
_ITEM_COLORS: tuple[tuple[int, int, int], ...] = (
    (220, 40, 40),    # t_shirt   - red
    (40, 60, 220),    # trousers  - blue
    (40, 200, 60),    # shorts    - green
    (240, 140, 30),   # sweater   - orange
    (140, 40, 200),   # jacket    - purple
    (40, 200, 200),   # socks     - cyan
    (230, 220, 40),   # underwear - yellow
    (140, 90, 50),    # shoes     - brown
)
_BACKGROUND: tuple[int, int, int] = (60, 60, 60)
_GRID_COLS: int = 4


def load_image(path: str | Path, image_size: int) -> np.ndarray:
    """Load a photo as a square ``(image_size, image_size, 3)`` uint8 RGB array."""
    with Image.open(path) as image:
        # Phones store portrait photos sideways plus a rotation tag.
        image = ImageOps.exif_transpose(image)
        image = image.convert("RGB").resize((image_size, image_size), Image.BILINEAR)
        # ``np.array`` (not ``np.asarray``) forces a writable copy so the array
        # can later be wrapped by ``torch.from_numpy`` without a warning.
        return np.array(image, dtype=np.uint8)


def render_sample(
    present: Sequence[int] | np.ndarray,
    image_size: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Render one synthetic packing photo.

    Each present item paints its grid cell with its colour; absent items leave
    the neutral background. Light integer noise is added so the task is not
    trivially separable.

    Returns
    -------
    np.ndarray
        ``(image_size, image_size, 3)`` uint8 RGB image.
    """
    present = np.asarray(present, dtype=bool)
    if present.shape != (NUM_ITEMS,):
        raise ValueError(f"present must have shape ({NUM_ITEMS},)")

    canvas = np.empty((image_size, image_size, 3), dtype=np.float32)
    canvas[:] = _BACKGROUND

    rows = NUM_ITEMS // _GRID_COLS
    cell_h = image_size // rows
    cell_w = image_size // _GRID_COLS
    for item_index, colour in enumerate(_ITEM_COLORS):
        if not present[item_index]:
            continue
        row, column = divmod(item_index, _GRID_COLS)
        y0, y1 = row * cell_h, (row + 1) * cell_h
        x0, x1 = column * cell_w, (column + 1) * cell_w
        canvas[y0:y1, x0:x1] = np.asarray(colour, dtype=np.float32)

    noise = rng.integers(-12, 13, size=canvas.shape, dtype=np.int16)
    return np.clip(canvas + noise, 0, 255).astype(np.uint8)


def make_smoke_sample(
    seed: int = 0,
    image_size: int = 32,
    items: Sequence[int] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Create a single synthetic sample.

    Parameters
    ----------
    items:
        Optional explicit presence vector. When ``None`` each item is present
        with probability 0.5.

    Returns
    -------
    (image, labels)
        ``image`` is ``(H, W, 3)`` uint8; ``labels`` is ``(NUM_ITEMS,)`` int64.
    """
    rng = np.random.default_rng(seed)
    if items is None:
        present = rng.random(NUM_ITEMS) < 0.5
    else:
        present = np.asarray(items, dtype=bool)
    return render_sample(present, image_size, rng), present.astype(np.int64)


def generate_smoke_data(
    root: str | Path,
    num_samples: int = 120,
    image_size: int = 32,
    seed: int = 0,
    num_kits: int = 8,
) -> Path:
    """Write a synthetic smoke dataset and return the manifest path.

    Consecutive images share a ``kit_id`` and every third one is tagged
    ``flat``, so the kit split and the group scores can be exercised.

    Layout::

        <root>/images/0000.png ...
        <root>/index.csv        # image_path, the 8 labels, kit_id, arrangement
    """
    root = Path(root)
    images_dir = root / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    rows: list[dict] = []
    for index in range(num_samples):
        present = rng.random(NUM_ITEMS) < 0.5
        image = render_sample(present, image_size, rng)
        relative = Path("images") / f"{index:04d}.png"
        Image.fromarray(image).save(root / relative)
        row: dict = {"image_path": relative.as_posix()}
        row.update({name: int(flag) for name, flag in zip(CLASS_NAMES, present)})
        row["kit_id"] = f"kit{index * num_kits // num_samples + 1}"
        row["arrangement"] = "flat" if index % 3 == 0 else "overlap"
        rows.append(row)

    manifest_path = root / "index.csv"
    pd.DataFrame(rows).to_csv(manifest_path, index=False)
    return manifest_path


def load_manifest(csv_path: str | Path) -> pd.DataFrame:
    """Load and validate a photo manifest.

    The manifest must contain an ``image_path`` column and one integer column per
    item in :data:`CLASS_NAMES` holding 0/1 presence labels.
    """
    frame = pd.read_csv(csv_path)
    required = ("image_path", *CLASS_NAMES)
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(f"manifest {csv_path} is missing columns: {missing}")
    if not frame[list(CLASS_NAMES)].isin([0, 1]).all().all():
        raise ValueError(f"manifest {csv_path} has labels other than 0 and 1")
    return frame


class PackedClothesDataset(Dataset):
    """PyTorch ``Dataset`` over a photo manifest.

    Parameters
    ----------
    manifest:
        DataFrame produced by :func:`load_manifest` (or built by hand).
    root:
        Directory that relative ``image_path`` values are resolved against.
    image_size:
        Side length photos are resized to before being returned.

    Notes
    -----
    ``__getitem__`` returns ``(image, label)`` where ``image`` is a
    ``(3, image_size, image_size)`` float32 tensor in ``[0, 1]`` and ``label`` is
    a ``(NUM_ITEMS,)`` float32 tensor. :meth:`as_arrays` exposes the same data as
    ``uint8`` NHWC arrays for the NumPy/sklearn detectors.
    """

    def __init__(
        self,
        manifest: pd.DataFrame,
        root: str | Path = ".",
        image_size: int = 64,
    ) -> None:
        self._root = Path(root)
        self._image_size = int(image_size)
        self._frame = manifest.reset_index(drop=True)
        self._paths: list[Path] = [
            Path(path) if Path(path).is_absolute() else self._root / path
            for path in self._frame["image_path"]
        ]
        self._labels = self._frame.loc[:, list(CLASS_NAMES)].to_numpy(dtype=np.int64)

    # -- standard Dataset API -------------------------------------------------
    def __len__(self) -> int:
        return len(self._paths)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        image = load_image(self._paths[index], self._image_size)
        tensor = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
        label = torch.from_numpy(self._labels[index].astype(np.float32))
        return tensor, label

    # -- convenience ----------------------------------------------------------
    @property
    def class_names(self) -> tuple[str, ...]:
        return CLASS_NAMES

    @property
    def num_classes(self) -> int:
        return NUM_ITEMS

    @property
    def image_size(self) -> int:
        return self._image_size

    @property
    def frame(self) -> pd.DataFrame:
        """Copy of the manifest, in the same order as the photos."""
        return self._frame.copy()

    @property
    def labels(self) -> np.ndarray:
        """Copy of the ``(N, NUM_ITEMS)`` label matrix."""
        return self._labels.copy()

    def as_arrays(self) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(images, labels)`` as ``(N, H, W, 3)`` uint8 and ``(N, C)`` int64."""
        images = np.stack(
            [load_image(path, self._image_size) for path in self._paths], axis=0
        )
        return images, self._labels.copy()
