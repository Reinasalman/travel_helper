"""Train/validation/test splits that keep every garment on one side.

A *kit* is one physical example of each of the eight items. Photos of the same
kit show the same garments, so a photo-level split would let a model recognise
a shirt it was trained on. Splits are therefore made by kit, once per dataset:
training seeds change the model, never the split.
"""

from __future__ import annotations

from typing import NamedTuple, Sequence

import numpy as np
import pandas as pd

SPLIT_NAMES: tuple[str, ...] = ("train", "val", "test")


class Split(NamedTuple):
    """Row indices of each part of the dataset."""

    train: np.ndarray
    val: np.ndarray
    test: np.ndarray


def assign_kits(
    kits: Sequence[str],
    *,
    val_kits: int,
    test_kits: int,
    seed: int,
    reserved_test: Sequence[str] = (),
) -> dict[str, str]:
    """Map every kit to ``train``, ``val`` or ``test``.

    ``reserved_test`` kits (those of an owner who is never seen in training) go
    to the test set first; the remaining places are drawn with a fixed seed.
    """
    reserved = list(dict.fromkeys(reserved_test))
    unknown = set(reserved) - set(kits)
    if unknown:
        raise ValueError(f"unknown reserved kits: {sorted(unknown)}")
    if len(reserved) > test_kits:
        raise ValueError("more reserved kits than test places")

    free = [kit for kit in dict.fromkeys(kits) if kit not in reserved]
    n_more_test = test_kits - len(reserved)
    if len(free) <= n_more_test + val_kits:
        raise ValueError("not enough kits left for training")

    order = [free[i] for i in np.random.default_rng(seed).permutation(len(free))]
    test = reserved + order[:n_more_test]
    val = order[n_more_test : n_more_test + val_kits]
    return {
        kit: "test" if kit in test else "val" if kit in val else "train"
        for kit in dict.fromkeys(kits)
    }


def make_split(frame: pd.DataFrame, spec: dict, seed: int) -> Split:
    """Split a manifest.

    Uses the manifest's own ``split`` column when there is one, a kit-level
    split when the config asks for it, and a photo-level split otherwise (only
    suitable for synthetic images, which contain no repeated garments).
    """
    if "split" in frame.columns:
        names = frame["split"].astype(str)
        unknown = set(names) - set(SPLIT_NAMES)
        if unknown:
            raise ValueError(f"unknown split names: {sorted(unknown)}")
    elif "split" in spec:
        rule = spec["split"]
        roles = assign_kits(
            sorted(frame["kit_id"].unique()),
            val_kits=int(rule["val_kits"]),
            test_kits=int(rule["test_kits"]),
            seed=seed,
        )
        names = frame["kit_id"].map(roles)
    else:
        return _photo_split(len(frame), spec, seed)

    split = Split(*(np.flatnonzero(names == name) for name in SPLIT_NAMES))
    check_no_shared_kits(frame, split)
    return split


def _photo_split(n: int, spec: dict, seed: int) -> Split:
    val_frac = float(spec.get("val_frac", 0.25))
    test_frac = float(spec.get("test_frac", 0.25))
    if val_frac + test_frac >= 1.0:
        raise ValueError("val_frac + test_frac must be < 1.0")
    order = np.random.default_rng(seed).permutation(n)
    n_val, n_test = int(round(n * val_frac)), int(round(n * test_frac))
    return Split(
        train=order[n_val + n_test :],
        val=order[:n_val],
        test=order[n_val : n_val + n_test],
    )


def check_no_shared_kits(frame: pd.DataFrame, split: Split) -> None:
    """Raise if a kit appears in more than one part of the split."""
    if "kit_id" not in frame.columns:
        return
    seen: dict[str, str] = {}
    for name, rows in zip(SPLIT_NAMES, split):
        for kit in frame["kit_id"].iloc[rows].unique():
            if kit in seen:
                raise ValueError(f"{kit} is in both {seen[kit]} and {name}")
            seen[kit] = name


def select_training_rows(
    frame: pd.DataFrame, train: np.ndarray, subset: str | None, seed: int
) -> np.ndarray:
    """Pick the training photos for one arm of the arrangement ablation.

    ``"flat"`` keeps only photos of clothes laid flat. ``"mixed_same_size"``
    draws the same number of photos from each kit, whatever the arrangement, so
    the two arms differ in content and not in size.
    """
    if subset is None:
        return train
    if subset == "own_only":
        return train[(frame["owner"].iloc[train] != "public").to_numpy()]
    rows = frame.iloc[train]
    is_flat = (rows["arrangement"] == "flat").to_numpy()
    if subset == "flat":
        return train[is_flat]
    if subset == "mixed_same_size":
        rng = np.random.default_rng(seed)
        kits = rows["kit_id"].to_numpy()
        chosen = [
            rng.choice(train[kits == kit], size=int(is_flat[kits == kit].sum()), replace=False)
            for kit in sorted(set(kits))
        ]
        return np.sort(np.concatenate(chosen))
    raise ValueError(f"unknown training subset: {subset!r}")
