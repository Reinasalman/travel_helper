"""Report figures: the dataset and the loss curves.

    python -m travel_helper.plots --config configs/real.json --out results/figures
    python -m travel_helper.plots --report results/real.json --out results/figures
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # write files without opening a window
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

from .dataset import CLASS_NAMES, NUM_ITEMS, PackedClothesDataset
from .runner import build_data, load_config
from .splits import SPLIT_NAMES, Split, make_split

_INK, _MUTED, _GRID = "#191919", "#666666", "#e4e4e4"
_BLUE, _ORANGE, _AQUA = "#257de0", "#f47230", "#00b894"
_SPLIT_COLOURS = dict(zip(SPLIT_NAMES, (_BLUE, _ORANGE, _AQUA)))
_ITEM_LABELS = [name.replace("_", "-") for name in CLASS_NAMES]

plt.rcParams.update(
    {
        "font.size": 10,
        "text.color": _INK,
        "axes.labelcolor": _MUTED,
        "axes.edgecolor": _GRID,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.axisbelow": True,
        "axes.titlelocation": "left",
        "axes.titlesize": 11,
        "xtick.color": _MUTED,
        "ytick.color": _MUTED,
        "grid.color": _GRID,
        "legend.frameon": False,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
    }
)


def _save(figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path)
    plt.close(figure)
    return path


def plot_item_counts(dataset: PackedClothesDataset, split: Split, path: Path) -> Path:
    """Photos containing each item, by split."""
    figure, axis = plt.subplots(figsize=(7.2, 3.2), layout="constrained")
    centres, width = np.arange(NUM_ITEMS), 0.26
    for offset, (name, rows) in enumerate(split._asdict().items()):
        axis.bar(
            centres + (offset - 1) * (width + 0.02),
            dataset.labels[rows].sum(axis=0),
            width,
            color=_SPLIT_COLOURS[name],
            label=f"{name} ({len(rows)} photos)",
        )
    axis.set_xticks(centres, _ITEM_LABELS)
    axis.yaxis.set_major_locator(MaxNLocator(integer=True))
    axis.grid(axis="y")
    axis.set_ylabel("photos with the item")
    axis.set_title("How often each item is present", pad=26)
    axis.legend(ncols=3, loc="lower left", bbox_to_anchor=(0, 1), borderaxespad=0)
    return _save(figure, path)


def plot_items_per_photo(dataset: PackedClothesDataset, path: Path) -> Path:
    """Number of items in each photo."""
    counts = np.bincount(dataset.labels.sum(axis=1), minlength=NUM_ITEMS + 1)
    figure, axis = plt.subplots(figsize=(5.2, 3.0), layout="constrained")
    bars = axis.bar(np.arange(NUM_ITEMS + 1), counts, 0.7, color=_BLUE)
    axis.bar_label(bars, padding=2, color=_INK)
    axis.set_xticks(np.arange(NUM_ITEMS + 1))
    axis.yaxis.set_visible(False)
    axis.spines["left"].set_visible(False)
    axis.set_xlabel("items in the photo")
    axis.set_title("Photos by number of items")
    return _save(figure, path)


def plot_conditions(dataset: PackedClothesDataset, path: Path) -> Path | None:
    """Photos by background, light and arrangement, where recorded."""
    frame = dataset.frame
    columns = [c for c in ("background", "light", "arrangement") if c in frame.columns]
    if not columns:
        return None
    counts = [frame[column].value_counts().sort_index(ascending=False) for column in columns]
    figure, axes = plt.subplots(
        1, len(columns), figsize=(2.8 * len(columns), 2.2), squeeze=False, layout="constrained"
    )
    largest = max(int(count.max()) for count in counts)
    for axis, column, count in zip(axes[0], columns, counts):
        names = [str(name).replace("_", " ") for name in count.index]
        axis.bar_label(axis.barh(names, count, 0.6, color=_BLUE), padding=3, color=_INK)
        axis.set_xlim(0, largest * 1.2)
        axis.xaxis.set_visible(False)
        axis.spines["bottom"].set_visible(False)
        axis.set_title(column.capitalize())
    return _save(figure, path)


def plot_samples(
    dataset: PackedClothesDataset, rows: np.ndarray, path: Path, *, seed: int = 0
) -> Path:
    """Eight random photos with their missing items."""
    chosen = np.random.default_rng(seed).choice(rows, size=min(8, len(rows)), replace=False)
    figure, axes = plt.subplots(2, 4, figsize=(8, 4.8), layout="constrained")
    for axis in axes.flat:
        axis.set_axis_off()
    for axis, row in zip(axes.flat, chosen):
        image, label = dataset[int(row)]
        axis.imshow(image.permute(1, 2, 0).numpy())
        missing = [name for name, flag in zip(_ITEM_LABELS, label) if not flag]
        lines = [", ".join(missing[i : i + 3]) for i in range(0, len(missing), 3)] or ["nothing"]
        axis.set_title("missing: " + ",\n".join(lines), fontsize=7)
    return _save(figure, path)


def plot_loss_curves(label: str, runs: list[dict], path: Path) -> Path | None:
    """Training and validation loss per epoch, one panel per seed."""
    runs = [run for run in runs if run["history"]]
    if not runs:
        return None
    figure, axes = plt.subplots(
        1,
        len(runs),
        figsize=(3.2 * len(runs) + 0.6, 2.9),
        sharey=True,
        squeeze=False,
        layout="constrained",
    )
    for axis, run in zip(axes[0], runs):
        history = run["history"]
        epochs = [entry["epoch"] for entry in history]
        axis.plot(epochs, [e["train_loss"] for e in history], color=_BLUE, lw=2, label="training")
        if history[0]["val_loss"] is not None:
            losses = [e["val_loss"] for e in history]
            axis.plot(epochs, losses, color=_ORANGE, lw=2, label="validation")
            best = int(np.argmin(losses))
            axis.plot(
                epochs[best], losses[best], "o", ms=8, color=_ORANGE, mec="white", mew=2,
                label="kept epoch",
            )
        for before, after in zip(history, history[1:]):
            if before["phase"] != after["phase"]:
                axis.axvline(before["epoch"] + 0.5, color=_MUTED, lw=1, ls=":")
        axis.xaxis.set_major_locator(MaxNLocator(integer=True))
        axis.set_ylim(bottom=0)
        axis.grid(axis="y")
        axis.set_xlabel("epoch")
        axis.set_title(f"seed {run['seed']}")
    axes[0][0].set_ylabel("loss")
    handles, names = axes[0][0].get_legend_handles_labels()
    figure.legend(handles, names, loc="outside upper right", ncols=3)
    figure.suptitle(label.replace("_", " "), x=0.01, ha="left", fontsize=11)
    return _save(figure, path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", help="plot the dataset of this experiment config")
    parser.add_argument("--report", help="plot the loss curves of this results file")
    parser.add_argument("--out", type=Path, default=Path("results/figures"))
    args = parser.parse_args(argv)
    if not args.config and not args.report:
        parser.error("give --config, --report or both")

    written = []
    if args.config:
        config = load_config(args.config)
        dataset = build_data(config)
        split = make_split(dataset.frame, config["dataset"], int(config.get("seed", 0)))
        written += [
            plot_item_counts(dataset, split, args.out / "item_counts.png"),
            plot_items_per_photo(dataset, args.out / "items_per_photo.png"),
            plot_conditions(dataset, args.out / "conditions.png"),
            plot_samples(dataset, split.train, args.out / "samples.png"),
        ]
    if args.report:
        with open(args.report, encoding="utf-8") as handle:
            training = json.load(handle)["training"]
        stem = Path(args.report).stem
        written += [
            plot_loss_curves(label, runs, args.out / f"{stem}_loss_{label}.png")
            for label, runs in training.items()
        ]
    for path in filter(None, written):
        print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
