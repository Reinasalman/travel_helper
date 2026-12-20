"""Plan the photo session, then attach the phone photos to the plan.

The shot list decides *before* shooting which items each photo contains, so the
labels are known when the photo is taken, and it fixes the kit split and the
balance of backgrounds, lights and arrangements::

    python -m travel_helper.shotlist plan --known-kits 6 --unseen-kits 2
    python -m travel_helper.shotlist import --kit kit1 --light daylight --folder path/to/photos
    python -m travel_helper.shotlist check
"""

from __future__ import annotations

import argparse
import html
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

from .dataset import CLASS_NAMES, NUM_ITEMS, load_manifest
from .splits import assign_kits

BACKGROUNDS: tuple[str, ...] = ("background_1", "background_2", "background_3")
LIGHTS: tuple[str, ...] = ("daylight", "lamp")
PHOTO_TYPES = {".jpg", ".jpeg", ".png", ".webp"}
#: Longest side of the stored photos; far above what the models read.
MAX_SIDE = 1024
_EXIF_IFD, _DATE_TAKEN = 0x8769, 0x9003


def make_shot_list(
    *,
    known_kits: int = 6,
    unseen_kits: int = 2,
    val_kits: int = 2,
    test_kits: int = 2,
    photos_per_kit: int = 30,
    seed: int = 0,
) -> pd.DataFrame:
    """Build the manifest of every photo to take.

    ``unseen_kits`` belong to the owner who never appears in training; they go
    to the test set. Within a kit, all daylight photos come before all lamp
    photos, grouped by background, and one in three is laid flat.
    """
    kits = [f"kit{number}" for number in range(1, known_kits + unseen_kits + 1)]
    unseen = kits[known_kits:]
    roles = assign_kits(
        kits, val_kits=val_kits, test_kits=test_kits, seed=seed, reserved_test=unseen
    )
    scenes = [(background, light) for light in LIGHTS for background in BACKGROUNDS]
    rng = np.random.default_rng(seed)
    rows = []
    for kit in kits:
        for number in range(photos_per_kit):
            present = np.zeros(NUM_ITEMS, dtype=bool)
            while not present.any():  # an empty photo has nothing to show
                present = rng.random(NUM_ITEMS) < 0.5
            background, light = scenes[number * len(scenes) // photos_per_kit]
            rows.append(
                {
                    "image_path": f"{kit}_{number + 1:03d}.jpg",
                    **{name: int(flag) for name, flag in zip(CLASS_NAMES, present)},
                    "owner": "unseen" if kit in unseen else "known",
                    "kit_id": kit,
                    "split": roles[kit],
                    "background": background,
                    "light": light,
                    "arrangement": "flat" if number % 3 == 0 else "overlap",
                }
            )
    return pd.DataFrame(rows)


def write_shot_sheet(frame: pd.DataFrame, path: Path) -> None:
    """Write a checklist page to follow while shooting."""
    parts = [
        "<!doctype html><meta charset='utf-8'><title>Shot sheet</title>"
        "<meta name='viewport' content='width=device-width'>"
        "<style>body{font:16px sans-serif;margin:1em}table{border-collapse:collapse}"
        "td,th{border:1px solid #bbb;padding:.35em .6em;text-align:left}"
        "h2{break-before:page}</style><h1>Shot sheet</h1>"
        "<p>Shoot every kit in daylight first, then every kit by lamp, in the order "
        "below. If you retake a photo, delete the bad one at once. Every listed item must be "
        "recognisable from the photo alone (about a quarter visible). Nothing else in view.</p>"
    ]
    for kit, rows in frame.groupby("kit_id", sort=False):
        parts.append(f"<h2>{html.escape(kit)}</h2>")
        for (background, light), group in rows.groupby(["background", "light"], sort=False):
            parts.append(f"<h3>{background.replace('_', ' ')}, {light}</h3><table>")
            for _, row in group.iterrows():
                items = ", ".join(n.replace("_", "-") for n in CLASS_NAMES if row[n])
                parts.append(
                    f"<tr><td><input type='checkbox'></td><td>{row['image_path']}</td>"
                    f"<td>{row['arrangement']}</td><td>{items}</td></tr>"
                )
            parts.append("</table>")
    path.write_text("\n".join(parts), encoding="utf-8")


def _taken_at(path: Path) -> str:
    with Image.open(path) as image:
        return str(image.getexif().get_ifd(_EXIF_IFD).get(_DATE_TAKEN, ""))


def write_contact_sheet(manifest: Path, kit: str) -> Path:
    """Show every imported photo of a kit next to its labels, to catch a shift."""
    folder = Path(manifest).parent
    frame = load_manifest(manifest)
    parts = [
        f"<!doctype html><meta charset='utf-8'><title>{html.escape(kit)}</title>"
        "<style>body{font:15px sans-serif;margin:1em}figure{display:inline-block;width:240px;"
        "margin:.5em;vertical-align:top}img{width:240px}</style>"
        f"<h1>{html.escape(kit)}: do the labels match the photos?</h1>"
    ]
    for _, row in frame[frame["kit_id"] == kit].iterrows():
        if (folder / row["image_path"]).exists():
            items = ", ".join(n.replace("_", "-") for n in CLASS_NAMES if row[n])
            parts.append(
                f"<figure><img loading='lazy' src='{row['image_path']}'><figcaption>"
                f"<b>{row['image_path']}</b><br>{items}<br>{row['background']}, "
                f"{row['light']}, {row['arrangement']}</figcaption></figure>"
            )
    path = folder / f"check_{kit}.html"
    path.write_text("\n".join(parts), encoding="utf-8")
    return path


def import_photos(
    manifest: Path,
    kit: str,
    folder: Path,
    *,
    light: str | None = None,
    start: int = 1,
    partial: bool = False,
    overwrite: bool = False,
) -> list[Path]:
    """Copy a kit's phone photos to the names the shot list expects.

    Photos are matched in the order they were taken, so one skipped shot would
    give every later photo the wrong labels. The number of photos must therefore
    be exact unless ``partial`` says that the last shots are still to come.
    ``light`` limits the import to one lighting session. The copies are upright,
    at most ``MAX_SIDE`` pixels wide or high and carry no metadata such as the
    location; the originals are not changed.
    """
    frame = load_manifest(manifest)
    wanted = frame["kit_id"] == kit
    if light is not None:
        wanted &= frame["light"] == light
    expected = frame.loc[wanted, "image_path"].tolist()[start - 1 :]
    if not expected:
        raise ValueError(f"the shot list has no photos for {kit} from number {start}")
    files = sorted(p for p in Path(folder).iterdir() if p.is_file())
    unsupported = [p.name for p in files if p.suffix.lower() not in PHOTO_TYPES]
    if unsupported:
        raise ValueError(f"unsupported files (export the photos as JPEG): {unsupported[:5]}")
    if not files or len(files) > len(expected) or (len(files) < len(expected) and not partial):
        raise ValueError(
            f"{len(files)} photos for {len(expected)} places in {kit}: find the skipped or "
            "repeated shot (use --partial only if the last shots are not taken yet)"
        )

    dates = {path: _taken_at(path) for path in files}
    if all(dates.values()):
        files.sort(key=lambda path: (dates[path], path.name))
    targets = [Path(manifest).parent / name for name in expected[: len(files)]]
    existing = [target.name for target in targets if target.exists()]
    if existing and not overwrite:
        raise FileExistsError(f"already imported: {existing[:5]} (use --overwrite)")
    for source, target in zip(files, targets):
        with Image.open(source) as image:
            upright = ImageOps.exif_transpose(image).convert("RGB")
        upright.thumbnail((MAX_SIDE, MAX_SIDE))
        clean = Image.new("RGB", upright.size)  # a new image has no metadata
        clean.paste(upright)
        clean.save(target, quality=92)
    return targets


def count_photos(manifest: Path) -> pd.DataFrame:
    """Photos taken and planned for each kit."""
    frame = load_manifest(manifest)
    frame["taken"] = [(Path(manifest).parent / name).exists() for name in frame["image_path"]]
    return frame.groupby(["kit_id", "split"], sort=False)["taken"].agg(taken="sum", planned="size")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--manifest", type=Path, default=Path("data/photos/index.csv"))
    commands = parser.add_subparsers(dest="command", required=True)

    plan = commands.add_parser("plan", help="write the shot list and the shot sheet")
    plan.add_argument("--known-kits", type=int, default=6)
    plan.add_argument("--unseen-kits", type=int, default=2)
    plan.add_argument("--val-kits", type=int, default=2)
    plan.add_argument("--test-kits", type=int, default=2)
    plan.add_argument("--photos-per-kit", type=int, default=30)
    plan.add_argument("--seed", type=int, default=0)

    load = commands.add_parser("import", help="copy one kit's phone photos into the dataset")
    load.add_argument("--kit", required=True)
    load.add_argument("--folder", type=Path, required=True)
    load.add_argument("--light", choices=LIGHTS, help="import one lighting session")
    load.add_argument("--start", type=int, default=1, help="position of the first photo")
    load.add_argument(
        "--partial", action="store_true", help="the last shots of this session are still to come"
    )
    load.add_argument("--overwrite", action="store_true")

    commands.add_parser("check", help="count the photos taken so far")
    args = parser.parse_args(argv)

    if args.command == "plan":
        if args.manifest.exists():
            parser.error(f"{args.manifest} exists; the split must not change after shooting")
        frame = make_shot_list(
            known_kits=args.known_kits,
            unseen_kits=args.unseen_kits,
            val_kits=args.val_kits,
            test_kits=args.test_kits,
            photos_per_kit=args.photos_per_kit,
            seed=args.seed,
        )
        args.manifest.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(args.manifest, index=False)
        sheet = args.manifest.with_name("shot_sheet.html")
        write_shot_sheet(frame, sheet)
        print(f"wrote {args.manifest} and {sheet}")
    elif args.command == "import":
        copied = import_photos(
            args.manifest,
            args.kit,
            args.folder,
            light=args.light,
            start=args.start,
            partial=args.partial,
            overwrite=args.overwrite,
        )
        print(f"imported {len(copied)} photos: {copied[0].name} to {copied[-1].name}")
        print(f"now compare photos and labels in {write_contact_sheet(args.manifest, args.kit)}")
    print(count_photos(args.manifest).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
