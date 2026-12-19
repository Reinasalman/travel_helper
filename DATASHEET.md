# Datasheet — Travel Helper packing photos

Following the "Datasheets for Datasets" structure (Gebru et al.).

## Motivation

Support travellers in packing: given a photo of their packed clothes, flag which
items from a fixed packing list are not visible in the photo (i.e. likely
forgotten). The data is collected solely to train and evaluate the detectors in
this repository.

## Composition

* **Instances.** Each instance is one photo of packed clothes paired with an
  eight-dimensional binary label vector.
* **Items (fixed order).** `t_shirt`, `trousers`, `shorts`, `sweater`, `jacket`,
  `socks`, `underwear`, `shoes`.
* **Labels.** 1 = the item is visible/present in the photo, 0 = absent. Labels
  are *presence* labels; the task derives *missing* labels as
  `packing_list & (1 - present)`.

### Current contents (synthetic smoke data)

Real phone photos have not been collected yet. To make the pipeline runnable
end-to-end, `travel_helper.dataset.generate_smoke_data` renders synthetic images:

* a `image_size × image_size` RGB canvas on a neutral grey background,
* a 4×2 grid in which the `i`-th cell is painted with a unique colour **iff**
  item `i` is present,
* additive integer noise to avoid a trivially separable task.

This gives both the histogram baseline and the CNN a learnable signal without any
external data or licensing concerns.

## Collection process (planned, for real photos)

1. Capture one photo per packed bag with a phone camera (varied lighting,
   backgrounds, and viewpoints).
2. Manually annotate the eight presence labels per photo.
3. Write a CSV manifest with an `image_path` column followed by the eight label
   columns sharing the exact names/order of `CLASS_NAMES`.

## Preprocessing

Photos are converted to RGB and resized to a square (`image_size`) with bilinear
interpolation; tensors are scaled to `[0, 1]`. Histogram features are computed
from the resized RGB image plus its HSV conversion, each channel normalised to a
probability distribution.

## Uses

* **Intended.** Multi-label clothing-presence classification and missing-item
  detection for this course project.
* **Not intended.** Any safety-, medical-, or access-decision use; the synthetic
  smoke data carries no real-world signal and must not be reported as a
  real-world accuracy claim.

## Distribution

The smoke data is generated deterministically from a seed, so it is not
distributed as files — regenerating it reproduces the same images. Real photos
would be subject to the consent and licensing of their contributors.

## Maintenance

Run `python -m travel_helper.runner --config configs/smoke.json` to regenerate the
synthetic dataset (written to `results/smoke_data/`) and its metric report.
Reports and checkpoints under `results/` are generated artifacts and are not
tracked by version control.
