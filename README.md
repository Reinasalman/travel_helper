# Travel Helper

## Project Overview

Travel Helper takes a single photo of packed clothes and a fixed 8-item packing
list (`t_shirt, trousers, shorts, sweater, jacket, socks, underwear, shoes`) and
predicts which list items are **missing** from the photo. It is framed as an
8-way multi-label presence/absence problem: an item is missing when it is on the
list but not detected as present, i.e. `packing_list & (1 - y_pred)`.

```
packing list:  t_shirt, trousers, shorts, sweater, jacket, socks, underwear, shoes
photo  ->  present/absent per item  ->  Missing: socks, shoes
```

## What's Done

- Python 3.12 `.venv` set up with CPU-only PyTorch (`torch 2.16.0+cpu`) and pinned deps in `requirements.txt`.
- OOP design: abstract `ClothingDetector(ABC)` with two interchangeable subclasses —
  `ColorHistogramDetector` (RGB+HSV histograms + per-item logistic regression) and
  `PackedClothesCNN` (PyTorch backbone + multi-label head, `BCEWithLogitsLoss`,
  per-epoch validation tracking, best-checkpoint saving).
- JSON-config-driven runner (`travel_helper/runner.py`) — no experiment logic in the CLI.
- 3-seed smoke run on synthetic data with mean ± std logging
  (`configs/smoke.json`): `color_histogram` macro-F1 **0.870 ± 0.011**,
  `packed_cnn` macro-F1 **0.906 ± 0.008**.
- 7/7 passing `pytest` tests covering missing-item math, detector interface/copy
  safety, dataset/model shapes, CNN save/reload, threshold tuning, and the full runner.
- Working `demo/app.py` CLI that loads a checkpoint and prints `Missing: ...`.

## How to Run

All commands are Windows PowerShell, run from the repository root.

```powershell
# 1. create the venv and install dependencies
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 2. run the tests
.\.venv\Scripts\python.exe -m pytest -q

# 3. run the full smoke experiment (synthetic data, 3 seeds)
.\.venv\Scripts\python.exe -m travel_helper.runner --config configs\smoke.json

# 4. run the demo against a saved checkpoint
.\.venv\Scripts\python.exe demo\app.py --checkpoint results\checkpoints\packed_cnn_s0.pt
```

Inspect a real photo and override the packing list:

```powershell
.\.venv\Scripts\python.exe demo\app.py --checkpoint results\checkpoints\packed_cnn_s0.pt --image path\to\photo.jpg --items t_shirt,trousers,socks,shoes
```

## What's Left To Do

- [ ] Collect and label real phone photos of packed clothes in `data/`.
- [ ] Create a train/val/test manifest CSV (`image_path` + the 8 label columns, fixed seed).
- [ ] Run the real 3-seed experiments and report missing-item precision/recall.
- [ ] Do a 10-image error analysis and save `results/` plots.
- [ ] Complete `DATASHEET.md` and the final PDF report.

## Repository Layout

```
travel_helper/
  dataset.py     # manifest loading, PackedClothesDataset, synthetic smoke generator
  detector.py    # ClothingDetector ABC + ColorHistogramDetector + PackedClothesCNN
  models.py      # SmallConvNet backbone and build_model factory
  evaluator.py   # missing-item metrics, validation-only threshold tuning
  runner.py      # config-driven experiment orchestration
  utils.py       # deterministic seeding
configs/
  smoke.json     # runnable end-to-end configuration
tests/
  test_pipeline.py
demo/
  app.py         # load a checkpoint, print "Missing: ..."
results/         # generated datasets, checkpoints and metric reports (git-ignored)
README.md
DATASHEET.md
requirements.txt
```

## Configuration

A run is fully described by a JSON file (see [`configs/smoke.json`](configs/smoke.json)):

| Key | Meaning |
| --- | --- |
| `seed` | Base seed used for data generation and default split. |
| `seeds` | List of seeds; results are reported as mean ± std across them. |
| `dataset.mode` | `smoke` (synthetic) or `csv` (real photo manifest). |
| `dataset.root` | Directory for smoke data / manifest root. |
| `dataset.image_size` | Photos are resized to `image_size × image_size`. |
| `dataset.val_frac` / `test_frac` | Validation / test fractions (rest is train). |
| `models` | List of detector entries (see below). |
| `eval.metric` | Metric maximised during threshold tuning (`precision`/`recall`/`f1`). |
| `eval.threshold_grid` | Candidate thresholds searched per item on the validation split. |
| `output` | Where the JSON report (and `checkpoints/`) is written. |

Detector entries:

* `{"name": "color_histogram", "bins": 8, "hsv_bins": 8, "C": 1.0}`
* `{"name": "packed_cnn", "backbone": "small_cnn", "epochs": 6, "lr": 0.01, "batch_size": 16}`

## Design Notes (Rubric Mapping)

**OOP design.** `ClothingDetector` is an `ABC` that owns the protected attributes
`_num_classes` and `_thresholds`. Getters return defensive copies (`thresholds`
returns a fresh array, `history` a fresh list), and `predict` is a concrete
method built on the abstract `predict_proba`. The two subclasses share that
interface and are selected purely from config.

**Missing-item evaluation.** An item is missing when it is on the list but not
predicted present:

```
predicted_missing = packing_list & (1 - y_pred)
actual_missing    = packing_list & (1 - y_true)
```

Precision/recall/F1 are computed from these masks in
[`evaluator.py`](travel_helper/evaluator.py). Thresholds are tuned on the
**validation** split only; the test split is touched once, in a single pass, and
every number is reported as mean ± std over the configured seeds.

**Code health.** Fixed seeds across Python/NumPy/PyTorch, the package layout
above, and `pytest` tests covering the missing-item math, the detector
interface / copy safety, and dataset/model shapes.

## Real Photos

The capture step should write a CSV manifest with `image_path` plus the eight 0/1
label columns (order given by `CLASS_NAMES`), then run with:

```json
{"dataset": {"mode": "csv", "manifest": "data/photos/index.csv", "root": "data/photos"}}
```

`load_manifest` validates the required columns for you.

## Known Limitations

* The smoke images are synthetic colour patches, not real photos; they exercise
  the pipeline, not real-world accuracy.
* `PackedClothesCNN` uses the validation split both for early stopping and for
  threshold tuning, so its test scores are mildly optimistic. A three-way
  val/tune split would remove this; it is left out to keep the pipeline small.
* The demo loads only CNN checkpoints; the histogram baseline is exercised via
  the runner and tests.

## References

* PyTorch, *Transfer learning for computer vision* —
  https://pytorch.org/tutorials/beginner/transfer_learning_tutorial.html
* PyTorch, `BCEWithLogitsLoss` —
  https://pytorch.org/docs/stable/generated/torch.nn.BCEWithLogitsLoss.html
* PyTorch, *Reproducibility* —
  https://pytorch.org/docs/stable/notes/randomness.html
* scikit-learn, `LogisticRegression` —
  https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html
