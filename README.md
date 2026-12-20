# Travel Helper

Travel Helper takes one photo of packed clothes and a packing list, and says which
items are **missing**. It knows eight items: `t_shirt, trousers, shorts, sweater,
jacket, socks, underwear, shoes`.

Public clothing data sets mostly show one garment, alone or worn. Here the clothes are
packed: folded, rolled and partly covering each other, in photos we take ourselves.

## Status

| Part | State |
| --- | --- |
| Pipeline, tests, demo | working on synthetic images |
| Real photos | **not taken yet**: follow "Real photos" below |
| Real results, error analysis | need the photos |

Synthetic results (`configs/smoke.json`, kit-level split, mean ± std over 3 seeds):

| Model | Missing-item recall | False-missing rate | Balanced accuracy |
| --- | --- | --- | --- |
| Colour histogram | 0.838 ± 0.000 | 0.157 ± 0.000 | 0.840 ± 0.000 |
| Small CNN | 0.826 ± 0.114 | 0.080 ± 0.028 | 0.873 ± 0.051 |
| Always "missing" | 1.000 | 1.000 | 0.500 |

These images are coloured rectangles. They check the code and say nothing about real clothes.

## Install

Windows PowerShell, Python 3.12, from the repository root:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.16.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Everything runs on a laptop CPU. An NVIDIA GPU is used automatically when a CUDA build of
PyTorch is installed. The first real-photo run downloads the ResNet-18 weights (45 MB).

## Run

```powershell
# tests
.\.venv\Scripts\python.exe -m pytest -q

# the whole experiment on synthetic images
.\.venv\Scripts\python.exe -m travel_helper.runner --config configs\smoke.json

# demo on a synthetic image, with the correct answer
.\.venv\Scripts\python.exe demo\app.py --checkpoint results\checkpoints\packed_cnn_s0.pt
```

## Real photos

A **kit** is one of each of the eight items. No garment belongs to two kits, and socks
and shoes count as one pair. All photos of a kit are in the same split, so the models
are tested on garments they have never seen.

**1. Plan.** Six kits from known owners and two from an owner who never appears in training:

```powershell
.\.venv\Scripts\python.exe -m travel_helper.shotlist plan --known-kits 6 --unseen-kits 2
```

This writes `data/photos/index.csv` (labels, split and conditions) and
`data/photos/shot_sheet.html`, the checklist to follow. For the short version use
`--known-kits 5 --unseen-kits 1 --val-kits 1 --test-kits 2 --photos-per-kit 25`.

**2. Shoot.** Follow the sheet in order, one photo per line. Retake a photo if someone
could not name every item from it. iPhone users: Settings > Camera > Formats > Most
Compatible, so that photos are JPEG.

**3. Import** each kit from its own folder. Photos are matched in the order they were
taken. The copies are resized and carry no location or other metadata:

```powershell
.\.venv\Scripts\python.exe -m travel_helper.shotlist import --kit kit1 --folder C:\path\to\kit1
.\.venv\Scripts\python.exe -m travel_helper.shotlist check
```

**4. Train and compare on validation**, as often as needed. Photos not taken yet are skipped:

```powershell
.\.venv\Scripts\python.exe -m travel_helper.runner --config configs\real.json
```

**5. Test once**, when every setting is fixed. A second final run is refused:

```powershell
.\.venv\Scripts\python.exe -m travel_helper.runner --config configs\real.json --final
```

This writes `results/real_final.json` and one `results/real_final_errors_<model>.csv` per
model: every wrong item, most confident first, with an empty `likely_cause` column to fill in.

**6. Figures and demo:**

```powershell
.\.venv\Scripts\python.exe -m travel_helper.plots --config configs\real.json --report results\real_final.json
.\.venv\Scripts\python.exe demo\app.py --checkpoint results\checkpoints\cnn_s0.pt --image photo.jpg --items t_shirt,socks,shoes
```

## Models

All detectors share the interface of the abstract class `ClothingDetector` and are chosen
by name in the JSON config.

| Config label | Class | What learns |
| --- | --- | --- |
| `baseline` | `FrozenFeatureDetector` | a logistic regression per item on frozen ResNet-18 features |
| `cnn` | `PackedClothesCNN` | a new head on ResNet-18, then the head and the last block |
| `cnn_flat_only`, `cnn_mixed_same_size` | `PackedClothesCNN` | the same, on equally many flat or mixed photos (ablation) |
| `color_histogram` | `ColorHistogramDetector` | a logistic regression per item on colour histograms (synthetic data) |

`configs/real_short.json` drops the ablation and tunes one shared threshold per model,
for a data set with a single validation kit.

## Evaluation

An item is missing when it is on the list but not detected:
`predicted_missing = packing_list & (1 - y_pred)`.

* **Goal, from the proposal:** missing-item recall of at least 0.80 and at least 15 points
  above the baseline, averaged over the items and over 3 seeds.
* Recall alone can be gamed: calling everything missing scores 1.00. The false-missing
  rate (present items wrongly flagged), balanced accuracy and the scores of that trivial
  answer are therefore always reported.
* Thresholds are tuned the same way for every model: balanced accuracy on validation.
* Scores are also given per item, per kit and per arrangement.
* The split is fixed. Seeds only change the training.

## Layout

```
travel_helper/
  shotlist.py    plan the photos, import them from the phone
  splits.py      kit-level split, ablation subsets
  dataset.py     manifest, photo loading, synthetic images
  models.py      small CNN and pretrained ResNet-18
  detector.py    ClothingDetector and its three implementations
  evaluator.py   missing-item metrics, threshold tuning
  runner.py      experiments described by a JSON config
  plots.py       data figures and loss curves
configs/         one JSON file per experiment
demo/app.py      photo in, missing items out
tests/           pytest tests
results/         tables and figures (checkpoints stay local)
```

## Limitations

* Few garments per item are tested, so a score describes those garments, not all clothes.
* The standard deviation covers training randomness only, and the baseline has none.
* Validation photos are used both to choose the best epoch and to tune thresholds.
* Every kit is photographed on the same backgrounds.

## References

* PyTorch, *Transfer learning for computer vision*: https://pytorch.org/tutorials/beginner/transfer_learning_tutorial.html
* torchvision, ResNet-18 ImageNet weights: https://pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html
* PyTorch, *Reproducibility*: https://pytorch.org/docs/stable/notes/randomness.html
* scikit-learn, `LogisticRegression`: https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html
