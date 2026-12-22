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
Each item has its own colour there, which is ideal for a colour histogram; the main model for
real photos is the pretrained ResNet-18 described under "Models".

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

Count your clothes first: the plan fixes the split and cannot change afterwards. Eight kits
need 64 different items, six kits need 48. More kits with fewer photos each are better than
fewer kits with more photos, because the models must learn clothes, not one shirt.

A **kit** is one of each of the eight items. No garment belongs to two kits, and socks
and shoes count as one pair. All photos of a kit are in the same split, so the models
are tested on garments they have never seen.

**1. Plan.** Six kits from known owners and two from an owner who never appears in training:

```powershell
.\.venv\Scripts\python.exe -m travel_helper.shotlist plan --known-kits 6 --unseen-kits 2 --photos-per-kit 24
```

This writes `data/photos/index.csv` (labels, split and conditions) and
`data/photos/shot_sheet.html`, the checklist to follow. With six kits, use
`--known-kits 5 --unseen-kits 1 --val-kits 1 --test-kits 2 --photos-per-kit 24`.

**2. Shoot.** Follow the sheet in order, one photo per line: all kits in daylight, then all
kits by lamp. Retake a photo if someone could not name every item from it, and delete the bad
one at once. Do one kit and import it before shooting the others. iPhone users: Settings > Camera > Formats > Most
Compatible, so that photos are JPEG.

**3. Import** each kit and light from its own folder. Photos are matched in the order they
were taken, so the number must be exact. The copies are resized and carry no location or
other metadata. Then open `data/photos/check_kit1.html` and compare photos and labels:

```powershell
.\.venv\Scripts\python.exe -m travel_helper.shotlist import --kit kit1 --light daylight --folder C:\path\to\kit1_daylight
.\.venv\Scripts\python.exe -m travel_helper.shotlist check
```

**4. Train and compare on validation**, as often as needed. Photos not taken yet are skipped:

```powershell
.\.venv\Scripts\python.exe -m travel_helper.runner --config configs\real.json
```

**5. Test once**, when every setting is fixed. A run with missing test photos, or a second
final run on the same photos, is refused:

```powershell
.\.venv\Scripts\python.exe -m travel_helper.runner --config configs\real.json --final
```

This writes `results/real_final.json` and one `results/real_final_errors_<model>.csv` per
model: every wrong item, most confident first, with an empty `likely_cause` column to fill in.

**6. Figures and demo:**

```powershell
.\.venv\Scripts\python.exe -m travel_helper.plots --config configs\real.json --report results\real_final.json
.\.venv\Scripts\python.exe demo\app.py --checkpoint results\checkpoints\cnn_s0.pt --image photo.jpg --items t_shirt,socks,shoes --save answer.png
```

**Web demo:** take or upload a photo and tick the trip list in a browser page:

```powershell
.\.venv\Scripts\python.exe demo\web.py --checkpoint results\checkpoints\cnn_s0.pt
```

Then open http://localhost:8000. To use a phone on the same Wi-Fi, add `--host 0.0.0.0` and open
`http://<this computer's address>:8000` on the phone. Windows may ask to allow Python through the firewall.

## Models

All detectors share the interface of the abstract class `ClothingDetector` and are chosen
by name in the JSON config.

| Config label | Class | What learns |
| --- | --- | --- |
| `baseline` | `FrozenFeatureDetector` | a logistic regression per item on frozen ResNet-18 features |
| `cnn` | `PackedClothesCNN` | a new head on ResNet-18, then the head and the last block |
| `cnn_flat_only`, `cnn_mixed_same_size` | `PackedClothesCNN` | the same, on equally many flat or mixed photos (ablation) |
| `color_histogram` | `ColorHistogramDetector` | a logistic regression per item on colour histograms (synthetic data) |

The baseline's regularisation is chosen on validation, like the network's best epoch.
`quarter_turns` in the config also trains on photos turned by 90 degrees. It is off; if clothes
lie in every direction in the photos, compare both settings on validation.

## Evaluation

An item is missing when it is on the list but not detected:
`predicted_missing = packing_list & (1 - y_pred)`.

* **Goal, from the proposal:** missing-item recall of at least 0.80 and at least 15 points
  above the baseline, averaged over the items and over 3 seeds.
* Recall alone can be gamed: calling everything missing scores 1.00. The false-missing
  rate (present items wrongly flagged), balanced accuracy and the scores of that trivial
  answer are therefore always reported.
* On real photos every model gets one threshold, tuned for balanced accuracy on validation. One
  per item would fit the one or two validation garments of that item. The synthetic images have
  no garments, so each item has its own threshold there.
* The share of photos that are entirely right, and of photos with at least one false alarm, show
  what a traveller would notice.
* Scores are also given per item, per kit, per item within a kit, and per arrangement.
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
demo/app.py      photo in, missing items out (command line)
demo/web.py      the same in a browser page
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
