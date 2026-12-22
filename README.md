# Travel Helper

Travel Helper takes one photo of packed clothes and a packing list, and says which
items are **missing**. It knows eight items: `t_shirt, trousers, shorts, sweater,
jacket, socks, underwear, shoes`.

Public clothing data sets mostly show one garment, alone or worn. Here the clothes are
packed: folded, rolled and partly covering each other, in photos we take ourselves.

## Status

Done. The report is `report/report.pdf`.

Results on the 9 test photos (one shooting session, used once), mean ± std over 3 seeds:

| Model | Missing-item recall | False-missing rate | Balanced accuracy |
| --- | --- | --- | --- |
| Fine-tuned ResNet-18, own + 1,000 public photos | 0.20 ± 0.03 | 0.01 | 0.61 ± 0.04 |
| Fine-tuned ResNet-18, own photos only | 0.15 ± 0.04 | 0.01 | 0.61 ± 0.03 |
| Frozen ResNet-18 + logistic regression | 0.03 | 0.00 | 0.52 |
| Answer "everything missing" | 1.00 | 1.00 | 0.50 |

Recall is averaged over the 5 items missing in at least one test photo; the other two
columns pool all items on the list. The goal (recall of at least 0.80) was missed; the network
beat the baseline by 17 points. On 200 unused public photos of single garments, the same
network reaches a balanced accuracy of 0.96 (`results/public_test.json`): packing, not
recognising a garment, is the hard part. Full numbers: `results/real_final.json`.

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

The photos are not in the repository; `data/photos/index.csv` lists them with their labels,
session and split. To rerun, put the photos (`p01.jpg` to `p44.jpg`) in `data/photos/` and the
public set in `data/external/`:

```powershell
# public photos (CC0), then rebuild the 1,000-photo training sample as described in DATASHEET.md
curl.exe -L -o data\external\clothing-small.zip https://codeload.github.com/alexeygrigorev/clothing-dataset-small/zip/refs/heads/master

# check or correct labels in a browser (phones on the same Wi-Fi: add --host 0.0.0.0)
.\.venv\Scripts\python.exe -m travel_helper.labeler --manifest data\photos\index.csv --hide underwear

# train and compare on validation (as often as needed)
.\.venv\Scripts\python.exe -m travel_helper.runner --config configs\real.json

# final test, once: refused if data\photos\index.test_used.txt exists
.\.venv\Scripts\python.exe -m travel_helper.runner --config configs\real.json --final

# extra test on 200 unused public photos, figures
.\.venv\Scripts\python.exe -m travel_helper.extra_test
.\.venv\Scripts\python.exe -m travel_helper.plots --config configs\real.json --report results\real_final.json
```

For a new photo set, `python -m travel_helper.shotlist plan` writes a shot list that fixes
each photo's items before it is taken, and `shotlist import` attaches the phone photos to it.

## Models

All detectors share the interface of the abstract class `ClothingDetector` and are chosen
by name in the JSON config.

| Config label | Class | What learns |
| --- | --- | --- |
| `baseline` | `FrozenFeatureDetector` | a logistic regression per item on frozen ResNet-18 features |
| `cnn` | `PackedClothesCNN` | a new head on ResNet-18, then the head and the last block |
| `cnn_own_photos_only` | `PackedClothesCNN` | the same, trained on our photos alone (ablation) |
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
* Scores are also given per item, per kit or session, and per arrangement.
* The split is fixed. Seeds only change the training.

## Layout

```
travel_helper/
  shotlist.py    plan the photos, import them from the phone
  splits.py      split by kit or session, ablation subsets
  dataset.py     manifest, photo loading, synthetic images
  models.py      small CNN and pretrained ResNet-18
  detector.py    ClothingDetector and its three implementations
  evaluator.py   missing-item metrics, threshold tuning
  runner.py      experiments described by a JSON config
  plots.py       data figures and loss curves
configs/         one JSON file per experiment
demo/app.py      photo in, missing items out (command line)
demo/web.py      the same in a browser page
travel_helper/labeler.py     label checking page
travel_helper/extra_test.py  test on unused public photos
tests/           pytest tests
results/         tables and figures (checkpoints stay local)
```

## Limitations

* 44 own photos in one room and light; the same garments appear in training and test photos.
* Validation photos almost never miss trousers, socks, shoes, jackets or sweaters, so the
  thresholds were tuned with little to find and the network rarely calls an item missing.
* The standard deviation covers training randomness only; the baseline has none.
* Public photos show single garments; long-sleeved tops stand in for sweaters.

## References

* PyTorch, *Transfer learning for computer vision*: https://pytorch.org/tutorials/beginner/transfer_learning_tutorial.html
* torchvision, ResNet-18 ImageNet weights: https://pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html
* PyTorch, *Reproducibility*: https://pytorch.org/docs/stable/notes/randomness.html
* scikit-learn, `LogisticRegression`: https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html
