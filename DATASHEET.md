# Data sheet

* **Source.** 44 photos taken by the team with a phone on 22 December 2026, in four shooting sessions of about 2 minutes. 1,000 photos from the public [Clothing dataset, small version](https://github.com/alexeygrigorev/clothing-dataset-small) by Alexey Grigorev, used for training only.
* **Licence and consent.** Our own clothes and photos, with no people or documents in view. Public photos: CC0 1.0.
* **Size.** 44 own photos (stored at 1024 px, metadata removed) and 1,000 public photos (stored at 320 px). A further 200 public photos, never used in training, form an extra test.
* **Labels.** One 0/1 label per item and photo. Labels were suggested from the photos, then checked by the team on the label page (`python -m travel_helper.labeler`); the team changed 2 of them. Public photos take their label from their class: t-shirt, pants (trousers), shorts, longsleeve (sweater), outwear (jacket), shoes; dresses, skirts and hats match none.
* **Known limitation.** The same garments appear in many photos, so the test photos contain garments also seen in training. Every photo has the same floor and lamp light.

## Details

* **Items, in label order:** `t_shirt, trousers, shorts, sweater, jacket, socks, underwear, shoes`. No photo contains underwear, so it is left off the scored list (`packing_list` in `configs/real.json`). Socks and shoes count as one pair; boots and sandals count as shoes.
* **Split:** by shooting session, fixed with seed 0 before any training: sessions 2 and 4 for training (23 photos), session 1 for validation (12), session 3 for test (9). Public photos only join training. Stored in the `split` column of `data/photos/index.csv`.
* **Conditions recorded:** session, background, light, arrangement (34 overlapping, 10 flat).
* **Storage:** photos stay on the team's computers; only the list with labels and split (`data/photos/index.csv`) is in the repository. The test photos were used once; `data/photos/index.test_used.txt` records it.

## Synthetic images

`generate_smoke_data` draws coloured rectangles on a grey background with light noise, one position and colour per item. They only test that the code runs.
