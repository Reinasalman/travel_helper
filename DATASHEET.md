# Data sheet

**State: no real photos yet.** Update the lines marked TODO once they are taken.

* **Source.** Photos of our own packed clothes, taken with our phones for this project. TODO: dates, phones.
* **Licence and consent.** Our own photos, with no people and no personal documents in view. TODO: ask every clothes owner for their agreement and record it here.
* **Size.** Planned: 192 photos, 8 kits of 8 items, 24 photos per kit. TODO: photos actually taken, and why this differs from the 300 in the proposal.
* **Labels.** One 0/1 presence label per item. A random shot list decides the items before each photo, and a second team member rechecks 30 photos. TODO: number of corrections.
* **Known limitation.** Few garments per item and the same three backgrounds for every kit.

## Details

* **Items, in label order:** `t_shirt, trousers, shorts, sweater, jacket, socks, underwear, shoes`. Socks and shoes count as one pair, present if at least one is visible.
* **Visibility rule:** a photo is retaken unless a person could name every present item from it (about a quarter visible).
* **Split:** by kit, fixed with seed 0 before any photo is taken: 4 kits for training, 2 for validation, 2 for test. The test kits belong to an owner who is not in training.
* **Conditions recorded:** owner, kit, background (3), light (2), arrangement (a third flat, the rest overlapping).
* **Preprocessing:** photos are turned upright, reduced to at most 1024 pixels, and stripped of metadata such as location when imported. Models read them resized to 224 x 224, which changes the proportions slightly.
* **Storage:** photos stay on our computers; only the list with labels and split (`data/photos/index.csv`) is in the repository.

## Synthetic images

`generate_smoke_data` draws coloured rectangles on a grey background with light noise, one
position and colour per item. They only test that the code runs, and no score on them is a
result about clothes.
