# ASDAMA Image Search

Upload a photo of an ASDAMA toy and find out whether it is in a catalog of 115
products from Wildberries.

![Search result: a customer photo next to the catalog photo it was matched to](docs/search-example.png)

*The search photo (left) comes from a customer review. It is not in the catalog:
the toy is matched to a different picture, the shop photo on the right.*

The application gives one of three answers:

| Answer | Meaning |
|---|---|
| **Товар найден** (FOUND) | One product: its original catalog title, article, photo and link |
| **Точный товар определить не удалось** (AMBIGUOUS) | Up to three similar products to compare |
| **Подходящий товар не найден** (NOT_FOUND) | No suitable product in the catalog |

It runs on your own computer, with or without a graphics card. Photos are not
sent anywhere and no API keys are needed. The interface is in Russian.

This is a prototype. It does not recognize every toy: see
[Results](#results) and [Known limitations](#known-limitations).

## Quick start

Requires Python 3.11 or newer. Linux and macOS:

```bash
git clone https://github.com/KirillEfirov/asdama-image-search.git
cd asdama-image-search
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/build_index.py    # once, about 2 minutes on a CPU
streamlit run app.py
```

**[SETUP.md](SETUP.md)** has the full guide: Windows, a smaller CPU-only
installation, NVIDIA graphics cards and solutions to common problems.

## Usage

### Web interface

- **Поиск по фото**: drop a photo on the upload field or click an example. Your
  photo and the catalog photo are shown side by side with the verdict.
- **База товаров**: the whole catalog with a search by title or article, to
  check whether a toy is in the database.

The examples are the images in `data/demo_photos/`; add or replace files there
and reload the page.

### Command line

```bash
python scripts/search_image.py photo.jpg    # search without the web interface
python scripts/build_index.py               # rebuild the index
python -m pytest                            # automated tests
```

Evaluation on the labelled review photos:

```bash
python scripts/evaluate_test_set.py         # quality metrics
python scripts/compare_strategies.py        # comparison of search methods
python scripts/create_diagnostic_report.py  # data/diagnostic_report.html
```

To test your own photos, put them in `data/test_images/` and list them in
`data/test_cases.csv`.

The GPU is used when available. Set `ASDAMA_DEVICE=cpu` to force the CPU.

## Data

| Path | Content |
|---|---|
| `data/catalog.json` | Products: `article`, `title`, `url`, `images`, `source_image_url`. The cover is first in `images`, then the seller's gallery photos 2 and 3 |
| `data/catalog_images/` | Covers; `gallery/<article>/` has the gallery photos |
| `data/embeddings.npy`, `data/patch_colors.npy`, `data/embedding_metadata.json` | Generated index |
| `data/test_cases.csv` | Labels and splits of the test photos |
| `data/test_images/` | 51 customer review photos: 32 of catalog products, 19 of absent ones |
| `data/demo_photos/` | Example photos shown in the interface |
| `data/test_results.csv` | Latest evaluation, one row per image; `failed` marks problem cases |
| `data/candidates.csv`, `data/selected_products.csv` | All collected products and the 115 chosen ones |

Review photos are never indexed: `build_index.py` accepts only paths under
`catalog_images/`.

### Changing the catalog

The catalog is ready to use. To collect a new one, install the browser once with
`playwright install chromium` and run:

```bash
python scripts/collect_candidates.py                 # data/candidates.csv
python scripts/create_selection_page.py              # page for choosing products
python scripts/download_catalog.py                   # data/catalog.json and covers
python scripts/download_gallery.py --update-catalog  # gallery photos
python scripts/build_index.py
```

On the selection page, export the chosen products to `data/selected_products.csv`.

## Algorithm

1. Validate the image, apply EXIF rotation and resize it without cropping to
   about 336x448 pixels, keeping the aspect ratio.
2. DINOv2 ViT-S/14 produces one 384-dimensional vector per 14x14 patch. The
   attention of its CLS token shows which patches belong to the main object.
3. For each catalog photo the index stores the 192 patches with the highest
   attention (the toy rather than advertising text and background).
4. The query is processed twice: the first pass locates the toy, the image is
   cropped to that region (`ZOOM_SPREAD`), and the second pass describes the
   close-up. This matters when the toy is small in the frame.
5. Each query patch takes its best cosine match in a catalog photo, reduced if
   the two patches differ in colour (CIELAB). The average, weighted by the
   query's attention, is the similarity. A mirror image of the query is scored
   too and the better score is used, since a toy may face either way.
6. Photo scores are grouped by article (best photo wins), so candidates are
   always distinct products.
7. `src/classifier.py` makes the decision.

### Thresholds

Similarity is not a probability. The decision uses the best similarity and its
margin over the second product:

`evidence = similarity + margin`

| Result | Condition | Setting in `config.py` |
|---|---|---|
| NOT_FOUND | evidence < 0.54 and margin < 0.07 | `NOT_FOUND_EVIDENCE`, `CLEAR_MARGIN` |
| FOUND | evidence >= 0.65 and margin >= 0.07 | `FOUND_EVIDENCE`, `CLEAR_MARGIN` |
| AMBIGUOUS | everything else | |

A product that clearly leads all others is never rejected outright: a poor photo
(for example a toy in a plastic bag) lowers the similarity but not the lead.

They were set on the 51 labelled photos plus searches with the correct product
removed from the catalog. FOUND sits just above the highest-scoring wrong match,
so a wrong product is shown as certain as rarely as possible. Thresholds, colour
penalties and `ZOOM_SPREAD` need no index rebuild; `IMAGE_AREA`,
`REFERENCE_PATCHES` and `REFERENCE_PHOTOS` do.

## Experiments

Top-1 on the calibration split (16 positives), from `compare_strategies.py`:

| Strategy | Cover only | 3 photos |
|---|---:|---:|
| CLS embedding (baseline) | 12/16 | 12/16 |
| Patch matching, uniform weights | 5/16 | 5/16 |
| Patch matching, attention weights | 16/16 | 16/16 |
| + zoom to the toy | 15/16 | 15/16 |
| + mirror image | 16/16 | 15/16 |
| **+ colour** | 16/16 | **16/16** |

- Zoom, mirror and colour mainly separate the scores of right and wrong matches.
  Colour lowered the highest wrong match from 0.761 to 0.635.
- On all 51 photos, three catalog photos gave more correct FOUND results than
  the cover alone at zero false ones (22 against 18). Gallery photos from the
  fourth on are identical shop slides and are not downloaded.
- The larger ViT-B/14 model did not separate matches better.

## Results

All 51 labelled photos. They were used for tuning, so expect less on new photos:

| Metric | Result |
|---|---:|
| Positive Top-1 / Top-3 | 30/32 / 32/32 |
| Positive FOUND, correct product | 22/32 |
| Positive AMBIGUOUS, expected product shown | 6/32 |
| Positive NOT_FOUND (false rejection) | 4/32 |
| Positive FOUND, wrong product | 0/32 |
| Negative NOT_FOUND | 15/19 |
| Negative AMBIGUOUS | 4/19 |
| Negative FOUND (false acceptance) | 0/19 |

Independent check on 28 other review photos, scored once after the settings were
fixed. They were not kept, and many show products that are also in the set above:

| Metric | Before mirror, colour and gallery | Current |
|---|---:|---:|
| Positive Top-1 / Top-3 | 19/23 / 23/23 | 20/23 / 23/23 |
| Positive FOUND, correct product | 11/23 | 13/23 |
| Positive AMBIGUOUS, expected product shown | 6/23 | 5/23 |
| Positive NOT_FOUND (false rejection) | 6/23 | 5/23 |
| Negative NOT_FOUND / AMBIGUOUS / FOUND | 4 / 0 / 1 of 5 | 4 / 1 / 0 of 5 |

All splits in `test_cases.csv` have now been used in development. For the next
independent check collect new photos. Add rows by hand:
`create_test_manifest.py` reshuffles the splits when photos are added.

## Known limitations

- Roughly one catalog toy in five to eight is still reported as NOT_FOUND. Typical causes:
  a toy inside a plastic bag, very dark photos, several toys in the frame.
- The sets are small, so all percentages are rough, and zero false acceptances
  does not mean they never happen.
- Near-identical products (the two Siren Head figures, similar Minecraft
  figures) usually end up as AMBIGUOUS.
- Absent products that resemble a catalog product can be shown as AMBIGUOUS.
- Catalog photos are rendered advertising images, mostly from the front.

## Credits

- Image features: [DINOv2](https://github.com/facebookresearch/dinov2) by Meta AI.
- Product titles, product photos and customer review photos come from the ASDAMA
  pages on Wildberries and belong to their owners. This project is not affiliated with either.
