"""Download the seller's gallery photos for every product in catalog.json.

Images come only from the product's own Wildberries gallery (never from
reviews). The cover that is already stored in the catalog is image #1, so the
download starts at #2. Only photos 1-3 show the product; from #4 on ASDAMA
galleries contain identical shop slides (trust, returns, certificate), which
would make every product match every other one, so they are not downloaded.

    python scripts/download_gallery.py                    # download only
    python scripts/download_gallery.py --update-catalog   # + add paths to catalog.json
"""

import argparse
import json
import shutil
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
CATALOG_PATH = DATA_DIR / "catalog.json"
BACKUP_PATH = DATA_DIR / "catalog.before_gallery.json"
GALLERY_DIR = DATA_DIR / "catalog_images" / "gallery"

HEADERS = {
    "User-Agent": "Mozilla/5.0 (X11; Linux x86_64)",
    "Referer": "https://www.wildberries.ru/",
}


def fetch(url):
    request = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(request, timeout=30) as response:
        return response.read()


def base_url(product):
    """https://basket-NN.wbbasket.ru/volX/partY/ARTICLE"""
    return product["source_image_url"].split("/images/")[0]


def download_product(product, max_images, delay):
    article = product["article"]
    base = base_url(product)
    card = json.loads(fetch(f"{base}/info/ru/card.json"))
    if str(card["nm_id"]) != article:
        raise ValueError(f"card.json belongs to article {card['nm_id']}")

    count = min(int(card["media"]["photo_count"]), max_images)
    target_dir = GALLERY_DIR / article
    paths = []

    for number in range(2, count + 1):
        path = target_dir / f"{number}.webp"
        if not path.exists():
            body = fetch(f"{base}/images/c516x688/{number}.webp")
            target_dir.mkdir(parents=True, exist_ok=True)
            path.write_bytes(body)
            time.sleep(delay)
        try:
            with Image.open(path) as image:
                image.load()
        except (OSError, SyntaxError) as error:
            path.unlink()
            raise ValueError(f"invalid image #{number}: {error}") from error
        paths.append(path.relative_to(DATA_DIR).as_posix())

    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-images", type=int, default=3,
                        help="use the first N gallery photos (cover included)")
    parser.add_argument("--delay", type=float, default=0.2)
    parser.add_argument("--update-catalog", action="store_true",
                        help="store the gallery paths in catalog.json")
    args = parser.parse_args()

    products = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
    failures = 0
    total = 0

    for index, product in enumerate(products, 1):
        try:
            gallery = download_product(product, args.max_images, args.delay)
        except (OSError, ValueError, KeyError, urllib.error.URLError) as error:
            failures += 1
            print(f"[{index}/{len(products)}] {product['article']}: FAILED {error}")
            continue
        total += len(gallery)
        # The cover always stays first; only gallery paths are replaced.
        product["images"] = [product["images"][0], *gallery]
        print(f"[{index}/{len(products)}] {product['article']}: {len(gallery)} photos")

    print(f"\nGallery photos: {total}, failed products: {failures}")

    if args.update_catalog:
        if not BACKUP_PATH.exists():
            shutil.copy2(CATALOG_PATH, BACKUP_PATH)
        CATALOG_PATH.write_text(
            json.dumps(products, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"Updated {CATALOG_PATH} (original kept in {BACKUP_PATH.name})")

    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
