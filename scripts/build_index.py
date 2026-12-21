"""Build the search index from the catalog photos listed in catalog.json."""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import config
from src.embeddings import extract_patch_features, open_image
from src.model import EMBEDDING_DIM, MODEL_NAME, get_device, load_model

DATA_DIR = config.DATA_DIR


def load_catalog(path=config.CATALOG_PATH):
    products = json.loads(path.read_text(encoding="utf-8"))

    if not products:
        raise ValueError("Catalog is empty")

    articles = [product["article"] for product in products]
    if len(set(articles)) != len(articles):
        raise ValueError("Catalog contains duplicate articles")

    for product in products:
        for field in ("article", "title", "url", "images"):
            if not product.get(field):
                raise ValueError(f"Missing {field}: {product.get('article')}")
        for image in product["images"]:
            # Guard: test/review photos must never get into the index.
            if not image.startswith("catalog_images/") or ".." in image:
                raise ValueError(f"Not a catalog photo: {image}")

    return products


def main():
    products = load_catalog()
    device = get_device()
    model = load_model(device)

    embeddings, colors, items = [], [], []

    for index, product in enumerate(products, 1):
        for relative_path in product["images"][:config.REFERENCE_PHOTOS]:
            image = open_image(DATA_DIR / relative_path)
            features = extract_patch_features(model, image, device)
            top = features.weights.topk(config.REFERENCE_PATCHES).indices
            embeddings.append(features.patches[top].cpu().numpy().astype(np.float16))
            colors.append(features.colors[top].cpu().numpy().astype(np.float16))
            items.append({
                "article": product["article"],
                "title": product["title"],
                "url": product["url"],
                "image": relative_path,
            })
        print(f"[{index}/{len(products)}] {product['article']}")

    matrix = np.stack(embeddings)
    np.save(DATA_DIR / "embeddings.npy", matrix)
    np.save(DATA_DIR / "patch_colors.npy", np.stack(colors))
    (DATA_DIR / "embedding_metadata.json").write_text(
        json.dumps({
            "model": MODEL_NAME,
            "features": "attention-selected patch tokens",
            "embedding_dimension": EMBEDDING_DIM,
            "image_area": config.IMAGE_AREA,
            "photos_per_product": config.REFERENCE_PHOTOS,
            "patches_per_image": config.REFERENCE_PATCHES,
            "embedding_count": len(items),
            "products_count": len(products),
            "items": items,
        }, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(f"\nProducts: {len(products)}, photos: {len(items)}, "
          f"index: {matrix.shape} {matrix.dtype}, device: {device}")


if __name__ == "__main__":
    main()
