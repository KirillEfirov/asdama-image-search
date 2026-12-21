"""Catalog index loading and product ranking."""

import json
from typing import NamedTuple

import numpy as np
import torch
from PIL import ImageOps

import config
from src.embeddings import crop_to_object, extract_patch_features


COLOR_SCALE = 60.0  # CIELAB distance treated as "completely different"


class CatalogIndex(NamedTuple):
    embeddings: torch.Tensor  # (photos, patches, 384)
    colors: torch.Tensor      # (photos, patches, 3), CIELAB
    items: list               # one metadata record per photo


def load_index(data_dir=config.DATA_DIR, device="cpu"):
    """Load and validate the catalog index."""

    embeddings_path = data_dir / "embeddings.npy"
    colors_path = data_dir / "patch_colors.npy"
    metadata_path = data_dir / "embedding_metadata.json"

    for path in (embeddings_path, colors_path, metadata_path):
        if not path.is_file():
            raise FileNotFoundError(
                f"{path} not found. Run: python scripts/build_index.py"
            )

    embeddings = np.load(embeddings_path)
    colors = np.load(colors_path)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    items = metadata["items"]

    if embeddings.ndim != 3:
        raise ValueError(
            "Outdated or invalid index. Run: python scripts/build_index.py"
        )

    if metadata.get("image_area") != config.IMAGE_AREA:
        raise ValueError(
            "The index was built with another IMAGE_AREA. "
            "Run: python scripts/build_index.py"
        )

    if len(embeddings) != len(items):
        raise ValueError("Embedding and metadata counts do not match")

    if colors.shape != (*embeddings.shape[:2], 3):
        raise ValueError("Embedding and colour shapes do not match")

    if not (np.isfinite(embeddings).all() and np.isfinite(colors).all()):
        raise ValueError("Embeddings contain invalid values")

    embeddings = embeddings.astype(np.float32)

    # Stored as float16, hence the tolerance.
    if not np.allclose(np.linalg.norm(embeddings, axis=2), 1.0, atol=1e-2):
        raise ValueError("Embeddings are not normalized")

    return CatalogIndex(
        torch.from_numpy(embeddings).to(device),
        torch.from_numpy(colors.astype(np.float32)).to(device),
        items,
    )


def score_photos(
    query,
    index,
    color_penalty=config.COLOR_PENALTY,
    lightness_penalty=config.LIGHTNESS_PENALTY,
):
    """
    Similarity of the query Features to every catalog photo.

    Each query patch takes its best cosine match in the photo, reduced when the
    two patches differ in colour. The results are averaged using the attention
    weights, so background patches count little.
    """

    similarity, match = torch.einsum(
        "rpd,qd->rpq", index.embeddings, query.patches
    ).max(dim=1)

    matched = index.colors.gather(1, match[..., None].expand(-1, -1, 3))
    difference = (matched - query.colors) / COLOR_SCALE
    lightness = difference[..., 0].abs().clamp(max=1)
    color = difference[..., 1:].norm(dim=-1).clamp(max=1)

    return (
        similarity - color_penalty * color - lightness_penalty * lightness
    ) @ query.weights


def rank_products(scores, items, top_k=config.TOP_K):
    """Group photo scores by article (best photo wins) and sort products."""

    best = {}

    for item, score in zip(items, scores, strict=True):
        article = item["article"]
        if article not in best or score > best[article]["similarity"]:
            best[article] = {**item, "similarity": float(score)}

    ranked = sorted(
        best.values(), key=lambda item: item["similarity"], reverse=True
    )

    return ranked[:top_k]


def locate_toy(image, model, device):
    """Crop the photo to the object DINOv2 attends to."""

    whole = extract_patch_features(model, image, device)

    return crop_to_object(image, whole.weights)


def search_toy(toy, model, device, index, top_k=config.TOP_K):
    """Return the most similar catalog products for a close-up of the toy."""

    # The toy may face the other way than on the cover: also try a mirror image.
    scores = torch.maximum(*(
        score_photos(extract_patch_features(model, view, device), index)
        for view in (toy, ImageOps.mirror(toy))
    ))

    return rank_products(scores.tolist(), index.items, top_k)


def search_image(image, model, device, index, top_k=config.TOP_K):
    """Return the most similar catalog products for an RGB image."""

    toy = locate_toy(image, model, device)

    return search_toy(toy, model, device, index, top_k)
