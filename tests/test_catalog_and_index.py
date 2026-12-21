import json

import numpy as np
import pytest

import config
from scripts.build_index import load_catalog
from src.search import load_index


def write_index(directory, embeddings, items, **metadata):
    np.save(directory / "embeddings.npy", embeddings)
    np.save(directory / "patch_colors.npy", np.zeros((*embeddings.shape[:2], 3)))
    document = {"image_area": config.IMAGE_AREA, "items": items, **metadata}
    (directory / "embedding_metadata.json").write_text(json.dumps(document))


def unit_vectors(photos, patches=4, dim=8):
    vectors = np.random.default_rng(0).normal(size=(photos, patches, dim))
    return (vectors / np.linalg.norm(vectors, axis=2, keepdims=True)).astype(np.float16)


def test_real_catalog_is_valid():
    products = load_catalog()
    assert len(products) == 115
    for product in products:
        for image in product["images"]:
            assert (config.DATA_DIR / image).is_file(), image


def test_real_index_matches_catalog():
    if not (config.DATA_DIR / "embeddings.npy").is_file():
        pytest.skip("index is not built")
    embeddings, _, items = load_index()
    titles = {p["article"]: p["title"] for p in load_catalog()}
    assert len(embeddings) == len(items)
    assert {item["article"]: item["title"] for item in items} == titles


def test_catalog_rejects_review_photos(tmp_path):
    path = tmp_path / "catalog.json"
    path.write_text(json.dumps([{
        "article": "1", "title": "t", "url": "u",
        "images": ["test_images/positive/1.webp"],
    }]))
    with pytest.raises(ValueError, match="Not a catalog photo"):
        load_catalog(path)


def test_load_index_returns_consistent_data(tmp_path):
    write_index(tmp_path, unit_vectors(2), [{"article": "a"}, {"article": "b"}])
    embeddings, colors, items = load_index(tmp_path)
    assert embeddings.shape == (2, 4, 8)
    assert colors.shape == (2, 4, 3)
    assert len(items) == 2


def test_load_index_rejects_count_mismatch(tmp_path):
    write_index(tmp_path, unit_vectors(2), [{"article": "a"}])
    with pytest.raises(ValueError, match="counts do not match"):
        load_index(tmp_path)


def test_load_index_rejects_unnormalized_vectors(tmp_path):
    write_index(tmp_path, unit_vectors(1) * 3, [{"article": "a"}])
    with pytest.raises(ValueError, match="not normalized"):
        load_index(tmp_path)


def test_load_index_rejects_other_image_area(tmp_path):
    write_index(tmp_path, unit_vectors(1), [{"article": "a"}], image_area=1)
    with pytest.raises(ValueError, match="IMAGE_AREA"):
        load_index(tmp_path)


def test_missing_index_explains_how_to_build_it(tmp_path):
    with pytest.raises(FileNotFoundError, match="build_index.py"):
        load_index(tmp_path)


def test_load_index_rejects_mismatched_colors(tmp_path):
    write_index(tmp_path, unit_vectors(2), [{"article": "a"}, {"article": "b"}])
    np.save(tmp_path / "patch_colors.npy", np.zeros((1, 4, 3)))
    with pytest.raises(ValueError, match="colour shapes"):
        load_index(tmp_path)
