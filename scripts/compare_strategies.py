"""
Compare feature strategies on the CALIBRATION split (holdout is never read).

Each calibration positive is also searched with its own product removed from
the catalog, which gives extra "product is absent" examples.
Prints evidence = similarity + margin, the value used by src/classifier.py.
"""

import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from torchvision import transforms

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import config
from scripts.build_index import load_catalog
from scripts.evaluate_test_set import load_test_cases
from src.embeddings import crop_to_object, extract_patch_features, open_image
from src.model import get_device, load_model
from src.search import CatalogIndex, rank_products, score_photos

BASELINE_PREPROCESS = transforms.Compose([
    transforms.Resize(256, interpolation=Image.Resampling.BICUBIC),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
])


def main():
    device = get_device()
    model = load_model(device)
    items = [
        {"article": product["article"], "image": image}
        for product in load_catalog() for image in product["images"]
    ]
    covers = [Path(item["image"]).parent.name == "catalog_images" for item in items]
    cases = [case for case in load_test_cases() if case["split"] == "calibration"]

    @torch.inference_mode()
    def cls_embedding(path):
        pixels = BASELINE_PREPROCESS(open_image(path)).unsqueeze(0).to(device)
        return F.normalize(model(pixels), dim=1)[0]

    def reference(path):
        features = extract_patch_features(model, open_image(path), device)
        top = features.weights.topk(config.REFERENCE_PATCHES).indices
        return features.patches[top], features.colors[top]

    def query_views(path):
        """Features of the whole photo, the zoomed toy and its mirror image."""
        image = open_image(path)
        whole = extract_patch_features(model, image, device)
        toy = crop_to_object(image, whole.weights)
        return whole, *(extract_patch_features(model, view, device)
                        for view in (toy, ImageOps.mirror(toy)))

    paths = [config.DATA_DIR / item["image"] for item in items]
    cls_index = torch.stack([cls_embedding(path) for path in paths])
    patches, colors = zip(*(reference(path) for path in paths))
    index = CatalogIndex(torch.stack(patches), torch.stack(colors), items)

    queries = [
        (cls_embedding(ROOT / case["image_path"]), *query_views(ROOT / case["image_path"]))
        for case in cases
    ]
    positives = sum(case["expected_in_catalog"] == "true" for case in cases)

    def shape(view):
        return score_photos(view, index, 0, 0)

    strategies = {
        "CLS (baseline)": lambda q: cls_index @ q[0],
        "Patches, uniform weights": lambda q: shape(
            q[1]._replace(weights=torch.full_like(q[1].weights, 1 / len(q[1].weights)))),
        "Patches, attention weights": lambda q: shape(q[1]),
        "+ zoom": lambda q: shape(q[2]),
        "+ zoom, mirror": lambda q: torch.maximum(shape(q[2]), shape(q[3])),
        "+ zoom, mirror, colour": lambda q: torch.maximum(
            score_photos(q[2], index), score_photos(q[3], index)),
    }

    def evidence(ranked):
        return 2 * ranked[0]["similarity"] - ranked[1]["similarity"]

    print(f"\n{'strategy':<28}{'photos':<8}{'top-1':<7}{'top-3':<7}"
          "evidence: lowest correct positive / highest negatives")
    for name, score in strategies.items():
        for label, mask in (("cover", covers), ("all", [True] * len(items))):
            top1 = top3 = 0
            positive, negative = [], []
            for case, query in zip(cases, queries):
                expected = case["expected_article"]
                pairs = [(item, value) for item, value, use
                         in zip(items, score(query).tolist(), mask) if use]
                ranked = rank_products([v for _, v in pairs], [i for i, _ in pairs],
                                       top_k=len(pairs))
                if expected:
                    top1 += ranked[0]["article"] == expected
                    top3 += expected in [item["article"] for item in ranked[:3]]
                    if ranked[0]["article"] == expected:
                        positive.append(evidence(ranked))
                    ranked = [r for r in ranked if r["article"] != expected]
                negative.append(evidence(ranked))
            worst = ", ".join(f"{v:.3f}" for v in sorted(negative, reverse=True)[:3])
            print(f"{name:<28}{label:<8}{f'{top1}/{positives}':<7}{f'{top3}/{positives}':<7}"
                  f"{min(positive, default=float('nan')):.3f} / {worst}")


if __name__ == "__main__":
    main()
