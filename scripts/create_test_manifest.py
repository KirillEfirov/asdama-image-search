
import csv
import json
import random
import re

from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data"

POSITIVE_DIR = DATA_DIR / "test_images" / "positive"
NEGATIVE_DIR = DATA_DIR / "test_images" / "negative"

CATALOG_PATH = DATA_DIR / "catalog.json"
OUTPUT_PATH = DATA_DIR / "test_cases.csv"

SUPPORTED_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".webp"
}

RANDOM_SEED = 42


def load_catalog_articles():
    with CATALOG_PATH.open(encoding="utf-8") as file:
        catalog = json.load(file)

    return {
        str(product["article"])
        for product in catalog
    }


def find_images(directory):
    if not directory.exists():
        raise FileNotFoundError(
            f"Test directory not found: {directory}"
        )

    return sorted(
        path
        for path in directory.rglob("*")
        if path.is_file()
        and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )


def extract_article(filename):
    match = re.match(r"^(\d+)(?:_|-|\.)", filename)

    if not match:
        raise ValueError(
            f"Cannot extract article from filename: {filename}. "
            "Expected format: ARTICLE_review_01.jpg"
        )

    return match.group(1)


def assign_splits(groups):
    """
    Keep all photos of the same positive product
    in the same split to prevent data leakage.
    """

    keys = list(groups.keys())

    rng = random.Random(RANDOM_SEED)
    rng.shuffle(keys)

    calibration_count = len(keys) // 2

    if len(keys) >= 2:
        calibration_count = max(
            1,
            min(calibration_count, len(keys) - 1)
        )

    calibration_groups = set(
        keys[:calibration_count]
    )

    result = {}

    for key in keys:
        split = (
            "calibration"
            if key in calibration_groups
            else "holdout"
        )

        for row in groups[key]:
            result[row["image_path"]] = split

    return result


def main():
    catalog_articles = load_catalog_articles()

    positive_images = find_images(POSITIVE_DIR)
    negative_images = find_images(NEGATIVE_DIR)

    print("Positive images:", len(positive_images))
    print("Negative images:", len(negative_images))

    if not positive_images or not negative_images:
        raise ValueError(
            "Both positive and negative directories "
            "must contain images."
        )

    positive_groups = defaultdict(list)
    negative_groups = defaultdict(list)

    rows = []

    # Process positive images.
    for image_path in positive_images:
        article = extract_article(image_path.name)

        if article not in catalog_articles:
            raise ValueError(
                f"Positive image article {article} "
                "is missing from catalog.json"
            )

        row = {
            "image_path": image_path.relative_to(ROOT).as_posix(),
            "expected_article": article,
            "expected_in_catalog": "true",
        }

        rows.append(row)
        positive_groups[article].append(row)

    # Process negative images.
    for image_path in negative_images:
        row = {
            "image_path": image_path.relative_to(ROOT).as_posix(),
            "expected_article": "",
            "expected_in_catalog": "false",
        }

        rows.append(row)

        # One negative image represents one product.
        negative_groups[image_path.name].append(row)

    # Assign calibration / holdout splits.
    positive_splits = assign_splits(positive_groups)
    negative_splits = assign_splits(negative_groups)

    for row in rows:
        path = row["image_path"]

        row["split"] = (
            positive_splits[path]
            if row["expected_in_catalog"] == "true"
            else negative_splits[path]
        )

    # Save CSV.
    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with OUTPUT_PATH.open(
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "image_path",
                "expected_article",
                "expected_in_catalog",
                "split"
            ]
        )

        writer.writeheader()
        writer.writerows(rows)

    # Print summary.
    print("\n========== TEST MANIFEST ==========")
    print("Total images:", len(rows))
    print("Positive:", len(positive_images))
    print("Negative:", len(negative_images))

    for split in ("calibration", "holdout"):
        selected = [
            row for row in rows
            if row["split"] == split
        ]

        positives = sum(
            row["expected_in_catalog"] == "true"
            for row in selected
        )

        negatives = sum(
            row["expected_in_catalog"] == "false"
            for row in selected
        )

        print(
            f"{split}: {len(selected)} "
            f"(positive={positives}, negative={negatives})"
        )

    print("Output:", OUTPUT_PATH)
    print("===================================")


if __name__ == "__main__":
    main()

