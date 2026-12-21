
import csv
import json

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

with open(DATA / "test_cases.csv", encoding="utf-8-sig") as f:
    cases = {
        row["image_path"]: row
        for row in csv.DictReader(f)
    }

with open(DATA / "test_results.csv", encoding="utf-8-sig") as f:
    results = list(csv.DictReader(f))

print("\n========== POSITIVE FAILURES ==========")

for row in results:
    if row["expected_in_catalog"] != "true":
        continue

    expected = row["expected_article"]
    predicted = row["top1_article"]

    candidates = json.loads(row["top3_candidates"])

    top1_correct = predicted == expected
    top3_correct = any(
        item["article"] == expected
        for item in candidates
    )

    if top1_correct:
        continue

    print(f"\nImage: {row['image_path']}")
    print(f"Expected: {expected}")
    print(f"Top 1: {predicted}")
    print(f"Similarity: {row['top1_similarity']}")
    print(f"Expected in Top 3: {top3_correct}")

    print("Candidates:")

    for candidate in candidates:
        marker = (
            " <-- EXPECTED"
            if candidate["article"] == expected
            else ""
        )

        print(
            f"  {candidate['article']} | "
            f"{candidate['similarity']:.4f} | "
            f"{candidate['title']}{marker}"
        )


print("\n========== NEGATIVE OUTLIERS ==========")

negative_results = [
    row for row in results
    if row["expected_in_catalog"] == "false"
]

negative_results.sort(
    key=lambda row: float(row["top1_similarity"]),
    reverse=True
)

for row in negative_results:
    candidates = json.loads(row["top3_candidates"])

    print(f"\nImage: {row['image_path']}")
    print(f"Nearest similarity: {row['top1_similarity']}")

    for candidate in candidates:
        print(
            f"  {candidate['article']} | "
            f"{candidate['similarity']:.4f} | "
            f"{candidate['title']}"
        )
