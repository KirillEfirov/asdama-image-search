"""
Evaluate retrieval and the FOUND / AMBIGUOUS / NOT_FOUND decision.

    python scripts/evaluate_test_set.py                      # everything, saves the CSV
    python scripts/evaluate_test_set.py --split calibration  # use this while tuning

All current splits have been looked at during development. For an independent
check, add new photos under a new split name (see SPLITS) and score them once.
"""

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import config
from src.classifier import AMBIGUOUS, FOUND, NOT_FOUND, classify
from src.embeddings import open_image
from src.model import get_device, load_model
from src.search import load_index, search_image

TEST_CASES = config.DATA_DIR / "test_cases.csv"
OUTPUT = config.DATA_DIR / "test_results.csv"
# holdout_2 was collected after the search had been tuned on earlier feedback.
SPLITS = ("calibration", "holdout", "holdout_2")


def load_test_cases(path=TEST_CASES):
    with path.open(encoding="utf-8-sig", newline="") as file:
        cases = list(csv.DictReader(file))

    if not cases:
        raise ValueError("No test cases found")

    for case in cases:
        if not (ROOT / case["image_path"]).is_file():
            raise FileNotFoundError(case["image_path"])
        if case["expected_in_catalog"] not in ("true", "false"):
            raise ValueError("Invalid expected_in_catalog value")
        if case["split"] not in SPLITS:
            raise ValueError("Invalid split value")
        if case["expected_in_catalog"] == "true" and not case["expected_article"]:
            raise ValueError(f"Missing expected article: {case['image_path']}")

    return cases


def judge(expected, status, shown):
    """Name the outcome. `shown` are the articles displayed to the user."""

    if not expected:
        return {
            NOT_FOUND: "correct_rejection",
            AMBIGUOUS: "negative_ambiguous",
            FOUND: "false_acceptance",
        }[status]
    if status == NOT_FOUND:
        return "false_rejection"
    if status == FOUND:
        return "correct_found" if expected in shown else "wrong_product"
    return "ambiguous_with_expected" if expected in shown else "ambiguous_without_expected"


def evaluate_case(case, candidates):
    decision = classify(candidates)
    expected = case["expected_article"]
    articles = [item["article"] for item in candidates]
    outcome = judge(expected, decision.status,
                    [item["article"] for item in decision.products])

    return {
        **case,
        "status": decision.status,
        "outcome": outcome,
        "failed": outcome not in (
            "correct_rejection", "correct_found", "ambiguous_with_expected"
        ),
        "top1_article": articles[0],
        "top1_title": candidates[0]["title"],
        "top1_similarity": round(decision.similarity, 6),
        "margin": round(decision.margin, 6),
        "top1_correct": articles[0] == expected if expected else "",
        "top3_contains_expected": expected in articles if expected else "",
        "top3_candidates": json.dumps(
            [{key: item[key] for key in ("article", "title", "similarity")}
             for item in candidates],
            ensure_ascii=False,
        ),
    }


def print_metrics(name, results):
    positive = [row for row in results if row["expected_article"]]
    negative = [row for row in results if not row["expected_article"]]
    outcomes = Counter(row["outcome"] for row in results)

    def line(label, count, group):
        share = f"{count / len(group):.0%}" if group else "n/a"
        print(f"  {label:<44}{count}/{len(group)}  ({share})")

    print(f"\n{name.upper()}")
    line("Positive Top-1 accuracy", sum(r["top1_correct"] for r in positive), positive)
    line("Positive Top-3 recall", sum(r["top3_contains_expected"] for r in positive), positive)
    line("Positive FOUND, correct product", outcomes["correct_found"], positive)
    line("Positive FOUND, wrong product", outcomes["wrong_product"], positive)
    line("Positive AMBIGUOUS, expected is shown", outcomes["ambiguous_with_expected"], positive)
    line("Positive AMBIGUOUS, expected is missing", outcomes["ambiguous_without_expected"], positive)
    line("False rejections (positive NOT_FOUND)", outcomes["false_rejection"], positive)
    line("Negative rejection rate (NOT_FOUND)", outcomes["correct_rejection"], negative)
    line("Negative AMBIGUOUS", outcomes["negative_ambiguous"], negative)
    line("False acceptances (negative FOUND)", outcomes["false_acceptance"], negative)
    line("Ambiguous results, all images",
         sum(r["status"] == AMBIGUOUS for r in results), results)
    line("Exact decisions (right FOUND or NOT_FOUND)",
         outcomes["correct_found"] + outcomes["correct_rejection"], results)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--split", choices=(*SPLITS, "all"), default="all")
    args = parser.parse_args()

    cases = [case for case in load_test_cases() if args.split in ("all", case["split"])]
    device = get_device()
    index = load_index(device=device)
    model = load_model(device)

    results = []
    for case in cases:
        image = open_image(ROOT / case["image_path"])
        candidates = search_image(image, model, device, index)
        row = evaluate_case(case, candidates)
        results.append(row)
        print(f"{'FAIL' if row['failed'] else 'ok  '} {row['split']:<11} "
              f"{Path(row['image_path']).name:<28} {row['status']:<9} "
              f"sim={row['top1_similarity']:.3f} margin={row['margin']:.3f} "
              f"{row['outcome']}")

    print("\n========== EVALUATION SUMMARY ==========")
    for split in SPLITS:
        subset = [row for row in results if row["split"] == split]
        if subset:
            print_metrics(split, subset)

    if args.split == "all":
        with OUTPUT.open("w", encoding="utf-8-sig", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(results[0]))
            writer.writeheader()
            writer.writerows(results)
        print("\nDetailed results:", OUTPUT)

    print("\nPreliminary: the test set is small, one image moves a "
          "per-split metric by 6 to 20 points.")


if __name__ == "__main__":
    main()
