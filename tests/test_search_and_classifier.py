import pytest
import torch
import torch.nn.functional as F

from scripts.evaluate_test_set import judge
from src.classifier import AMBIGUOUS, FOUND, NOT_FOUND, classify
from src.embeddings import Features
from src.search import CatalogIndex, rank_products, score_photos

LIMITS = {"found_evidence": 0.74, "not_found_evidence": 0.655, "clear_margin": 0.05}


def items(*articles):
    return [{"article": a, "title": f"title {a}", "image": f"{i}.webp"}
            for i, a in enumerate(articles)]


def candidates(*similarities):
    return [{"article": str(i), "similarity": s} for i, s in enumerate(similarities)]


def test_ranking_is_descending():
    ranked = rank_products([0.2, 0.9, 0.5], items("a", "b", "c"))
    assert [r["article"] for r in ranked] == ["b", "c", "a"]


def test_photos_are_grouped_by_article_using_the_best_one():
    ranked = rank_products([0.3, 0.8, 0.5], items("a", "a", "b"))
    assert [(r["article"], r["similarity"]) for r in ranked] == [("a", 0.8), ("b", 0.5)]
    assert ranked[0]["image"] == "1.webp"


def test_top3_are_distinct_products():
    ranked = rank_products([0.9, 0.89, 0.88, 0.7, 0.6, 0.5], items("a", "a", "a", "b", "c", "d"))
    assert [r["article"] for r in ranked] == ["a", "b", "c"]


def test_scores_and_metadata_must_have_equal_length():
    with pytest.raises(ValueError):
        rank_products([0.1], items("a", "b"))


def score(query, weights, catalog, query_colors=None, catalog_colors=None):
    if query_colors is None:
        query_colors = torch.zeros(len(query), 3)
    if catalog_colors is None:
        catalog_colors = torch.zeros(*catalog.shape[:2], 3)
    index = CatalogIndex(catalog, catalog_colors, [])
    return score_photos(Features(query, weights, query_colors), index, 0.2, 0.1)


def test_identical_photo_scores_one():
    photos = F.normalize(torch.randn(3, 6, 16, generator=torch.manual_seed(0)), dim=2)
    scores = score(photos[1], torch.full((6,), 1 / 6), photos)
    assert scores.argmax() == 1
    assert scores[1].item() == pytest.approx(1.0, abs=1e-5)


def test_low_weight_patches_barely_affect_the_score():
    toy, background = torch.eye(4)[0], torch.eye(4)[1]
    catalog = torch.stack([toy.repeat(2, 1), background.repeat(2, 1)])
    scores = score(torch.stack([toy, background]), torch.tensor([0.9, 0.1]), catalog)
    assert scores.tolist() == pytest.approx([0.9, 0.1])


def test_same_shape_in_another_colour_scores_lower():
    shape = torch.eye(4)[:1]
    red, blue = [50.0, 60.0, 0.0], [50.0, 0.0, -60.0]
    scores = score(shape, torch.ones(1), shape.repeat(2, 1, 1),
                   torch.tensor([red]), torch.tensor([[red], [blue]]))
    assert scores.tolist() == pytest.approx([1.0, 0.8])


def test_found():
    decision = classify(candidates(0.70, 0.60, 0.50), **LIMITS)
    assert decision.status == FOUND
    assert [p["article"] for p in decision.products] == ["0"]


def test_ambiguous_between_thresholds():
    decision = classify(candidates(0.68, 0.66, 0.65), **LIMITS)
    assert decision.status == AMBIGUOUS
    assert len(decision.products) == 3


def test_near_tie_is_ambiguous_even_with_high_similarity():
    assert classify(candidates(0.95, 0.94, 0.5), **LIMITS).status == AMBIGUOUS


def test_single_candidate_is_never_found():
    assert classify(candidates(0.95), **LIMITS).status == AMBIGUOUS


def test_ambiguous_shows_at_most_three():
    assert len(classify(candidates(0.8, 0.79, 0.78, 0.77), **LIMITS).products) == 3


@pytest.mark.parametrize("similarities", [(0.60, 0.59, 0.58), (0.3, 0.28), ()])
def test_not_found_returns_no_products(similarities):
    decision = classify(candidates(*similarities), **LIMITS)
    assert decision.status == NOT_FOUND
    assert decision.products == []


def test_clear_leader_with_low_similarity_is_ambiguous():
    assert classify(candidates(0.39, 0.31, 0.30), **LIMITS).status == AMBIGUOUS


def test_thresholds_are_configurable():
    ranked = candidates(0.60, 0.50)
    assert classify(ranked, **LIMITS).status == AMBIGUOUS
    assert classify(ranked, **{**LIMITS, "found_evidence": 0.69}).status == FOUND
    strict = {**LIMITS, "not_found_evidence": 0.71, "clear_margin": 0.11}
    assert classify(ranked, **strict).status == NOT_FOUND


@pytest.mark.parametrize("expected, status, shown, outcome", [
    ("a", FOUND, ["a"], "correct_found"),
    ("a", FOUND, ["b"], "wrong_product"),
    ("a", AMBIGUOUS, ["b", "a"], "ambiguous_with_expected"),
    ("a", AMBIGUOUS, ["b"], "ambiguous_without_expected"),
    ("a", NOT_FOUND, [], "false_rejection"),
    ("", FOUND, ["a"], "false_acceptance"),
    ("", AMBIGUOUS, ["a"], "negative_ambiguous"),
    ("", NOT_FOUND, [], "correct_rejection"),
])
def test_evaluation_outcomes(expected, status, shown, outcome):
    assert judge(expected, status, shown) == outcome
