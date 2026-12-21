"""Turn ranked candidates into FOUND / AMBIGUOUS / NOT_FOUND."""

from dataclasses import dataclass

import config

FOUND = "FOUND"
AMBIGUOUS = "AMBIGUOUS"
NOT_FOUND = "NOT_FOUND"


@dataclass(frozen=True)
class Decision:
    status: str
    products: list      # one product, up to three candidates, or empty
    similarity: float   # of the best candidate; not a probability
    margin: float       # best minus second-best similarity


def classify(
    candidates,
    found_evidence=config.FOUND_EVIDENCE,
    not_found_evidence=config.NOT_FOUND_EVIDENCE,
    clear_margin=config.CLEAR_MARGIN,
):
    """`candidates` are distinct products sorted by descending similarity."""

    if not candidates:
        return Decision(NOT_FOUND, [], 0.0, 0.0)

    similarity = candidates[0]["similarity"]
    # A lone candidate has nothing to be compared with: treat it as a tie.
    runner_up = candidates[1]["similarity"] if len(candidates) > 1 else similarity
    margin = similarity - runner_up
    evidence = similarity + margin

    # A clear leader is never rejected outright, even when the photo is poor
    # (for example a toy in a plastic bag): it is shown as uncertain instead.
    if evidence < not_found_evidence and margin < clear_margin:
        return Decision(NOT_FOUND, [], similarity, margin)

    if evidence >= found_evidence and margin >= clear_margin:
        return Decision(FOUND, candidates[:1], similarity, margin)

    return Decision(AMBIGUOUS, candidates[:3], similarity, margin)
