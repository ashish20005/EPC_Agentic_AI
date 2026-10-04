"""Reciprocal Rank Fusion of the edit, embedding and schema-context rankings.

Called by retriever.retrieve_relevant_values after candidates are scored.
"""

from __future__ import annotations


from app.value_retrieval.models import (
    RetrievedCandidate,
)


# Reciprocal Rank Fusion configuration.
RRF_CONSTANT = 60.0


EDIT_RANK_WEIGHT = 0.30


EMBEDDING_RANK_WEIGHT = 0.30


SCHEMA_RANK_WEIGHT = 0.40


def assign_ranks(
    candidates: list[RetrievedCandidate],
) -> None:
    """
    Assign independent ranks for edit distance,
    embeddings and schema context.
    """

    edit_order = sorted(
        range(len(candidates)),
        key=lambda index: candidates[index].edit_similarity,
        reverse=True,
    )

    embedding_order = sorted(
        range(len(candidates)),
        key=lambda index: candidates[index].embedding_similarity,
        reverse=True,
    )

    schema_order = sorted(
        range(len(candidates)),
        key=lambda index: candidates[index].schema_context_score,
        reverse=True,
    )

    for rank, candidate_index in enumerate(
        edit_order,
        start=1,
    ):
        candidates[candidate_index].edit_rank = rank

    for rank, candidate_index in enumerate(
        embedding_order,
        start=1,
    ):
        candidates[candidate_index].embedding_rank = rank

    for rank, candidate_index in enumerate(
        schema_order,
        start=1,
    ):
        candidates[candidate_index].schema_rank = rank


def reciprocal_rank(
    rank: int,
) -> float:
    """
    Convert a rank into a Reciprocal Rank Fusion score.
    """

    return 1.0 / (RRF_CONSTANT + rank)


def calculate_rank_fusion(
    candidates: list[RetrievedCandidate],
) -> None:
    """
    Fuse the edit, embedding and schema rankings.
    """

    if not candidates:
        return

    raw_scores: list[float] = []

    for candidate in candidates:
        raw_score = (
            EDIT_RANK_WEIGHT * reciprocal_rank(candidate.edit_rank)
            + EMBEDDING_RANK_WEIGHT * reciprocal_rank(candidate.embedding_rank)
            + SCHEMA_RANK_WEIGHT * reciprocal_rank(candidate.schema_rank)
        )

        raw_scores.append(raw_score)

    maximum_score = max(raw_scores)

    if maximum_score <= 0:
        return

    for candidate, raw_score in zip(
        candidates,
        raw_scores,
        strict=True,
    ):
        candidate.combined_rank_score = raw_score / maximum_score
