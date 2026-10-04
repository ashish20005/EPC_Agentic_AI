"""Bounding and table-context filtering of the raw LSH candidate pool.

The index-backed gathering functions stay in retriever.py because they read the
module-level value index; retriever.retrieve_relevant_values calls these helpers.
"""

from __future__ import annotations


from app.value_retrieval.models import (
    DatabaseValue,
)
from app.value_retrieval.phrases import (
    detect_referenced_tables,
    is_explicit_database_value_mention,
)
from app.value_retrieval.scoring import (
    calculate_edit_metrics,
)


MAX_LSH_CANDIDATES = 100


def limit_lsh_candidates_for_scoring(
    candidates: dict[
        str,
        tuple[DatabaseValue, str],
    ],
) -> dict[
    str,
    tuple[DatabaseValue, str],
]:
    """
    Bound the expensive edit/embedding scoring stage without first-hit bias.

    The raw LSH pool may contain more than MAX_LSH_CANDIDATES values after all
    phrases are scanned.  Keep the candidates whose best LSH-triggering phrase
    has the strongest lexical relation to the real database value.
    """

    if len(candidates) <= MAX_LSH_CANDIDATES:
        return candidates

    ranked_items = sorted(
        candidates.items(),
        key=lambda item: (
            calculate_edit_metrics(
                query_phrase=item[1][1],
                candidate_value=str(item[1][0].value),
            )[2],
            len(item[1][1].split()),
            len(item[1][1]),
        ),
        reverse=True,
    )

    return dict(ranked_items[:MAX_LSH_CANDIDATES])


def filter_candidates_by_table_context(
    question: str,
    candidates: dict[
        str,
        tuple[DatabaseValue, str],
    ],
) -> dict[
    str,
    tuple[DatabaseValue, str],
]:
    """
    Prefer candidates from explicitly referenced tables while preserving
    real database values explicitly named by the user.

    Table context remains a hard guard for fuzzy candidates so unrelated
    tables do not pollute grounding.  The only exception is an exact real
    database value that is literally present in the user's question.

    Example:
        "Tell me about Site preparation and excavation, its materials,
         contractor and purchase orders"

    The words "materials", "contractor" and "purchase orders" create
    table context, but the named activity belongs to construction_activities.
    The exact activity value must therefore survive this filter.
    """

    referenced_tables = detect_referenced_tables(question)

    if not referenced_tables:
        return candidates

    filtered_candidates: dict[
        str,
        tuple[DatabaseValue, str],
    ] = {}

    for value_id, candidate_data in candidates.items():
        database_value = candidate_data[0]

        belongs_to_referenced_table = database_value.table_name in referenced_tables

        explicitly_named_by_user = is_explicit_database_value_mention(
            question=question,
            database_value=database_value,
        )

        if belongs_to_referenced_table or explicitly_named_by_user:
            filtered_candidates[value_id] = candidate_data

    return filtered_candidates
