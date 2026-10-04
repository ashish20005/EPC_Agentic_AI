"""Per-candidate scores for value retrieval: lexical (edit/prefix), embedding and schema context.

Also holds the strong-entity-grounding checks. Used by candidates, retriever and
(through the retriever facade) the Alpha-SQL action executor.
"""

from __future__ import annotations


import numpy as np
from rapidfuzz.distance import Levenshtein

from app.value_retrieval.index import (
    normalize_value_text,
)
from app.value_retrieval.models import (
    DatabaseValue,
    RetrievedCandidate,
)
from app.container import get_embedder
from app.domain.catalog import (  # noqa: F401  (schema knowledge, plan step 3.5)
    ENTITY_NAME_COLUMNS,
)
from app.value_retrieval.phrases import (
    detect_referenced_tables,
    expand_schema_tokens,
    tokenize_text,
)


def calculate_token_prefix_similarity(
    query_phrase: str,
    candidate_value: str,
) -> float:
    """
    Score natural token-prefix abbreviations.

    Example:

        solar comp
        SolarEdge Components

    maps as:

        solar -> solaredge
        comp  -> components

    This complements Levenshtein distance instead of replacing it.
    """

    query_tokens = normalize_value_text(query_phrase).split()

    candidate_tokens = normalize_value_text(candidate_value).split()

    if not query_tokens or not candidate_tokens:
        return 0.0

    # Prefix matching is specifically an abbreviation signal.  A single word
    # such as "solar" is far too broad: it would make both
    # "SolarEdge Components" and "Solar plant foundation works" look like
    # perfect matches.  Require at least two meaningful query tokens before
    # granting the prefix-abbreviation boost.  Single-token phrases still use
    # normal Levenshtein + embedding similarity.
    if len(query_tokens) < 2:
        return 0.0

    matched = 0
    used_candidate_indexes: set[int] = set()

    for query_token in query_tokens:
        for index, candidate_token in enumerate(candidate_tokens):
            if index in used_candidate_indexes:
                continue

            # Exact short tokens such as PV/PO are useful when they occur as
            # part of a multi-token entity phrase, but are too broad to use as
            # standalone prefix evidence.
            if len(query_token) < 3:
                if query_token == candidate_token:
                    matched += 1
                    used_candidate_indexes.add(index)
                    break
                continue

            # Normal abbreviation: ``reinf`` -> ``reinforcement``.
            if candidate_token.startswith(query_token):
                matched += 1
                used_candidate_indexes.add(index)
                break

            # Tolerate one extra trailing character in the user's abbreviated
            # token, e.g. ``barr`` -> ``bar``.  Restrict this to a one-character
            # difference so broad reverse-prefix matches do not become hard
            # grounding evidence.
            if (
                len(candidate_token) >= 3
                and query_token.startswith(candidate_token)
                and len(query_token) - len(candidate_token) <= 1
            ):
                matched += 1
                used_candidate_indexes.add(index)
                break

            # Multi-token entity names often contain BOTH a spelling typo and
            # an abbreviation, e.g. ``safear indust`` ->
            # ``SafeGear Industrial``. Whole-token Levenshtein works there.
            #
            # A harder but still common form is a typoed PREFIX abbreviation,
            # e.g. ``electrk sys`` -> ``ElectroTech Systems``. Comparing
            # ``electrk`` against the whole ``electrotech`` unfairly penalizes
            # all omitted suffix characters. Compare against a small window of
            # candidate prefixes around the query-token length as well. This is
            # still purely lexical, table-scoped, multi-token evidence; it does
            # not guess arbitrary database values or invoke another model.
            if len(query_token) >= 4 and len(candidate_token) >= 4:
                token_distance = Levenshtein.distance(
                    query_token,
                    candidate_token,
                )
                token_max_length = max(
                    len(query_token),
                    len(candidate_token),
                    1,
                )
                token_similarity = 1.0 - (token_distance / token_max_length)

                prefix_similarity = 0.0
                min_prefix_length = max(
                    3,
                    len(query_token) - 2,
                )
                max_prefix_length = min(
                    len(candidate_token),
                    len(query_token) + 2,
                )
                for prefix_length in range(
                    min_prefix_length,
                    max_prefix_length + 1,
                ):
                    candidate_prefix = candidate_token[:prefix_length]
                    prefix_distance = Levenshtein.distance(
                        query_token,
                        candidate_prefix,
                    )
                    prefix_max_length = max(
                        len(query_token),
                        len(candidate_prefix),
                        1,
                    )
                    prefix_similarity = max(
                        prefix_similarity,
                        1.0 - (prefix_distance / prefix_max_length),
                    )

                # Preserve the V12 whole-token typo tolerance (>= 0.75),
                # while requiring the stricter >= 0.80 threshold for the new
                # typoed-prefix-abbreviation rescue.
                if token_similarity >= 0.75 or prefix_similarity >= 0.80:
                    matched += 1
                    used_candidate_indexes.add(index)
                    break

    return matched / max(len(query_tokens), 1)


def calculate_edit_metrics(
    query_phrase: str,
    candidate_value: str,
) -> tuple[int, float, float]:
    """
    Calculate lexical similarity using both Levenshtein distance
    and token-prefix abbreviation matching.

    The stronger lexical signal is used for thresholding/ranking.
    """

    normalized_query = normalize_value_text(query_phrase)

    normalized_candidate = normalize_value_text(candidate_value)

    distance = Levenshtein.distance(
        normalized_query,
        normalized_candidate,
    )

    maximum_length = max(
        len(normalized_query),
        len(normalized_candidate),
        1,
    )

    levenshtein_distance = distance / maximum_length

    levenshtein_similarity = 1.0 - levenshtein_distance

    prefix_similarity = calculate_token_prefix_similarity(
        query_phrase=query_phrase,
        candidate_value=candidate_value,
    )

    similarity = max(
        levenshtein_similarity,
        prefix_similarity,
    )

    normalized_distance = 1.0 - similarity

    return (
        distance,
        normalized_distance,
        similarity,
    )


def is_strong_multi_token_lexical_match(
    candidate: RetrievedCandidate,
    *,
    minimum_similarity: float = 0.70,
) -> bool:
    """
    Return True only for lexical evidence strong enough to become a hard
    entity constraint.

    Multi-token phrases are required for abbreviation matching, e.g.
    ``solar comp`` -> ``SolarEdge Components``.  A single-token phrase may
    qualify only when it is an exact normalized value match.
    """

    matched_phrase = normalize_value_text(candidate.matched_phrase)
    value_text = normalize_value_text(str(candidate.value))
    phrase_tokens = matched_phrase.split()

    if candidate.edit_similarity < minimum_similarity:
        return False

    if len(phrase_tokens) >= 2:
        return True

    return bool(len(phrase_tokens) == 1 and matched_phrase == value_text)


def is_strong_entity_grounding_candidate(
    candidate: RetrievedCandidate,
) -> bool:
    """
    Return True when a real entity-name value has strong multi-token lexical
    evidence from the user's wording.

    Example:
        "solar comp" -> vendors.vendor_name = "SolarEdge Components"

    A weaker one-token value such as materials.material_category = "Solar"
    must not outrank that longer entity match merely because "solar" is an
    exact token.
    """

    return bool(
        candidate.column_name.casefold() in ENTITY_NAME_COLUMNS
        and is_strong_multi_token_lexical_match(candidate)
    )


def calculate_embedding_similarities(
    phrases: list[str],
    candidate_values: list[str],
) -> np.ndarray:
    """
    Calculate maximum cosine similarity between each
    candidate value and the user-query phrases.
    """

    embedder = get_embedder()

    phrase_embeddings = embedder.embed(phrases)

    candidate_embeddings = embedder.embed(candidate_values)

    cosine_matrix = candidate_embeddings @ phrase_embeddings.T

    return cosine_matrix.max(axis=1)


def calculate_schema_context_score(
    question: str,
    database_value: DatabaseValue,
) -> float:
    """
    Score how strongly the candidate's table and column
    match the subject of the user question.

    The result is between 0.0 and 1.0.
    """

    referenced_tables = detect_referenced_tables(question)

    # Exact table context is the strongest signal.
    if referenced_tables:
        if database_value.table_name in referenced_tables:
            exact_table_score = 0.70
        else:
            return 0.0

    else:
        exact_table_score = 0.0

    question_tokens = expand_schema_tokens(tokenize_text(question))

    table_tokens = expand_schema_tokens(tokenize_text(database_value.table_name))

    column_tokens = expand_schema_tokens(tokenize_text(database_value.column_name))

    value_tokens = expand_schema_tokens(tokenize_text(str(database_value.value)))

    table_overlap = len(question_tokens & table_tokens)

    column_overlap = len(question_tokens & column_tokens)

    value_overlap = len(question_tokens & value_tokens)

    token_score = min(
        (table_overlap * 0.10 + column_overlap * 0.08 + value_overlap * 0.04),
        0.30,
    )

    return min(
        exact_table_score + token_score,
        1.0,
    )
