"""Public entry point of value retrieval: the cached value index and the full pipeline.

Owns the module-level LSH index (get_value_index / rebuild_value_index), the
index-backed candidate gathering, retrieve_relevant_values (lru_cache) and the
prompt formatter. Also re-exports helpers that other modules still import from here
(facade kept during refactoring Phase 4; removed in step 4.9).
"""

from __future__ import annotations


from functools import lru_cache

from app.value_retrieval.index import (
    ValueLSHIndex,
    build_value_lsh_index,
)
from app.value_retrieval.models import (
    DatabaseValue,
    RetrievedCandidate,
)
from app.domain.catalog import (  # noqa: F401  (schema knowledge, plan step 3.5)
    ENTITY_NAME_COLUMNS,
)
from app.value_retrieval.phrases import (
    detect_referenced_tables,
    extract_query_phrases,
    is_explicit_database_value_mention,
)
from app.value_retrieval.scoring import (
    calculate_edit_metrics,
    calculate_embedding_similarities,
    calculate_schema_context_score,
    is_strong_entity_grounding_candidate,
)
from app.value_retrieval.candidates import (
    filter_candidates_by_table_context,
    limit_lsh_candidates_for_scoring,
)
from app.value_retrieval.fusion import (
    assign_ranks,
    calculate_rank_fusion,
)


EDIT_DISTANCE_THRESHOLD = 0.30


EMBEDDING_SIMILARITY_THRESHOLD = 0.60


MAX_RESULTS = 15


_value_index: ValueLSHIndex | None = None


def get_value_index() -> ValueLSHIndex:
    """
    Build the LSH index once and reuse it.
    """

    global _value_index

    if _value_index is None:
        _value_index = build_value_lsh_index()

    return _value_index


def rebuild_value_index() -> ValueLSHIndex:
    """
    Rebuild the value index after database data changes.
    """

    global _value_index

    _value_index = build_value_lsh_index()

    retrieve_relevant_values.cache_clear()

    return _value_index


def retrieve_explicit_value_candidates(
    question: str,
) -> dict[
    str,
    tuple[DatabaseValue, str],
]:
    """
    Return indexed database values that are explicitly written in the
    user's question.

    This does NOT replace MinHash LSH, edit distance, embeddings or schema
    scoring.  It only guarantees that an exact real database value already
    present in the question is available to the normal ranking pipeline.
    """

    index = get_value_index()

    candidates: dict[
        str,
        tuple[DatabaseValue, str],
    ] = {}

    for database_value in index.values_by_id.values():
        if not is_explicit_database_value_mention(
            question=question,
            database_value=database_value,
        ):
            continue

        candidates[database_value.value_id] = (
            database_value,
            str(database_value.value),
        )

    return candidates


def retrieve_contextual_entity_candidates(
    question: str,
) -> dict[
    str,
    tuple[DatabaseValue, str],
]:
    """Cheap lexical rescue for typoed/abbreviated named entities.

    LSH remains the main candidate retriever. This fallback only scans the
    already-loaded values of entity-name columns in tables explicitly referenced
    by the question. The scan is bounded by the index's per-column value cap and
    uses only the existing lexical metric -- no extra embedding or LLM call.

    Example: ``vender nam safear indust`` can establish vendors-table context
    and rescue ``SafeGear Industrial`` even if MinHash happens to miss it.
    """

    referenced_tables = detect_referenced_tables(question)
    if not referenced_tables:
        return {}

    phrases = [
        phrase for phrase in extract_query_phrases(question) if len(phrase.split()) >= 2
    ]
    if not phrases:
        return {}

    index = get_value_index()
    rescued: dict[str, tuple[DatabaseValue, str]] = {}

    for database_value in index.values_by_id.values():
        if database_value.table_name not in referenced_tables:
            continue
        if database_value.column_name.casefold() not in ENTITY_NAME_COLUMNS:
            continue

        best_phrase = ""
        best_similarity = 0.0
        for phrase in phrases:
            _distance, _normalized_distance, similarity = calculate_edit_metrics(
                query_phrase=phrase,
                candidate_value=str(database_value.value),
            )
            if similarity > best_similarity:
                best_similarity = similarity
                best_phrase = phrase

        if best_similarity < 0.70 or not best_phrase:
            continue

        rescued[database_value.value_id] = (
            database_value,
            best_phrase,
        )

    return rescued


def retrieve_lsh_candidates(
    question: str,
) -> dict[
    str,
    tuple[DatabaseValue, str],
]:
    """
    Use MinHash LSH to retrieve the raw candidate pool.

    Important: do not stop at the first MAX_LSH_CANDIDATES hits.
    Query phrases are generated longest-first, so an early hard cap can let
    generic long phrases crowd out the short entity phrase that actually
    matters (for example ``Reinf Barr`` or ``Solar PV Mod``).

    LSH queries are cheap.  We therefore scan all query phrases, keep the
    strongest lexical phrase seen for each database value, then apply the
    MAX_LSH_CANDIDATES cap later *after* table-context filtering.
    Embedding work is still bounded by MAX_LSH_CANDIDATES.
    """

    index = get_value_index()
    phrases = extract_query_phrases(question)

    # Seed the normal LSH pool with exact real database values explicitly
    # written by the user.  LSH still runs normally below and can add fuzzy
    # candidates; this is only a fail-safe against losing an exact entity.
    candidates: dict[
        str,
        tuple[DatabaseValue, str],
    ] = retrieve_explicit_value_candidates(question)

    # Add a cheap, table-scoped lexical rescue for typoed/abbreviated entity
    # names. This does not replace LSH; it prevents a near-miss in LSH from
    # deleting an otherwise strong named-entity candidate before ranking.
    contextual_entity_candidates = retrieve_contextual_entity_candidates(question)
    for value_id, candidate_data in contextual_entity_candidates.items():
        current_candidate = candidates.get(value_id)
        if current_candidate is None:
            candidates[value_id] = candidate_data
            continue

        existing_similarity = calculate_edit_metrics(
            query_phrase=current_candidate[1],
            candidate_value=str(current_candidate[0].value),
        )[2]
        rescue_similarity = calculate_edit_metrics(
            query_phrase=candidate_data[1],
            candidate_value=str(candidate_data[0].value),
        )[2]
        if rescue_similarity > existing_similarity:
            candidates[value_id] = candidate_data

    for phrase in phrases:
        matching_values = index.query(phrase)

        for database_value in matching_values:
            current_candidate = candidates.get(database_value.value_id)

            if current_candidate is None:
                candidates[database_value.value_id] = (
                    database_value,
                    phrase,
                )
                continue

            existing_phrase = current_candidate[1]

            _, _, existing_similarity = calculate_edit_metrics(
                query_phrase=existing_phrase,
                candidate_value=str(database_value.value),
            )
            _, _, new_similarity = calculate_edit_metrics(
                query_phrase=phrase,
                candidate_value=str(database_value.value),
            )

            if new_similarity > existing_similarity or (
                new_similarity == existing_similarity
                and len(phrase) > len(existing_phrase)
            ):
                candidates[database_value.value_id] = (
                    database_value,
                    phrase,
                )

    return candidates


@lru_cache(maxsize=256)
def retrieve_relevant_values(
    question: str,
    maximum_results: int = MAX_RESULTS,
) -> list[RetrievedCandidate]:
    """
    Complete value-retrieval pipeline:

    1. Extract phrases from the user question.
    2. Seed exact values explicitly written by the user and retrieve
       approximate candidates through LSH.
    3. Apply table context without deleting exact user-named values.
    4. Calculate edit-distance similarity.
    5. Calculate embedding cosine similarity.
    6. Calculate schema-context relevance.
    7. Rank and fuse all scores.
    """

    cleaned_question = question.strip()

    if not cleaned_question:
        return []

    phrases = extract_query_phrases(cleaned_question)

    if not phrases:
        return []

    lsh_candidates = retrieve_lsh_candidates(cleaned_question)

    lsh_candidates = filter_candidates_by_table_context(
        question=cleaned_question,
        candidates=lsh_candidates,
    )

    if not lsh_candidates:
        return []

    lsh_candidates = limit_lsh_candidates_for_scoring(lsh_candidates)

    database_values = [database_value for database_value, _ in lsh_candidates.values()]

    candidate_strings = [
        str(database_value.value) for database_value in database_values
    ]

    embedding_similarities = calculate_embedding_similarities(
        phrases=phrases,
        candidate_values=(candidate_strings),
    )

    scored_candidates: list[RetrievedCandidate] = []

    for candidate_index, (
        database_value,
        original_lsh_phrase,
    ) in enumerate(lsh_candidates.values()):
        best_phrase = original_lsh_phrase

        # Seed scoring with the phrase that actually admitted this candidate.
        # This matters for exact-value rescue candidates because their full
        # value can be longer than MAX_QUERY_PHRASE_LENGTH and therefore may
        # not appear in the generated n-gram phrase list.
        (
            best_distance,
            best_normalized_distance,
            best_edit_similarity,
        ) = calculate_edit_metrics(
            query_phrase=original_lsh_phrase,
            candidate_value=str(database_value.value),
        )

        for phrase in phrases:
            (
                distance,
                normalized_distance,
                edit_similarity,
            ) = calculate_edit_metrics(
                query_phrase=phrase,
                candidate_value=str(database_value.value),
            )

            if normalized_distance < best_normalized_distance:
                best_phrase = phrase
                best_distance = distance
                best_normalized_distance = normalized_distance
                best_edit_similarity = edit_similarity

        embedding_similarity = float(embedding_similarities[candidate_index])

        schema_context_score = calculate_schema_context_score(
            question=cleaned_question,
            database_value=database_value,
        )

        passes_edit_threshold = best_normalized_distance <= EDIT_DISTANCE_THRESHOLD

        passes_embedding_threshold = (
            embedding_similarity >= EMBEDDING_SIMILARITY_THRESHOLD
        )

        passes_explicit_value_match = is_explicit_database_value_mention(
            question=cleaned_question,
            database_value=database_value,
        )

        if not (
            passes_explicit_value_match
            or passes_edit_threshold
            or passes_embedding_threshold
        ):
            continue

        scored_candidates.append(
            RetrievedCandidate(
                database_value=database_value,
                matched_phrase=best_phrase,
                edit_distance=best_distance,
                normalized_edit_distance=(best_normalized_distance),
                edit_similarity=(best_edit_similarity),
                embedding_similarity=(embedding_similarity),
                schema_context_score=(schema_context_score),
            )
        )

    assign_ranks(scored_candidates)

    calculate_rank_fusion(scored_candidates)

    # Prefer a strong multi-token ENTITY match over a weaker one-token
    # category/topic match.  This is intentionally applied only after the
    # existing LSH + edit + embedding + schema scoring has admitted candidates.
    #
    # Example:
    #   "solar comp" -> vendors.vendor_name = 'SolarEdge Components'
    # must rank ahead of:
    #   "solar"      -> materials.material_category = 'Solar'
    scored_candidates.sort(
        key=lambda candidate: (
            1
            if is_explicit_database_value_mention(
                question=cleaned_question,
                database_value=candidate.database_value,
            )
            else 0,
            1 if is_strong_entity_grounding_candidate(candidate) else 0,
            (
                len(candidate.matched_phrase.split())
                if is_strong_entity_grounding_candidate(candidate)
                else 0
            ),
            candidate.combined_rank_score,
            candidate.schema_context_score,
            candidate.edit_similarity,
            candidate.embedding_similarity,
        ),
        reverse=True,
    )

    return scored_candidates[:maximum_results]


def format_retrieved_values_for_prompt(
    question: str,
) -> str:
    """
    Format the final ranked values for A3, A5 and A6.
    """

    referenced_tables = detect_referenced_tables(question)

    candidates = retrieve_relevant_values(question)

    if not candidates:
        if referenced_tables:
            table_list = ", ".join(sorted(referenced_tables))

            return (
                "No matching database value was found "
                f"in the referenced table(s): {table_list}. "
                "Do not invent a filter value."
            )

        return (
            "No database value passed the LSH, "
            "edit-distance, embedding and "
            "schema-context checks."
        )

    lines = [
        (
            "The following real SQLite values were "
            "retrieved using MinHash LSH and reranked "
            "using edit distance, embedding similarity "
            "and schema-context relevance:"
        )
    ]

    strong_entity_candidates = [
        candidate
        for candidate in candidates
        if is_strong_entity_grounding_candidate(candidate)
    ]

    if strong_entity_candidates:
        lines.extend(
            [
                "",
                "STRONG MULTI-TOKEN ENTITY GROUNDING:",
            ]
        )
        for candidate in strong_entity_candidates:
            lines.append(
                "- "
                f"{candidate.qualified_column} = {candidate.value!r} "
                f"(matched user phrase {candidate.matched_phrase!r}; "
                "prefer this full entity match over weaker one-word "
                "category/topic matches)."
            )

        lines.extend(
            [
                "",
                "FULL RANKED VALUE LIST:",
            ]
        )

    for candidate in candidates:
        lines.append(f"- {candidate.to_prompt_text()}")

    lines.extend(
        [
            "",
            ("Use only relevant values from this ranked list."),
            ("Copy their spelling and capitalization exactly."),
            ("Do not use values from unrelated tables."),
            ("If no matching value exists in the requested table, do not invent one."),
        ]
    )

    return "\n".join(lines)
