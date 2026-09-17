from __future__ import annotations

print('[AlphaSQL patch] retriever-explicit-entity-v3 loaded')
print('[AlphaSQL patch] typo-aware-entity-grounding-v5 loaded')

import re
from functools import lru_cache

import numpy as np
from rapidfuzz.distance import Levenshtein
from sentence_transformers import SentenceTransformer

from app.value_retrieval.index import (
    ValueLSHIndex,
    build_value_lsh_index,
    normalize_text,
)
from app.value_retrieval.models import (
    DatabaseValue,
    RetrievedCandidate,
)


EDIT_DISTANCE_THRESHOLD = 0.30
EMBEDDING_SIMILARITY_THRESHOLD = 0.60

MAX_QUERY_PHRASE_LENGTH = 4
MAX_LSH_CANDIDATES = 100
MAX_RESULTS = 15

# Entity-name columns deserve special treatment when a longer user phrase
# strongly matches a real database entity.  This lets a phrase such as
# "solar comp" outrank the weaker single-token category value "Solar".
ENTITY_NAME_COLUMNS = {
    "project_name",
    "vendor_name",
    "material_name",
    "contractor_name",
    "activity_name",
    "milestone_name",
}

EMBEDDING_MODEL_NAME = (
    "sentence-transformers/all-MiniLM-L6-v2"
)


# Reciprocal Rank Fusion configuration.
RRF_CONSTANT = 60.0

EDIT_RANK_WEIGHT = 0.30
EMBEDDING_RANK_WEIGHT = 0.30
SCHEMA_RANK_WEIGHT = 0.40


STOP_WORDS = {
    "a",
    "all",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "do",
    "does",
    "for",
    "from",
    "give",
    "in",
    "is",
    "list",
    "me",
    "of",
    "on",
    "ordered",
    "please",
    "show",
    "the",
    "to",
    "what",
    "which",
    "who",
    "with",
}


# Natural-language names that map directly
# to actual database tables.
TABLE_PHRASE_ALIASES = {
    "projects": {
        "project",
        "projects",
    },
    "vendors": {
        "vendor",
        "vendors",
        "supplier",
        "suppliers",
    },
    "materials": {
        "material",
        "materials",
    },
    "purchase_orders": {
        "purchase order",
        "purchase orders",
        "po",
        "pos",
    },
    "purchase_order_items": {
        "purchase order item",
        "purchase order items",
        "po item",
        "po items",
    },
    "material_deliveries": {
        # Keep only explicit table phrases here. Generic words such as
        # "delivery" also occur in column names like expected_delivery_date
        # and must not hard-restrict value retrieval to this table.
        "material delivery",
        "material deliveries",
    },
    "contractors": {
        "contractor",
        "contractors",
    },
    "construction_activities": {
        "construction activity",
        "construction activities",
        "activity",
        "activities",
    },
    "project_expenses": {
        # Generic words such as "expense" and "cost" are useful semantic
        # context, but they are too broad for a hard table restriction.
        "project expense",
        "project expenses",
    },
    "project_milestones": {
        "project milestone",
        "project milestones",
        "milestone",
        "milestones",
    },
}


SCHEMA_SYNONYMS = {
    "project": {
        "project",
        "projects",
    },
    "vendor": {
        "vendor",
        "vendors",
        "supplier",
        "suppliers",
    },
    "material": {
        "material",
        "materials",
    },
    "delivery": {
        "delivery",
        "deliveries",
        "delivered",
    },
    "activity": {
        "activity",
        "activities",
        "construction",
    },
    "milestone": {
        "milestone",
        "milestones",
    },
    "expense": {
        "expense",
        "expenses",
        "cost",
        "costs",
    },
    "purchase": {
        "purchase",
        "order",
        "orders",
        "po",
    },
    "contractor": {
        "contractor",
        "contractors",
    },
    "status": {
        "status",
        "active",
        "completed",
        "pending",
        "delayed",
        "cancelled",
        "approved",
    },
    "name": {
        "name",
        "named",
        "called",
    },
}


_value_index: ValueLSHIndex | None = None
_embedding_model: SentenceTransformer | None = None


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


def get_embedding_model() -> SentenceTransformer:
    """
    Load the embedding model only once.
    """

    global _embedding_model

    if _embedding_model is None:
        _embedding_model = SentenceTransformer(
            EMBEDDING_MODEL_NAME
        )

    return _embedding_model


def tokenize_text(
    text: str,
) -> set[str]:
    """
    Convert text into normalized tokens.
    """

    normalized = normalize_text(text)

    return {
        token
        for token in normalized.split()
        if (
            len(token) >= 2
            and token not in STOP_WORDS
        )
    }


def tokenize_question(
    question: str,
) -> list[str]:
    """
    Extract meaningful ordered tokens.
    """

    normalized = normalize_text(question)

    return [
        token
        for token in normalized.split()
        if (
            len(token) >= 2
            and token not in STOP_WORDS
        )
    ]


def expand_schema_tokens(
    tokens: set[str],
) -> set[str]:
    """
    Add related schema words to a token set.
    """

    expanded = set(tokens)

    for canonical_term, synonyms in (
        SCHEMA_SYNONYMS.items()
    ):
        if tokens & synonyms:
            expanded.add(canonical_term)
            expanded.update(synonyms)

    return expanded


def _controlled_schema_token_close(
    user_token: str,
    canonical_token: str,
) -> bool:
    """Conservative typo match for table/schema vocabulary only.

    This is intentionally NOT a database-value spell checker. It is used only
    when comparing a user token with a known table alias such as ``vendor``.
    Database entity values continue through the normal LSH/edit/embedding
    retrieval pipeline.
    """

    user_token = normalize_text(user_token)
    canonical_token = normalize_text(canonical_token)

    if user_token == canonical_token:
        return True
    if not user_token or not canonical_token:
        return False
    if min(len(user_token), len(canonical_token)) <= 3:
        return False

    if len(user_token) == len(canonical_token):
        differences = [
            index
            for index, (left, right) in enumerate(
                zip(user_token, canonical_token, strict=True)
            )
            if left != right
        ]
        if len(differences) == 2 and differences[1] == differences[0] + 1:
            first, second = differences
            if (
                user_token[first] == canonical_token[second]
                and user_token[second] == canonical_token[first]
            ):
                return True

    distance = Levenshtein.distance(user_token, canonical_token)
    maximum_length = max(len(user_token), len(canonical_token), 1)
    similarity = 1.0 - (distance / maximum_length)
    max_distance = 1 if maximum_length <= 7 else 2
    return distance <= max_distance and similarity >= 0.75


def _fuzzy_table_alias_spans(
    question: str,
) -> list[tuple[int, int, int, int, str, str]]:
    """Return typo-tolerant matches for the controlled table vocabulary."""

    normalized_question = normalize_text(question)
    word_matches = list(re.finditer(r"[a-z0-9]+", normalized_question))
    if not word_matches:
        return []

    results: list[tuple[int, int, int, int, str, str]] = []

    for table_name, aliases in TABLE_PHRASE_ALIASES.items():
        for alias in aliases:
            normalized_alias = normalize_text(alias)
            alias_tokens = normalized_alias.split()
            width = len(alias_tokens)
            if not alias_tokens or width > len(word_matches):
                continue

            for start_index in range(len(word_matches) - width + 1):
                window = word_matches[start_index:start_index + width]
                user_tokens = [item.group(0) for item in window]
                if user_tokens == alias_tokens:
                    continue
                if not all(
                    _controlled_schema_token_close(user_token, alias_token)
                    for user_token, alias_token in zip(
                        user_tokens, alias_tokens, strict=True
                    )
                ):
                    continue
                results.append(
                    (
                        width,
                        len(normalized_alias),
                        window[0].start(),
                        window[-1].end(),
                        table_name,
                        normalized_alias,
                    )
                )

    return results


def detect_referenced_tables(
    question: str,
) -> set[str]:
    """
    Detect every table that is explicitly referenced by the question.

    Specific multi-word aliases suppress shorter aliases only when the text
    spans overlap.  This preserves separate mentions in a multi-table query.

    Examples:

    - "Show delayed material deliveries"
      -> {"material_deliveries"}

    - "show the material name and purchase order item ids"
      -> {"materials", "purchase_order_items"}

    The old implementation kept only the globally longest alias in the entire
    question.  That incorrectly dropped ``materials`` whenever the same query
    also contained a longer phrase such as ``purchase order item``.
    """

    normalized_question = normalize_text(question)

    if not normalized_question:
        return set()

    # (token_count, character_count, start, end, table_name, alias)
    matches: list[tuple[int, int, int, int, str, str]] = []

    for table_name, aliases in TABLE_PHRASE_ALIASES.items():
        for alias in aliases:
            normalized_alias = normalize_text(alias)

            if not normalized_alias:
                continue

            # Word boundaries prevent short aliases such as ``po`` from
            # matching inside unrelated words.  ``normalize_text`` leaves only
            # letters/digits/spaces, so an escaped literal pattern is enough.
            pattern = (
                r"(?<![a-z0-9])"
                + re.escape(normalized_alias)
                + r"(?![a-z0-9])"
            )

            for match in re.finditer(pattern, normalized_question):
                matches.append(
                    (
                        len(normalized_alias.split()),
                        len(normalized_alias),
                        match.start(),
                        match.end(),
                        table_name,
                        normalized_alias,
                    )
                )

    # Add conservative typo-tolerant matches for the controlled table-alias
    # vocabulary. This lets ``vender`` establish vendors-table context while
    # leaving approximate database VALUE matching to the normal retriever.
    matches.extend(_fuzzy_table_alias_spans(question))

    if not matches:
        return set()

    # Resolve overlapping aliases locally, not globally.  Long/specific table
    # phrases win for the same span (``purchase order item`` over
    # ``purchase order``; ``material deliveries`` over ``material``).
    matches.sort(
        key=lambda item: (
            item[0],
            item[1],
        ),
        reverse=True,
    )

    accepted_spans: list[tuple[int, int]] = []
    detected_tables: set[str] = set()

    for (
        _token_count,
        _character_count,
        start,
        end,
        table_name,
        _alias,
    ) in matches:
        overlaps_existing = any(
            start < accepted_end and end > accepted_start
            for accepted_start, accepted_end in accepted_spans
        )

        if overlaps_existing:
            continue

        accepted_spans.append((start, end))
        detected_tables.add(table_name)

    return detected_tables


def extract_query_phrases(
    question: str,
) -> list[str]:
    """
    Generate single-word and multi-word phrases
    from the user's question.
    """

    tokens = tokenize_question(question)

    phrases: list[str] = []

    maximum_size = min(
        MAX_QUERY_PHRASE_LENGTH,
        len(tokens),
    )

    for phrase_size in range(
        1,
        maximum_size + 1,
    ):
        for start in range(
            len(tokens) - phrase_size + 1
        ):
            phrase = " ".join(
                tokens[
                    start:start + phrase_size
                ]
            )

            phrases.append(phrase)

    phrases.sort(
        key=lambda phrase: (
            len(phrase.split()),
            len(phrase),
        ),
        reverse=True,
    )

    return list(
        dict.fromkeys(phrases)
    )


def is_explicit_database_value_mention(
    question: str,
    database_value: DatabaseValue,
) -> bool:
    """
    Return True when a real database value appears explicitly in the
    user's question.

    This is a deterministic safety check around approximate retrieval.
    A real value typed by the user must not disappear merely because its
    table name was not explicitly mentioned or because a fuzzy retrieval
    stage failed to return it.

    Example:
        question:
            "Tell me about Site preparation and excavation, its contractor
             and purchase orders"

        database value:
            construction_activities.activity_name
            = "Site preparation and excavation"

    The activity value must survive even when the words
    "construction activity" are not present in the question.
    """

    normalized_question = normalize_text(question)
    normalized_value = normalize_text(str(database_value.value))

    if not normalized_question or not normalized_value:
        return False

    # Very short values are too ambiguous to use as a deterministic
    # cross-table rescue signal.
    if len(normalized_value) < 3:
        return False

    padded_question = f" {normalized_question} "
    padded_value = f" {normalized_value} "

    return padded_value in padded_question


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
        phrase
        for phrase in extract_query_phrases(question)
        if len(phrase.split()) >= 2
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
            _distance, _normalized_distance, similarity = (
                calculate_edit_metrics(
                    query_phrase=phrase,
                    candidate_value=str(database_value.value),
                )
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
    ] = retrieve_explicit_value_candidates(
        question
    )

    # Add a cheap, table-scoped lexical rescue for typoed/abbreviated entity
    # names. This does not replace LSH; it prevents a near-miss in LSH from
    # deleting an otherwise strong named-entity candidate before ranking.
    contextual_entity_candidates = retrieve_contextual_entity_candidates(
        question
    )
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
            current_candidate = candidates.get(
                database_value.value_id
            )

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

            if (
                new_similarity > existing_similarity
                or (
                    new_similarity == existing_similarity
                    and len(phrase) > len(existing_phrase)
                )
            ):
                candidates[database_value.value_id] = (
                    database_value,
                    phrase,
                )

    return candidates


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

    referenced_tables = detect_referenced_tables(
        question
    )

    if not referenced_tables:
        return candidates

    filtered_candidates: dict[
        str,
        tuple[DatabaseValue, str],
    ] = {}

    for value_id, candidate_data in candidates.items():
        database_value = candidate_data[0]

        belongs_to_referenced_table = (
            database_value.table_name
            in referenced_tables
        )

        explicitly_named_by_user = (
            is_explicit_database_value_mention(
                question=question,
                database_value=database_value,
            )
        )

        if (
            belongs_to_referenced_table
            or explicitly_named_by_user
        ):
            filtered_candidates[value_id] = (
                candidate_data
            )

    return filtered_candidates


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

    query_tokens = normalize_text(
        query_phrase
    ).split()

    candidate_tokens = normalize_text(
        candidate_value
    ).split()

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
        for index, candidate_token in enumerate(
            candidate_tokens
        ):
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
                token_similarity = 1.0 - (
                    token_distance / token_max_length
                )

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
                if (
                    token_similarity >= 0.75
                    or prefix_similarity >= 0.80
                ):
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

    normalized_query = normalize_text(
        query_phrase
    )

    normalized_candidate = normalize_text(
        candidate_value
    )

    distance = Levenshtein.distance(
        normalized_query,
        normalized_candidate,
    )

    maximum_length = max(
        len(normalized_query),
        len(normalized_candidate),
        1,
    )

    levenshtein_distance = (
        distance / maximum_length
    )

    levenshtein_similarity = (
        1.0 - levenshtein_distance
    )

    prefix_similarity = (
        calculate_token_prefix_similarity(
            query_phrase=query_phrase,
            candidate_value=candidate_value,
        )
    )

    similarity = max(
        levenshtein_similarity,
        prefix_similarity,
    )

    normalized_distance = (
        1.0 - similarity
    )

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

    matched_phrase = normalize_text(candidate.matched_phrase)
    value_text = normalize_text(str(candidate.value))
    phrase_tokens = matched_phrase.split()

    if candidate.edit_similarity < minimum_similarity:
        return False

    if len(phrase_tokens) >= 2:
        return True

    return bool(
        len(phrase_tokens) == 1
        and matched_phrase == value_text
    )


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

    model = get_embedding_model()

    phrase_embeddings = model.encode(
        phrases,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )

    candidate_embeddings = model.encode(
        candidate_values,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )

    cosine_matrix = (
        candidate_embeddings
        @ phrase_embeddings.T
    )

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

    referenced_tables = detect_referenced_tables(
        question
    )

    # Exact table context is the strongest signal.
    if referenced_tables:
        if (
            database_value.table_name
            in referenced_tables
        ):
            exact_table_score = 0.70
        else:
            return 0.0

    else:
        exact_table_score = 0.0

    question_tokens = expand_schema_tokens(
        tokenize_text(question)
    )

    table_tokens = expand_schema_tokens(
        tokenize_text(
            database_value.table_name
        )
    )

    column_tokens = expand_schema_tokens(
        tokenize_text(
            database_value.column_name
        )
    )

    value_tokens = expand_schema_tokens(
        tokenize_text(
            str(database_value.value)
        )
    )

    table_overlap = len(
        question_tokens & table_tokens
    )

    column_overlap = len(
        question_tokens & column_tokens
    )

    value_overlap = len(
        question_tokens & value_tokens
    )

    token_score = min(
        (
            table_overlap * 0.10
            + column_overlap * 0.08
            + value_overlap * 0.04
        ),
        0.30,
    )

    return min(
        exact_table_score + token_score,
        1.0,
    )


def assign_ranks(
    candidates: list[RetrievedCandidate],
) -> None:
    """
    Assign independent ranks for edit distance,
    embeddings and schema context.
    """

    edit_order = sorted(
        range(len(candidates)),
        key=lambda index: (
            candidates[
                index
            ].edit_similarity
        ),
        reverse=True,
    )

    embedding_order = sorted(
        range(len(candidates)),
        key=lambda index: (
            candidates[
                index
            ].embedding_similarity
        ),
        reverse=True,
    )

    schema_order = sorted(
        range(len(candidates)),
        key=lambda index: (
            candidates[
                index
            ].schema_context_score
        ),
        reverse=True,
    )

    for rank, candidate_index in enumerate(
        edit_order,
        start=1,
    ):
        candidates[
            candidate_index
        ].edit_rank = rank

    for rank, candidate_index in enumerate(
        embedding_order,
        start=1,
    ):
        candidates[
            candidate_index
        ].embedding_rank = rank

    for rank, candidate_index in enumerate(
        schema_order,
        start=1,
    ):
        candidates[
            candidate_index
        ].schema_rank = rank


def reciprocal_rank(
    rank: int,
) -> float:
    """
    Convert a rank into a Reciprocal Rank Fusion score.
    """

    return 1.0 / (
        RRF_CONSTANT + rank
    )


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
            EDIT_RANK_WEIGHT
            * reciprocal_rank(
                candidate.edit_rank
            )
            +
            EMBEDDING_RANK_WEIGHT
            * reciprocal_rank(
                candidate.embedding_rank
            )
            +
            SCHEMA_RANK_WEIGHT
            * reciprocal_rank(
                candidate.schema_rank
            )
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
        candidate.combined_rank_score = (
            raw_score / maximum_score
        )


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

    phrases = extract_query_phrases(
        cleaned_question
    )

    if not phrases:
        return []

    lsh_candidates = retrieve_lsh_candidates(
        cleaned_question
    )

    lsh_candidates = (
        filter_candidates_by_table_context(
            question=cleaned_question,
            candidates=lsh_candidates,
        )
    )

    if not lsh_candidates:
        return []

    lsh_candidates = limit_lsh_candidates_for_scoring(
        lsh_candidates
    )

    database_values = [
        database_value
        for database_value, _
        in lsh_candidates.values()
    ]

    candidate_strings = [
        str(database_value.value)
        for database_value
        in database_values
    ]

    embedding_similarities = (
        calculate_embedding_similarities(
            phrases=phrases,
            candidate_values=(
                candidate_strings
            ),
        )
    )

    scored_candidates: list[
        RetrievedCandidate
    ] = []

    for candidate_index, (
        database_value,
        original_lsh_phrase,
    ) in enumerate(
        lsh_candidates.values()
    ):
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
            candidate_value=str(
                database_value.value
            ),
        )

        for phrase in phrases:
            (
                distance,
                normalized_distance,
                edit_similarity,
            ) = calculate_edit_metrics(
                query_phrase=phrase,
                candidate_value=str(
                    database_value.value
                ),
            )

            if (
                normalized_distance
                < best_normalized_distance
            ):
                best_phrase = phrase
                best_distance = distance
                best_normalized_distance = (
                    normalized_distance
                )
                best_edit_similarity = (
                    edit_similarity
                )

        embedding_similarity = float(
            embedding_similarities[
                candidate_index
            ]
        )

        schema_context_score = (
            calculate_schema_context_score(
                question=cleaned_question,
                database_value=database_value,
            )
        )

        passes_edit_threshold = (
            best_normalized_distance
            <= EDIT_DISTANCE_THRESHOLD
        )

        passes_embedding_threshold = (
            embedding_similarity
            >= EMBEDDING_SIMILARITY_THRESHOLD
        )

        passes_explicit_value_match = (
            is_explicit_database_value_mention(
                question=cleaned_question,
                database_value=database_value,
            )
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
                normalized_edit_distance=(
                    best_normalized_distance
                ),
                edit_similarity=(
                    best_edit_similarity
                ),
                embedding_similarity=(
                    embedding_similarity
                ),
                schema_context_score=(
                    schema_context_score
                ),
            )
        )

    assign_ranks(
        scored_candidates
    )

    calculate_rank_fusion(
        scored_candidates
    )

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

    return scored_candidates[
        :maximum_results
    ]


def format_retrieved_values_for_prompt(
    question: str,
) -> str:
    """
    Format the final ranked values for A3, A5 and A6.
    """

    referenced_tables = detect_referenced_tables(
        question
    )

    candidates = retrieve_relevant_values(
        question
    )

    if not candidates:
        if referenced_tables:
            table_list = ", ".join(
                sorted(referenced_tables)
            )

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
        lines.append(
            f"- {candidate.to_prompt_text()}"
        )

    lines.extend(
        [
            "",
            (
                "Use only relevant values from this "
                "ranked list."
            ),
            (
                "Copy their spelling and capitalization "
                "exactly."
            ),
            (
                "Do not use values from unrelated tables."
            ),
            (
                "If no matching value exists in the "
                "requested table, do not invent one."
            ),
        ]
    )

    return "\n".join(lines)