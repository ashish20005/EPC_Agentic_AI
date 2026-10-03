from __future__ import annotations

print('[AlphaSQL patch] retriever-explicit-entity-v3 loaded')
print('[AlphaSQL patch] typo-aware-entity-grounding-v5 loaded')

import re
from functools import lru_cache

import numpy as np
from rapidfuzz.distance import Levenshtein
from sentence_transformers import SentenceTransformer

from app.database.schema_reader import (
    get_table_columns,
    get_table_names,
)
from app.value_retrieval.diagnostics import emit
from app.value_retrieval.index import (
    ValueLSHIndex,
    build_value_lsh_index,
    normalize_text,
)
from app.value_retrieval.models import (
    DatabaseValue,
    RetrievedCandidate,
)
from app.value_retrieval.vector_store import (
    get_value_vectors,
    sync_value_vectors,
)


EDIT_DISTANCE_THRESHOLD = 0.30
EMBEDDING_SIMILARITY_THRESHOLD = 0.60

MAX_QUERY_PHRASE_LENGTH = 4
MAX_LSH_CANDIDATES = 100
# Only the #1 candidate by Reciprocal Rank Fusion leaves value retrieval.
MAX_RESULTS = 1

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


# Ordinary query words that never need value correction. A word that is not
# here, not a schema word, not a number and not part of an exact database
# value is treated as "needs change" and sent through LSH / edit distance /
# embeddings. Missing words therefore only cost retrieval time, never accuracy.
QUERY_VOCABULARY = frozenset({
    "about", "above", "after", "ahead", "along", "also", "amount", "amounts",
    "another", "any", "asc", "ascending", "average", "avg", "before",
    "behind", "below", "between", "both", "bottom", "but", "can", "column",
    "columns", "contain", "containing", "contains", "context", "count",
    "data", "database", "date", "dates", "day", "days", "desc",
    "descending", "detail", "details", "did", "different", "display",
    "during", "each", "earliest", "early", "either", "end", "ending", "ends",
    "equal", "every", "exceed", "exceeded", "exceeds", "field", "fields", "find", "first", "fewer", "get",
    "greater", "group", "grouped", "handled", "has", "have", "having",
    "highest", "how", "id", "ids", "if", "include", "including", "info",
    "information", "inside", "into", "it", "its", "just", "largest", "last",
    "late", "latest", "least", "less", "like", "lowest", "many", "marked",
    "max", "maximum", "mean", "min", "minimum", "month", "months", "more",
    "most", "much", "my", "name", "names", "no", "not", "now", "number",
    "numbers", "one", "only", "or", "order", "orders", "other", "our",
    "out", "output", "over", "per", "percent", "percentage", "rank",
    "ranked", "recent", "record", "recorded", "records", "related",
    "request", "requested", "return", "row", "rows", "same", "schedule",
    "since", "smallest", "sort", "spend", "spent", "sorted", "start", "starting", "starts",
    "sum", "supplied", "supply", "table", "tables", "than", "that", "their",
    "them", "then", "there", "these", "they", "this", "those", "three",
    "today", "together", "top", "total", "totals", "two", "under", "until",
    "value", "values", "want", "was", "we", "week", "were", "when", "where",
    "why", "within", "work", "working", "year", "years", "you", "your",
    "january", "february", "march", "april", "may", "june", "july",
    "august", "september", "october", "november", "december",
})

_NUMBER_TOKEN_PATTERN = re.compile(
    r"\d+(?:\.\d+)?(?:st|nd|rd|th|k|m)?"
)


# Human-readable report of the last computation for each retrieval call,
# keyed by (question, expected_column, raw_phrase). Results are cached, so the
# report is kept here and replayed into every query trace that uses it.
_RETRIEVAL_REPORTS: dict[tuple[str, str | None, str | None], str] = {}


def get_retrieval_report(
    question: str,
    expected_column: str | None = None,
    raw_phrase: str | None = None,
) -> str | None:
    """Return the step-by-step report for one retrieval call, if computed."""

    return _RETRIEVAL_REPORTS.get((question.strip(), expected_column, raw_phrase))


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
    sync_value_embeddings()

    _retrieve_relevant_values_cached.cache_clear()
    _RETRIEVAL_REPORTS.clear()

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


def retrieve_lsh_candidates(
    question: str,
    extra_phrases: list[str] | tuple[str, ...] = (),
) -> dict[
    str,
    tuple[DatabaseValue, str],
]:
    """
    Use MinHash LSH to retrieve the raw candidate pool.

    LSH is the only similarity gate: edit distance and embeddings later score
    only the values returned here. The one exception is an exact real database
    value written verbatim in the question, which is seeded directly because
    values longer than MAX_QUERY_PHRASE_LENGTH never appear as a query phrase.

    Important: do not stop at the first MAX_LSH_CANDIDATES hits.
    Query phrases are generated longest-first, so an early hard cap can let
    generic long phrases crowd out the short entity phrase that actually
    matters (for example ``Reinf Barr`` or ``Solar PV Mod``).

    LSH queries are cheap.  We therefore scan all query phrases, keep the
    strongest lexical phrase seen for each database value, then apply the
    MAX_LSH_CANDIDATES cap later *after* table-context filtering.
    """

    index = get_value_index()
    phrases = list(
        dict.fromkeys(
            [
                *extra_phrases,
                *extract_query_phrases(question),
            ]
        )
    )

    candidates: dict[
        str,
        tuple[DatabaseValue, str],
    ] = retrieve_explicit_value_candidates(
        question
    )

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
        candidate.column_name.casefold().endswith("_name")
        and is_strong_multi_token_lexical_match(candidate)
    )


def encode_texts(
    texts: list[str],
) -> np.ndarray:
    """Embed texts as L2-normalised vectors with the retrieval model."""

    return get_embedding_model().encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )


def sync_value_embeddings() -> tuple[int, int, int]:
    """Store a ChromaDB vector for every indexed database value.

    Only values without a stored vector are embedded, so after the first run
    startup is a quick id comparison. Returns (stored, added, removed).
    """

    return sync_value_vectors(
        get_value_index().values_by_id.values(),
        model_name=EMBEDDING_MODEL_NAME,
        encode=encode_texts,
    )


def calculate_embedding_similarities(
    phrases: list[str],
    candidate_values: list[DatabaseValue],
) -> np.ndarray:
    """
    Calculate maximum cosine similarity between each
    candidate value and the user-query phrases.

    Candidate vectors are read from ChromaDB (stored once per database
    value); only the query phrases are embedded here.
    """

    phrase_embeddings = encode_texts(phrases)

    candidate_embeddings = get_value_vectors(
        candidate_values,
        model_name=EMBEDDING_MODEL_NAME,
        encode=encode_texts,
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


def _competition_ranks(scores: list[float]) -> list[int]:
    """Rank 1 = highest score; equal scores share a rank (1, 2, 2, 4)."""

    ranks = [0] * len(scores)
    order = sorted(range(len(scores)), key=lambda index: scores[index], reverse=True)
    for position, index in enumerate(order, start=1):
        previous = order[position - 2] if position > 1 else None
        if previous is not None and scores[previous] == scores[index]:
            ranks[index] = ranks[previous]
        else:
            ranks[index] = position
    return ranks


def assign_ranks(
    candidates: list[RetrievedCandidate],
) -> None:
    """
    Assign independent ranks for edit similarity,
    embedding similarity and schema-context score.
    """

    edit_ranks = _competition_ranks(
        [candidate.edit_similarity for candidate in candidates]
    )
    embedding_ranks = _competition_ranks(
        [candidate.embedding_similarity for candidate in candidates]
    )
    schema_ranks = _competition_ranks(
        [candidate.schema_context_score for candidate in candidates]
    )

    for candidate, edit_rank, embedding_rank, schema_rank in zip(
        candidates,
        edit_ranks,
        embedding_ranks,
        schema_ranks,
        strict=True,
    ):
        candidate.edit_rank = edit_rank
        candidate.embedding_rank = embedding_rank
        candidate.schema_rank = schema_rank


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
    Fuse the edit, embedding and schema rankings:

        RRF = 0.30 / (60 + edit rank)
            + 0.30 / (60 + embedding rank)
            + 0.40 / (60 + schema rank)

    Raw scores are normalised by the maximum, so the best candidate gets 1.0.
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


def retrieve_lsh_scoring_pool(
    question: str,
    phrases: list[str],
    expected_column: str | None = None,
    stats: dict | None = None,
) -> tuple[
    dict[str, tuple[DatabaseValue, str]],
    dict[str, float],
]:
    """
    Return the LSH candidate pool and the embedding score of each candidate.

    Only values found by LSH are kept (narrowed to ``expected_column`` or to
    the question's table context, then capped at MAX_LSH_CANDIDATES). Only
    those candidates' stored ChromaDB vectors are looked up and compared with
    the question phrases -- never the whole database.
    """

    candidates = retrieve_lsh_candidates(
        question,
        extra_phrases=phrases,
    )
    if stats is not None:
        stats["lsh_raw"] = len(candidates)

    if expected_column:
        candidates = {
            key: item
            for key, item in candidates.items()
            if item[0].qualified_column.casefold()
            == expected_column.casefold()
        }
    else:
        candidates = filter_candidates_by_table_context(
            question=question,
            candidates=candidates,
        )

    if stats is not None:
        stats["after_context"] = len(candidates)
        stats["context"] = (
            f"column {expected_column}"
            if expected_column
            else "tables " + (", ".join(sorted(detect_referenced_tables(question))) or "(none named)")
        )

    candidates = limit_lsh_candidates_for_scoring(
        candidates
    )
    if stats is not None:
        stats["scored"] = len(candidates)

    if not candidates:
        return {}, {}

    values = [item[0] for item in candidates.values()]
    try:
        vector_scores = calculate_embedding_similarities(
            phrases,
            values,
        )
    except Exception:
        # An unavailable embedding model cannot disable exact/typo retrieval.
        vector_scores = [0.0] * len(values)

    embedding_by_id = {
        value.value_id: float(score)
        for value, score in zip(values, vector_scores)
    }
    return candidates, embedding_by_id


@lru_cache(maxsize=1)
def get_schema_vocabulary() -> frozenset[str]:
    """Words taken from live table/column names plus the table aliases."""

    words: set[str] = set()

    for table_name in get_table_names():
        words.update(normalize_text(table_name).split())
        for column in get_table_columns(table_name):
            words.update(normalize_text(column["column_name"]).split())

    for aliases in TABLE_PHRASE_ALIASES.values():
        for alias in aliases:
            words.update(normalize_text(alias).split())

    # Status words are deliberately left out: "active" or "delayed" may be a
    # real database value and must be matched exactly or corrected.
    for canonical_term, synonyms in SCHEMA_SYNONYMS.items():
        if canonical_term != "status":
            words.add(canonical_term)
            words.update(synonyms)

    return frozenset(words)


def _word_forms(token: str) -> set[str]:
    """The token plus its simple singular/plural forms."""

    forms = {token, token + "s"}
    if token.endswith("ies"):
        forms.add(token[:-3] + "y")
    if token.endswith("es"):
        forms.add(token[:-2])
    if token.endswith("s"):
        forms.add(token[:-1])
    return forms


def find_words_needing_change(
    question: str,
) -> list[str]:
    """
    Return the question words that value retrieval would have to correct.

    Exact database values written in the question are removed first. Every
    remaining meaningful word must then be an ordinary query word, a schema
    word or a number; anything else (a typo, an abbreviation, a partial entity
    name, an unknown value) needs LSH / edit distance / embeddings.
    """

    remaining = f" {normalize_text(question)} "

    exact_values = sorted(
        {
            normalize_text(str(item[0].value))
            for item in retrieve_explicit_value_candidates(question).values()
        },
        key=len,
        reverse=True,
    )
    for value_text in exact_values:
        remaining = remaining.replace(f" {value_text} ", " ")

    known_words = QUERY_VOCABULARY | get_schema_vocabulary()

    return [
        token
        for token in tokenize_question(remaining)
        if not _NUMBER_TOKEN_PATTERN.fullmatch(token)
        and not (_word_forms(token) & known_words)
    ]


def _exact_match_candidate(
    question: str,
    database_value: DatabaseValue,
) -> RetrievedCandidate:
    """Candidate for a value the user wrote exactly; nothing to correct."""

    return RetrievedCandidate(
        database_value=database_value,
        matched_phrase=normalize_text(str(database_value.value)),
        edit_distance=0,
        normalized_edit_distance=0.0,
        edit_similarity=1.0,
        embedding_similarity=1.0,
        schema_context_score=calculate_schema_context_score(
            question=question,
            database_value=database_value,
        ),
    )


def retrieve_exact_values(
    question: str,
    maximum_results: int = MAX_RESULTS,
    expected_column: str | None = None,
    raw_phrase: str | None = None,
) -> list[RetrievedCandidate] | None:
    """
    Pre-check that runs before LSH.

    Returns the exact database values when the wording needs no change, so the
    question can go straight to MCTS. Returns None when some word needs
    correcting and the full LSH / edit distance / embedding pipeline must run.
    """

    if expected_column:
        if not raw_phrase:
            return None
        target = normalize_text(raw_phrase)
        matches = [
            value
            for value in get_value_index().values_by_id.values()
            if value.qualified_column.casefold() == expected_column.casefold()
            and normalize_text(str(value.value)) == target
        ]
        if not matches:
            return None
        return rank_by_rrf(
            [
                _exact_match_candidate(question, value)
                for value in matches
            ]
        )

    if find_words_needing_change(question):
        return None

    candidates = [
        _exact_match_candidate(question, item[0])
        for item in retrieve_explicit_value_candidates(question).values()
    ]
    return rank_by_rrf(candidates)


def rank_by_rrf(
    candidates: list[RetrievedCandidate],
) -> list[RetrievedCandidate]:
    """Order candidates by their Reciprocal Rank Fusion score (#1 first).

    Equal RRF scores fall back to edit similarity, embedding similarity,
    schema score, then the longer (more specific) value.
    """

    assign_ranks(candidates)
    calculate_rank_fusion(candidates)
    return sorted(
        candidates,
        key=lambda candidate: (
            candidate.combined_rank_score,
            candidate.edit_similarity,
            candidate.embedding_similarity,
            candidate.schema_context_score,
            len(str(candidate.value)),
        ),
        reverse=True,
    )


def _candidate_label(candidate: RetrievedCandidate) -> str:
    return f"{candidate.qualified_column} = {candidate.value!r}"


def _format_retrieval_report(
    *,
    question: str,
    expected_column: str | None,
    raw_phrase: str | None,
    path: str,
    words_needing_change: list[str] | None,
    ranked: list[RetrievedCandidate],
    selected_count: int,
    stats: dict | None = None,
    lsh_pool: list[tuple[DatabaseValue, str]] | None = None,
    rejected: list[tuple[DatabaseValue, str, float, float]] | None = None,
    note: str | None = None,
) -> str:
    """Step-by-step value-retrieval report for the query trace logs."""

    title = (
        f"ENTITY LOOKUP for {expected_column} = {raw_phrase!r}"
        if expected_column
        else "QUESTION CONTEXT (shown to A3 / A5 / A6)"
    )
    lines = [f"VALUE RETRIEVAL | {title}", ""]

    if path == "exact":
        lines += [
            "PRE-CHECK: no word needs correction -> exact database values go "
            "straight to MCTS (LSH skipped; exact values score edit = 1.0 and "
            "cosine = 1.0).",
        ]
    else:
        lines += [
            f"PRE-CHECK: words needing correction = {words_needing_change}",
            "PATH: LSH -> edit distance -> embedding (ChromaDB vectors) -> "
            "schema context -> Reciprocal Rank Fusion",
            "",
            "STEP 1 | LSH SIMILAR CANDIDATES",
        ]
        if stats:
            lines.append(
                f"  raw LSH hits={stats.get('lsh_raw', 0)} | after "
                f"{stats.get('context', 'context')} filter="
                f"{stats.get('after_context', 0)} | scored="
                f"{stats.get('scored', 0)}"
            )
        for number, (value, phrase) in enumerate(lsh_pool or [], start=1):
            lines.append(
                f"  {number:>2}. {value.qualified_column} = {value.value!r}"
                f"  (LSH phrase {phrase!r})"
            )
        if rejected:
            lines += ["", "  Rejected by thresholds (edit distance <= "
                      f"{EDIT_DISTANCE_THRESHOLD} or cosine >= "
                      f"{EMBEDDING_SIMILARITY_THRESHOLD} required):"]
            for value, phrase, distance, cosine in rejected:
                lines.append(
                    f"      {value.qualified_column} = {value.value!r}  "
                    f"(phrase {phrase!r}, edit distance={distance:.3f}, "
                    f"cosine={cosine:.3f})"
                )

    if note:
        lines += ["", note]

    if ranked:
        def ranking(step, heading, score_of, rank_of, detail):
            block = ["", f"{step} | {heading} (highest first)"]
            for candidate in sorted(ranked, key=rank_of):
                block.append(
                    f"  rank {rank_of(candidate):>2} | {score_of(candidate):.3f} | "
                    f"{_candidate_label(candidate)}{detail(candidate)}"
                )
            return block

        lines += ranking(
            "STEP 2", "EDIT-DISTANCE SIMILARITY RANKING",
            lambda c: c.edit_similarity, lambda c: c.edit_rank,
            lambda c: f"  (phrase {c.matched_phrase!r}, edit distance="
                      f"{c.normalized_edit_distance:.3f})",
        )
        lines += ranking(
            "STEP 3", "EMBEDDING COSINE SIMILARITY RANKING",
            lambda c: c.embedding_similarity, lambda c: c.embedding_rank,
            lambda c: "",
        )
        lines += ranking(
            "STEP 4", "SCHEMA-CONTEXT SCORE RANKING",
            lambda c: c.schema_context_score, lambda c: c.schema_rank,
            lambda c: "",
        )

        lines += [
            "",
            "STEP 5 | RECIPROCAL RANK FUSION",
            f"  RRF = {EDIT_RANK_WEIGHT:.2f}/({RRF_CONSTANT:.0f} + edit rank)"
            f" + {EMBEDDING_RANK_WEIGHT:.2f}/({RRF_CONSTANT:.0f} + embedding rank)"
            f" + {SCHEMA_RANK_WEIGHT:.2f}/({RRF_CONSTANT:.0f} + schema rank),"
            " normalised by the highest raw RRF",
        ]
        for position, candidate in enumerate(ranked, start=1):
            raw = (
                EDIT_RANK_WEIGHT * reciprocal_rank(candidate.edit_rank)
                + EMBEDDING_RANK_WEIGHT * reciprocal_rank(candidate.embedding_rank)
                + SCHEMA_RANK_WEIGHT * reciprocal_rank(candidate.schema_rank)
            )
            lines.append(
                f"  #{position:<2} RRF={candidate.combined_rank_score:.4f} "
                f"(raw {raw:.6f} = {EDIT_RANK_WEIGHT:.2f}/(60+{candidate.edit_rank})"
                f" + {EMBEDDING_RANK_WEIGHT:.2f}/(60+{candidate.embedding_rank})"
                f" + {SCHEMA_RANK_WEIGHT:.2f}/(60+{candidate.schema_rank})) | "
                f"{_candidate_label(candidate)}"
            )

    lines += ["", "SELECTED:"]
    chosen = ranked[:selected_count]
    if chosen:
        for candidate in chosen:
            lines.append(f"  #1 -> {_candidate_label(candidate)}")
    else:
        lines.append("  none (no database value passed retrieval)")

    return "\n".join(lines)


def retrieve_relevant_values(
    question: str,
    maximum_results: int = MAX_RESULTS,
    expected_column: str | None = None,
    raw_phrase: str | None = None,
    filters=(),
) -> list[RetrievedCandidate]:
    """
    Run the value-retrieval pipeline (see ``_retrieve_relevant_values_cached``).

    ``filters`` (FilterRequirement items) runs it once per distinct
    column/value, with the value as the raw phrase, so each text filter keeps
    its own #1 candidate. Each call's step-by-step report is also emitted to
    the active retrieval diagnostics (the pre-MCTS snapshot trace).
    """

    calls = (
        [(item.column, item.value) for item in filters]
        if filters
        else [(expected_column, raw_phrase)]
    )
    result = []
    seen = set()
    for column, phrase in calls:
        if (column, phrase) in seen:
            continue
        seen.add((column, phrase))
        result.extend(
            _retrieve_relevant_values_cached(
                question,
                maximum_results,
                column,
                phrase,
            )
        )
        report = get_retrieval_report(question, column, phrase)
        if report:
            emit(report)
    return result


@lru_cache(maxsize=256)
def _retrieve_relevant_values_cached(
    question: str,
    maximum_results: int = MAX_RESULTS,
    expected_column: str | None = None,
    raw_phrase: str | None = None,
) -> list[RetrievedCandidate]:
    """
    Complete value-retrieval pipeline:

    0. Pre-check: if no word needs changing, return the exact database
       values and skip steps 1-7 (see ``retrieve_exact_values``).
    1. Extract phrases from the user question.
    2. Seed exact values explicitly written by the user and retrieve
       approximate candidates through LSH.
    3. Apply table context without deleting exact user-named values.
    4. Calculate edit-distance similarity.
    5. Calculate embedding cosine similarity.
    6. Calculate schema-context relevance.
    7. Rank each score separately, fuse the three ranks with Reciprocal Rank
       Fusion and return only the #1 candidate.
    """

    cleaned_question = question.strip()

    if not cleaned_question:
        return []

    report_key = (cleaned_question, expected_column, raw_phrase)

    exact_candidates = retrieve_exact_values(
        cleaned_question,
        maximum_results=maximum_results,
        expected_column=expected_column,
        raw_phrase=raw_phrase,
    )
    if exact_candidates is not None:
        selected = exact_candidates[:maximum_results]
        print(
            "[ValueRetrieval] pre-check | no word needs change | "
            "path=exact-values -> MCTS | skipped LSH/edit/embedding | "
            f"values={[candidate.value for candidate in selected]}"
        )
        _RETRIEVAL_REPORTS[report_key] = _format_retrieval_report(
            question=cleaned_question,
            expected_column=expected_column,
            raw_phrase=raw_phrase,
            path="exact",
            words_needing_change=None,
            ranked=exact_candidates,
            selected_count=maximum_results,
        )
        return selected

    words_needing_change = (
        [raw_phrase]
        if expected_column
        else find_words_needing_change(cleaned_question)
    )
    print(
        "[ValueRetrieval] pre-check | words needing change="
        f"{words_needing_change} | "
        "path=LSH -> edit distance -> embedding"
    )

    phrases = [raw_phrase] if raw_phrase else extract_query_phrases(cleaned_question)

    def record(ranked, **extra):
        _RETRIEVAL_REPORTS[report_key] = _format_retrieval_report(
            question=cleaned_question,
            expected_column=expected_column,
            raw_phrase=raw_phrase,
            path="lsh",
            words_needing_change=words_needing_change,
            ranked=ranked,
            selected_count=maximum_results,
            **extra,
        )

    if not phrases:
        record([], note="No searchable phrase in the question.")
        return []

    # LSH is the candidate gate. Edit distance and embeddings below only
    # score values that LSH returned.
    pool_stats: dict = {}
    lsh_candidates, embedding_by_id = retrieve_lsh_scoring_pool(
        cleaned_question, phrases, expected_column=expected_column,
        stats=pool_stats)
    if not lsh_candidates:
        record([], stats=pool_stats, note="LSH found no similar candidate.")
        return []
    embedding_similarities = [embedding_by_id.get(key, 0.0) for key in lsh_candidates]

    scored_candidates: list[
        RetrievedCandidate
    ] = []
    rejected: list[tuple[DatabaseValue, str, float, float]] = []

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

        if expected_column:
            schema_context_score = 1.0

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
            rejected.append(
                (
                    database_value,
                    best_phrase,
                    best_normalized_distance,
                    embedding_similarity,
                )
            )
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

    ranked = rank_by_rrf(
        scored_candidates
    )
    record(
        ranked,
        stats=pool_stats,
        lsh_pool=list(lsh_candidates.values()),
        rejected=rejected,
    )
    return ranked[:maximum_results]


def format_retrieved_values_for_prompt(
    question: str,
) -> str:
    """
    Format the selected database value for A3, A5 and A6.

    Only the #1 candidate by Reciprocal Rank Fusion is passed on.
    """

    return format_retrieved_candidates_for_prompt(
        question,
        retrieve_relevant_values(question),
    )


def format_retrieved_candidates_for_prompt(
    question: str,
    candidates: list[RetrievedCandidate],
) -> str:
    """Format already-retrieved candidates without running retrieval again."""

    referenced_tables = detect_referenced_tables(
        question
    )

    wording_is_exact = not find_words_needing_change(question)

    if not candidates:
        if wording_is_exact:
            return (
                "The question needs no value correction and names no "
                "database value. Do not invent a filter value."
            )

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
            "The question needs no value correction. This real SQLite "
            "value appears exactly in the question:"
        )
        if wording_is_exact
        else (
            "This real SQLite value was retrieved using MinHash LSH and "
            "selected as #1 by Reciprocal Rank Fusion of edit distance, "
            "embedding similarity and schema-context relevance:"
        )
    ]

    for candidate in candidates:
        lines.append(
            f"- {candidate.to_prompt_text()}"
        )

    lines.extend(
        [
            "",
            "Use this value only if the question filters on it.",
            "Copy its spelling and capitalization exactly.",
            "Do not invent any other filter value.",
        ]
    )

    return "\n".join(lines)

retrieve_relevant_values.cache_clear = _retrieve_relevant_values_cached.cache_clear
