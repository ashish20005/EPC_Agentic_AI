"""
Value-retrieval context, SQL text-filter value grounding and explicit
entity-lookup detection/validation (moved from action_executor in Phase 4).
Used by the support plan, prompt builders, SQL execution and the executor.
"""

from __future__ import annotations

import re
from functools import lru_cache

from app.alpha_sql.intent.pipeline import build_question_intent
from app.alpha_sql.state import ReasoningState
from app.value_retrieval.retriever import (
    format_retrieved_values_for_prompt,
    retrieve_relevant_values,
)
from app.value_retrieval.phrases import detect_referenced_tables
from app.value_retrieval.scoring import is_strong_entity_grounding_candidate
from app.domain.catalog import ENTITY_LOOKUP_COLUMN_PATTERNS
from app.domain.vocabulary import (
    FILTER_PREDICATE_FIELD_WORDS as _FILTER_PREDICATE_FIELD_WORDS,
    GENERIC_ENTITY_TARGET_WORDS as _GENERIC_ENTITY_TARGET_WORDS,
)


@lru_cache(maxsize=128)
def get_cached_value_retrieval_context(
    question: str,
) -> str:
    """
    Retrieve ranked database values once per unique
    normalized question.

    Alpha-SQL can execute several actions and rollouts for
    the same question. Caching prevents the value-retrieval
    pipeline from repeating identical work for every action.
    """

    try:
        return format_retrieved_values_for_prompt(
            question=question,
        )

    except Exception as error:
        return f"Value retrieval failed. Do not invent database values. Error: {error}"


def get_value_retrieval_context(
    state: ReasoningState,
) -> str:
    """
    Return cached retrieved-value context for the current
    user question.
    """

    normalized_question = " ".join(state.question.strip().split())

    return get_cached_value_retrieval_context(normalized_question)


def extract_retrieved_value_map(
    retrieved_context: str,
) -> dict[str, set[str]]:
    """
    Parse retrieved database values from the value-retrieval
    prompt context.

    Expected lines look like:

    - material_deliveries.delivery_status = 'Delayed'
      [edit_rank=1, ...]

    Both fully-qualified and bare column names are indexed.
    """

    value_map: dict[str, set[str]] = {}

    pattern = re.compile(
        (
            r"^\s*-\s*"
            r"([a-zA-Z_][a-zA-Z0-9_]*"
            r"(?:\.[a-zA-Z_][a-zA-Z0-9_]*)?)"
            r"\s*=\s*"
            r"['\"]([^'\"]+)['\"]"
        ),
        flags=re.MULTILINE,
    )

    for match in pattern.finditer(retrieved_context):
        full_column = match.group(1).lower()
        bare_column = full_column.split(".")[-1]
        value = match.group(2)

        value_map.setdefault(
            full_column,
            set(),
        ).add(value)

        value_map.setdefault(
            bare_column,
            set(),
        ).add(value)

    return value_map


def extract_sql_text_filters(
    sql: str,
) -> list[tuple[str, str, str]]:
    """
    Extract simple text equality and LIKE filters.

    Supported forms include:

        table.column = 'value'
        table.column LIKE '%value%'
        LOWER(table.column) LIKE '%value%'
        UPPER(table.column) = 'VALUE'

    Returning the operator prevents an LLM from bypassing exact value
    grounding simply by changing ``=`` into ``LIKE``.
    """

    pattern = re.compile(
        (
            r"(?:(?:LOWER|UPPER)\s*\(\s*)?"
            r"\b("
            r"[a-zA-Z_][a-zA-Z0-9_]*"
            r"(?:\.[a-zA-Z_][a-zA-Z0-9_]*)?"
            r")"
            r"\s*\)?\s*"
            r"(=|LIKE)\s*"
            r"(['\"])(.*?)\3"
        ),
        flags=re.IGNORECASE | re.DOTALL,
    )

    return [
        (
            match.group(1),
            match.group(2).upper(),
            match.group(4),
        )
        for match in pattern.finditer(sql)
    ]


def _question_allows_like_filter(
    state: ReasoningState,
    sql_value: str,
) -> bool:
    """
    Return True only when the user explicitly requested substring/fuzzy
    matching and the LIKE fragment itself came from the user question.
    """

    normalized_question = " ".join(state.question.strip().casefold().split())

    explicitly_fuzzy = bool(
        re.search(
            (
                r"\b("
                r"contains?|containing|"
                r"starts?\s+with|"
                r"ends?\s+with|"
                r"similar\s+to|"
                r"like"
                r")\b"
            ),
            normalized_question,
            flags=re.IGNORECASE,
        )
    )

    if not explicitly_fuzzy:
        return False

    literal_fragment = sql_value.replace("%", " ").replace("_", " ")
    literal_fragment = " ".join(literal_fragment.strip().casefold().split())

    if not literal_fragment:
        return False

    return literal_fragment in normalized_question


def _intent_allows_text_filter(
    state: ReasoningState,
    column: str,
    sql_value: str,
) -> bool:
    """Return True when a deterministic question-intent filter authorizes the literal."""

    intent = build_question_intent(state.question)
    bare_column = column.lower().split(".")[-1]
    normalized_value = " ".join(sql_value.strip().casefold().split())

    for requirement in intent.required_filters:
        if not requirement.value_is_text:
            continue
        if requirement.operator != "=":
            continue
        if requirement.column.lower().split(".")[-1] != bare_column:
            continue
        if " ".join(requirement.value.strip().casefold().split()) == normalized_value:
            return True

    return False


def validate_sql_value_grounding(
    state: ReasoningState,
    sql: str,
) -> list[str]:
    """
    Validate SQL string literals against retrieved SQLite values and reject
    obvious placeholder literals even when A3 was skipped.
    """

    retrieved_context = get_value_retrieval_context(state)
    value_map = extract_retrieved_value_map(retrieved_context)
    errors: list[str] = []
    intent = build_question_intent(state.question)

    placeholder_values = {
        "vendor_name",
        "project_name",
        "material_name",
        "activity_name",
        "milestone_name",
        "contractor_name",
        "vendor name",
        "project name",
        "material name",
        "activity name",
        "milestone name",
        "contractor name",
        "value",
        "name",
        "status",
    }

    for (
        column,
        operator,
        sql_value,
    ) in extract_sql_text_filters(sql):
        normalized_column = column.lower()
        bare_column = normalized_column.split(".")[-1]
        normalized_value = " ".join(sql_value.strip().lower().split())

        # Approximate natural-language text must first be resolved through the
        # custom value-retrieval pipeline.  Do not let A5/A6 evade that rule by
        # swapping an exact equality filter for LIKE '%user text%'.
        if operator == "LIKE":
            if _question_allows_like_filter(
                state=state,
                sql_value=sql_value,
            ):
                continue

            errors.append(
                f"Value grounding failed for {column}: SQL used LIKE "
                f"{sql_value!r}, but the user did not explicitly request "
                "substring/fuzzy matching. Resolve the user's approximate "
                "text through value retrieval and use the exact retrieved "
                "database value with '=' instead."
            )
            continue

        if (
            intent.required_temporal_column is not None
            and intent.required_temporal_year is not None
            and (bare_column.endswith("_date") or bare_column == "date")
        ):
            required_date_column = intent.required_temporal_column.lower().split(".")[
                -1
            ]

            if bare_column != required_date_column:
                errors.append(
                    f"Value grounding failed for {column}: the user requested "
                    f"{intent.required_temporal_column} for calendar year "
                    f"{intent.required_temporal_year}, not {column}."
                )
                continue

            if re.fullmatch(
                r"\d{4}-\d{2}-\d{2}",
                sql_value.strip(),
            ):
                errors.append(
                    f"Value grounding failed for {column}: the user requested "
                    f"the whole year {intent.required_temporal_year}, so the SQL "
                    f"must not invent the exact date {sql_value!r}."
                )
                continue

        if normalized_value in placeholder_values or normalized_value == bare_column:
            errors.append(
                f"Value grounding failed for {column}: {sql_value!r} is a placeholder, not a real database value."
            )
            continue

        allowed_values = value_map.get(normalized_column) or value_map.get(bare_column)
        if not allowed_values:
            if _intent_allows_text_filter(
                state=state,
                column=column,
                sql_value=sql_value,
            ):
                continue

            errors.append(
                f"Value grounding failed for {column}: SQL used {sql_value!r}, "
                "but that text literal was not found in retrieved database values "
                "and is not a deterministic filter required by the user question."
            )
            continue

        allowed_lookup = {value.casefold(): value for value in allowed_values}
        if sql_value.casefold() in allowed_lookup:
            continue

        expected_values = ", ".join(repr(value) for value in sorted(allowed_values))
        errors.append(
            f"Value grounding failed for {column}: SQL used {sql_value!r}, "
            f"but value retrieval found database value(s) {expected_values}. "
            "Use the retrieved database spelling exactly."
        )

    return errors


_FILTER_PREDICATE_RELATION_WORDS = {
    "above",
    "after",
    "are",
    "before",
    "below",
    "between",
    "equal",
    "equals",
    "greater",
    "is",
    "less",
    "like",
    "over",
    "under",
}


def _looks_like_filter_predicate(text: str) -> bool:
    """Return True when a short ``of/for`` phrase is a filter, not a name.

    ``_detect_explicit_named_entity_lookup`` intentionally supports natural
    phrases such as ``details of FlowLine Piping Solutions``. A broad
    ``of/for <text>`` extractor, however, must not reinterpret ordinary filter
    clauses such as ``for completion percent is 100`` as a named contractor.

    This helper stays schema-agnostic: it looks for comparison syntax and for
    field-like words combined with a numeric/date value or a comparison word.
    It does not try to decide which table owns the filter.
    """

    cleaned = re.sub(r"^[\s'\"]+|[\s'\"]+$", "", text.strip())
    if not cleaned:
        return False

    if re.search(r"(?:!=|<>|>=|<=|=|>|<)", cleaned):
        return True

    tokens = [
        token.casefold() for token in re.findall(r"[A-Za-z0-9][A-Za-z0-9_-]*", cleaned)
    ]
    token_set = set(tokens)
    has_field_word = bool(token_set & _FILTER_PREDICATE_FIELD_WORDS)
    has_relation_word = bool(token_set & _FILTER_PREDICATE_RELATION_WORDS)
    has_numeric_value = bool(
        re.search(r"(?<![A-Za-z])[-+]?\d+(?:\.\d+)?%?(?![A-Za-z])", cleaned)
    )
    has_date_value = bool(re.search(r"\b\d{4}[-/]\d{1,2}[-/]\d{1,2}\b", cleaned))

    # Natural text filters often omit ``is``: ``for location Kochi`` or
    # ``for status Active``. If the phrase starts with a known non-name field
    # and supplies at least one value token, it is a predicate rather than a
    # named EPC entity. This prevents the nearest-entity heuristic from turning
    # ``location Kochi`` into an activity_name lookup merely because
    # ``activity name`` appeared earlier in the SELECT list.
    starts_with_field = bool(
        tokens and tokens[0] in _FILTER_PREDICATE_FIELD_WORDS and len(tokens) >= 2
    )

    # A comparison word sitting between a left-hand phrase and a value is
    # itself strong predicate evidence even when the schema phrase is misspelled
    # (e.g. ``expense catogry is labour``).  Typed entity forms such as
    # ``vendor name is X`` are handled by the earlier dedicated ``name is``
    # extractor, which extracts only X, so this does not weaken fail-closed
    # entity grounding.
    has_infix_relation = any(
        token in _FILTER_PREDICATE_RELATION_WORDS and 0 < index < len(tokens) - 1
        for index, token in enumerate(tokens)
    )

    return bool(
        has_infix_relation
        or starts_with_field
        or (
            has_field_word
            and (has_relation_word or has_numeric_value or has_date_value)
        )
    )


def _looks_like_explicit_entity_value(text: str) -> bool:
    """Return True only for short literal-looking entity phrases.

    This deliberately stays conservative.  Its purpose is not to resolve the
    entity; the retrieval pipeline still does that.  It only detects that the
    user supplied a specific name-like value and therefore that removing the
    entity filter would change the question into an unfiltered query.
    """

    cleaned = re.sub(r"^[\s'\"]+|[\s'\"]+$", "", text.strip())
    cleaned = re.sub(
        r"\s+(?:inside|in)\s+(?:my|the)\s+database\s*$",
        "",
        cleaned,
        flags=re.IGNORECASE,
    ).strip()

    if not cleaned:
        return False

    # ``of`` and ``for`` can introduce a real entity name, but they also
    # introduce ordinary predicates. Never turn a predicate-looking phrase
    # into a mandatory named-entity filter.
    if _looks_like_filter_predicate(cleaned):
        return False

    tokens = re.findall(r"[A-Za-z0-9][A-Za-z0-9_-]*", cleaned)
    if not 1 <= len(tokens) <= 6:
        return False

    lowered = {token.casefold() for token in tokens}
    if lowered & _GENERIC_ENTITY_TARGET_WORDS:
        return False

    return any(re.search(r"[A-Za-z]", token) for token in tokens)


def _detect_explicit_named_entity_lookup(
    question: str,
) -> tuple[str, str] | None:
    """Detect a typed, explicit name lookup without guessing its DB value.

    The name phrase is detected first, then bound to the nearest entity field
    mentioned in the question.  This matters for queries such as:

        "Find FlowLe Pip Solutons and show its vendor id ... material ids ..."

    where the supplied name identifies the vendor, not the later material IDs.
    """

    compact = " ".join(question.strip().split())
    if not compact:
        return None

    extraction_patterns = (
        r"\bfind\s+(.+?)(?=\s+(?:and|then)\s+(?:show|give|list|display)\b|\s+show\b|,|$)",
        r"\b(?:named|called|name\s+is)\s+['\"]?(.+?)['\"]?(?=,|\s+(?:and|then)\b|$)",
        r"\b(?:of|for)\s+(.+?)(?=,|\s+(?:and|then)\s+(?:show|give|list|display)\b|$)",
    )

    target_match: re.Match[str] | None = None
    user_entity_text: str | None = None

    for pattern in extraction_patterns:
        match = re.search(pattern, compact, flags=re.IGNORECASE)
        if not match:
            continue

        candidate = match.group(1).strip()
        if _looks_like_explicit_entity_value(candidate):
            target_match = match
            user_entity_text = candidate
            break

    if target_match is None or user_entity_text is None:
        return None

    target_center = (target_match.start(1) + target_match.end(1)) / 2.0
    nearest: tuple[float, int, str] | None = None

    for priority, (pattern, column) in enumerate(ENTITY_LOOKUP_COLUMN_PATTERNS):
        for entity_match in re.finditer(pattern, compact, flags=re.IGNORECASE):
            entity_center = (entity_match.start() + entity_match.end()) / 2.0
            distance = abs(entity_center - target_center)
            candidate_key = (distance, priority, column)
            if nearest is None or candidate_key < nearest:
                nearest = candidate_key

    if nearest is None:
        # The explicit entity TYPE itself may be misspelled (for example
        # ``vender nam ...``). The value-retrieval layer already performs
        # conservative typo-aware table detection. Reuse that signal only as a
        # fail-closed fallback, and only when it identifies exactly ONE
        # name-bearing entity table. This prevents an unresolved named entity
        # from being weakened into LIKE/fuzzy SQL merely because the entity
        # label had a typo.
        table_to_name_column = {
            "materials": "material_name",
            "vendors": "vendor_name",
            "contractors": "contractor_name",
            "projects": "project_name",
            "construction_activities": "activity_name",
            "project_milestones": "milestone_name",
        }
        referenced_entity_columns = {
            table_to_name_column[table_name]
            for table_name in detect_referenced_tables(compact)
            if table_name in table_to_name_column
        }
        if len(referenced_entity_columns) != 1:
            return None
        return next(iter(referenced_entity_columns)), user_entity_text

    return nearest[2], user_entity_text


def validate_required_retrieved_entity_filter(
    state: ReasoningState,
    sql: str,
) -> list[str]:
    """
    Prevent A5/A6 from deleting a strongly grounded entity condition.

    MCTS paths are allowed to skip A3.  Therefore a strong entity value found
    directly by the custom LSH + lexical + embedding retrieval pipeline must
    still survive into the final SQL even when ``state.identified_values`` is
    empty.

    Only strong lexical/fuzzy evidence is promoted to a hard requirement; an
    embedding-only semantic match is not enough to force a filter.
    """

    try:
        # Inspect the full normal retrieval shortlist rather than only the
        # top five. A strong full entity match can otherwise be hidden behind
        # several weaker exact one-token values such as the category "Solar".
        candidates = retrieve_relevant_values(
            question=state.question,
            maximum_results=15,
        )
    except Exception:
        # The normal value-retrieval context already reports retrieval errors.
        # Do not turn a secondary safeguard into a new runtime failure.
        return []

    # Use exactly the same strong-entity definition as the retriever's final
    # ranking. This keeps prompt ranking and hard SQL validation consistent.
    strong_candidates = [
        candidate
        for candidate in candidates
        if is_strong_entity_grounding_candidate(candidate)
    ]

    explicit_lookup = _detect_explicit_named_entity_lookup(state.question)

    if explicit_lookup is not None:
        expected_lookup_column, user_entity_text = explicit_lookup

        # When the question names a specific typed entity (for example a
        # material) only a strong candidate from that entity-name column can
        # satisfy the lookup.  A strong incidental value from another column
        # must not mask a failed material/vendor/contractor lookup.
        typed_strong_candidates = [
            candidate
            for candidate in strong_candidates
            if candidate.column_name.strip().casefold() == expected_lookup_column
        ]

        if not typed_strong_candidates:
            return [
                (
                    "Explicit entity lookup could not be grounded. "
                    f"The question supplies the specific {expected_lookup_column} "
                    f"text {user_entity_text!r}, but value retrieval did not "
                    "produce a strong exact database entity candidate for that "
                    "column. Do not delete the entity condition, weaken it to an "
                    "unrelated filter, or return unfiltered rows. Keep this SQL "
                    "candidate invalid until value retrieval resolves the exact "
                    "database value."
                )
            ]

        strong_candidates = typed_strong_candidates

    if not strong_candidates:
        return []

    best = max(
        strong_candidates,
        key=lambda candidate: (
            candidate.edit_similarity,
            len(candidate.matched_phrase.split()),
            candidate.combined_rank_score,
            candidate.embedding_similarity,
            candidate.schema_context_score,
        ),
    )

    expected_column = best.column_name.strip().casefold()
    expected_value = str(best.value).strip().casefold()
    normalized_sql = " ".join(sql.casefold().split())

    if expected_column in normalized_sql and expected_value in normalized_sql:
        return []

    return [
        (
            "SQL dropped a strongly grounded entity condition. "
            f"The user's wording matched {best.qualified_column} = "
            f"{best.value!r} with lexical similarity "
            f"{best.edit_similarity:.3f}. Preserve that exact retrieved "
            "entity filter instead of deleting or weakening it."
        )
    ]
