"""Schema column matching: fuzzy alias lookup, leading-column matches and
filter-clause boundary helpers. Used by the projection, output-scope and
schema-filter detectors and by ``build_question_intent``.
"""

from __future__ import annotations

import re

from rapidfuzz.distance import Levenshtein

from app.domain.catalog import (  # noqa: F401  (schema knowledge, plan step 3.5)
    COLUMN_OWNER_TABLES as _DIRECT_COLUMN_OWNER_TABLES,
)
from app.domain.vocabulary import (  # noqa: F401  (schema knowledge, plan step 3.5)
    PROJECTION_ALIASES as _DIRECT_PROJECTION_ALIASES,
)


def _schema_token_is_close(user_token: str, canonical_token: str) -> bool:
    """Cheap edit-distance check for controlled schema/intent vocabulary.

    This intentionally reuses the same Levenshtein idea as the Value Retrieval
    module, but only against a tiny in-memory schema vocabulary. No LSH,
    embeddings, database scan, or LLM call is performed here.
    """

    user_token = user_token.lower().strip()
    canonical_token = canonical_token.lower().strip()
    if user_token == canonical_token:
        return True
    if not user_token or not canonical_token:
        return False

    # Never fuzz tiny control tokens such as PO / ID / AS.
    if min(len(user_token), len(canonical_token)) <= 3:
        return False

    # Treat a single adjacent transposition as one typo. Standard
    # Levenshtein counts a swap as two edits, which previously caused
    # schema words such as ``statsu`` -> ``status`` to miss the projection
    # vocabulary even though the intent is unambiguous.
    if len(user_token) == len(canonical_token) and len(user_token) >= 4:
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

    max_distance = 1 if maximum_length <= 5 else 2
    minimum_similarity = 0.70
    return distance <= max_distance and similarity >= minimum_similarity


def _fuzzy_phrase_match(
    text: str,
    phrase: str,
) -> tuple[int, int] | None:
    """Find a controlled schema phrase with typo tolerance.

    Only contiguous word windows with the same token count are considered.
    This prevents arbitrary user/database value text from being spell-corrected.
    """

    word_matches = list(re.finditer(r"[a-z0-9]+", text.lower()))
    target_tokens = re.findall(r"[a-z0-9]+", phrase.lower())
    if not word_matches or not target_tokens:
        return None

    width = len(target_tokens)
    if width > len(word_matches):
        return None

    best: tuple[int, int, int] | None = None
    for start_index in range(0, len(word_matches) - width + 1):
        window = word_matches[start_index : start_index + width]
        window_tokens = [item.group(0) for item in window]
        if not all(
            _schema_token_is_close(user_token, target_token)
            for user_token, target_token in zip(
                window_tokens, target_tokens, strict=True
            )
        ):
            continue

        total_distance = sum(
            Levenshtein.distance(user_token, target_token)
            for user_token, target_token in zip(
                window_tokens, target_tokens, strict=True
            )
        )
        candidate = (total_distance, window[0].start(), window[-1].end())
        if best is None or candidate < best:
            best = candidate

    if best is None:
        return None
    return best[1], best[2]


def _find_projection_alias(
    scope: str,
    alias: str,
) -> tuple[int, int] | None:
    exact = re.search(
        rf"\b{re.escape(alias)}\b",
        scope,
        flags=re.IGNORECASE,
    )
    if exact is not None:
        return exact.start(), exact.end()

    # V26: never fuzzy-match a one-token output alias against arbitrary prose.
    # A single schema word such as ``project`` can be only two edits away from
    # a database VALUE such as ``reject``. Treating that as an output column is
    # exactly how value/filter text leaked into SELECT. Multi-token schema
    # labels retain typo tolerance because their structure is far less ambiguous.
    if len(re.findall(r"[a-z0-9]+", alias.lower())) == 1:
        return None

    return _fuzzy_phrase_match(scope, alias)


def _leading_schema_column_match(
    text: str,
    *,
    filterable_only: bool = False,
) -> tuple[str, int] | None:
    """Return the most specific schema column that starts ``text``.

    This is a structural helper, not a value matcher.  Longer aliases win over
    shorter overlapping aliases (for example ``project status`` before the bare
    entity word ``project``).  When ``filterable_only`` is true, only columns
    that can sensibly lead a WHERE-style predicate are considered.
    """

    normalized = text.lstrip()
    filterable_columns = {
        "location",
        "project_name",
        "project_status",
        "vendor_name",
        "vendor_category",
        "contractor_name",
        "material_name",
        "activity_name",
        "activity_status",
        "milestone_name",
        "po_number",
        "po_status",
        "completion_percentage",
        "delay_reason",
        "ordered_quantity",
        "delivered_quantity",
        "performance_rating",
        "approved_budget",
        "amount",
        "expense_date",
        "expense_category",
        "order_date",
        "expected_delivery_date",
        "actual_delivery_date",
        "inspection_status",
        "delivery_status",
        "unit_price",
        "total_amount",
        "client_name",
        "contact_email",
        "specialisation",
        "standard_cost",
    }

    candidates: list[tuple[int, str]] = []
    for aliases, column_name in _DIRECT_PROJECTION_ALIASES:
        if filterable_only and column_name not in filterable_columns:
            continue
        for alias in aliases:
            alias_match = _find_projection_alias(normalized, alias)
            if alias_match is None or alias_match[0] != 0:
                continue
            candidates.append((alias_match[1], column_name))

    if not candidates:
        return None

    # Longest leading alias wins.  This prevents nested aliases such as
    # ``amount`` from beating ``total amount`` and bare entity nouns from
    # beating qualified fields such as ``project status``.
    end, column_name = max(candidates, key=lambda item: item[0])
    return column_name, end


def _starts_with_another_schema_field(text: str) -> bool:
    """Return True when a connector is followed by another output-like field."""

    remainder = text.lstrip(" ,;/")
    remainder = re.sub(r"^(?:and|or)\s+", "", remainder, flags=re.IGNORECASE)
    return _leading_schema_column_match(remainder, filterable_only=False) is not None


def _with_starts_filter_clause(relation_tail: str) -> bool:
    """Disambiguate output-conjunction WITH from predicate/filter WITH.

    Generic examples::

        show A with B                    -> B is an output
        show A with B and C              -> B/C are outputs
        show A with B = 10               -> B is a filter
        show A, B with B = 10            -> B is output + filter
        show A with B Active             -> B is a shorthand filter

    The function never looks at database values.  It only checks the grammar
    immediately following a schema field, so it remains value-agnostic and
    reusable across tables/columns.
    """

    match = re.match(
        r"with\s+(?:the\s+)?(?P<tail>.*)",
        relation_tail.strip(),
        flags=re.IGNORECASE,
    )
    if match is None:
        return False

    tail = match.group("tail").strip()
    leading_match = _leading_schema_column_match(tail, filterable_only=True)
    if leading_match is None:
        return False

    _column_name, field_end = leading_match
    remainder = tail[field_end:].strip()

    # No value/predicate follows the field: "with B" is an output conjunction.
    if not remainder:
        return False

    # Another schema field joined by AND/OR/comma means an output list:
    # "with B and C" / "with B, C".  Predicate evidence on B would have
    # appeared before that connector and is handled below.
    if re.match(r"^(?:,|and\b|or\b)", remainder, flags=re.IGNORECASE):
        if _starts_with_another_schema_field(remainder):
            return False

    # Structural clauses after the field do not turn that field into a filter.
    # Examples: "with B ordered by C", "with B where C = 10".
    if re.match(
        r"^(?:where\b|whose\b|for\b|of\b|from\b|inside\b|including\b|include\b|"
        r"related\s+to\b|associated\s+with\b|"
        r"(?:order(?:ed)?|sort(?:ed)?|group(?:ed)?|rank(?:ed)?)\s+by\b)",
        remainder,
        flags=re.IGNORECASE,
    ):
        return False

    # Explicit predicate syntax is unambiguous.
    if re.match(
        r"^(?:is\b|is\s+not\b|equals?\b|equal\s+to\b|==|=|!=|<>|>=|<=|>|<|"
        r"like\b|contains?\b|starts?\s+with\b|ends?\s+with\b|"
        r"in\b|not\s+in\b|between\b|not\s+between\b|"
        r"is\s+null\b|is\s+not\s+null\b)",
        remainder,
        flags=re.IGNORECASE,
    ):
        return True

    # A literal/value immediately after the field is natural shorthand for a
    # predicate: "with status Active", "with quantity 80", "with reason 'x'".
    if re.match(
        r"^(?:[-+]?\d|['\"]|null\b|true\b|false\b)", remainder, flags=re.IGNORECASE
    ):
        return True

    # If the next words begin another known schema field, treat WITH as an
    # output connector rather than assuming the first field owns a text value.
    if _starts_with_another_schema_field(remainder):
        return False

    # Remaining free text after a recognized filterable field is a shorthand
    # value phrase (e.g. "with project status Active" or "with delay reason
    # valve reject").  This does not canonicalize the value; A3/value retrieval
    # remains responsible for that.
    return True


def _prepositional_schema_filter_target_match(relation_tail: str) -> bool:
    """Return True when FOR/OF/WITH begins a controlled schema-field filter.

    Matching is typo tolerant only against the small schema vocabulary.  The
    field must begin immediately after the preposition (optionally ``the``),
    so unrelated prose is not treated as a filter boundary.
    """

    match = re.match(
        r"(?:for|of|with)\s+(?:the\s+)?(?P<tail>.*)",
        relation_tail.strip(),
        flags=re.IGNORECASE,
    )
    if match is None:
        return False

    tail = match.group("tail").strip()
    # Only the leading few words can name the filter field. Keeping this
    # window small prevents distant answer text from matching accidentally.
    leading_words = re.findall(r"[a-z0-9]+", tail.lower())[:4]
    leading = " ".join(leading_words)
    if not leading:
        return False

    filterable_columns = {
        "location",
        "project_name",
        "project_status",
        "vendor_name",
        "vendor_category",
        "contractor_name",
        "material_name",
        "activity_name",
        "activity_status",
        "milestone_name",
        "po_number",
        "po_status",
        "completion_percentage",
        "delay_reason",
        "ordered_quantity",
        "delivered_quantity",
        "performance_rating",
        "approved_budget",
        "amount",
        "expense_date",
        "expense_category",
        "order_date",
        "expected_delivery_date",
        "actual_delivery_date",
    }

    for aliases, column_name in _DIRECT_PROJECTION_ALIASES:
        if column_name not in filterable_columns:
            continue
        for alias in aliases:
            alias_match = _find_projection_alias(leading, alias)
            if alias_match is not None and alias_match[0] == 0:
                return True
    return False


def _resolve_direct_column_owner_table(
    column_name: str,
    normalized_question: str,
    requested_outputs: list[str] | tuple[str, ...] | set[str],
) -> str | None:
    """Resolve the base-table owner for a requested schema column.

    Some live-schema column names are intentionally duplicated across tables.
    ``contact_email`` exists for both vendors and contractors, so a global
    one-column -> one-table mapping is unsafe. Resolve ambiguous ownership from
    the co-requested entity/context and otherwise fail open (no invented table).
    """

    if column_name != "contact_email":
        return _DIRECT_COLUMN_OWNER_TABLES.get(column_name)

    outputs = set(requested_outputs)
    contractor_context = "contractor_name" in outputs
    vendor_context = "vendor_name" in outputs

    # Also consider an explicitly mentioned owner even when its name is only a
    # filter, using the same tiny typo-tolerant schema vocabulary.
    if not contractor_context:
        contractor_context = any(
            _find_projection_alias(normalized_question, alias) is not None
            for alias in ("contractor", "contractor name")
        )
    if not vendor_context:
        vendor_context = any(
            _find_projection_alias(normalized_question, alias) is not None
            for alias in ("vendor", "vendor name")
        )

    if contractor_context and not vendor_context:
        return "contractors"
    if vendor_context and not contractor_context:
        return "vendors"

    # Ambiguous/no owner context: do not force an unrelated relation. Other
    # requested fields or deterministic filters can still establish the table.
    return None
