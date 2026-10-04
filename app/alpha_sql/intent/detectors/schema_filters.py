"""Numeric and text schema filter detectors ("budget over X", "name
starts with Y"). Called by ``build_question_intent``.
"""

from __future__ import annotations

import re

from app.domain.vocabulary import (  # noqa: F401  (schema knowledge, plan step 3.5)
    PROJECTION_ALIASES as _DIRECT_PROJECTION_ALIASES,
)
from app.alpha_sql.intent.detectors.schema_match import _find_projection_alias
from app.alpha_sql.intent.normalize import _normalize_and_repair_question


def _detect_numeric_schema_filters(
    question: str,
) -> list[tuple[str, str, str]]:
    """Detect numeric WHERE-style predicates with typo-tolerant schema terms.

    Example: ``orded quantit is 20`` resolves to ``ordered_quantity = 20``.
    The numeric literal is never hard-coded; it is read from the question.
    """

    normalized = _normalize_and_repair_question(question.replace("_", " "))
    results: list[tuple[str, str, str]] = []
    comparator_pattern = re.compile(
        r"(?P<operator>is|equals?|equal\s+to|==|=|!=|<>|>=|<=|>|<)\s*"
        r"(?P<value>[-+]?\d+(?:\.\d+)?)\b",
        flags=re.IGNORECASE,
    )
    operator_map = {
        "is": "=",
        "equal": "=",
        "equals": "=",
        "equal to": "=",
        "==": "=",
        "=": "=",
        "!=": "!=",
        "<>": "!=",
        ">=": ">=",
        "<=": "<=",
        ">": ">",
        "<": "<",
    }

    # IDs and numeric/amount/quantity/percentage fields are safe numeric filter
    # candidates. Text/status/name fields remain grounded through the normal
    # value-retrieval path instead of this helper.
    numeric_filter_columns = {
        "project_id",
        "vendor_id",
        "material_id",
        "contractor_id",
        "activity_id",
        "milestone_id",
        "po_item_id",
        "po_id",
        "approved_budget",
        "amount",
        "performance_rating",
        "standard_cost",
        "ordered_quantity",
        "delivered_quantity",
        "completion_percentage",
    }

    for comparison in comparator_pattern.finditer(normalized):
        left_text = normalized[: comparison.start()].rstrip()
        candidates: list[tuple[int, int, str]] = []

        for aliases, column_name in _DIRECT_PROJECTION_ALIASES:
            if column_name not in numeric_filter_columns:
                continue
            for alias in aliases:
                match = _find_projection_alias(left_text, alias)
                if match is None:
                    continue
                start, end = match
                # Prefer the schema phrase closest to the comparator, then the
                # longer phrase when two aliases end at the same point.
                gap = len(left_text) - end
                if gap > 12:
                    continue
                candidates.append((gap, -(end - start), column_name))

        if not candidates:
            continue

        candidates.sort()
        column_name = candidates[0][2]
        raw_operator = " ".join(comparison.group("operator").lower().split())
        operator = operator_map.get(raw_operator, "=")
        value = comparison.group("value")
        item = (column_name, operator, value)
        if item not in results:
            results.append(item)

    # Natural shorthand often omits ``is``/``=`` after a filter preposition,
    # e.g. ``for completion percentag 72``. Detect this generically against
    # controlled numeric schema fields; the number itself always comes from
    # the user question.
    shorthand_pattern = re.compile(
        r"\b(?:for|of|with)\s+(?P<label>[a-z][a-z0-9_\- ]{0,48}?)\s+"
        r"(?P<value>[-+]?\d+(?:\.\d+)?)\s*%?\b",
        flags=re.IGNORECASE,
    )
    for shorthand in shorthand_pattern.finditer(normalized):
        label = " ".join(shorthand.group("label").split())
        candidates: list[tuple[int, int, str]] = []
        for aliases, column_name in _DIRECT_PROJECTION_ALIASES:
            if column_name not in numeric_filter_columns:
                continue
            for alias in aliases:
                alias_match = _find_projection_alias(label, alias)
                if alias_match is None:
                    continue
                start, end = alias_match
                # The schema phrase must consume the shorthand label rather
                # than matching a distant word inside it.
                if start > 0 or len(label) - end > 2:
                    continue
                candidates.append((start, -(end - start), column_name))

        if not candidates:
            continue
        candidates.sort()
        column_name = candidates[0][2]
        item = (column_name, "=", shorthand.group("value"))
        if item not in results:
            results.append(item)

    return results


def _detect_text_schema_filters(
    question: str,
) -> list[tuple[str, str, str]]:
    """Detect explicit text predicates using typo-tolerant schema labels.

    This is the text sibling of ``_detect_numeric_schema_filters``.  It keeps
    filter values out of the answer projection and prevents phrases such as
    ``for expense catogry is labour`` from being mistaken for a named EPC
    entity.  Both the schema label and the literal come from the user question;
    no database value is hard-coded here.  Exact DB-value grounding is still
    enforced later by the normal Value Retrieval / semantic-validation layer.
    """

    normalized = _normalize_and_repair_question(question.replace("_", " "))
    results: list[tuple[str, str, str]] = []

    # Restrict this deterministic parser to text-valued schema concepts.  Name
    # values are still verified against Value Retrieval before SQL is accepted.
    text_filter_columns = {
        "project_name",
        "project_status",
        "client_name",
        "location",
        "vendor_name",
        "vendor_category",
        "contact_email",
        "material_name",
        "contractor_name",
        "specialisation",
        "activity_name",
        "activity_status",
        "delay_reason",
        "milestone_name",
        "po_number",
        "po_status",
        "delivery_status",
        "inspection_status",
        "expense_category",
        "description",
    }

    pattern = re.compile(
        r"\b(?:for|where|whose|with)\s+"
        r"(?P<label>[a-z][a-z0-9_\- ]{0,56}?)\s+"
        r"(?P<operator>is|equals?|equal\s+to|==|=)\s*"
        r"(?P<value>['\"]?[^,;]+?['\"]?)"
        r"(?=\s+(?:and|then)\b|\s+inside\s+(?:my\s+|the\s+)?database\b|$)",
        flags=re.IGNORECASE,
    )

    for match in pattern.finditer(normalized):
        label = " ".join(match.group("label").split())
        raw_value = match.group("value").strip()
        value = raw_value.strip("'\"").strip()
        if not value:
            continue

        candidates: list[tuple[int, int, str]] = []
        for aliases, column_name in _DIRECT_PROJECTION_ALIASES:
            if column_name not in text_filter_columns:
                continue
            for alias in aliases:
                alias_match = _find_projection_alias(label, alias)
                if alias_match is None:
                    continue
                start, end = alias_match
                # The schema label should explain essentially the whole left
                # side; this prevents a distant output word from becoming a
                # filter owner.
                if start > 0 or len(label) - end > 3:
                    continue
                candidates.append((start, -(end - start), column_name))

        if not candidates:
            continue
        candidates.sort()
        column_name = candidates[0][2]
        item = (column_name, "=", value)
        if item not in results:
            results.append(item)

    return results
