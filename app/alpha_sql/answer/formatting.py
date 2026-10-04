"""
Shared helpers for final answers: configuration constants, row extraction, and
column/value/entity labelling. Used by ``formatters``, ``llm_summary``, ``preview`` and
``generate``.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from typing import Any

from app.settings import env_bool
from app.domain.vocabulary import (  # (schema knowledge, plan step 3.5)
    COLUMN_LABELS,
    ANSWER_IDENTITY_COLUMNS as IDENTITY_COLUMNS,
    PREFERRED_DETAIL_COLUMNS,
)


# ------------------------------------------------------------------
# Final-answer configuration
# ------------------------------------------------------------------
#
# The normal path is deterministic and therefore adds no extra LLM
# latency after HITL approval.  For wide/complex result sets, an optional
# local-LLM summarizer can be enabled with:
#
#     FINAL_ANSWER_USE_LLM=true
#
# The deterministic formatter remains the fallback if that call fails.
# ------------------------------------------------------------------
FINAL_ANSWER_USE_LLM_ENV = "FINAL_ANSWER_USE_LLM"
DEFAULT_LLM_MAX_TOKENS = 220
DEFAULT_MAX_SUMMARY_ROWS = 8


def _environment_flag(
    name: str,
    default: bool = False,
) -> bool:
    return env_bool(name, default)


def _normalize_question(question: str) -> str:
    return " ".join(question.strip().lower().split())


def _extract_rows(
    execution_result: Any,
) -> list[dict[str, Any]]:
    """
    Convert the query executor payload into a predictable list of dicts.

    Production execution results are dictionaries containing ``rows``.
    List/tuple support is retained for tests and older compatibility paths.
    """

    if execution_result is None:
        return []

    raw_rows: Any

    if isinstance(execution_result, Mapping):
        raw_rows = execution_result.get(
            "rows",
            [],
        )
    elif isinstance(execution_result, (list, tuple)):
        raw_rows = execution_result
    else:
        return []

    if not isinstance(raw_rows, (list, tuple)):
        return []

    rows: list[dict[str, Any]] = []

    for raw_row in raw_rows:
        if isinstance(raw_row, Mapping):
            rows.append(dict(raw_row))
            continue

        # Older tests occasionally use scalar values. Preserve them in a
        # single-column row instead of failing final-answer generation.
        rows.append({"value": raw_row})

    return rows


def _humanize_column(column: str) -> str:
    normalized = column.strip().lower()

    if normalized in COLUMN_LABELS:
        return COLUMN_LABELS[normalized]

    return normalized.replace("_", " ")


def _is_percentage_column(column: str) -> bool:
    normalized = column.lower()

    return (
        "percentage" in normalized
        or normalized.endswith("_percent")
        or normalized.endswith("_pct")
    )


def _format_number(
    value: int | float,
    *,
    percentage: bool,
) -> str:
    if isinstance(value, bool):
        return str(value)

    numeric_value = float(value)

    if percentage:
        rendered = f"{numeric_value:,.2f}".rstrip("0").rstrip(".")
        return f"{rendered}%"

    if numeric_value.is_integer():
        return f"{int(numeric_value):,}"

    return f"{numeric_value:,.2f}".rstrip("0").rstrip(".")


def _format_value(
    column: str,
    value: Any,
) -> str:
    if value is None:
        return "not recorded"

    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return _format_number(
            value,
            percentage=_is_percentage_column(column),
        )

    if isinstance(value, bool):
        return "yes" if value else "no"

    if isinstance(value, (dict, list, tuple)):
        return json.dumps(
            value,
            ensure_ascii=False,
            default=str,
        )

    return str(value)


def _entity_word(question: str) -> str:
    q = _normalize_question(question)

    entity_patterns: tuple[tuple[str, str], ...] = (
        (r"\bpurchase\s+orders?\b", "purchase orders"),
        (r"\bprojects?\b", "projects"),
        (r"\bvendors?\b", "vendors"),
        (r"\bmaterials?\b", "materials"),
        (r"\bcontractors?\b", "contractors"),
        (r"\bactivit(?:y|ies)\b", "activities"),
        (r"\bmilestones?\b", "milestones"),
        (r"\bdeliver(?:y|ies)\b", "deliveries"),
    )

    for pattern, label in entity_patterns:
        if re.search(pattern, q):
            return label

    return "records"


def _singular_entity_from_column(column: str) -> str:
    mapping = {
        "project_name": "project",
        "vendor_name": "vendor",
        "po_number": "purchase order",
        "material_name": "material",
        "contractor_id": "contractor ID",
        "contractor_name": "contractor",
        "activity_id": "activity ID",
        "activity_name": "activity",
        "milestone_name": "milestone",
        "expense_category": "expense category",
    }

    return mapping.get(
        column,
        "result",
    )


def _plural_entity_from_column(column: str) -> str:
    singular = _singular_entity_from_column(column)

    irregular = {
        "expense category": "expense categories",
        "activity": "activities",
        "result": "results",
    }

    if singular in irregular:
        return irregular[singular]

    return singular + "s"


def _question_identity_priority(
    question: str,
) -> list[str]:
    """
    Order identity columns by where their entity is first mentioned in the
    original question. This keeps a PO question centered on ``po_number`` and
    a vendor question centered on ``vendor_name`` even when project_name is
    also present in every returned row.
    """

    q = _normalize_question(question)

    patterns: tuple[tuple[str, str], ...] = (
        ("po_number", r"\bpurchase\s+orders?\b"),
        ("vendor_name", r"\bvendors?\b"),
        ("project_name", r"\bprojects?\b"),
        ("material_name", r"\bmaterials?\b"),
        ("contractor_name", r"\bcontractors?\b"),
        ("activity_name", r"\bactivit(?:y|ies)\b"),
        ("milestone_name", r"\bmilestones?\b"),
        ("expense_category", r"\bexpense\s+categor(?:y|ies)\b"),
    )

    positioned: list[tuple[int, str]] = []

    for column, pattern in patterns:
        match = re.search(pattern, q)
        if match:
            positioned.append((match.start(), column))

    positioned.sort(key=lambda item: item[0])

    ordered = [column for _, column in positioned]

    for column in IDENTITY_COLUMNS:
        if column not in ordered:
            ordered.append(column)

    return ordered


def _find_identity_column(
    row: Mapping[str, Any],
    question: str = "",
) -> str | None:
    priority = _question_identity_priority(question)

    # Never choose a NULL placeholder as an identity. Mixed-scope UNION rows
    # intentionally contain NULLs for columns owned by another result branch.
    for column in priority:
        if column in row and row[column] is not None:
            return column

    # Scope-qualified output aliases such as project_material_name and
    # project_po_number should still behave like their base identity columns.
    for base_column in priority:
        suffix = "_" + base_column
        for column, value in row.items():
            if value is None:
                continue
            if column.lower().endswith(suffix):
                return column

    return None


def _preferred_columns_for_row(
    row: Mapping[str, Any],
    *,
    identity_column: str | None,
    maximum: int,
) -> list[str]:
    selected: list[str] = []

    for column in PREFERRED_DETAIL_COLUMNS:
        if column in row and column != identity_column and column not in selected:
            selected.append(column)

        if len(selected) >= maximum:
            return selected

    for column in row.keys():
        if column != identity_column and column not in selected:
            selected.append(column)

        if len(selected) >= maximum:
            break

    return selected
