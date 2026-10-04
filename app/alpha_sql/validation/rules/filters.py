"""Required filter and requested ordering rules.

Grounded filter requirements from identified values, ORDER BY direction checks
and the forbidden unrequested "active" filter rule. Used by validator.py and
quality.py.
"""

from __future__ import annotations

import re

from app.alpha_sql.intent.pipeline import build_question_intent
from app.alpha_sql.validation.sql_structure import (
    extract_order_by_clause,
    extract_where_clause,
    normalize_sql_fragment,
)


def extract_filter_requirements(
    identified_values: str | None,
) -> list[tuple[str, str]]:
    """
    Extract equality filter requirements from A3 output.
    """

    if not identified_values:
        return []

    pattern = re.compile(
        (
            r"(?:[a-zA-Z_][a-zA-Z0-9_]*\.)?"
            r"([a-zA-Z_][a-zA-Z0-9_]*)"
            r"\s*=\s*"
            r"['\"]([^'\"]+)['\"]"
        )
    )

    return [
        (
            match.group(1),
            match.group(2),
        )
        for match in pattern.finditer(identified_values)
    ]


def detect_requested_ordering(
    question: str,
) -> tuple[str, str] | None:
    """
    Detect ordering from the deterministic question-intent contract.

    This avoids a previous false positive where a question such as
    "highest total expenses ... percentage of approved budget" was
    incorrectly interpreted as ORDER BY approved_budget merely because
    the words "approved budget" appeared later in the question.
    """

    intent = build_question_intent(question)

    if not intent.order_by or not intent.order_direction:
        return None

    return (
        intent.order_by,
        intent.order_direction.lower(),
    )


def get_filter_columns(
    identified_values: str | None,
) -> set[str]:
    """
    Return columns used as required A3 filters.
    """

    return {
        column_name.lower()
        for column_name, _ in extract_filter_requirements(identified_values)
    }


def validate_required_filters(
    sql: str,
    identified_values: str | None,
) -> list[str]:
    """
    Ensure filters discovered by A3 are present in SQL.
    """

    errors: list[str] = []

    requirements = extract_filter_requirements(identified_values)

    if not requirements:
        return errors

    where_clause = normalize_sql_fragment(extract_where_clause(sql))

    if not where_clause:
        return [
            (
                "The SQL is missing a WHERE clause "
                "even though A3 identified required "
                "filters."
            )
        ]

    for (
        column_name,
        value,
    ) in requirements:
        normalized_column = normalize_sql_fragment(column_name)

        normalized_value = normalize_sql_fragment(value).strip("'")

        if normalized_column not in where_clause:
            errors.append(
                (
                    "The WHERE clause is missing "
                    "the required filter column "
                    f"{column_name}."
                )
            )

        if normalized_value not in where_clause:
            errors.append(
                (f"The WHERE clause is missing the required value {value!r}.")
            )

    return errors


def validate_requested_ordering(
    sql: str,
    question: str,
) -> list[str]:
    """Ensure SQL follows ordering explicitly required by the intent contract."""

    intent = build_question_intent(question)

    # In compound queries the ranking that selects an intermediate entity can
    # live inside a CTE/subquery while the final result has a different ORDER
    # BY (for example category rank or PO number).  Dedicated contract checks
    # validate those stage-level sorts.
    if (
        intent.require_top_expense_categories is not None
        or intent.require_lowest_vendor_active_project_stage
    ):
        return []

    requested_ordering = detect_requested_ordering(question)

    if requested_ordering is None:
        return []

    required_target, required_direction = requested_ordering
    order_by_clause = normalize_sql_fragment(extract_order_by_clause(sql))

    if not order_by_clause:
        return [
            (
                "The SQL is missing ORDER BY. "
                f"The question requires ordering by {required_target} "
                f"{required_direction.upper()}."
            )
        ]

    errors: list[str] = []

    if required_target == "total_expenses":
        orders_by_total = bool(
            re.search(
                r"\bsum\s*\(\s*(?:[a-z_][a-z0-9_]*\.)?amount\s*\)",
                order_by_clause,
            )
            or re.search(
                r"\b(total_expense|total_expenses|total_spent|total_spending|total_amount)\b",
                order_by_clause,
            )
        )
        if not orders_by_total:
            errors.append(
                "The SQL must ORDER BY the aggregated total expenses, not an individual expense or approved budget."
            )
    elif required_target == "percentage_spent":
        orders_by_percentage = bool(
            "percentage_spent" in order_by_clause
            or (
                re.search(r"\bsum\s*\(", order_by_clause)
                and "approved_budget" in order_by_clause
                and "/" in order_by_clause
            )
        )
        if not orders_by_percentage:
            errors.append(
                "The SQL must rank by percentage_spent (total expenses / approved_budget), not by absolute total expenses."
            )
    elif required_target == "difference":
        if "difference" not in order_by_clause and "abs(" not in order_by_clause:
            errors.append("The SQL must rank by the calculated absolute difference.")
    elif required_target not in order_by_clause:
        errors.append(
            (f"The SQL orders by the wrong column. It must order by {required_target}.")
        )

    if not re.search(
        rf"\b{re.escape(required_direction)}\b",
        order_by_clause,
    ):
        errors.append(
            (
                "The SQL uses the wrong ordering direction. "
                f"It must use {required_direction.upper()}."
            )
        )

    return errors


def validate_forbidden_unrequested_active_filter(
    sql: str,
    question: str,
) -> list[str]:
    """
    Reject the recurring stale-pattern hallucination where
    an unrelated question is answered with Active projects.
    """

    q = normalize_sql_fragment(question)
    normalized_sql = normalize_sql_fragment(sql)

    active_requested = bool(
        re.search(
            r"\b(active|ongoing|current active)\b",
            q,
        )
        or re.search(
            r"\bcurrent\s+(?:epc\s+)?projects?\b",
            q,
        )
    )

    has_active_project_filter = bool(
        re.search(
            (
                r"\b(?:projects\.)?"
                r"project_status\s*=\s*"
                r"['\"]active['\"]"
            ),
            normalized_sql,
        )
    )

    if has_active_project_filter and not active_requested:
        return [
            (
                "The SQL adds "
                "project_status = 'Active', "
                "but the current user question did "
                "not ask for active projects."
            )
        ]

    return []
