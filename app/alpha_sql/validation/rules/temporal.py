"""Relative time ("last 30 days", "this year", ...) filter rule.

Used by validator.py.
"""

from __future__ import annotations

import re

from app.alpha_sql.validation.sql_structure import normalize_sql_fragment


def detect_relative_time_requirement(
    question: str,
) -> str | None:
    """
    Detect relative calendar periods needing SQL date
    filtering.
    """

    q = normalize_sql_fragment(question)

    if re.search(
        r"\b(last month|previous month)\b",
        q,
    ):
        return "last_month"

    if re.search(
        r"\b(this month|current month)\b",
        q,
    ):
        return "this_month"

    return None


def validate_relative_time_filter(
    sql: str,
    question: str,
) -> list[str]:
    """
    Validate supported relative-time filtering.

    For expense questions, expense_date is the date column
    in project_expenses.
    """

    requirement = detect_relative_time_requirement(question)

    if requirement is None:
        return []

    q = normalize_sql_fragment(question)
    normalized_sql = normalize_sql_fragment(sql)

    date_column: str | None = None

    if re.search(
        r"\b(expense|expenses|spending|expenditure)\b",
        q,
    ):
        date_column = "expense_date"

    if date_column is None:
        return []

    errors: list[str] = []

    if not re.search(
        (
            rf"\b(?:[a-z_][a-z0-9_]*\.)?"
            rf"{re.escape(date_column)}\b"
        ),
        normalized_sql,
    ):
        errors.append(
            (
                "The SQL is missing the date column "
                "required for the relative-time request: "
                f"{date_column}."
            )
        )

    if "where" not in normalized_sql:
        errors.append(
            ("The SQL is missing a WHERE clause for the requested time period.")
        )

    if requirement == "last_month":
        has_dynamic_now = bool(
            re.search(
                (
                    r"\b(?:date|datetime|strftime)\s*"
                    r"\([^)]*['\"]now['\"]"
                ),
                normalized_sql,
            )
        )

        has_previous_month_logic = (
            "-1 month" in normalized_sql or "-1 months" in normalized_sql
        )

        if not (has_dynamic_now and has_previous_month_logic):
            errors.append(
                (
                    "The SQL does not implement "
                    "'last month' as a dynamic "
                    "previous-calendar-month date filter."
                )
            )

    elif requirement == "this_month":
        has_dynamic_now = bool(
            re.search(
                (
                    r"\b(?:date|datetime|strftime)\s*"
                    r"\([^)]*['\"]now['\"]"
                ),
                normalized_sql,
            )
        )

        if not has_dynamic_now:
            errors.append(
                (
                    "The SQL does not implement "
                    "'this month' with a dynamic "
                    "current-date expression."
                )
            )

    return errors
