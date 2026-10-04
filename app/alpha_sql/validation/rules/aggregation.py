"""Aggregation and project-spending shape rules.

Detects when the question needs an aggregate (and the project spending shape)
and checks the candidate SQL for it. Used by validator.py.
"""

from __future__ import annotations

import re

from app.alpha_sql.question_intent import build_question_intent
from app.alpha_sql.validation.sql_structure import (
    extract_group_by_clause,
    extract_order_by_clause,
    extract_select_clause,
    normalize_sql_fragment,
)


def detect_required_aggregation(
    question: str,
) -> tuple[str, str | None] | None:
    """
    Detect unambiguous aggregation requirements.
    """

    q = normalize_sql_fragment(question)

    expense_topic = bool(
        re.search(
            (
                r"\b(expense|expenses|spent|spending|"
                r"expenditure|cost|costs|money)\b"
            ),
            q,
        )
    )

    project_topic = bool(
        re.search(
            r"\b(project|projects)\b",
            q,
        )
    )

    total_spending_intent = bool(
        expense_topic
        and (
            re.search(
                r"\b(total|sum|overall)\b",
                q,
            )
            or re.search(
                r"\bhow much\b.*\bspent\b",
                q,
            )
            or (
                project_topic
                and re.search(
                    r"\b(most|highest|largest|greatest|least|lowest|smallest)\b",
                    q,
                )
            )
        )
    )

    if total_spending_intent:
        return ("sum", "amount")

    if re.search(
        r"\b(how many|number of|count of|count)\b",
        q,
    ):
        return ("count", None)

    if re.search(
        r"\b(average|avg|mean)\b",
        q,
    ):
        return ("avg", None)

    return None


def validate_required_aggregation(
    sql: str,
    question: str,
) -> list[str]:
    """
    Require the aggregate function and target column implied by
    the user question.
    """

    requirement = detect_required_aggregation(question)

    if requirement is None:
        return []

    function_name, required_column = requirement

    normalized_sql = normalize_sql_fragment(sql)

    if not re.search(
        rf"\b{re.escape(function_name)}\s*\(",
        normalized_sql,
    ):
        return [
            (
                "The SQL is missing the aggregation "
                "required by the question: "
                f"{function_name.upper()}(...)."
            )
        ]

    if required_column is not None:
        aggregate_match = re.search(
            (
                rf"\b{re.escape(function_name)}\s*\("
                r"\s*(?:[a-z_][a-z0-9_]*\.)?"
                rf"{re.escape(required_column)}\s*\)"
            ),
            normalized_sql,
        )

        if not aggregate_match:
            return [
                (
                    "The SQL uses the wrong aggregation target. "
                    "The question requires "
                    f"{function_name.upper()}"
                    f"({required_column})."
                )
            ]

    return []


def detect_project_spending_shape(
    question: str,
) -> str | None:
    """
    Detect special project-spending aggregation shapes.

    Returns:
        "per_project_total"
        "highest_total"
        "lowest_total"
        None
    """

    q = normalize_sql_fragment(question)

    intent = build_question_intent(question)
    if (
        intent.rank_by_budget_percentage
        or intent.require_separate_po_expense_preaggregation
    ):
        return None

    project_topic = bool(
        re.search(
            r"\b(project|projects)\b",
            q,
        )
    )

    expense_topic = bool(
        re.search(
            (
                r"\b(expense|expenses|spent|spending|"
                r"expenditure|cost|costs|money)\b"
            ),
            q,
        )
    )

    if not (project_topic and expense_topic):
        return None

    # Per-project reports stay per-project even when the wording contains
    # phrases such as "highest percentage to lowest".  Those words describe
    # sorting of all rows, not selection of one highest-expense project.
    if re.search(
        r"\b(each|every|per)\s+(?:epc\s+)?projects?\b",
        q,
    ):
        return "per_project_total"

    if re.search(
        r"\b(most|highest|largest|greatest)\b",
        q,
    ):
        return "highest_total"

    if re.search(
        r"\b(least|lowest|smallest)\b",
        q,
    ):
        return "lowest_total"

    return None


def validate_project_spending_aggregation_shape(
    sql: str,
    question: str,
) -> list[str]:
    """
    Validate the full semantic structure for project-spending
    questions.

    This prevents:
      - one grand total when the user asked for each project;
      - MAX(single expense) when the user asked for total spent;
      - ORDER BY individual expense for "spent the most".
    """

    shape = detect_project_spending_shape(question)

    if shape is None:
        return []

    normalized_sql = normalize_sql_fragment(sql)

    errors: list[str] = []

    has_sum_amount = bool(
        re.search(
            (
                r"\bsum\s*\(\s*"
                r"(?:[a-z_][a-z0-9_]*\.)?"
                r"amount\s*\)"
            ),
            normalized_sql,
        )
    )

    if not has_sum_amount:
        errors.append(
            (
                "Project spending must be calculated with "
                "SUM(project_expenses.amount), not an individual "
                "expense value or MAX(amount)."
            )
        )

    group_by_clause = normalize_sql_fragment(extract_group_by_clause(sql))

    if not group_by_clause:
        errors.append(
            (
                "The question requires project-level aggregation, "
                "but SQL is missing GROUP BY."
            )
        )
    else:
        groups_by_project = bool(
            re.search(
                (
                    r"\b(?:projects\.)?"
                    r"(?:project_id|project_name)\b"
                ),
                group_by_clause,
            )
            or re.search(
                r"\bproject_expenses\.project_id\b",
                group_by_clause,
            )
        )

        if not groups_by_project:
            errors.append(
                (
                    "GROUP BY does not group results by project. "
                    "Group by a project identifier/name."
                )
            )

    select_clause = normalize_sql_fragment(extract_select_clause(sql))

    identifies_project = bool(
        re.search(
            (
                r"\b(?:projects\.)?"
                r"(?:project_name|project_id)\b"
            ),
            select_clause,
        )
        or re.search(
            r"\bproject_expenses\.project_id\b",
            select_clause,
        )
    )

    if not identifies_project:
        errors.append(
            (
                "The SELECT list does not identify which project "
                "each aggregated spending result belongs to."
            )
        )

    if shape in {
        "highest_total",
        "lowest_total",
    }:
        order_by_clause = normalize_sql_fragment(extract_order_by_clause(sql))

        if not order_by_clause:
            errors.append(
                (
                    "The ranked total-spending question requires "
                    "ORDER BY on the aggregated total."
                )
            )
        else:
            orders_by_aggregate = bool(
                re.search(
                    (
                        r"\bsum\s*\(\s*"
                        r"(?:[a-z_][a-z0-9_]*\.)?"
                        r"amount\s*\)"
                    ),
                    order_by_clause,
                )
                or re.search(
                    (
                        r"\b(total_spent|total_spending|"
                        r"total_expense|total_expenses|"
                        r"total_amount)\b"
                    ),
                    order_by_clause,
                )
            )

            if not orders_by_aggregate:
                errors.append(
                    (
                        "ORDER BY must rank the aggregated total "
                        "spending, not an individual expense row."
                    )
                )

            required_direction = "desc" if shape == "highest_total" else "asc"

            if not re.search(
                rf"\b{required_direction}\b",
                order_by_clause,
            ):
                errors.append(
                    (
                        "The aggregate ranking uses the wrong "
                        f"direction; expected "
                        f"{required_direction.upper()}."
                    )
                )

        if not (
            re.search(r"\blimit\s+1\b", normalized_sql)
            or re.search(
                r"\b(?:expense_rank|project_rank|rn)\s*=\s*1\b", normalized_sql
            )
        ):
            errors.append(
                (
                    "The question asks for one ranked project, so SQL must use "
                    "LIMIT 1 or an equivalent rank = 1 condition."
                )
            )

    return errors
