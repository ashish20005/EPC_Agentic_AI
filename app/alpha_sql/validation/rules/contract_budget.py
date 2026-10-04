"""Intent-contract rules for budgets, percentages and PO-vs-expense totals.

Budget ratio/percentage output and direction, distinct projects, top expense
categories, remaining budget and PO expense pre-aggregation. Used by
rules/intent_contract.py.
"""

from __future__ import annotations

import re

from app.alpha_sql.question_intent import QuestionIntent
from app.alpha_sql.validation.rules.projection import (
    _select_expression_satisfies_output,
    sql_has_correct_budget_percentage_expression,
    sql_has_reversed_budget_percentage_expression,
)
from app.alpha_sql.validation.sql_structure import (
    _top_level_sql_skeleton,
    extract_group_by_clause,
    extract_select_clause,
    extract_where_clause,
    normalize_sql_fragment,
    split_select_expressions,
)


def _validate_contract_budget_ratio(
    sql: str,
    intent: QuestionIntent,
) -> list[str]:
    """
    Validate aggregate-vs-budget threshold semantics.

    Accepted SQL shapes:
      1. direct grouped aggregate + HAVING;
      2. aggregate in a CTE/derived relation + outer WHERE on the
         aggregate alias.

    Requiring HAVING unconditionally was too strict and rejected valid
    post-aggregation SQL. The invariant is POST-AGGREGATION filtering,
    not a specific SQL spelling.
    """

    if intent.budget_ratio_threshold is None:
        return []

    normalized_sql = normalize_sql_fragment(sql)
    errors: list[str] = []
    where_clause = normalize_sql_fragment(extract_where_clause(sql))

    # Never compare one raw expense row with approved_budget.
    if (
        "approved_budget" in where_clause
        and re.search(
            r"(?:[a-z_][a-z0-9_]*\.)?amount\s*(?:>=|<=|>|<)",
            where_clause,
        )
        and "sum(" not in where_clause
        and "total_expenses" not in where_clause
    ):
        errors.append(
            "Budget utilisation must compare aggregated project expenses, "
            "not one expense row, against approved_budget."
        )

    having_match = re.search(
        r"\bhaving\b(.*?)(?=\border\s+by\b|\blimit\b|$)",
        normalized_sql,
        flags=re.IGNORECASE | re.DOTALL,
    )
    having_clause = having_match.group(1).strip() if having_match else ""

    has_preaggregated_expenses = bool(
        re.search(
            r"\bsum\s*\(\s*(?:[a-z_][a-z0-9_]*\.)?amount\s*\)"
            r"\s+(?:as\s+)?total_expenses\b",
            normalized_sql,
        )
        and re.search(
            r"\bgroup\s+by\s+(?:[a-z_][a-z0-9_]*\.)?project_id\b",
            normalized_sql,
        )
    )

    direct_having = bool(
        having_clause
        and re.search(
            r"\bsum\s*\(\s*(?:[a-z_][a-z0-9_]*\.)?amount\s*\)",
            having_clause,
        )
        and "approved_budget" in having_clause
    )

    preaggregated_where = bool(
        has_preaggregated_expenses
        and where_clause
        and "total_expenses" in where_clause
        and "approved_budget" in where_clause
    )

    # An uncorrelated scalar budget subquery compares every project with an
    # arbitrary single projects row. Reject it even if SQLite executes it.
    scalar_budget_subquery = bool(
        re.search(
            r"\(\s*select\s+(?:[a-z_][a-z0-9_]*\.)?approved_budget"
            r"(?:\s*\*\s*[0-9.]+)?\s+from\s+projects\s*\)",
            normalized_sql,
        )
    )
    if scalar_budget_subquery:
        errors.append(
            "Budget utilisation must compare each project's aggregate "
            "expenses with that same project's approved_budget, not an "
            "uncorrelated scalar SELECT approved_budget FROM projects."
        )

    if not (direct_having or preaggregated_where):
        errors.append(
            "The percentage-of-budget condition must be post-aggregation: "
            "either GROUP BY + HAVING SUM(project_expenses.amount) ... "
            "approved_budget, or preaggregate total_expenses by project and "
            "filter that aggregate alias in an outer WHERE."
        )
        return errors

    condition = having_clause if direct_having else where_clause

    operator = intent.budget_ratio_operator or ">"
    operator_pattern = re.escape(operator)

    if not re.search(
        operator_pattern,
        condition,
    ):
        errors.append(
            f"The budget-utilisation comparison must use operator {operator}."
        )

    decimal = intent.budget_ratio_threshold
    percent = decimal * 100.0
    decimal_text = f"{decimal:g}"
    percent_text = f"{percent:g}"

    threshold_present = bool(
        re.search(
            rf"(?<![0-9.]){re.escape(decimal_text)}(?![0-9.])",
            condition,
        )
        or re.search(
            rf"(?<![0-9.]){re.escape(percent_text)}"
            r"(?:\.0+)?(?![0-9.])",
            condition,
        )
    )

    if not threshold_present:
        errors.append(
            "The post-aggregation budget condition does not contain "
            f"the requested {percent:g}% threshold."
        )

    return errors


def _validate_contract_percentage_output(sql: str, intent: QuestionIntent) -> list[str]:
    if not intent.require_budget_percentage_output:
        return []

    if _select_expression_satisfies_output(sql, "percentage_spent"):
        return []

    return [
        "The answer must return percentage_spent based on total project expenses / approved_budget * 100."
    ]


def _validate_contract_distinct_projects(sql: str, intent: QuestionIntent) -> list[str]:
    if not intent.require_distinct_projects:
        return []

    normalized_sql = normalize_sql_fragment(sql)
    select_clause = normalize_sql_fragment(extract_select_clause(sql))
    errors: list[str] = []

    if "activity_name" in select_clause:
        errors.append(
            "The user asked which projects are behind schedule; selecting activity_name can create multiple rows per project. Return project identifiers/names only."
        )

    has_distinct = bool(re.search(r"\bselect\s+distinct\b", normalized_sql))
    group_clause = normalize_sql_fragment(extract_group_by_clause(sql))
    groups_project = bool(
        re.search(r"\b(?:[a-z_][a-z0-9_]*\.)?(project_id|project_name)\b", group_clause)
    )

    if not has_distinct and not groups_project:
        errors.append(
            "The question asks which projects match, so return each project once using SELECT DISTINCT or project-level GROUP BY."
        )

    return errors


def _validate_correct_budget_percentage_direction(
    sql: str,
    intent: QuestionIntent,
) -> list[str]:
    if not intent.require_correct_budget_percentage_direction:
        return []

    if sql_has_reversed_budget_percentage_expression(sql):
        return [
            "The budget percentage formula is reversed. Use total_expenses / approved_budget * 100, not approved_budget / total_expenses * 100."
        ]

    # Only require a visible percentage expression when the question asks to
    # output/rank by percentage. Threshold-only queries can compare SUM to a
    # budget multiple without selecting the ratio itself.
    #
    # IMPORTANT: the mere presence of an alias named percentage_spent is NOT
    # evidence that the formula is correct.  A candidate such as
    #
    #   approved_budget * 100.0 / approved_budget AS percentage_spent
    #
    # always returns 100 and previously slipped through because the alias was
    # present.  The SQL must contain the actual expense/budget ratio somewhere
    # in the query (directly or in a CTE/subquery).
    if (
        intent.require_budget_percentage_output or intent.rank_by_budget_percentage
    ) and not sql_has_correct_budget_percentage_expression(sql):
        return [
            "The SQL must calculate percentage_spent as total_expenses / approved_budget * 100."
        ]

    return []


def _validate_budget_percentage_ranking_stage(
    sql: str,
    intent: QuestionIntent,
) -> list[str]:
    if not intent.rank_by_budget_percentage:
        return []

    normalized = normalize_sql_fragment(sql)
    errors: list[str] = []

    ranked_by_percentage = bool(
        re.search(r"\border\s+by\s+percentage_spent\s+desc\b", normalized)
        or re.search(
            r"\border\s+by\s+[^;]*sum\s*\([^;]*amount[^;]*\)[^;]*/[^;]*approved_budget[^;]*\bdesc\b",
            normalized,
        )
        or re.search(
            r"row_number\s*\(\s*\)\s*over\s*\([^)]*order\s+by[^)]*sum\s*\([^)]*amount[^)]*\)[^)]*/[^)]*approved_budget[^)]*desc",
            normalized,
        )
    )

    if not ranked_by_percentage:
        errors.append(
            "The top project must be selected by percentage_spent DESC, not by absolute SUM(amount) DESC."
        )

    selects_one_project = bool(
        re.search(
            r"\border\s+by\s+percentage_spent\s+desc[^;]*\blimit\s+1\b",
            normalized,
            flags=re.DOTALL,
        )
        or re.search(r"\bproject_rank\s*=\s*1\b", normalized)
        or re.search(r"\brn\s*=\s*1\b", normalized)
    )
    if not selects_one_project:
        errors.append(
            "The percentage-ranking stage must select exactly one top project using LIMIT 1 or an equivalent rank = 1 condition."
        )

    return errors


def _validate_top_expense_categories(
    sql: str,
    intent: QuestionIntent,
) -> list[str]:
    top_n = intent.require_top_expense_categories
    if top_n is None:
        return []

    normalized = normalize_sql_fragment(sql)
    errors: list[str] = []

    if "expense_category" not in normalized:
        errors.append(
            "The compound query must return expense_category for the selected project."
        )

    has_category_sum = bool(
        re.search(
            r"sum\s*\(\s*(?:[a-z_][a-z0-9_]*\.)?amount\s*\)\s+(?:as\s+)?category_(?:expense|total|spending)",
            normalized,
        )
        or (
            "expense_category" in normalized
            and re.search(r"sum\s*\(\s*(?:[a-z_][a-z0-9_]*\.)?amount\s*\)", normalized)
        )
    )
    if not has_category_sum:
        errors.append(
            "Expense categories must be ranked by SUM(project_expenses.amount) per expense_category."
        )

    top_n_ok = bool(
        re.search(rf"\blimit\s+{top_n}\b", normalized)
        or re.search(
            rf"\b(?:category_rank|category_rn|rn)\s*<=\s*{top_n}\b", normalized
        )
        or re.search(
            rf"\b(?:category_rank|category_rn|rn)\s+between\s+1\s+and\s+{top_n}\b",
            normalized,
        )
    )
    if not top_n_ok:
        errors.append(
            f"The query must return up to the top {top_n} expense categories using LIMIT {top_n} or an equivalent category rank condition."
        )

    orders_categories_desc = bool(
        re.search(
            r"order\s+by\s+(?:[a-z_][a-z0-9_]*\.)?(?:category_expense|category_total|category_spending)\s+desc",
            normalized,
        )
        or re.search(
            r"row_number\s*\(\s*\)\s*over\s*\([^)]*order\s+by\s+sum\s*\([^)]*amount[^)]*\)\s+desc",
            normalized,
        )
        or re.search(r"order\s+by\s+(?:[a-z_][a-z0-9_]*\.)?category_rank", normalized)
    )
    if not orders_categories_desc:
        errors.append(
            "The selected project's expense categories must be ranked from largest category total to smallest."
        )

    return errors


def _validate_remaining_budget(
    sql: str,
    intent: QuestionIntent,
) -> list[str]:
    if not intent.require_remaining_budget:
        return []

    select_text = extract_select_clause(sql)
    errors: list[str] = []

    remaining_expression: str | None = None
    for expression in split_select_expressions(select_text):
        normalized_expression = normalize_sql_fragment(expression)
        if re.search(r"\bremaining_budget\b", normalized_expression):
            remaining_expression = normalized_expression
            break

    if remaining_expression is None:
        return ["The per-project budget report must return remaining_budget."]

    minus_index = remaining_expression.find("-")
    budget_index = remaining_expression.find("approved_budget")
    expense_positions = [
        index
        for index in (
            remaining_expression.find("total_expenses"),
            remaining_expression.find("sum("),
        )
        if index >= 0
    ]
    expense_index = min(expense_positions) if expense_positions else -1

    if not (
        budget_index >= 0 and minus_index > budget_index and expense_index > minus_index
    ):
        errors.append(
            "remaining_budget must be calculated as approved_budget - total_expenses, not the reverse."
        )

    normalized_sql = normalize_sql_fragment(sql)
    if "total_expenses" not in normalized_sql and not re.search(
        r"sum\s*\(\s*(?:[a-z_][a-z0-9_]*\.)?amount\s*\)",
        normalized_sql,
    ):
        errors.append(
            "remaining_budget must use the aggregated total project expenses."
        )

    return errors


def _po_expense_difference_expression(
    sql: str,
) -> str:
    """
    Return the outer SELECT expression that calculates the PO-vs-expense
    difference, when one can be identified.
    """

    select_clause = extract_select_clause(sql)

    for expression in split_select_expressions(select_clause):
        normalized_expression = normalize_sql_fragment(expression)

        if re.search(r"\babs\s*\(", normalized_expression) or re.search(
            r"\bas\s+difference\b",
            normalized_expression,
        ):
            return normalized_expression

    return ""


def _validate_po_expense_preaggregation(
    sql: str,
    intent: QuestionIntent,
) -> list[str]:
    if not intent.require_separate_po_expense_preaggregation:
        return []

    normalized = normalize_sql_fragment(sql)
    errors: list[str] = []

    has_po_sum = bool(
        re.search(r"sum\s*\(\s*(?:[a-z_][a-z0-9_]*\.)?total_amount\s*\)", normalized)
    )
    has_expense_sum = bool(
        re.search(r"sum\s*\(\s*(?:[a-z_][a-z0-9_]*\.)?amount\s*\)", normalized)
    )
    if not has_po_sum:
        errors.append(
            "The comparison must aggregate purchase_orders.total_amount per project."
        )
    if not has_expense_sum:
        errors.append(
            "The comparison must aggregate project_expenses.amount per project."
        )

    # Raw joining both sibling tables in one FROM graph before aggregation is
    # the exact fan-out failure we want to prevent.  Accept CTE/subquery or
    # correlated-subquery formulations where each SUM is isolated.
    direct_raw_sibling_join = bool(
        re.search(
            r"from\s+projects\s+[a-z_][a-z0-9_]*[\s\S]*join\s+purchase_orders\b[\s\S]*join\s+project_expenses\b[\s\S]*group\s+by",
            normalized,
        )
        or re.search(
            r"from\s+projects\s+[a-z_][a-z0-9_]*[\s\S]*join\s+project_expenses\b[\s\S]*join\s+purchase_orders\b[\s\S]*group\s+by",
            normalized,
        )
    )
    has_isolation = bool("with " in normalized or normalized.count("select") >= 3)
    if direct_raw_sibling_join and not has_isolation:
        errors.append(
            "Do not raw-join purchase_orders and project_expenses before SUM; pre-aggregate each sibling table separately to avoid fan-out."
        )

    if not has_isolation:
        errors.append(
            "The PO-vs-expense comparison requires separate CTE/subquery aggregation for the two independent child tables."
        )

    if not re.search(r"\babs\s*\(", normalized):
        errors.append(
            "Largest difference must use ABS(total_po_amount - total_expenses)."
        )

    # ------------------------------------------------------------
    # Project-preservation invariant
    # ------------------------------------------------------------
    # The comparison is across projects. A project can legitimately have a
    # total on only one side. Starting the outer query from the intersection
    # of the PO-total and expense-total relations silently removes such a
    # project and can therefore change which project has the largest
    # difference.
    #
    # Accepted shapes:
    #   1. projects is the OUTER driving relation and both child aggregates
    #      are brought in with LEFT JOIN;
    #   2. projects is the OUTER driving relation and the two totals are
    #      calculated with correlated scalar subqueries.
    outer_sql = normalize_sql_fragment(_top_level_sql_skeleton(sql))

    outer_from_projects = bool(
        re.search(
            r"\bfrom\s+projects\b",
            outer_sql,
        )
    )

    outer_left_join_count = len(
        re.findall(
            r"\bleft\s+(?:outer\s+)?join\b",
            outer_sql,
        )
    )

    # With all nested query text removed, zero top-level JOINs means the
    # isolated child aggregates must be scalar/correlated subqueries rather
    # than derived relations joined to projects.
    outer_join_count = len(
        re.findall(
            r"\b(?:left\s+(?:outer\s+)?|inner\s+|cross\s+|full\s+(?:outer\s+)?|right\s+(?:outer\s+)?|)join\b",
            outer_sql,
        )
    )

    uses_project_preserving_left_joins = (
        outer_from_projects and outer_left_join_count >= 2
    )

    uses_project_correlated_subqueries = (
        outer_from_projects
        and outer_join_count == 0
        and normalized.count("select") >= 3
    )

    if not (uses_project_preserving_left_joins or uses_project_correlated_subqueries):
        errors.append(
            "The PO-vs-expense comparison must preserve every project. "
            "Drive the outer query from projects and LEFT JOIN the separately "
            "aggregated PO/expense totals, or use equivalent correlated "
            "subqueries. INNER JOINing the two totals excludes projects that "
            "have data on only one side."
        )

    # A missing aggregate must mean zero for the arithmetic comparison.
    # Requiring the zero-fill inside the final difference expression prevents
    # NULL from removing a one-sided project from the ranking.
    difference_expression = _po_expense_difference_expression(sql)

    coalesce_count = len(
        re.findall(
            r"\bcoalesce\s*\(",
            difference_expression,
        )
    )

    if coalesce_count < 2:
        errors.append(
            "The PO-vs-expense difference must treat a missing PO total or "
            "expense total as 0. Apply COALESCE(..., 0) to both sides of the "
            "ABS difference calculation."
        )

    if not re.search(
        r"\border\s+by\s+(?:[a-z_][a-z0-9_]*\.)?difference\s+desc\b", normalized
    ):
        errors.append("The query must ORDER BY the calculated difference DESC.")

    if not re.search(r"\blimit\s+1\b", normalized):
        errors.append(
            "The largest-difference query must LIMIT the result to 1 project."
        )

    return errors
