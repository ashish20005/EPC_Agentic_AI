"""
Output sanitizers for the A3 (conditions) and A4 (aggregation) actions and
safe SQL extraction from LLM responses. Used by A6 repair and the executor.
"""

from __future__ import annotations

import re

from app.alpha_sql.intent.pipeline import build_question_intent
from app.llm.response_parser import extract_sql_from_response
from app.alpha_sql.action_handlers.grounding import (
    extract_retrieved_value_map,
)


def remove_sorting_from_conditions(
    output: str,
) -> str:
    """
    Remove sorting instructions from the A1
    CONDITIONS section.
    """

    lines = output.splitlines()

    rephrased_lines: list[str] = []
    condition_lines: list[str] = []

    inside_conditions = False

    for line in lines:
        stripped = line.strip()

        if stripped.upper().startswith("REPHRASED_QUESTION:"):
            inside_conditions = False

            text_after_heading = stripped.split(
                ":",
                maxsplit=1,
            )[1].strip()

            rephrased_lines.append("REPHRASED_QUESTION:")

            if text_after_heading:
                rephrased_lines.append(text_after_heading)

            continue

        if stripped.upper().startswith("CONDITIONS:"):
            inside_conditions = True
            continue

        if inside_conditions:
            if not stripped.startswith("-"):
                continue

            condition = stripped[1:].strip()
            normalized_condition = condition.lower()

            contains_sorting = (
                "order by" in normalized_condition
                or "ordered by" in normalized_condition
                or "sort by" in normalized_condition
                or "sorted by" in normalized_condition
                or re.search(
                    r"\b(?:asc|desc)\b",
                    normalized_condition,
                )
                is not None
            )

            if contains_sorting:
                continue

            if condition and condition not in condition_lines:
                condition_lines.append(condition)

        elif stripped:
            rephrased_lines.append(line.rstrip())

    if not rephrased_lines:
        rephrased_lines = [
            "REPHRASED_QUESTION:",
            output.strip(),
        ]

    cleaned_lines = list(rephrased_lines)

    cleaned_lines.append("")
    cleaned_lines.append("CONDITIONS:")

    if condition_lines:
        for condition in condition_lines:
            cleaned_lines.append(f"- {condition}")
    else:
        cleaned_lines.append("- None")

    return "\n".join(cleaned_lines).strip()


def clean_filter_expression(
    expression: str,
) -> str:
    """
    Remove sorting accidentally attached to an
    A3 filter expression.
    """

    cleaned = expression.strip()

    sorting_patterns = [
        r"\s+AND\s+ORDER\s+BY\b.*$",
        (
            r"\s+AND\s+"
            r"[a-zA-Z_][a-zA-Z0-9_.]*"
            r"\s+(?:ASC|DESC)\b.*$"
        ),
        r"\s+ORDER\s+BY\b.*$",
        (
            r"\s+"
            r"[a-zA-Z_][a-zA-Z0-9_.]*"
            r"\s+(?:ASC|DESC)\b.*$"
        ),
    ]

    for pattern in sorting_patterns:
        cleaned = re.sub(
            pattern,
            "",
            cleaned,
            flags=re.IGNORECASE,
        ).strip()

    return cleaned


def sanitize_a3_output(
    output: str,
    *,
    question: str,
    retrieved_context: str,
) -> str:
    """
    Validate and clean A3 filters.

    Text equality values must be grounded in values retrieved
    from the real SQLite database.

    Numeric comparison literals may be used only when the
    number appears explicitly in the user's question.
    """

    filter_pattern = re.compile(
        (
            r"^"
            r"("
            r"(?:"
            r"[a-zA-Z_][a-zA-Z0-9_]*\."
            r")?"
            r"[a-zA-Z_][a-zA-Z0-9_]*"
            r")"
            r"\s*"
            r"(=|!=|<>|>=|<=|>|<)"
            r"\s*"
            r"("
            r"'[^']*'"
            r'|"[^"]*"'
            r"|-?\d+(?:\.\d+)?"
            r")"
            r"$"
        ),
        flags=re.IGNORECASE,
    )

    retrieved_value_map = extract_retrieved_value_map(retrieved_context)

    question_numbers = set(
        re.findall(
            r"(?<![\w.])-?\d+(?:\.\d+)?(?![\w.])",
            question,
        )
    )

    forbidden_ungrounded_values = {
        "all",
        "all vendor",
        "all vendors",
        "all material",
        "all materials",
        "all project",
        "all projects",
        "everything",
        "every",
        "any",
        "none",
        "null",
        "last year",
        "this year",
        "previous year",
        "last month",
        "this month",
        "previous month",
        "today",
        "yesterday",
        "tomorrow",
        "above",
        "below",
        "greater than",
        "less than",
        "at least",
        "at most",
    }

    cleaned_filters: list[str] = []

    for line in output.splitlines():
        stripped = line.strip()

        if not stripped.startswith("-"):
            continue

        expression = stripped[1:].strip()

        if expression.lower() == "none":
            continue

        expression = clean_filter_expression(expression)

        match = filter_pattern.match(expression)

        if not match:
            continue

        column = match.group(1)
        operator = match.group(2)
        raw_value = match.group(3)

        normalized_column = column.lower()
        bare_column = normalized_column.split(".")[-1]

        # Quoted values are categorical/text values.
        if raw_value.startswith("'") or raw_value.startswith('"'):
            value = raw_value[1:-1].strip()

            if not value:
                continue

            if value.casefold() in forbidden_ungrounded_values:
                continue

            # Retrieved dates are not automatically user-requested filters.
            # A full date may be used only when the user explicitly supplied
            # that same YYYY-MM-DD value.  Year-level temporal requirements
            # are handled by the deterministic question-intent contract.
            if bare_column.endswith("_date") or bare_column == "date":
                if re.fullmatch(
                    r"\d{4}-\d{2}-\d{2}",
                    value,
                ):
                    if value not in question:
                        continue

            allowed_values = retrieved_value_map.get(
                normalized_column
            ) or retrieved_value_map.get(bare_column)

            # A3 may not invent string literals.
            if not allowed_values:
                continue

            canonical_lookup = {
                allowed_value.casefold(): allowed_value
                for allowed_value in allowed_values
            }

            canonical_value = canonical_lookup.get(value.casefold())

            if canonical_value is None:
                continue

            # For categorical values we currently allow
            # equality / inequality only.
            if operator not in {"=", "!=", "<>"}:
                continue

            escaped_value = canonical_value.replace(
                "'",
                "''",
            )

            normalized_expression = f"{column} {operator} '{escaped_value}'"

        # Unquoted values are numeric literals.
        else:
            numeric_value = raw_value.strip()

            # Numeric filters must be explicitly grounded in
            # a number written by the user.
            if numeric_value not in question_numbers:
                continue

            normalized_expression = f"{column} {operator} {numeric_value}"

        if normalized_expression not in cleaned_filters:
            cleaned_filters.append(normalized_expression)

    # Add exact high-confidence filters from the deterministic question
    # contract even if the small model omitted A3 or used a synonym.
    intent = build_question_intent(question)
    for requirement in intent.required_filters:
        expression = requirement.to_sql_hint()
        if expression not in cleaned_filters:
            cleaned_filters.append(expression)

    if not cleaned_filters:
        return "FILTERS:\n- None"

    lines = ["FILTERS:"]

    for filter_expression in cleaned_filters:
        lines.append(f"- {filter_expression}")

    return "\n".join(lines)


def sanitize_a4_output(
    output: str,
    *,
    question: str,
) -> str:
    """
    Clean A4 output and add deterministic operations required by the
    question-intent contract.

    The LLM may still contribute operations for questions that are not covered
    by a high-confidence contract.  Contract operations replace contradictory
    ordering/aggregation instructions instead of merely appending to them.
    """

    operations: list[str] = []
    allowed_operation_pattern = re.compile(
        r"^(?:COUNT\b.*|SUM\b.*|AVG\b.*|MIN\b.*|MAX\b.*|"
        r"GROUP\s+BY\b.*|HAVING\b.*|ORDER\s+BY\b.*|LIMIT\b.*|STRFTIME\b.*|"
        r"LOWER\b.*|UPPER\b.*|SUBSTR\b.*|DERIVED\b.*|TOP\b.*|PREAGGREGATE\b.*|"
        r"ABS\b.*|ELIGIBLE\b.*|RANK\b.*|THEN\b.*|None)$",
        flags=re.IGNORECASE,
    )

    for line in output.splitlines():
        stripped = line.strip()
        if not stripped.startswith("-"):
            continue
        operation = stripped[1:].strip()
        if not operation or not allowed_operation_pattern.match(operation):
            continue
        if operation.lower() == "none":
            continue
        if operation not in operations:
            operations.append(operation)

    intent = build_question_intent(question)

    def remove_prefix(prefix: str) -> None:
        nonlocal operations
        operations = [
            item for item in operations if not item.lower().startswith(prefix.lower())
        ]

    def add(operation: str) -> None:
        if operation not in operations:
            operations.append(operation)

    if intent.require_sum_expenses:
        # Remove misleading MAX/MIN of individual expense rows.
        operations = [
            item
            for item in operations
            if not re.match(
                r"^(?:MAX|MIN)\s*\(\s*(?:project_expenses\.)?amount\s*\)",
                item,
                flags=re.IGNORECASE,
            )
        ]
        if not any(item.lower().startswith("sum(") for item in operations):
            add("SUM(project_expenses.amount)")

    if intent.require_group_by_project:
        remove_prefix("GROUP BY")
        add("GROUP BY projects.project_id, projects.project_name")

    if intent.budget_ratio_threshold is not None:
        remove_prefix("HAVING")
        operator = intent.budget_ratio_operator or ">"
        threshold = f"{intent.budget_ratio_threshold:g}"
        add(
            "HAVING SUM(project_expenses.amount) "
            f"{operator} projects.approved_budget * {threshold}"
        )

    if intent.require_correct_budget_percentage_direction:
        add(
            "DERIVED percentage_spent = SUM(project_expenses.amount) * 100.0 / projects.approved_budget"
        )

    if intent.require_top_expense_categories is not None:
        add("GROUP BY selected project, project_expenses.expense_category")
        add("SUM(project_expenses.amount) AS category_expense")
        add(
            f"TOP {intent.require_top_expense_categories} categories by category_expense DESC"
        )

    if intent.require_separate_po_expense_preaggregation:
        add("PREAGGREGATE purchase_orders: SUM(total_amount) GROUP BY project_id")
        add("PREAGGREGATE project_expenses: SUM(amount) GROUP BY project_id")
        add("ABS(total_po_amount - total_expenses) AS difference")

    if intent.require_lowest_vendor_active_project_stage:
        add("ELIGIBLE vendors via projects.project_status = 'Active'")
        add(
            "RANK eligible vendors by vendors.performance_rating ASC and select one vendor"
        )
        add(
            "THEN fetch selected vendor purchase_orders -> purchase_order_items -> materials"
        )

    if intent.require_remaining_budget:
        add(
            "DERIVED remaining_budget = projects.approved_budget - "
            "COALESCE(SUM(project_expenses.amount), 0)"
        )

    if (
        intent.required_temporal_column is not None
        and intent.required_temporal_year is not None
    ):
        remove_prefix("STRFTIME")
        add(
            "STRFTIME('%Y', "
            f"{intent.required_temporal_column}) = "
            f"'{intent.required_temporal_year}'"
        )

    if intent.require_delivery_quantity_aggregation:
        add(
            "PREAGGREGATE material_deliveries: "
            "SUM(delivered_quantity) GROUP BY po_item_id"
        )
        add(
            "DERIVED remaining_quantity = "
            "purchase_order_items.ordered_quantity - delivered_quantity"
        )
        add(
            "THEN keep rows where delivered_quantity < "
            "purchase_order_items.ordered_quantity"
        )

    if intent.order_by:
        remove_prefix("ORDER BY")
        direction = (intent.order_direction or "ASC").upper()
        if intent.order_by == "total_expenses":
            add(f"ORDER BY SUM(project_expenses.amount) {direction}")
        elif intent.order_by == "percentage_spent":
            add(
                "ORDER BY (SUM(project_expenses.amount) * 100.0 / "
                f"projects.approved_budget) {direction}"
            )
        elif intent.order_by == "difference":
            add(f"ORDER BY difference {direction}")
        else:
            add(f"ORDER BY {intent.order_by} {direction}")

    if intent.limit is not None:
        remove_prefix("LIMIT")
        add(f"LIMIT {intent.limit}")

    if not operations:
        return "FUNCTIONS:\n- None"

    return "FUNCTIONS:\n" + "\n".join(f"- {operation}" for operation in operations)


def safely_extract_sql(
    output: str,
) -> tuple[str | None, str | None]:
    """
    Extract SQL without allowing malformed LLM output
    to crash the complete MCTS search.
    """

    try:
        sql = extract_sql_from_response(output)

    except Exception as error:
        return (
            None,
            (
                "No SELECT or WITH query was found "
                "in the LLM response. "
                f"Parser error: {error}"
            ),
        )

    if not sql or not sql.strip():
        return (
            None,
            ("No SELECT or WITH query was found in the LLM response."),
        )

    return sql.strip(), None
