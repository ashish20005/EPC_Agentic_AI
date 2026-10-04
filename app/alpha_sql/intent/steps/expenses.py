"""Expense aggregation steps: per-project totals, budget percentages,
expense rankings, top expense categories and the PO-vs-expense difference.
"""

from __future__ import annotations

import re

from app.alpha_sql.intent.detectors.ordering import _percentage_threshold
from app.alpha_sql.intent.normalize import _has
from app.alpha_sql.intent.steps.state import IntentBuildState


def step_detect_expense_semantics(state: IntentBuildState) -> None:
    """Classify the expense question shape once; later expense steps read these flags."""

    q = state.q
    project_topic, expense_topic = state.project_topic, state.expense_topic
    per_project_total = bool(
        project_topic
        and expense_topic
        and _has(q, r"\b(each|every|per)\s+(?:epc\s+)?projects?\b")
    )

    total_expense_requested = bool(
        expense_topic and _has(q, r"\b(total|sum|overall)\b")
    )

    percentage_threshold = _percentage_threshold(q)

    budget_percentage_phrase = bool(
        project_topic
        and expense_topic
        and _has(q, r"\bapproved\s+budget\b")
        and (_has(q, r"\b(percent|percentage)\b|%") or percentage_threshold is not None)
    )

    sort_all_by_percentage = bool(
        per_project_total
        and budget_percentage_phrase
        and _has(
            q,
            r"\b(order(?:ed)?|sort(?:ed)?)\b[\s\S]*\bpercentage\b|"
            r"\bhighest\s+percentage\b[\s\S]*\blowest\b",
        )
    )

    highest_budget_percentage = bool(
        budget_percentage_phrase
        and not sort_all_by_percentage
        and (
            _has(
                q,
                r"\b(highest|largest|greatest)\s+(?:percentage|percent)\b",
            )
            or _has(
                q,
                r"\bspent\s+the\s+(?:highest|largest|greatest)\s+(?:percentage|percent)\b",
            )
            or _has(
                q,
                r"\b(?:percentage|percent)\s+of\s+(?:its\s+)?approved\s+budget\b[\s\S]*\b(highest|largest|greatest)\b",
            )
        )
    )

    # Important: only treat "highest" as highest TOTAL expense if the question
    # is not explicitly ranking a percentage-of-budget metric.
    ranked_highest_expense = bool(
        project_topic
        and expense_topic
        and _has(q, r"\b(highest|most|largest|greatest)\b")
        and not highest_budget_percentage
        and not sort_all_by_percentage
    )

    ranked_lowest_expense = bool(
        project_topic
        and expense_topic
        and _has(q, r"\b(lowest|least|smallest)\b")
        and not budget_percentage_phrase
    )

    state.per_project_total = per_project_total
    state.total_expense_requested = total_expense_requested
    state.percentage_threshold = percentage_threshold
    state.budget_percentage_phrase = budget_percentage_phrase
    state.sort_all_by_percentage = sort_all_by_percentage
    state.highest_budget_percentage = highest_budget_percentage
    state.ranked_highest_expense = ranked_highest_expense
    state.ranked_lowest_expense = ranked_lowest_expense


def step_expense_aggregation(state: IntentBuildState) -> None:
    """Project expense totals need SUM + GROUP BY project (LEFT JOIN for per-project)."""

    intent, q = state.intent, state.q
    project_topic, expense_topic = state.project_topic, state.expense_topic
    per_project_total = state.per_project_total
    if (
        (
            per_project_total
            or state.total_expense_requested
            or state.ranked_highest_expense
            or state.ranked_lowest_expense
            or state.percentage_threshold is not None
            or state.budget_percentage_phrase
        )
        and project_topic
        and expense_topic
    ):
        intent.required_tables.update({"projects", "project_expenses"})
        intent.require_sum_expenses = True
        intent.require_group_by_project = True
        if intent.allowed_tables is None:
            intent.allowed_tables = {"projects", "project_expenses"}

    if per_project_total:
        intent.required_output_columns.update({"project_name", "total_expenses"})
        intent.require_left_join_project_expenses = True
        intent.require_zero_for_missing_expenses = True

    if per_project_total and _has(q, r"\bapproved\s+budget\b"):
        intent.required_output_columns.add("approved_budget")

    if per_project_total and _has(q, r"\bremaining\s+budget\b"):
        intent.required_output_columns.add("remaining_budget")
        intent.require_remaining_budget = True


def step_budget_percentage_and_ranking(state: IntentBuildState) -> None:
    """Percentage-of-budget outputs, sorting/ranking and highest/lowest expense ranking."""

    intent, q = state.intent, state.q
    budget_percentage_phrase = state.budget_percentage_phrase
    highest_budget_percentage = state.highest_budget_percentage
    sort_all_by_percentage = state.sort_all_by_percentage
    percentage_threshold = state.percentage_threshold

    percentage_output_requested = bool(
        budget_percentage_phrase
        # Ranked-percentage questions already have their own output contract:
        # project_name + percentage_spent.  approved_budget and total_expenses
        # are calculation operands, not mandatory display columns unless the
        # wording separately asks for those values.
        and not highest_budget_percentage
        and not sort_all_by_percentage
        and (
            _has(
                q,
                r"\bhow\s+much\b[\s\S]*\bpercentage\b|\bas\s+a\s+percentage\b|"
                r"\bpercentage\s+spent\b|\bwhat\s+(?:percentage|percent)\b",
            )
            or _has(
                q,
                r"\bpercentage\b[\s\S]*\b(?:already\s+)?spent\b|"
                r"\bspent\b[\s\S]*\bpercentage\b",
            )
        )
    )

    if percentage_output_requested:
        intent.required_output_columns.update(
            {"project_name", "approved_budget", "total_expenses", "percentage_spent"}
        )
        intent.require_budget_percentage_output = True

    if sort_all_by_percentage:
        intent.required_output_columns.update(
            {"project_name", "approved_budget", "total_expenses", "percentage_spent"}
        )
        intent.require_budget_percentage_output = True
        intent.rank_by_budget_percentage = False
        intent.order_by = "percentage_spent"
        intent.order_direction = "DESC"
        intent.limit = None

    _apply_expense_rank(state)

    if percentage_threshold is not None and state.project_topic and state.expense_topic:
        operator, threshold = percentage_threshold
        intent.required_output_columns.add("project_name")
        intent.budget_ratio_operator = operator
        intent.budget_ratio_threshold = threshold
        intent.require_sum_expenses = True
        intent.require_group_by_project = True
        intent.required_tables.update({"projects", "project_expenses"})
        intent.allowed_tables = {"projects", "project_expenses"}

    if budget_percentage_phrase:
        intent.require_correct_budget_percentage_direction = True

    if highest_budget_percentage:
        intent.required_output_columns.update({"project_name", "percentage_spent"})
        intent.require_budget_percentage_output = True
        intent.rank_by_budget_percentage = True
        intent.order_by = "percentage_spent"
        intent.order_direction = "DESC"
        # For compound category queries the project-selection LIMIT belongs in
        # a CTE/subquery, while final result may contain multiple category rows.
        if not _has(q, r"\bexpense\s+categor(?:y|ies)\b"):
            intent.limit = 1


def _apply_expense_rank(state: IntentBuildState) -> None:
    """Highest (else lowest) total expense ranks projects by total_expenses, LIMIT 1."""

    intent = state.intent
    if state.ranked_highest_expense:
        intent.required_output_columns.update({"project_name", "total_expenses"})
        intent.order_by = "total_expenses"
        intent.order_direction = "DESC"
        intent.limit = 1

    elif state.ranked_lowest_expense:
        intent.required_output_columns.update({"project_name", "total_expenses"})
        intent.order_by = "total_expenses"
        intent.order_direction = "ASC"
        intent.limit = 1


def step_top_expense_categories(state: IntentBuildState) -> None:
    """Top-N expense categories of the highest-budget-percentage project."""

    intent, q = state.intent, state.q
    top_category_match = re.search(
        r"\b(?:top\s+)?(\d+)\s+(?:largest|highest|top)?\s*expense\s+categor(?:y|ies)\b",
        q,
    )
    if _has(q, r"\bexpense\s+categor(?:y|ies)\b") and state.highest_budget_percentage:
        top_n = int(top_category_match.group(1)) if top_category_match else 3
        intent.require_top_expense_categories = top_n
        intent.required_output_columns.update({"expense_category", "category_expense"})
        intent.allowed_tables = {"projects", "project_expenses"}
        intent.notes.append(
            "The final result can contain up to N category rows for the selected top project; do not globally LIMIT the entire answer to 1 row."
        )


def step_po_expense_difference(state: IntentBuildState) -> None:
    """PO total vs recorded expense total: separately preaggregated sibling tables."""

    q = state.q
    po_expense_difference = bool(
        state.project_topic
        and state.po_context
        and state.expense_topic
        and _has(q, r"\b(compare|comparison|difference|gap|variance)\b")
        and _has(q, r"\b(largest|highest|greatest|biggest)\b")
    )
    state.po_expense_difference = po_expense_difference

    if not po_expense_difference:
        return
    intent = state.intent
    # A PO-vs-expense difference question is a ranking over a DERIVED
    # comparison metric, not a generic "rank project by SUM(PO amount)"
    # question.  The earlier generic detector can match phrases such as
    # "largest" + "total purchase order amount", so explicitly let this
    # more specific sibling-aggregate contract override it.
    intent.require_aggregate_ranking = False
    intent.aggregate_rank_entity = None
    intent.aggregate_rank_function = None
    intent.aggregate_rank_column = None
    intent.aggregate_rank_source_table = None
    intent.aggregate_rank_direction = None

    intent.required_tables.update(
        {"projects", "purchase_orders", "project_expenses"}
    )
    intent.allowed_tables = {"projects", "purchase_orders", "project_expenses"}
    # The aggregate totals are mandatory calculation inputs, but they are
    # not mandatory display columns for a "which project has the largest
    # difference?" question.  Requiring intermediate operands in SELECT
    # caused otherwise-correct preaggregated SQL to be rejected and sent
    # through expensive A6 retries.
    # Earlier generic "largest expense" detection may have added
    # total_expenses because this question contains both "largest" and
    # "expenses". For a PO-vs-expense difference question that value is an
    # internal calculation operand, not a mandatory display column.
    intent.required_output_columns.discard("total_expenses")
    intent.required_output_columns.discard("total_po_amount")
    intent.required_output_columns.update({"project_name", "difference"})
    intent.require_separate_po_expense_preaggregation = True
    intent.require_absolute_difference = True
    # These totals are aggregated in separate CTEs/subqueries, so the old
    # direct projects->project_expenses GROUP BY contract is not appropriate.
    intent.require_sum_expenses = False
    intent.require_group_by_project = False
    intent.require_left_join_project_expenses = False
    intent.require_zero_for_missing_expenses = False
    intent.order_by = "difference"
    intent.order_direction = "DESC"
    intent.limit = 1
