"""Ordering steps that apply only when no more specific contract chose an
ORDER BY target: completion ranking, alphabetical sorting, budget sorting.
"""

from __future__ import annotations

from app.alpha_sql.intent.detectors.ordering import (
    _detect_simple_budget_order,
    _detect_completion_percentage_order,
    _detect_alphabetical_name_order,
)
from app.alpha_sql.intent.steps.state import IntentBuildState


def step_completion_percentage_order(state: IntentBuildState) -> None:
    """Direct construction-activity completion ranking (raw column, LIMIT 1)."""

    # This is a raw-column ranking, not a derived percentage calculation.
    # Example: "least-completed activity" -> completion_percentage ASC LIMIT 1.
    intent = state.intent
    if intent.order_by is None:
        completion_order = _detect_completion_percentage_order(state.q)
        if completion_order is not None:
            column, direction = completion_order
            intent.required_tables.add("construction_activities")
            intent.required_output_columns.add("completion_percentage")
            intent.order_by = column
            intent.order_direction = direction
            intent.limit = 1


def step_alphabetical_name_order(state: IntentBuildState) -> None:
    """Explicit alphabetical name sorting, unless an ordering target is already chosen."""

    # Apply this only when a more specific semantic contract has not already
    # chosen an ordering target (for example aggregate ranking or budget rank).
    intent = state.intent
    if intent.order_by is None:
        alphabetical_order = _detect_alphabetical_name_order(state.q)
        if alphabetical_order is not None:
            column, direction = alphabetical_order
            intent.order_by = column
            intent.order_direction = direction
            intent.required_output_columns.add(column)


def step_simple_budget_order(state: IntentBuildState) -> None:
    """Direct approved-budget sorting, unless an expense/budget ranking already applies."""

    if not (
        state.ranked_highest_expense
        or state.ranked_lowest_expense
        or state.highest_budget_percentage
        or state.sort_all_by_percentage
        or state.po_expense_difference
    ):
        intent = state.intent
        simple_budget_order = _detect_simple_budget_order(state.q)
        if simple_budget_order is not None:
            column, direction = simple_budget_order
            intent.required_tables.add("projects")
            intent.required_output_columns.update({"project_name", "approved_budget"})
            intent.allowed_tables = {"projects"}
            intent.order_by = column
            intent.order_direction = direction
