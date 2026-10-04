"""Schema-field steps: explicit display fields and filter predicates parsed
from the question, their owner tables, the sibling-scope bridge, the exact
projection contract and the final allowed-tables widening.
"""

from __future__ import annotations

from app.domain.catalog import (
    COLUMN_OWNER_TABLES as _DIRECT_COLUMN_OWNER_TABLES,
)
from app.alpha_sql.intent.detectors.ordering import (
    _detect_completion_percentage_filter,
)
from app.alpha_sql.intent.detectors.projection import detect_direct_projection_columns
from app.alpha_sql.intent.detectors.schema_filters import (
    _detect_numeric_schema_filters,
    _detect_text_schema_filters,
)
from app.alpha_sql.intent.detectors.schema_match import _resolve_direct_column_owner_table
from app.alpha_sql.intent.model import FilterRequirement
from app.alpha_sql.intent.normalize import _has
from app.alpha_sql.intent.steps.state import IntentBuildState


def step_completion_percentage_filter(state: IntentBuildState) -> None:
    """Completion-percentage predicates are deterministic filters, not display fields."""

    # Explicit construction-activity completion predicates are filters, not
    # automatic display fields.  Preserve them deterministically so A5/A6 and
    # hard validation do not depend on the LLM noticing the numeric condition.
    intent = state.intent
    completion_filter = _detect_completion_percentage_filter(state.q)
    if completion_filter is not None:
        operator, value = completion_filter
        intent.required_tables.add("construction_activities")
        if not any(
            item.column.split(".")[-1] == "completion_percentage"
            and item.operator == operator
            and item.value == value
            for item in intent.required_filters
        ):
            intent.required_filters.append(
                FilterRequirement(
                    "completion_percentage",
                    operator,
                    value,
                    value_is_text=False,
                )
            )


def step_direct_output_columns(state: IntentBuildState) -> None:
    """Keep explicit display fields and require the tables that own them."""

    # Preserve explicit display fields recognized from the answer-field scope.
    intent, q = state.intent, state.q
    direct_output_order = detect_direct_projection_columns(state.question)
    state.direct_output_order = direct_output_order
    intent.required_output_columns.update(direct_output_order)

    # Schema-field ownership is deterministic and cheap. It tells A5 which base
    # relations are needed for explicitly requested outputs without invoking an
    # additional LLM or embedding search.
    for output_column in direct_output_order:
        owner_table = _resolve_direct_column_owner_table(
            output_column,
            q,
            direct_output_order,
        )
        if owner_table is not None:
            intent.required_tables.add(owner_table)


def step_location_requires_projects(state: IntentBuildState) -> None:
    """A location filter (even filter-only) needs the projects relation."""

    # ``location`` can be a filter-only field (for example, ``for location
    # Kochi, Kerala``).  Even when it is intentionally excluded from the final
    # SELECT projection, the projects relation is still required to apply that
    # filter through the live project_id relationship.
    if _has(state.q, r"\blocation\b"):
        state.intent.required_tables.add("projects")


def step_numeric_schema_filters(state: IntentBuildState) -> None:
    """Typo-tolerant numeric predicates go to WHERE, not SELECT."""

    # Numeric filter fields are separate from display fields. This catches
    # typo-tolerant predicates such as "orded quantit is 20" while keeping
    # ordered_quantity in WHERE rather than SELECT.
    intent = state.intent
    for filter_column, operator, value in _detect_numeric_schema_filters(state.question):
        if not any(
            item.column.split(".")[-1] == filter_column
            and item.operator == operator
            and item.value == value
            for item in intent.required_filters
        ):
            intent.required_filters.append(
                FilterRequirement(
                    filter_column,
                    operator,
                    value,
                    value_is_text=False,
                )
            )
        owner_table = _DIRECT_COLUMN_OWNER_TABLES.get(filter_column)
        if owner_table is not None:
            intent.required_tables.add(owner_table)


def step_text_schema_filters(state: IntentBuildState) -> None:
    """Explicit text predicates are parsed separately from answer fields."""

    # Explicit text filters are parsed separately from answer fields.  This is
    # typo-tolerant at the schema-label level (for example ``catogry`` ->
    # ``category``) while the literal itself remains subject to normal Value
    # Retrieval grounding.
    intent = state.intent
    for filter_column, operator, value in _detect_text_schema_filters(state.question):
        if not any(
            item.column.split(".")[-1] == filter_column
            and item.operator == operator
            and item.value.casefold() == value.casefold()
            for item in intent.required_filters
        ):
            intent.required_filters.append(
                FilterRequirement(
                    filter_column,
                    operator,
                    value,
                    value_is_text=True,
                )
            )
        owner_table = _resolve_direct_column_owner_table(
            filter_column,
            state.q,
            state.direct_output_order,
        )
        if owner_table is None:
            owner_table = _DIRECT_COLUMN_OWNER_TABLES.get(filter_column)
        if owner_table is not None:
            intent.required_tables.add(owner_table)


def step_sibling_scope_bridge(state: IntentBuildState) -> None:
    """Activities + expenses must be bridged through projects, never joined directly."""

    # construction_activities and project_expenses are sibling children of
    # projects in the live EPC schema.  When a question combines an activity
    # answer with an expense predicate, require the real parent bridge instead
    # of allowing a synthetic sibling-to-sibling join on project_id.
    intent = state.intent
    if {"construction_activities", "project_expenses"}.issubset(intent.required_tables):
        intent.required_tables.add("projects")
        intent.notes.append(
            "SIBLING-SCOPE BRIDGE: construction_activities and project_expenses "
            "must be related through projects.project_id using the declared "
            "foreign-key paths. Do not directly join the two child tables on "
            "their project_id columns. The expense predicate establishes "
            "project scope; it does not prove an expense row belongs to one "
            "specific activity."
        )


def step_exact_direct_projection(state: IntentBuildState) -> None:
    """For ordinary selective retrieval the user's explicit display list is authoritative."""

    # Exact projection is intentionally disabled for report/aggregate/mixed-scope
    # contracts that need derived or scope-discriminator outputs. For ordinary
    # selective retrieval, the user's explicit display list is authoritative.
    intent = state.intent
    direct_output_order = state.direct_output_order
    exact_projection_blocked = bool(
        state.full_row_requested
        or intent.require_scoped_relationship_integrity
        or intent.require_scoped_anchor_full_details
        or intent.require_peer_comparison
        or intent.require_project_expense_vendor_bundle
        or intent.require_project_expense_vendor_projection
        or intent.require_schema_wide_column_lookup
        or intent.require_aggregate_ranking
        or intent.require_material_delivery_balance
        or intent.require_delivery_quantity_aggregation
        or intent.require_current_delivery_problem
        or intent.require_project_expense_rows
        or intent.require_top_expense_categories is not None
        or intent.require_sum_expenses
        or intent.require_remaining_budget
    )
    if direct_output_order and not exact_projection_blocked:
        intent.require_exact_direct_projection = True
        intent.exact_direct_output_columns = list(direct_output_order)
        # Explicit display fields override automatic identity defaults.
        intent.required_output_columns = set(direct_output_order)


def step_widen_allowed_tables(state: IntentBuildState) -> None:
    """Required tables always take precedence over earlier narrow shortcuts."""

    intent = state.intent
    if intent.allowed_tables is not None:
        intent.allowed_tables.update(intent.required_tables)
