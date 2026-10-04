"""Intent pipeline: ``build_question_intent`` turns a question into a
``QuestionIntent`` by running the detector steps in ``INTENT_STEPS`` in order,
then ``_finalize_column_role_contract``. Entry point used by the planner,
validator, action executor and reward (via the ``question_intent`` facade).

Pattern: Pipeline / Chain of Responsibility (refactoring plan section 5.3).
Each step lives in ``app.alpha_sql.intent.steps`` and returns ``FINAL`` to end
the pipeline early (the early exits of the original single function).
"""

from __future__ import annotations

import re
from collections.abc import Callable

from app.alpha_sql.intent.detectors.projection import (
    detect_negated_projection_columns,
    detect_filter_role_columns,
)
from app.alpha_sql.intent.model import QuestionIntent
from app.alpha_sql.intent.steps.early_exits import (
    step_database_table_listing,
    step_direct_project_expense_rows,
    step_project_expense_vendor_bundle,
    step_schema_wide_column_lookup,
)
from app.alpha_sql.intent.steps.entity_contracts import (
    step_aggregate_ranking,
    step_active_projects,
    step_behind_schedule,
    step_po_vendor_project_details,
    step_po_order_year,
    step_current_delivery_problem,
    step_material_delivery_balance,
    step_lowest_vendor_active_materials,
)
from app.alpha_sql.intent.steps.expenses import (
    step_detect_expense_semantics,
    step_expense_aggregation,
    step_budget_percentage_and_ranking,
    step_top_expense_categories,
    step_po_expense_difference,
)
from app.alpha_sql.intent.steps.identity_outputs import (
    step_project_identity_output,
    step_vendor_identity_outputs,
    step_rating_material_po_outputs,
)
from app.alpha_sql.intent.steps.ordering import (
    step_completion_percentage_order,
    step_alphabetical_name_order,
    step_simple_budget_order,
)
from app.alpha_sql.intent.steps.schema_fields import (
    step_completion_percentage_filter,
    step_direct_output_columns,
    step_location_requires_projects,
    step_numeric_schema_filters,
    step_text_schema_filters,
    step_sibling_scope_bridge,
    step_exact_direct_projection,
    step_widen_allowed_tables,
)
from app.alpha_sql.intent.steps.state import (
    FINAL,
    IntentBuildState,
    start_intent_build,
)
from app.alpha_sql.intent.steps.topic_tables import (
    step_entity_topic_tables,
    step_project_date_scope,
    step_activity_and_expense_tables,
    step_relational_detail_outputs,
    step_relational_scope_notes,
    step_full_row_wildcard,
)

# A step reads the question / partially built state and updates state.intent.
# Returning FINAL ends the pipeline (the intent is then finalised as is).
IntentStep = Callable[[IntentBuildState], object]


def _finalize_column_role_contract(intent: QuestionIntent) -> QuestionIntent:
    """Populate the V26 role contract without changing SQL business semantics."""

    excluded = detect_negated_projection_columns(intent.question)
    intent.negated_output_columns.update(excluded)

    # Explicit negative output language applies only to the final projection.
    # Do not delete filters or table requirements that still need the column.
    if excluded and not intent.require_full_row_wildcard:
        intent.required_output_columns.difference_update(excluded)
        intent.exact_direct_output_columns = [
            column
            for column in intent.exact_direct_output_columns
            if column not in excluded
        ]
        intent.requested_output_order = [
            column for column in intent.requested_output_order if column not in excluded
        ]

    roles: dict[str, set[str]] = {}

    def add_role(column: str | None, role: str) -> None:
        if not column:
            return
        canonical = column.split(".")[-1]
        roles.setdefault(canonical, set()).add(role)

    for column in intent.required_output_columns:
        add_role(column, "OUTPUT")
    for item in intent.required_filters:
        add_role(item.column, "FILTER")
    for column in detect_filter_role_columns(intent.question):
        add_role(column, "FILTER")
    if intent.order_by and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_.]*", intent.order_by):
        add_role(intent.order_by, "ORDER")
    for column in intent.negated_output_columns:
        add_role(column, "NEGATED_OUTPUT")

    intent.column_roles = roles
    return intent


# ORDER IS LOAD-BEARING: later steps read and overwrite what earlier steps
# set (for example order_by, limit, allowed_tables, required_output_columns),
# and the first four steps are early exits that must run before any generic
# topic rule. Do not reorder, insert or remove steps without re-running the
# intent/planning/validation/actions golden snapshots.
INTENT_STEPS: tuple[IntentStep, ...] = (
    step_database_table_listing,  # may return FINAL
    step_direct_project_expense_rows,  # may return FINAL
    step_project_expense_vendor_bundle,  # may return FINAL
    step_schema_wide_column_lookup,  # may return FINAL
    step_entity_topic_tables,
    step_project_date_scope,
    step_activity_and_expense_tables,
    step_relational_detail_outputs,
    step_relational_scope_notes,
    step_full_row_wildcard,
    step_project_identity_output,
    step_vendor_identity_outputs,
    step_rating_material_po_outputs,
    step_aggregate_ranking,
    step_active_projects,
    step_behind_schedule,
    step_po_vendor_project_details,
    step_po_order_year,
    step_current_delivery_problem,
    step_material_delivery_balance,
    step_lowest_vendor_active_materials,
    step_detect_expense_semantics,
    step_expense_aggregation,
    step_budget_percentage_and_ranking,
    step_top_expense_categories,
    step_po_expense_difference,
    step_completion_percentage_order,
    step_alphabetical_name_order,
    step_simple_budget_order,
    step_completion_percentage_filter,
    step_direct_output_columns,
    step_location_requires_projects,
    step_numeric_schema_filters,
    step_text_schema_filters,
    step_sibling_scope_bridge,
    step_exact_direct_projection,
    step_widen_allowed_tables,
)


def build_question_intent(question: str) -> QuestionIntent:
    """Run the intent steps in order (stopping at an early exit), then finalise roles."""

    state = start_intent_build(question)
    for step in INTENT_STEPS:
        if step(state) is FINAL:
            break
    return _finalize_column_role_contract(state.intent)
