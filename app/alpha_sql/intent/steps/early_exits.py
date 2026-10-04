"""Early-exit steps: question shapes whose intent is complete on its own.

Each step returns ``FINAL`` when it matched; the remaining generic steps are
then skipped (they would otherwise widen the contract).
"""

from __future__ import annotations

from app.alpha_sql.intent.detectors.projection import detect_direct_projection_columns
from app.alpha_sql.intent.model import FilterRequirement
from app.alpha_sql.intent.steps.state import FINAL, IntentBuildState


def step_database_table_listing(state: IntentBuildState) -> object:
    """SQLite metadata: list the user-created database table names."""

    if not state.database_table_listing:
        return None
    intent = state.intent
    intent.require_database_table_listing = True
    intent.required_output_columns.add("name")
    intent.required_filters.append(FilterRequirement("type", "=", "table"))
    intent.notes.append(
        "Exclude SQLite internal metadata tables such as sqlite_sequence by filtering names that start with sqlite_."
    )
    return FINAL


def step_direct_project_expense_rows(state: IntentBuildState) -> object:
    """Direct row listing: "Show me all project expenses." is a plain table dump."""

    if not state.direct_project_expense_rows:
        return None
    intent = state.intent
    intent.required_tables = {"project_expenses"}
    intent.allowed_tables = {"project_expenses"}
    intent.required_output_columns.update(
        {"expense_id", "project_id", "expense_category", "amount"}
    )
    intent.require_project_expense_rows = True
    intent.forbid_unrequested_filters = True
    intent.notes.append(
        "'Project expenses' names the project_expenses data topic here; it is not "
        "a request for projects.project_name and it is not the literal value "
        "expense_category = 'Project Expenses'."
    )
    return FINAL


def step_project_expense_vendor_bundle(state: IntentBuildState) -> object:
    """Project + expense + vendor filter triple: full-row bundle or selective projection.

    The same filter triple supports two distinct answer shapes:
      1) "all values" -> full-row bundle across the connected relations;
      2) explicit output fields -> selective projection, with project_id,
         amount and vendor_id remaining FILTER-ONLY semantics.
    With neither shape, the bundle values are recorded and the pipeline continues.
    """

    if state.project_expense_vendor_bundle is None:
        return None
    intent = state.intent
    project_id_value, expense_amount_value, vendor_id_value = (
        state.project_expense_vendor_bundle
    )

    intent.bundle_project_id = project_id_value
    intent.bundle_expense_amount = expense_amount_value
    intent.bundle_vendor_id = vendor_id_value

    if state.full_row_requested:
        _apply_bundle_full_row(
            state, project_id_value, expense_amount_value, vendor_id_value
        )
        return FINAL

    requested_outputs = detect_direct_projection_columns(state.question)

    if requested_outputs:
        _apply_bundle_projection(
            state,
            requested_outputs,
            project_id_value,
            expense_amount_value,
            vendor_id_value,
        )
        return FINAL
    return None


def _apply_bundle_full_row(
    state: IntentBuildState,
    project_id_value: str,
    expense_amount_value: str,
    vendor_id_value: str,
) -> None:
    """ "All values" for the bundle means every row of the four connected tables."""

    intent = state.intent
    intent.require_project_expense_vendor_bundle = True
    intent.required_tables = {
        "projects",
        "project_expenses",
        "purchase_orders",
        "vendors",
    }
    intent.allowed_tables = set(intent.required_tables)
    intent.require_full_row_wildcard = True
    intent.required_full_row_table = None
    intent.required_full_row_tables = set(intent.required_tables)

    intent.required_filters.extend(
        [
            FilterRequirement(
                "projects.project_id",
                "=",
                project_id_value,
                value_is_text=False,
            ),
            FilterRequirement(
                "project_expenses.amount",
                "=",
                expense_amount_value,
                value_is_text=False,
            ),
            FilterRequirement(
                "vendors.vendor_id",
                "=",
                vendor_id_value,
                value_is_text=False,
            ),
        ]
    )

    intent.notes.append(
        "Use projects as the common parent of project_expenses and "
        "purchase_orders, then reach vendors through "
        "purchase_orders.vendor_id = vendors.vendor_id. A JOIN predicate "
        "that compares one column to itself is always invalid."
    )


def _apply_bundle_projection(
    state: IntentBuildState,
    requested_outputs: list[str],
    project_id_value: str,
    expense_amount_value: str,
    vendor_id_value: str,
) -> None:
    """Explicit output fields for the bundle; the triple stays filter-only."""

    intent = state.intent
    intent.require_project_expense_vendor_projection = True
    intent.requested_output_order = list(requested_outputs)
    intent.required_output_columns = set(requested_outputs)

    # project_expenses supplies the expense row; projects supplies the
    # common project context; purchase_orders supplies the vendor_id
    # existence condition. Do not add vendors unless a vendor field is
    # actually requested as output.
    intent.required_tables = {
        "project_expenses",
        "projects",
        "purchase_orders",
    }

    vendor_output_columns = {
        "vendor_name",
        "vendor_category",
        "contact_email",
        "performance_rating",
    }
    if intent.required_output_columns.intersection(vendor_output_columns):
        intent.required_tables.add("vendors")

    intent.allowed_tables = set(intent.required_tables)

    intent.required_filters.extend(
        [
            FilterRequirement(
                "projects.project_id",
                "=",
                project_id_value,
                value_is_text=False,
            ),
            FilterRequirement(
                "project_expenses.amount",
                "=",
                expense_amount_value,
                value_is_text=False,
            ),
            FilterRequirement(
                "purchase_orders.vendor_id",
                "=",
                vendor_id_value,
                value_is_text=False,
            ),
        ]
    )

    intent.notes.append(
        "Explicit SELECT fields and WHERE filters are separate. amount "
        "and vendor_id are filter-only unless the output phrase explicitly "
        "asks to display them. Use purchase_orders.vendor_id for vendor "
        "existence and prefer EXISTS to avoid duplicate expense rows."
    )


def step_schema_wide_column_lookup(state: IntentBuildState) -> object:
    """Search every live table owning a filtered column (before generic topic rules).

    A phrase such as project_id contains the word "project", but the user is
    explicitly asking for every live table that owns project_id, not only the
    projects table.
    """

    if state.schema_wide_lookup is None:
        return None
    intent = state.intent
    (
        lookup_column,
        lookup_operator,
        lookup_value,
        lookup_value_is_text,
    ) = state.schema_wide_lookup

    intent.require_schema_wide_column_lookup = True
    intent.schema_wide_lookup_column = lookup_column
    intent.schema_wide_lookup_operator = lookup_operator
    intent.schema_wide_lookup_value = lookup_value
    intent.schema_wide_lookup_value_is_text = lookup_value_is_text

    intent.required_filters.append(
        FilterRequirement(
            lookup_column,
            lookup_operator,
            lookup_value,
            value_is_text=lookup_value_is_text,
        )
    )

    intent.notes.append(
        "Search the LIVE schema for every table that contains "
        f"{lookup_column}. Return matching rows from each owner table "
        "independently. Do not collapse the request to projects and do not "
        "join all owner tables into one Cartesian result."
    )
    return FINAL
