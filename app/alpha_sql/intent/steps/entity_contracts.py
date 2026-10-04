"""Entity-level contracts: aggregate ranking, active / behind-schedule
projects, PO + vendor + project details, PO year, delivery problems and
balances, and the lowest-rated-vendor compound query.
"""

from __future__ import annotations

from app.alpha_sql.intent.model import FilterRequirement
from app.alpha_sql.intent.normalize import _has
from app.alpha_sql.intent.steps.state import IntentBuildState


def step_aggregate_ranking(state: IntentBuildState) -> None:
    """Generic entity-by-aggregate ranking (e.g. vendor with most PO items)."""

    aggregate_ranking = state.aggregate_ranking
    if aggregate_ranking is None:
        return
    intent, q = state.intent, state.q
    entity = aggregate_ranking["entity"]
    source_table = aggregate_ranking["source_table"]

    intent.require_aggregate_ranking = True
    intent.aggregate_rank_entity = entity
    intent.aggregate_rank_function = aggregate_ranking["function"]
    intent.aggregate_rank_column = aggregate_ranking["column"]
    intent.aggregate_rank_source_table = source_table
    intent.aggregate_rank_direction = aggregate_ranking["direction"]
    intent.required_output_columns = {aggregate_ranking["output_column"]}
    intent.limit = 1

    if entity == "vendor":
        intent.required_tables.update({"vendors", source_table})
    elif entity == "material":
        intent.required_tables.update({"materials", source_table})
    elif entity == "project":
        intent.required_tables.update({"projects", source_table})

    # For ordered-quantity ranking, purchase_order_items already spans all
    # PO lines. The purchase_orders header is optional unless some header
    # attribute is actually needed. Keep it allowed (because the model may
    # legitimately traverse PO -> items) but do not require it.
    optional_tables: set[str] = set()
    if source_table == "purchase_order_items" and state.po_context:
        intent.required_tables.discard("purchase_orders")
        optional_tables.add("purchase_orders")

    # Active is a filter on projects.  For vendor ranking this introduces
    # projects as the eligibility relation; for project ranking it is the
    # target relation itself.
    if _has(q, r"\b(active|currently\s+active|ongoing)\b"):
        intent.required_tables.add("projects")
        intent.required_filters.append(
            FilterRequirement("project_status", "=", "Active")
        )

    # "Delayed activities" is a row filter on the counted activity set,
    # not a request to return activity_name.
    if source_table == "construction_activities" and _has(q, r"\bdelayed\b"):
        intent.required_filters.append(
            FilterRequirement("activity_status", "=", "Delayed")
        )

    intent.allowed_tables = set(intent.required_tables) | optional_tables


def step_active_projects(state: IntentBuildState) -> None:
    """Active project mapping: simple active-project lists and the Active filter."""

    intent, q = state.intent, state.q
    project_topic = state.project_topic
    active_project_phrase = _has(
        q, r"\bactive\s+projects?\b|\bcurrently\s+active\s+projects?\b"
    )
    state.active_project_phrase = active_project_phrase
    active_projects_simple = bool(
        project_topic
        and _has(q, r"\b(active|currently\s+active|ongoing)\b")
        and not _has(q, r"\bbehind\s+schedule\b")
        and not _has(
            q,
            r"\b(vendors?|contractors?|construction\s+activit(?:y|ies)|"
            r"activities?|milestones?|materials?|purchase\s+orders?|"
            r"deliver(?:y|ies|ed)|drawings?)\b",
        )
        and not _has(
            q,
            r"\b(average|avg|mean|least[-\s]+completed|completion\s+percentage)\b",
        )
        and not intent.require_aggregate_ranking
    )

    if active_projects_simple:
        intent.required_tables.add("projects")
        intent.required_output_columns.add("project_name")
        intent.required_filters.append(
            FilterRequirement("project_status", "=", "Active")
        )
        intent.allowed_tables = {"projects"}

    # "Active projects" remains a required filter even when the question is
    # compound (delivery/procurement/material/vendor/etc.).  The old logic only
    # preserved this condition for simple project queries or vendor-specific
    # compound queries, which let valid-looking delivery SQL escape the explicit
    # project_status='Active' intent contract.
    if (
        active_project_phrase
        and project_topic
        and not any(
            item.column == "project_status"
            and item.operator == "="
            and item.value == "Active"
            for item in intent.required_filters
        )
    ):
        intent.required_tables.add("projects")
        intent.required_filters.append(
            FilterRequirement("project_status", "=", "Active")
        )


def step_behind_schedule(state: IntentBuildState) -> None:
    """Behind-schedule projects are projects with a Delayed construction activity."""

    intent = state.intent
    if state.project_topic and _has(
        state.q, r"\b(behind\s+schedule|delayed\s+projects?|projects?\s+delayed)\b"
    ):
        intent.required_tables.update({"projects", "construction_activities"})
        intent.required_output_columns.add("project_name")
        intent.required_filters.append(
            FilterRequirement("activity_status", "=", "Delayed")
        )
        intent.allowed_tables = {"projects", "construction_activities"}
        intent.require_distinct_projects = True


def step_po_vendor_project_details(state: IntentBuildState) -> None:
    """PO + vendor + project detail requests return po_number, vendor_name, project_name."""

    intent = state.intent
    if (
        state.po_context
        and state.project_topic
        and state.po_vendor_context
        and not state.material_delivery_balance
        and not intent.require_aggregate_ranking
    ):
        intent.required_tables.update({"purchase_orders", "vendors", "projects"})
        intent.required_output_columns.update(
            {"po_number", "vendor_name", "project_name"}
        )
        intent.allowed_tables = {"purchase_orders", "vendors", "projects"}
        intent.po_context_vendor_alias = True
        intent.forbid_unrequested_entity_name_filters = not _has(
            state.q,
            r"\b(for|from|by|named|called)\s+[a-z]",
        )


def step_po_order_year(state: IntentBuildState) -> None:
    """Explicit PO placement/order/issue year filters purchase_orders.order_date."""

    po_order_year = state.po_order_year
    if po_order_year is None:
        return
    intent = state.intent
    intent.required_tables.add("purchase_orders")
    intent.required_temporal_column = "purchase_orders.order_date"
    intent.required_temporal_year = po_order_year
    intent.forbid_other_temporal_columns = True
    intent.notes.append(
        "A calendar-year PO placement request must filter order_date for "
        f"{po_order_year}; retrieved full dates are examples/data values, "
        "not extra filters."
    )


def step_current_delivery_problem(state: IntentBuildState) -> None:
    """Current procurement-related delivery problems need the unresolved-shortage contract."""

    if not state.current_delivery_problem:
        return
    intent = state.intent
    intent.required_tables.update(
        {
            "projects",
            "purchase_orders",
            "purchase_order_items",
            "materials",
            "material_deliveries",
        }
    )
    intent.allowed_tables = set(intent.required_tables)
    intent.require_current_delivery_problem = True
    intent.require_delivery_quantity_aggregation = True
    intent.notes.append(
        "For current delivery problems, unresolved quantity shortage is mandatory: total delivered per po_item_id must be less than ordered_quantity. In addition, the outstanding item must be due/overdue or explicitly marked Delayed/Partially Delivered. Fully delivered rows are not current problems, even if they were delivered late historically."
    )


def step_material_delivery_balance(state: IntentBuildState) -> None:
    """One row per not-fully-delivered PO item, including items with no delivery yet."""

    if not state.material_delivery_balance:
        return
    intent = state.intent
    intent.required_tables.update(
        {
            "projects",
            "purchase_orders",
            "vendors",
            "purchase_order_items",
            "materials",
            "material_deliveries",
        }
    )
    intent.allowed_tables = set(intent.required_tables)
    intent.required_output_columns.update(
        {
            "project_name",
            "po_number",
            "vendor_name",
            "material_name",
            "ordered_quantity",
            "delivered_quantity",
            "remaining_quantity",
        }
    )
    # delivery_status is an optional display field.  Quantity balance is
    # authoritative for "not fully delivered"; do not force an unrequested
    # status column into every complex material-delivery answer.
    if _has(
        state.q,
        r"\bdelivery\s+status\b|\bstatus\s+of\s+(?:the\s+)?delivery\b",
    ):
        intent.required_output_columns.add("delivery_status")
    intent.require_material_delivery_balance = True
    intent.require_delivery_quantity_aggregation = True
    intent.po_context_vendor_alias = True
    intent.notes.append(
        "Use LEFT JOIN semantics for material_deliveries so purchase-order items with zero delivery rows are still reported as outstanding."
    )


def step_lowest_vendor_active_materials(state: IntentBuildState) -> None:
    """Lowest-rated vendor supplying active projects, then its associated POs/materials."""

    q = state.q
    lowest_vendor_active_materials = bool(
        _has(q, r"\bvendors?\b")
        and _has(q, r"\b(lowest|least|smallest|worst)\b")
        and _has(q, r"\bperformance\s+rating\b")
        and state.active_project_phrase
        and state.po_context
        and _has(q, r"\bmaterials?\b")
    )

    if not lowest_vendor_active_materials:
        return
    intent = state.intent
    intent.required_tables.update(
        {
            "vendors",
            "purchase_orders",
            "projects",
            "purchase_order_items",
            "materials",
        }
    )
    intent.allowed_tables = set(intent.required_tables)
    intent.required_output_columns.update(
        {
            "vendor_name",
            "performance_rating",
            "po_number",
            "project_name",
            "material_name",
        }
    )
    intent.require_lowest_vendor_active_project_stage = True
    intent.order_by = "performance_rating"
    intent.order_direction = "ASC"
    # Do not set global LIMIT 1 because the outer answer must return all
    # associated PO/material rows for the one selected vendor.
    intent.notes.append(
        "LIMIT 1 belongs inside the vendor-selection stage, not on the final associated-record result."
    )
