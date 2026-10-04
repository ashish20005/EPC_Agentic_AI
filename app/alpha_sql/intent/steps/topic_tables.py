"""Generic entity/topic steps: which tables the question needs and which
scope notes apply.
"""

from __future__ import annotations

from app.alpha_sql.intent.detectors.projection import detect_direct_projection_columns
from app.alpha_sql.intent.detectors.relational import (
    _detect_project_date_scope,
    detect_relational_detail_outputs,
)
from app.alpha_sql.intent.normalize import _has
from app.alpha_sql.intent.steps.state import IntentBuildState


def step_entity_topic_tables(state: IntentBuildState) -> None:
    """Map entity words (project, vendor, material, delivery, PO, ...) to required tables."""

    intent, q, question = state.intent, state.q, state.question
    if state.project_topic:
        intent.required_tables.add("projects")

    if _has(q, r"\bvendors?\b|\bsuppliers?\b") or state.po_vendor_context:
        intent.required_tables.add("vendors")

    if _has(q, r"\bmaterials?\b"):
        intent.required_tables.add("materials")

    # ``expected_delivery_date`` belongs to purchase_orders.  The word
    # "delivery" inside "expected delivery date" must NOT force the
    # material_deliveries event table into an otherwise simple PO/vendor lookup.
    expected_delivery_date_requested = bool(
        _has(
            q,
            r"\bexpected\s+delivery\s+date\b",
        )
        or "expected_delivery_date" in detect_direct_projection_columns(question)
    )

    if expected_delivery_date_requested:
        intent.required_tables.add("purchase_orders")
        intent.required_output_columns.add("expected_delivery_date")

    explicit_delivery_event_topic = _has(
        q,
        (
            r"\bmaterial\s+deliver(?:y|ies)\b|"
            r"\bdelivery\s+status\b|"
            r"\bdelivered\s+quantity\b|"
            r"\bactual\s+delivery\s+date\b|"
            r"\bdelivery\s+(?:event|events|record|records)\b"
        ),
    )

    generic_delivery_topic = _has(
        q,
        r"\bdeliver(?:y|ies|ed)\b",
    )

    if explicit_delivery_event_topic or (
        generic_delivery_topic and not expected_delivery_date_requested
    ):
        intent.required_tables.add("material_deliveries")

    # Critical fix: do not require contractors for PO wording such as
    # "contractor/vendor".  Contractors belong to construction_activities.
    if _has(q, r"\bcontractors?\b") and not state.po_vendor_context:
        intent.required_tables.add("contractors")

    if state.po_context:
        intent.required_tables.add("purchase_orders")

    if _has(q, r"\bpurchase\s+order\s+items?\b|\bpo\s+items?\b"):
        intent.required_tables.add("purchase_order_items")

    if _has(q, r"\bmilestones?\b"):
        intent.required_tables.add("project_milestones")


def step_project_date_scope(state: IntentBuildState) -> None:
    """Bare project planned/actual dates mean milestones; explicit end dates mean projects."""

    intent = state.intent
    project_date_scope = _detect_project_date_scope(state.question)
    if project_date_scope == "milestone":
        intent.required_tables.update({"projects", "project_milestones"})
        intent.required_output_columns.update(
            {"milestone_name", "planned_date", "actual_date"}
        )
        intent.notes.append(
            "BARE PROJECT PLANNED/ACTUAL DATE RULE: wording such as 'planned and "
            "actual dates for project X' refers to the project's milestone schedule, "
            "not projects.planned_end_date / projects.actual_end_date. Join projects "
            "to project_milestones by project_id and return one row per milestone with "
            "milestone_name, project_milestones.planned_date, and "
            "project_milestones.actual_date. Use project-level *_end_date columns only "
            "when the user explicitly says end date(s) or completion date(s)."
        )
    elif project_date_scope == "project_end":
        intent.required_tables.add("projects")
        intent.required_output_columns.update({"planned_end_date", "actual_end_date"})
        intent.notes.append(
            "EXPLICIT PROJECT END-DATE RULE: the user explicitly asked for project "
            "end/completion dates, so use projects.planned_end_date and "
            "projects.actual_end_date; do not substitute milestone schedule dates."
        )


def step_activity_and_expense_tables(state: IntentBuildState) -> None:
    """Activity wording needs construction_activities; expense wording needs project_expenses."""

    intent = state.intent
    if _has(
        state.q,
        r"\b(construction\s+activities|construction\s+activity|activities|activity)\b",
    ):
        intent.required_tables.add("construction_activities")

    if state.expense_topic:
        intent.required_tables.add("project_expenses")
        if state.project_topic:
            intent.required_tables.add("projects")


def step_relational_detail_outputs(state: IntentBuildState) -> None:
    """Natural compound relationship-detail outputs add answer fields and owner tables."""

    # Natural compound relationship-detail outputs.  These supplement, rather
    # than replace, the conservative direct-projection parser above.
    intent = state.intent
    relational_detail_outputs = detect_relational_detail_outputs(state.question)
    if relational_detail_outputs:
        intent.required_output_columns.update(relational_detail_outputs)

        output_owner_tables = {
            "material_id": "materials",
            "material_name": "materials",
            "material_category": "materials",
            "unit": "materials",
            "contractor_id": "contractors",
            "contractor_name": "contractors",
            "po_id": "purchase_orders",
            "po_number": "purchase_orders",
            "completion_percentage": "construction_activities",
            "activity_name": "construction_activities",
        }
        for output_name in relational_detail_outputs:
            owner = output_owner_tables.get(output_name)
            if owner is not None:
                intent.required_tables.add(owner)

        intent.notes.append(
            "Natural relationship-detail wording identified required answer "
            "fields: "
            + ", ".join(sorted(relational_detail_outputs))
            + ". A5/A6 must preserve these answer semantics."
        )


def step_relational_scope_notes(state: IntentBuildState) -> None:
    """Explain the scoped-integrity, peer-comparison and anchor-details contracts."""

    intent = state.intent
    if intent.require_scoped_relationship_integrity:
        intent.notes.append(
            "If a requested relation is only available at a broader parent "
            "scope, return it only as an explicitly labeled broader-scope "
            "fallback; never imply unsupported entity-specific ownership."
        )

    if intent.require_peer_comparison:
        intent.notes.append(
            "The answer must include comparison evidence for the target and "
            "its peers; a target-only query is incomplete."
        )

    if intent.require_scoped_anchor_full_details:
        intent.notes.append(
            "The user asked for all details of the anchored target entity inside "
            "a mixed-scope relationship question. Require every live anchor-table "
            "column for the target-details branch only. If peers are requested, "
            "keep their branch compact and comparison-focused instead of repeating "
            "every target-detail field. Do not activate a global wildcard for "
            "related sibling tables."
        )


def step_full_row_wildcard(state: IntentBuildState) -> None:
    """Strict full-row wildcard / "all details" / "all values" contract."""

    if not state.full_row_requested:
        return
    intent = state.intent
    full_row_tables = state.full_row_tables
    full_row_table = state.full_row_table
    intent.require_full_row_wildcard = True
    intent.required_full_row_tables.update(full_row_tables)

    if len(full_row_tables) > 1:
        intent.required_tables.update(full_row_tables)
        intent.required_full_row_table = None
        intent.notes.append(
            "The user explicitly requested all values/details from multiple "
            "tables: "
            + ", ".join(sorted(full_row_tables))
            + ". Return a qualified wildcard for EVERY requested table "
            "(table1.*, table2.* or their aliases). A single table wildcard "
            "does not satisfy this request."
        )
    elif full_row_table is not None:
        intent.required_full_row_table = full_row_table
        intent.required_tables.add(full_row_table)
        intent.notes.append(
            f"The user explicitly requested the complete {full_row_table} "
            "record. The final SELECT must use wildcard projection (* / "
            "target_table.* / target_alias.*); do not enumerate the columns."
        )
    else:
        intent.notes.append(
            "The user explicitly requested all details / all values / all "
            "information. Resolve the target table from grounded A3 filters "
            "or schema ownership, then use wildcard projection. Do not return "
            "only a name/identifier and do not enumerate columns manually."
        )
