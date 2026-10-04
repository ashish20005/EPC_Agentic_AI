"""Intent pipeline: ``build_question_intent`` turns a question into a
``QuestionIntent`` by running the detectors in order, then
``_finalize_column_role_contract``. Entry point used by the planner,
validator, action executor and reward (via the ``question_intent`` facade).
"""

from __future__ import annotations

import re

from app.domain.catalog import (  # noqa: F401  (schema knowledge, plan step 3.5)
    COLUMN_OWNER_TABLES as _DIRECT_COLUMN_OWNER_TABLES,
)
from app.alpha_sql.intent.detectors.full_row import (
    _is_full_row_wildcard_request,
    _is_scoped_anchor_full_detail_request,
    _detect_full_row_tables,
)
from app.alpha_sql.intent.detectors.ordering import (
    _percentage_threshold,
    _detect_simple_budget_order,
    _detect_completion_percentage_order,
    _detect_completion_percentage_filter,
    _detect_alphabetical_name_order,
    _detect_generic_aggregate_ranking,
)
from app.alpha_sql.intent.detectors.projection import (
    detect_negated_projection_columns,
    detect_filter_role_columns,
    detect_direct_projection_columns,
)
from app.alpha_sql.intent.detectors.relational import (
    _detect_project_expense_vendor_bundle,
    _detect_schema_wide_column_lookup,
    _detect_project_date_scope,
    _requests_scoped_relationship_integrity,
    _requests_peer_comparison,
    detect_relational_detail_outputs,
)
from app.alpha_sql.intent.detectors.schema_filters import (
    _detect_numeric_schema_filters,
    _detect_text_schema_filters,
)
from app.alpha_sql.intent.detectors.schema_match import _resolve_direct_column_owner_table
from app.alpha_sql.intent.detectors.topics import (
    _contains_project_topic,
    _contains_expense_topic,
    _is_po_context,
    _vendor_requested_in_po_context,
    _detect_purchase_order_year_requirement,
    _is_material_delivery_balance_question,
    _is_current_delivery_problem_question,
    _is_direct_project_expense_row_listing,
    _is_database_table_listing_question,
)
from app.alpha_sql.intent.model import (
    FilterRequirement,
    QuestionIntent,
)
from app.alpha_sql.intent.normalize import (
    _strip_terminal_ui_role_artifact,
    _normalize_and_repair_question,
    _has,
)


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


def build_question_intent(question: str) -> QuestionIntent:
    clean_question = _strip_terminal_ui_role_artifact(question)
    q = _normalize_and_repair_question(clean_question)
    intent = QuestionIntent(question=clean_question)

    intent.require_scoped_relationship_integrity = (
        _requests_scoped_relationship_integrity(question)
    )
    intent.require_peer_comparison = _requests_peer_comparison(question)
    intent.require_scoped_anchor_full_details = bool(
        intent.require_scoped_relationship_integrity
        and _is_scoped_anchor_full_detail_request(q)
    )

    project_topic = _contains_project_topic(q)
    expense_topic = _contains_expense_topic(q)
    po_context = _is_po_context(q)

    # Bare "status" is an output request, but it is not automatically
    # project_status.  The relevant grounded entity/schema path decides the
    # concrete *_status column (for example purchase_orders.po_status for a
    # vendor-linked PO lookup).
    generic_status_requested = bool(
        _has(q, r"\bstatus\b")
        and not _has(
            q,
            r"\b(project|po|purchase\s+order|delivery|activity|"
            r"construction\s+activity|drawing|milestone)\s+status\b",
        )
    )
    if generic_status_requested:
        intent.notes.append(
            "The user explicitly requested a status output. Return the "
            "semantically appropriate grounded *_status column; do not replace "
            "status with name/category/rating fields and do not assume "
            "project_status unless project context actually requires it."
        )
    po_vendor_context = _vendor_requested_in_po_context(q)
    material_delivery_balance = _is_material_delivery_balance_question(q)
    current_delivery_problem = _is_current_delivery_problem_question(q)
    database_table_listing = _is_database_table_listing_question(q)
    direct_project_expense_rows = _is_direct_project_expense_row_listing(q)
    po_order_year = _detect_purchase_order_year_requirement(q)
    aggregate_ranking = _detect_generic_aggregate_ranking(q)
    project_expense_vendor_bundle = _detect_project_expense_vendor_bundle(question)
    schema_wide_lookup = _detect_schema_wide_column_lookup(question)
    full_row_requested = (
        _is_full_row_wildcard_request(q)
        and not intent.require_scoped_anchor_full_details
    )
    full_row_tables = _detect_full_row_tables(q)
    full_row_table = next(iter(full_row_tables)) if len(full_row_tables) == 1 else None

    # ------------------------------------------------------------------
    # SQLite metadata: list the user-created database table names.
    # ------------------------------------------------------------------
    if database_table_listing:
        intent.require_database_table_listing = True
        intent.required_output_columns.add("name")
        intent.required_filters.append(FilterRequirement("type", "=", "table"))
        intent.notes.append(
            "Exclude SQLite internal metadata tables such as sqlite_sequence by filtering names that start with sqlite_."
        )
        return _finalize_column_role_contract(intent)

    # ------------------------------------------------------------------
    # Direct row listing: "Show me all project expenses."
    # ------------------------------------------------------------------
    if direct_project_expense_rows:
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
        return _finalize_column_role_contract(intent)

    # ------------------------------------------------------------------
    # Relational project + expense + vendor conjunction.
    #
    # The same filter triple supports two distinct answer shapes:
    #   1) "all values" -> full-row bundle across the connected relations;
    #   2) explicit output fields -> selective projection, with project_id,
    #      amount and vendor_id remaining FILTER-ONLY semantics.
    # ------------------------------------------------------------------
    if project_expense_vendor_bundle is not None:
        project_id_value, expense_amount_value, vendor_id_value = (
            project_expense_vendor_bundle
        )

        intent.bundle_project_id = project_id_value
        intent.bundle_expense_amount = expense_amount_value
        intent.bundle_vendor_id = vendor_id_value

        if full_row_requested:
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
            return _finalize_column_role_contract(intent)

        requested_outputs = detect_direct_projection_columns(question)

        if requested_outputs:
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
            return _finalize_column_role_contract(intent)

    # ------------------------------------------------------------------
    # Schema-wide column lookup.
    #
    # This must run before generic topic rules. A phrase such as project_id
    # contains the word "project", but the user is explicitly asking for every
    # live table that owns project_id, not only the projects table.
    # ------------------------------------------------------------------
    if schema_wide_lookup is not None:
        (
            lookup_column,
            lookup_operator,
            lookup_value,
            lookup_value_is_text,
        ) = schema_wide_lookup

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
        return _finalize_column_role_contract(intent)

    # ------------------------------------------------------------------
    # Generic entity/topic requirements.
    # ------------------------------------------------------------------
    if project_topic:
        intent.required_tables.add("projects")

    if _has(q, r"\bvendors?\b|\bsuppliers?\b") or po_vendor_context:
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
    if _has(q, r"\bcontractors?\b") and not po_vendor_context:
        intent.required_tables.add("contractors")

    if po_context:
        intent.required_tables.add("purchase_orders")

    if _has(q, r"\bpurchase\s+order\s+items?\b|\bpo\s+items?\b"):
        intent.required_tables.add("purchase_order_items")

    if _has(q, r"\bmilestones?\b"):
        intent.required_tables.add("project_milestones")

    project_date_scope = _detect_project_date_scope(question)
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

    if _has(
        q,
        r"\b(construction\s+activities|construction\s+activity|activities|activity)\b",
    ):
        intent.required_tables.add("construction_activities")

    if expense_topic:
        intent.required_tables.add("project_expenses")
        if project_topic:
            intent.required_tables.add("projects")

    # Natural compound relationship-detail outputs.  These supplement, rather
    # than replace, the conservative direct-projection parser above.
    relational_detail_outputs = detect_relational_detail_outputs(question)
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

    # ------------------------------------------------------------------
    # Strict full-row wildcard / "all details" / "all values" contract.
    # ------------------------------------------------------------------
    if full_row_requested:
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

    # ------------------------------------------------------------------
    # Basic output identities.
    # ------------------------------------------------------------------
    # Explicit answer fields take precedence over generic entity identity
    # defaults.  For example, "give planned and actual dates for project X"
    # names a project as a FILTER TARGET; it does not automatically ask to
    # return project_name.  Conversely, "show active projects" has no narrower
    # projection, so project_name remains the natural default identity.
    direct_projection_columns = set(detect_direct_projection_columns(question))

    if _has(q, r"\bproject\s+names?\b"):
        intent.required_output_columns.add("project_name")
    elif (
        project_topic
        and _has(q, r"\b(which|show|list|display|give|what|find)\b")
        and (
            not direct_projection_columns or "project_name" in direct_projection_columns
        )
    ):
        intent.required_output_columns.add("project_name")

    explicit_vendor_id_output = "vendor_id" in direct_projection_columns
    explicit_vendor_name_output = "vendor_name" in direct_projection_columns

    # Keep vendor identity outputs faithful to the user's requested projection.
    # "vendor ids" means vendor_id, not vendor_name.  Preserve the historical
    # shorthand behavior for generic requests such as "show vendors" /
    # "which vendors", where vendor_name is the natural display identity.
    if explicit_vendor_id_output:
        intent.required_output_columns.add("vendor_id")

    if explicit_vendor_name_output:
        intent.required_output_columns.add("vendor_name")
    elif (
        not explicit_vendor_id_output
        and _has(q, r"\bvendors?\b|\bsuppliers?\b")
        and _has(q, r"\b(which|show|list|display|give|what|find|names?)\b")
    ):
        intent.required_output_columns.add("vendor_name")

    if _has(q, r"\bperformance\s+rating\b"):
        intent.required_output_columns.add("performance_rating")

    explicit_material_id_without_name = bool(
        _has(q, r"\bmaterial[_\s]+ids?\b") and not _has(q, r"\bmaterial\s+names?\b")
    )

    if (
        _has(q, r"\bmaterials?\b")
        and _has(q, r"\b(associated|show|list|what|which)\b")
        and not explicit_material_id_without_name
    ):
        intent.required_output_columns.add("material_name")

    po_row_output_requested = bool(
        po_context
        and not _has(q, r"\bpurchase\s+order\s+items?\b|\bpo\s+items?\b")
        and (
            _has(q, r"\b(show|list|display|give)\b[\s\S]*\bpurchase\s+orders?\b")
            or _has(q, r"\bwhat\s+purchase\s+orders?\b")
            or _has(
                q,
                r"\bpurchase\s+orders?\b[\s\S]*\b(associated|details?|along\s+with)\b",
            )
        )
    )
    if po_row_output_requested:
        intent.required_output_columns.add("po_number")

    # ------------------------------------------------------------------
    # Generic entity-by-aggregate ranking.
    # ------------------------------------------------------------------
    if aggregate_ranking is not None:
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
        if source_table == "purchase_order_items" and po_context:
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

    # ------------------------------------------------------------------
    # Active project mapping.
    # ------------------------------------------------------------------
    active_project_phrase = _has(
        q, r"\bactive\s+projects?\b|\bcurrently\s+active\s+projects?\b"
    )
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

    # ------------------------------------------------------------------
    # Behind schedule mapping.
    # ------------------------------------------------------------------
    if project_topic and _has(
        q, r"\b(behind\s+schedule|delayed\s+projects?|projects?\s+delayed)\b"
    ):
        intent.required_tables.update({"projects", "construction_activities"})
        intent.required_output_columns.add("project_name")
        intent.required_filters.append(
            FilterRequirement("activity_status", "=", "Delayed")
        )
        intent.allowed_tables = {"projects", "construction_activities"}
        intent.require_distinct_projects = True

    # ------------------------------------------------------------------
    # PO + vendor + project detail requests.
    # ------------------------------------------------------------------
    if (
        po_context
        and project_topic
        and po_vendor_context
        and not material_delivery_balance
        and not intent.require_aggregate_ranking
    ):
        intent.required_tables.update({"purchase_orders", "vendors", "projects"})
        intent.required_output_columns.update(
            {"po_number", "vendor_name", "project_name"}
        )
        intent.allowed_tables = {"purchase_orders", "vendors", "projects"}
        intent.po_context_vendor_alias = True
        intent.forbid_unrequested_entity_name_filters = not _has(
            q,
            r"\b(for|from|by|named|called)\s+[a-z]",
        )

    # ------------------------------------------------------------------
    # Explicit PO placement/order/issue year.
    # ------------------------------------------------------------------
    if po_order_year is not None:
        intent.required_tables.add("purchase_orders")
        intent.required_temporal_column = "purchase_orders.order_date"
        intent.required_temporal_year = po_order_year
        intent.forbid_other_temporal_columns = True
        intent.notes.append(
            "A calendar-year PO placement request must filter order_date for "
            f"{po_order_year}; retrieved full dates are examples/data values, "
            "not extra filters."
        )

    # ------------------------------------------------------------------
    # Current procurement-related delivery problems.
    # ------------------------------------------------------------------
    if current_delivery_problem:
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

    # ------------------------------------------------------------------
    # Material delivery balance: one row per PO item that is not yet fully
    # delivered, including items with no delivery event at all.
    # ------------------------------------------------------------------
    if material_delivery_balance:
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
            q,
            r"\bdelivery\s+status\b|\bstatus\s+of\s+(?:the\s+)?delivery\b",
        ):
            intent.required_output_columns.add("delivery_status")
        intent.require_material_delivery_balance = True
        intent.require_delivery_quantity_aggregation = True
        intent.po_context_vendor_alias = True
        intent.notes.append(
            "Use LEFT JOIN semantics for material_deliveries so purchase-order items with zero delivery rows are still reported as outstanding."
        )

    # ------------------------------------------------------------------
    # Compound vendor query: lowest rating among vendors supplying active
    # projects, then associated POs/materials.
    # ------------------------------------------------------------------
    lowest_vendor_active_materials = bool(
        _has(q, r"\bvendors?\b")
        and _has(q, r"\b(lowest|least|smallest|worst)\b")
        and _has(q, r"\bperformance\s+rating\b")
        and active_project_phrase
        and po_context
        and _has(q, r"\bmaterials?\b")
    )

    if lowest_vendor_active_materials:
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

    # ------------------------------------------------------------------
    # Expense aggregation semantics.
    # ------------------------------------------------------------------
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

    if (
        (
            per_project_total
            or total_expense_requested
            or ranked_highest_expense
            or ranked_lowest_expense
            or percentage_threshold is not None
            or budget_percentage_phrase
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

    if ranked_highest_expense:
        intent.required_output_columns.update({"project_name", "total_expenses"})
        intent.order_by = "total_expenses"
        intent.order_direction = "DESC"
        intent.limit = 1

    elif ranked_lowest_expense:
        intent.required_output_columns.update({"project_name", "total_expenses"})
        intent.order_by = "total_expenses"
        intent.order_direction = "ASC"
        intent.limit = 1

    if percentage_threshold is not None and project_topic and expense_topic:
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

    top_category_match = re.search(
        r"\b(?:top\s+)?(\d+)\s+(?:largest|highest|top)?\s*expense\s+categor(?:y|ies)\b",
        q,
    )
    if _has(q, r"\bexpense\s+categor(?:y|ies)\b") and highest_budget_percentage:
        top_n = int(top_category_match.group(1)) if top_category_match else 3
        intent.require_top_expense_categories = top_n
        intent.required_output_columns.update({"expense_category", "category_expense"})
        intent.allowed_tables = {"projects", "project_expenses"}
        intent.notes.append(
            "The final result can contain up to N category rows for the selected top project; do not globally LIMIT the entire answer to 1 row."
        )

    # ------------------------------------------------------------------
    # PO total vs recorded project expense total.  This is a sibling-table
    # aggregate and must be preaggregated separately.
    # ------------------------------------------------------------------
    po_expense_difference = bool(
        project_topic
        and po_context
        and expense_topic
        and _has(q, r"\b(compare|comparison|difference|gap|variance)\b")
        and _has(q, r"\b(largest|highest|greatest|biggest)\b")
    )

    if po_expense_difference:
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

    # ------------------------------------------------------------------
    # Direct construction-activity completion ranking.
    # ------------------------------------------------------------------
    # This is a raw-column ranking, not a derived percentage calculation.
    # Example: "least-completed activity" -> completion_percentage ASC LIMIT 1.
    if intent.order_by is None:
        completion_order = _detect_completion_percentage_order(q)
        if completion_order is not None:
            column, direction = completion_order
            intent.required_tables.add("construction_activities")
            intent.required_output_columns.add("completion_percentage")
            intent.order_by = column
            intent.order_direction = direction
            intent.limit = 1

    # ------------------------------------------------------------------
    # Explicit alphabetical name sorting.
    # ------------------------------------------------------------------
    # Apply this only when a more specific semantic contract has not already
    # chosen an ordering target (for example aggregate ranking or budget rank).
    if intent.order_by is None:
        alphabetical_order = _detect_alphabetical_name_order(q)
        if alphabetical_order is not None:
            column, direction = alphabetical_order
            intent.order_by = column
            intent.order_direction = direction
            intent.required_output_columns.add(column)

    # ------------------------------------------------------------------
    # Direct approved-budget sorting.
    # ------------------------------------------------------------------
    if not (
        ranked_highest_expense
        or ranked_lowest_expense
        or highest_budget_percentage
        or sort_all_by_percentage
        or po_expense_difference
    ):
        simple_budget_order = _detect_simple_budget_order(q)
        if simple_budget_order is not None:
            column, direction = simple_budget_order
            intent.required_tables.add("projects")
            intent.required_output_columns.update({"project_name", "approved_budget"})
            intent.allowed_tables = {"projects"}
            intent.order_by = column
            intent.order_direction = direction

    # Explicit construction-activity completion predicates are filters, not
    # automatic display fields.  Preserve them deterministically so A5/A6 and
    # hard validation do not depend on the LLM noticing the numeric condition.
    completion_filter = _detect_completion_percentage_filter(q)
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

    # Preserve explicit display fields recognized from the answer-field scope.
    direct_output_order = detect_direct_projection_columns(question)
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

    # ``location`` can be a filter-only field (for example, ``for location
    # Kochi, Kerala``).  Even when it is intentionally excluded from the final
    # SELECT projection, the projects relation is still required to apply that
    # filter through the live project_id relationship.
    if _has(q, r"\blocation\b"):
        intent.required_tables.add("projects")

    # Numeric filter fields are separate from display fields. This catches
    # typo-tolerant predicates such as "orded quantit is 20" while keeping
    # ordered_quantity in WHERE rather than SELECT.
    for filter_column, operator, value in _detect_numeric_schema_filters(question):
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

    # Explicit text filters are parsed separately from answer fields.  This is
    # typo-tolerant at the schema-label level (for example ``catogry`` ->
    # ``category``) while the literal itself remains subject to normal Value
    # Retrieval grounding.
    for filter_column, operator, value in _detect_text_schema_filters(question):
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
            q,
            direct_output_order,
        )
        if owner_table is None:
            owner_table = _DIRECT_COLUMN_OWNER_TABLES.get(filter_column)
        if owner_table is not None:
            intent.required_tables.add(owner_table)

    # construction_activities and project_expenses are sibling children of
    # projects in the live EPC schema.  When a question combines an activity
    # answer with an expense predicate, require the real parent bridge instead
    # of allowing a synthetic sibling-to-sibling join on project_id.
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

    # Exact projection is intentionally disabled for report/aggregate/mixed-scope
    # contracts that need derived or scope-discriminator outputs. For ordinary
    # selective retrieval, the user's explicit display list is authoritative.
    exact_projection_blocked = bool(
        full_row_requested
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

    # Required tables always take precedence over earlier narrow shortcuts.
    if intent.allowed_tables is not None:
        intent.allowed_tables.update(intent.required_tables)

    return _finalize_column_role_contract(intent)
