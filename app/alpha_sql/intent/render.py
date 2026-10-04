"""Prompt renderer for ``QuestionIntent`` (``QuestionIntent.to_prompt``).

Split out of ``intent/model.py`` (refactoring step 4.10). Each prompt section is
one small function that returns the bullet lines it contributes (usually zero
or one). ``render_intent_prompt`` runs the sections in the original order and
joins them. The rendered text is sent to the LLM and snapshotted by the golden
suite, so every literal here is frozen byte for byte.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from app.alpha_sql.intent.model import QuestionIntent


# --- table / projection sections ---------------------------------------------


def _required_tables(intent: QuestionIntent) -> list[str]:
    """Name the tables the SQL must touch."""
    if not intent.required_tables:
        return []
    return ["Required tables: " + ", ".join(sorted(intent.required_tables)) + "."]


def _allowed_tables(intent: QuestionIntent) -> list[str]:
    """Restrict a high-confidence question to its whitelist of tables."""
    if intent.allowed_tables is None:
        return []
    return [
        "Allowed tables for this high-confidence question: "
        + ", ".join(sorted(intent.allowed_tables))
        + ". Do not add unrelated tables."
    ]


def _required_output_columns(intent: QuestionIntent) -> list[str]:
    """List the answer semantics the projection must cover."""
    if not intent.required_output_columns:
        return []
    return [
        "Required output semantics: "
        + ", ".join(sorted(intent.required_output_columns))
        + "."
    ]


def _column_roles(intent: QuestionIntent) -> list[str]:
    """Spell out which columns are output vs. internal (filter/order/group)."""
    if not intent.column_roles:
        return []
    role_parts: list[str] = []
    role_order = ("OUTPUT", "FILTER", "ORDER", "GROUP", "NEGATED_OUTPUT")
    for column in sorted(intent.column_roles):
        roles = intent.column_roles[column]
        ordered_roles = [role for role in role_order if role in roles]
        ordered_roles.extend(sorted(roles.difference(ordered_roles)))
        role_parts.append(f"{column}=[{', '.join(ordered_roles)}]")
    return [
        "COLUMN ROLE CONTRACT: " + "; ".join(role_parts) + ". "
        "Only columns carrying OUTPUT may appear in the final answer projection. "
        "FILTER/ORDER/GROUP columns remain internal unless they also carry OUTPUT. "
        "NEGATED_OUTPUT explicitly forbids a column from the final projection."
    ]


def _negated_output_columns(intent: QuestionIntent) -> list[str]:
    """Forbid explicitly excluded columns from the answer projection."""
    if not intent.negated_output_columns:
        return []
    return [
        "Explicitly excluded answer columns: "
        + ", ".join(sorted(intent.negated_output_columns))
        + ". They may still be used internally for filtering/joining/ordering when required."
    ]


def _exact_direct_projection(intent: QuestionIntent) -> list[str]:
    """Pin the final SELECT to exactly the fields the user named."""
    if not intent.require_exact_direct_projection:
        return []
    ordered_outputs = intent.exact_direct_output_columns or sorted(
        intent.required_output_columns
    )
    return [
        "EXACT SELECTIVE PROJECTION: the user explicitly requested only "
        + ", ".join(ordered_outputs)
        + ". The FINAL SELECT must return exactly these answer fields "
        "(aliases/qualification are allowed). Columns used only for WHERE, "
        "JOIN, EXISTS, grouping, or relationship traversal must remain "
        "internal. Do NOT automatically add an identifier/name such as "
        "po_number, project_name, vendor_name, material_name, or an ID "
        "unless the user explicitly requested it."
    ]


# --- relational-scope sections ------------------------------------------------


def _scoped_relationship_integrity(intent: QuestionIntent) -> list[str]:
    """Stop sibling-branch data being presented as owned by the filtered entity."""
    if not intent.require_scoped_relationship_integrity:
        return []
    return [
        "RELATIONSHIP-SCOPE INTEGRITY: when wording such as its/their, "
        "used by/for, belongs to, linked to, or associated with asks for "
        "data tied to a specifically filtered entity, verify that the LIVE "
        "foreign-key path actually preserves that entity scope. A legal "
        "join is not automatically an entity-specific relationship. If the "
        "only supported path first climbs to a parent/shared ancestor and "
        "then fans out into a sibling branch, that branch is broader-scope "
        "data. It may still be returned when useful, but it MUST be labeled "
        "with the supported parent scope and MUST NOT be attached to the "
        "entity row as though ownership were proven. When entity/peer rows "
        "and broader-scope rows are both requested, keep them in separate "
        "scope-tagged result branches (for example UNION ALL with a "
        "result_scope column)."
    ]


def _peer_comparison(intent: QuestionIntent) -> list[str]:
    """Require peers, not just the target, when a comparison was asked for."""
    if not intent.require_peer_comparison:
        return []
    return [
        "PEER-COMPARISON COVERAGE: the user explicitly asked to compare "
        "the target with the rest/other peers. Do not return only the "
        "filtered target. Derive the peer set from the target's relational "
        "context and return enough peer identity + metric evidence for the "
        "comparison."
    ]


def _scoped_anchor_full_details(intent: QuestionIntent) -> list[str]:
    """Return all anchor columns without smearing them onto peer rows."""
    if not intent.require_scoped_anchor_full_details:
        return []
    return [
        "SCOPED FULL-DETAILS REQUEST: return every live schema column of "
        "the specifically filtered/anchored TARGET entity. Do NOT duplicate "
        "all target details onto every peer row merely because a comparison "
        "was requested. When peer comparison is also active, use separate "
        "scope-tagged branches: one target-details branch containing every "
        "anchor column, and one compact peer-comparison branch containing "
        "only peer identity + fields actually needed for the comparison "
        "(for example progress/status). For mixed-scope UNION/UNION ALL "
        "answers, keep one aligned result schema and use NULL placeholders "
        "for target-only columns in peer/broader-scope branches. This is NOT "
        "the legacy global wildcard contract, and later example relations "
        "such as materials/POs are not additional full-row targets."
    ]


def _schema_wide_column_lookup(intent: QuestionIntent) -> list[str]:
    """Describe the every-owner-table lookup for one column/value filter."""
    if not intent.require_schema_wide_column_lookup:
        return []
    value_sql = intent.schema_wide_lookup_value or "<unknown>"
    if intent.schema_wide_lookup_value_is_text:
        escaped = value_sql.replace("'", "''")
        value_sql = f"'{escaped}'"

    return [
        "SCHEMA-WIDE COLUMN LOOKUP: the user requested ALL VALUES from "
        "EVERY live database table that contains column "
        f"{intent.schema_wide_lookup_column}. Discover the owner tables "
        "from the live schema instead of choosing only one table. "
        "Filter every owner table independently with "
        f"{intent.schema_wide_lookup_column} "
        f"{intent.schema_wide_lookup_operator or '='} {value_sql}. "
        "Do NOT join unrelated owner tables together because that can "
        "multiply rows. The backend will normalize this request into one "
        "read-only UNION ALL result containing source_table and row_json, "
        "with every row_json built from every live column of its source "
        "table."
    ]


def _project_expense_vendor_bundle(intent: QuestionIntent) -> list[str]:
    """Give the FK path for the project/expense/vendor full-row bundle."""
    if not intent.require_project_expense_vendor_bundle:
        return []
    return [
        "RELATIONAL PROJECT/EXPENSE/VENDOR FULL-ROW CONTRACT: the user "
        "combined project_id, an expense amount, and vendor_id in one "
        "all-values request. Required relationship path: "
        "project_expenses.project_id = projects.project_id; "
        "purchase_orders.project_id = projects.project_id; "
        "purchase_orders.vendor_id = vendors.vendor_id. "
        "project_expenses and purchase_orders are sibling children of "
        "projects; do NOT join them directly. Every JOIN ... ON clause "
        "must involve the table introduced by that JOIN and another "
        "table through a schema-declared foreign key. Never use a "
        "self-comparison such as vendors.vendor_id = vendors.vendor_id. "
        "Return qualified wildcards for projects, project_expenses, "
        "purchase_orders, and vendors."
    ]


def _project_expense_vendor_projection(intent: QuestionIntent) -> list[str]:
    """Keep bundle filter fields out of a selective projection."""
    if not intent.require_project_expense_vendor_projection:
        return []
    ordered_outputs = intent.requested_output_order or sorted(
        intent.required_output_columns
    )
    return [
        "SELECTIVE PROJECT/EXPENSE/VENDOR FILTER CONTRACT: project_id, "
        "expense amount and vendor_id are FILTER CONDITIONS, not automatic "
        "display fields. Return ONLY the explicitly requested output columns: "
        + ", ".join(ordered_outputs)
        + ". Use project_expenses for expense fields, projects for project "
        "fields such as location, and purchase_orders.vendor_id for the vendor "
        "existence filter. Do NOT require vendor_name merely because vendor_id "
        "appears in the WHERE condition, and do NOT require amount merely "
        "because it is used as a filter. Prefer EXISTS over purchase_orders "
        "for the vendor condition so multiple matching purchase orders cannot "
        "duplicate the expense row."
    ]


# --- full-row wildcard section -------------------------------------------------


def _full_row_wildcard(intent: QuestionIntent) -> list[str]:
    """Demand wildcard projection for multi-, single- or unresolved-table full rows."""
    if intent.require_full_row_wildcard:
        full_row_tables = set(intent.required_full_row_tables)
        if intent.required_full_row_table is not None:
            full_row_tables.add(intent.required_full_row_table)

        if len(full_row_tables) > 1:
            return [_multi_table_wildcard_line(sorted(full_row_tables))]
        if len(full_row_tables) == 1:
            return [_single_table_wildcard_line(next(iter(full_row_tables)))]
        return [
            "STRICT FULL-ROW WILDCARD: the user requested all details / "
            "all values / all information. Resolve the target table from "
            "the grounded database value/filter and schema ownership, then "
            "use SELECT * for that single target table (or target_table.* / "
            "target_alias.* only if a join is genuinely required). DO NOT "
            "fall back to a partial projection or manually enumerate columns."
        ]
    if intent.required_full_row_table is not None:
        return [
            "Full-row wildcard output is mandatory for table "
            f"{intent.required_full_row_table}. Use SELECT * / target_table.* / "
            "target_alias.*; do not enumerate the columns manually."
        ]
    return []


def _multi_table_wildcard_line(ordered_tables: list[str]) -> str:
    """Require a qualified wildcard for every one of several named tables."""
    wildcard_list = ", ".join(f"{table}.*" for table in ordered_tables)
    return (
        "STRICT MULTI-TABLE FULL-ROW WILDCARD: the user requested "
        "all values / all details from multiple explicitly named "
        "tables: "
        + ", ".join(ordered_tables)
        + ". The FINAL SELECT MUST return a qualified wildcard for "
        "EVERY requested table, for example SELECT "
        + wildcard_list
        + ". Aliases are allowed (for example ca.*, c.*). A single "
        "table wildcard, SELECT *, a partial projection, or manually "
        "enumerating columns is not sufficient."
    )


def _single_table_wildcard_line(table_name: str) -> str:
    """Require SELECT * (or table.*) for the one requested table."""
    return (
        "STRICT FULL-ROW WILDCARD: the user requested all details / "
        "all values / all information for table "
        f"{table_name}. The FINAL SELECT MUST use "
        "SELECT * when this is the only returned base table, or "
        f"SELECT {table_name}.* / the target alias.* "
        "when a join is genuinely required. DO NOT manually enumerate "
        "all columns, even if the list appears complete."
    )


# --- filter / project-spending sections ----------------------------------------


def _required_filters(intent: QuestionIntent) -> list[str]:
    """List the grounded WHERE predicates as SQL hints."""
    if not intent.required_filters:
        return []
    return [
        "Required grounded filters: "
        + "; ".join(item.to_sql_hint() for item in intent.required_filters)
        + "."
    ]


def _project_spending(intent: QuestionIntent) -> list[str]:
    """Explain project-spending aggregation (sum, group, left join, zero-fill)."""
    lines: list[str] = []
    if intent.require_sum_expenses:
        lines.append(
            "Project spending means SUM(project_expenses.amount), not a single expense row."
        )

    if intent.require_group_by_project:
        lines.append("Aggregate project spending separately by project.")

    if intent.require_left_join_project_expenses:
        lines.append(
            "Preserve every project when the wording is each/every project; use a LEFT JOIN or an equivalent preaggregated/correlated formulation."
        )

    if intent.require_zero_for_missing_expenses:
        lines.append(
            "Projects with no recorded expense rows must be represented as 0, not omitted."
        )
    return lines


def _order_by(intent: QuestionIntent) -> list[str]:
    """State the ranking/sorting target, expanding derived metric names."""
    if not intent.order_by:
        return []
    direction = (intent.order_direction or "ASC").upper()
    target = intent.order_by
    if target == "total_expenses":
        target = "aggregated total expenses"
    elif target == "percentage_spent":
        target = "SUM(project_expenses.amount) / approved_budget * 100"
    return [f"Required ranking/sorting target: {target} {direction}."]


def _limit(intent: QuestionIntent) -> list[str]:
    """State the required top-N size."""
    if intent.limit is None:
        return []
    return [f"Required final/top selection size: {intent.limit}."]


# --- budget sections ------------------------------------------------------------


def _budget_ratio_threshold(intent: QuestionIntent) -> list[str]:
    """Require a post-aggregation budget-utilisation comparison."""
    if intent.budget_ratio_threshold is None:
        return []
    percentage = intent.budget_ratio_threshold * 100.0
    operator = intent.budget_ratio_operator or ">"
    return [
        "Budget-utilisation condition must compare the aggregated project total "
        f"with approved_budget using {operator} {percentage:g}%. Use HAVING or an "
        "equivalent post-aggregation filter, never a row-level expense comparison."
    ]


def _budget_percentage(intent: QuestionIntent) -> list[str]:
    """Fix the percentage direction and, if asked, rank by percentage."""
    lines: list[str] = []
    if (
        intent.require_budget_percentage_output
        or intent.require_correct_budget_percentage_direction
    ):
        lines.append(
            "Budget percentage direction is mandatory: percentage_spent = total_expenses * 100.0 / approved_budget. Never calculate approved_budget / total_expenses."
        )

    if intent.rank_by_budget_percentage:
        lines.append(
            "Rank projects by percentage_spent, not by absolute total_expenses."
        )
    return lines


def _distinct_and_name_filters(intent: QuestionIntent) -> list[str]:
    """Deduplicate projects and forbid invented entity-name filters."""
    lines: list[str] = []
    if intent.require_distinct_projects:
        lines.append("Return each matching project once.")

    if intent.forbid_unrequested_entity_name_filters:
        lines.append("Do not invent project/vendor/material/activity name filters.")
    return lines


# --- procurement / compound-ranking sections -----------------------------------


def _top_expense_categories(intent: QuestionIntent) -> list[str]:
    """Rank expense categories within the selected project."""
    if intent.require_top_expense_categories is None:
        return []
    return [
        f"After selecting the target project, aggregate by expense_category, order category totals DESC, and return up to {intent.require_top_expense_categories} categories."
    ]


def _po_expense_comparison(intent: QuestionIntent) -> list[str]:
    """Pre-aggregate PO and expense children separately; compare by ABS difference."""
    lines: list[str] = []
    if intent.require_separate_po_expense_preaggregation:
        lines.append(
            "purchase_orders and project_expenses are independent one-to-many children of projects. Aggregate each child separately before comparing totals; never raw-join both and then SUM."
        )

    if intent.require_absolute_difference:
        lines.append(
            "Largest difference means ABS(total_purchase_order_amount - total_expenses), ordered DESC."
        )
    return lines


def _vendor_context(intent: QuestionIntent) -> list[str]:
    """Stage lowest-vendor ranking and map contractor to vendor in PO context."""
    lines: list[str] = []
    if intent.require_lowest_vendor_active_project_stage:
        lines.append(
            "First find vendors supplying Active projects, then rank eligible vendors by performance_rating ASC and select one vendor before fetching that vendor's purchase orders/items/materials."
        )

    if intent.po_context_vendor_alias:
        lines.append(
            "In purchase-order context, contractor/vendor means the linked vendor. purchase_orders has vendor_id, not contractor_id; do not join contractors unless construction activities are explicitly requested."
        )
    return lines


def _remaining_budget(intent: QuestionIntent) -> list[str]:
    """Define remaining_budget as a COALESCE'd derived value."""
    if not intent.require_remaining_budget:
        return []
    return [
        "remaining_budget is a derived value: approved_budget - total_expenses. "
        "Use a COALESCE'd per-project expense total so projects with no expense rows "
        "calculate correctly. Do not add any percentage output unless the original "
        "question explicitly asks for one."
    ]


def _aggregate_ranking(intent: QuestionIntent) -> list[str]:
    """Rank an entity by an aggregate metric at the entity grain."""
    if not intent.require_aggregate_ranking:
        return []
    function_name = (intent.aggregate_rank_function or "aggregate").upper()
    metric = intent.aggregate_rank_column or "the requested metric"
    entity = intent.aggregate_rank_entity or "entity"
    direction = (intent.aggregate_rank_direction or "DESC").upper()
    source_table = intent.aggregate_rank_source_table or "the metric table"
    if metric == "*":
        metric_text = f"rows from {source_table}"
        ownership_text = f"Count rows from {source_table}."
    else:
        metric_text = f"{source_table}.{metric}"
        ownership_text = (
            f"The aggregate metric column {metric} belongs to {source_table}; "
            "do not qualify it with a different joined table."
        )
    return [
        f"Rank {entity} results by {function_name}({metric_text}) {direction}: "
        + ownership_text
        + " Aggregate at the entity grain, GROUP BY the entity, ORDER BY the aggregate "
        "metric (or its alias), and return the top row with LIMIT 1. Do not rank a raw "
        "row value or use MAX/MIN of an identifier as a substitute for the aggregate."
    ]


# --- delivery sections ------------------------------------------------------------


def _material_delivery_balance(intent: QuestionIntent) -> list[str]:
    """Decide 'not fully delivered' from quantities, not status text."""
    if not intent.require_material_delivery_balance:
        return []
    return [
        "Not fully delivered must be decided from quantities: aggregate delivered_quantity by purchase_order_items.po_item_id, preserve items with no delivery rows, and keep rows where delivered total < ordered_quantity."
    ]


def _current_delivery_problem(intent: QuestionIntent) -> list[str]:
    """Define a current delivery problem as an unresolved quantity shortage."""
    if not intent.require_current_delivery_problem:
        return []
    return [
        "A CURRENT procurement delivery problem means an unresolved PO-item quantity shortage. "
        "Aggregate material_deliveries.delivered_quantity by po_item_id, COALESCE missing delivery totals to 0, and require delivered total < purchase_order_items.ordered_quantity. "
        "Do not classify an item as a current problem merely because delivery_status IS NOT NULL, delivery_status <> 'Delivered', or because a fully delivered item was historically late."
    ]


def _delivery_quantity_aggregation(intent: QuestionIntent) -> list[str]:
    """Aggregate delivered quantity per PO item (wording depends on balance mode)."""
    if not intent.require_delivery_quantity_aggregation:
        return []
    if intent.require_material_delivery_balance:
        return [
            "delivered_quantity must be SUM(material_deliveries.delivered_quantity) per po_item_id (COALESCE to 0); remaining_quantity = ordered_quantity - delivered_quantity. Do not raw-join multiple delivery rows and return one row per delivery event."
        ]
    return [
        "delivered_quantity must be SUM(material_deliveries.delivered_quantity) per po_item_id and COALESCE missing totals to 0. Do not raw-join multiple delivery rows and do not expose remaining_quantity unless the user asked for it."
    ]


# --- listing / temporal sections ----------------------------------------------------


def _database_table_listing(intent: QuestionIntent) -> list[str]:
    """Route table-listing questions to sqlite_master, not business tables."""
    if not intent.require_database_table_listing:
        return []
    return [
        "This is a SQLite database-metadata request, not an EPC row-data request. "
        "Return only user-created table names from sqlite_master (or sqlite_schema): "
        "SELECT name, restrict type = 'table', and exclude SQLite internal objects "
        "whose names start with sqlite_. Do not answer by selecting rows from an EPC business table."
    ]


def _project_expense_rows(intent: QuestionIntent) -> list[str]:
    """Return raw project_expenses rows rather than a project-level summary."""
    if not intent.require_project_expense_rows:
        return []
    return [
        "This is a direct row-listing request for project_expenses. "
        "Return the expense records themselves (expense_id, project_id, expense_category, amount, "
        "or project_expenses.*). Do not replace the expense rows with project names, totals, or "
        "construction-activity rows."
    ]


def _forbid_unrequested_filters(intent: QuestionIntent) -> list[str]:
    """Stop a topic phrase being turned into an invented WHERE filter."""
    if not intent.forbid_unrequested_filters:
        return []
    return [
        "No row filter was requested. Do not add WHERE or HAVING conditions and do not reinterpret "
        "the topic phrase as a categorical database value."
    ]


def _temporal_filter(intent: QuestionIntent) -> list[str]:
    """Require a calendar-year predicate and forbid other date columns."""
    lines: list[str] = []
    if (
        intent.required_temporal_column is not None
        and intent.required_temporal_year is not None
    ):
        lines.append(
            "Temporal filter is mandatory: use "
            f"{intent.required_temporal_column} for calendar year "
            f"{intent.required_temporal_year}. "
            "Use a year predicate such as LIKE 'YYYY-%', "
            "STRFTIME('%Y', column) = 'YYYY', or an equivalent "
            "year-boundary range. Do not substitute an arbitrary exact "
            "date retrieved from the database."
        )

    if intent.forbid_other_temporal_columns:
        lines.append(
            "Do not add filters on other date columns such as "
            "expected_delivery_date when the question refers to the "
            "purchase-order placement/order/issue date."
        )
    return lines


def _notes(intent: QuestionIntent) -> list[str]:
    """Append free-form detector notes verbatim, last."""
    return list(intent.notes)


# ORDER IS LOAD-BEARING: the prompt text is a frozen contract (golden snapshots),
# so sections must render in exactly this order.
_SECTIONS: tuple[Callable[[QuestionIntent], list[str]], ...] = (
    _required_tables,
    _allowed_tables,
    _required_output_columns,
    _column_roles,
    _negated_output_columns,
    _exact_direct_projection,
    _scoped_relationship_integrity,
    _peer_comparison,
    _scoped_anchor_full_details,
    _schema_wide_column_lookup,
    _project_expense_vendor_bundle,
    _project_expense_vendor_projection,
    _full_row_wildcard,
    _required_filters,
    _project_spending,
    _order_by,
    _limit,
    _budget_ratio_threshold,
    _budget_percentage,
    _distinct_and_name_filters,
    _top_expense_categories,
    _po_expense_comparison,
    _vendor_context,
    _remaining_budget,
    _aggregate_ranking,
    _material_delivery_balance,
    _current_delivery_problem,
    _delivery_quantity_aggregation,
    _database_table_listing,
    _project_expense_rows,
    _forbid_unrequested_filters,
    _temporal_filter,
    _notes,
)


def render_intent_prompt(intent: QuestionIntent) -> str:
    """Render the intent contract as the bullet list fed to the LLM prompts."""
    lines: list[str] = []
    for section in _SECTIONS:
        lines.extend(section(intent))

    if not lines:
        return (
            "No extra deterministic contract. Follow only the original question, "
            "database schema, retrieved values, and Alpha-SQL reasoning."
        )

    return "\n".join(f"- {line}" for line in lines)
