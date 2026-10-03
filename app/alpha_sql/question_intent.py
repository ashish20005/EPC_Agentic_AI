from __future__ import annotations

print('[AlphaSQL patch] date-scope-disambiguation-v10 loaded')
print('[AlphaSQL patch] relational-scope-plan-v3 loaded')
print('[AlphaSQL patch] scoped-full-details-v2 loaded')
print('[AlphaSQL patch] typo-tolerant-intent-v1 loaded')
print('[AlphaSQL patch] selective-projection-v10 loaded')
print('[AlphaSQL patch] schema-token-transposition-v12 loaded')
print('[AlphaSQL patch] projection-filter-boundary-v15 loaded')
print('[AlphaSQL patch] contextual-column-owner-v17 loaded')
print('[AlphaSQL patch] typo-filter-shorthand-v17 loaded')
print('[AlphaSQL patch] text-filter-grounding-v18 loaded')
print('[AlphaSQL patch] terminal-role-artifact-v19 loaded')
print('[AlphaSQL patch] unit-price-projection-v20 loaded')
print('[AlphaSQL patch] schema-output-registry-v21 loaded')
print('[AlphaSQL patch] explicit-only-projection-v23 loaded')
print('[AlphaSQL patch] sibling-scope-bridge-v18 loaded')
print('[AlphaSQL patch] role-aware-intent-v26 loaded')
print('[AlphaSQL patch] predicate-aware-with-v27 loaded')

import re
from contextvars import ContextVar
_active_contract = ContextVar("active_semantic_contract", default=None)
from dataclasses import dataclass, field

from rapidfuzz.distance import Levenshtein
from app.alpha_sql.entity_contract import EntityFilter, extract_entity_filters, entity_contract_prompt


@dataclass(frozen=True)
class FilterRequirement:
    """One deterministic SQL filter required by the user question."""

    column: str
    operator: str
    value: str
    value_is_text: bool = True

    def to_sql_hint(self) -> str:
        if self.value_is_text:
            escaped = self.value.replace("'", "''")
            return f"{self.column} {self.operator} '{escaped}'"
        return f"{self.column} {self.operator} {self.value}"


@dataclass
class QuestionIntent:
    """
    High-confidence semantic contract extracted from the original question.

    The contract is intentionally deterministic.  It does not try to solve
    every English sentence.  It captures the recurring EPC semantics that the
    3B model has repeatedly confused: project totals, percentages, PO/vendor
    paths, compound ranking, top-N categories, and sibling-table aggregates.
    """

    question: str
    entity_filters: tuple[EntityFilter, ...] = ()
    outputs: tuple = ()
    predicates: tuple = ()
    categorical_predicates: tuple = ()
    relationship_conditions: tuple = ()
    ordering: object | None = None
    grouping: tuple = ()
    aggregates: tuple = ()
    derived_outputs: tuple = ()
    negated_outputs: tuple = ()
    column_owners: dict[str, str] = field(default_factory=dict)
    required_endpoints: set[str] = field(default_factory=set)
    contract_errors: list[str] = field(default_factory=list)
    # (phrase, message) pairs the parser could not settle on its own: a lookup
    # value that is not an exact stored value, or an "in/inside X" label that
    # is not a table (X may be a value). Retrieval + literal binding decide
    # before MCTS; a message becomes a contract error only if X stays unbound.
    deferred_value_errors: list[tuple[str, str]] = field(default_factory=list)
    required_tables: set[str] = field(default_factory=set)
    allowed_tables: set[str] | None = None
    required_output_columns: set[str] = field(default_factory=set)

    # Exact selective projection contract. When the user explicitly names the
    # fields to display (A, B, C) and supplies other fields only as filters, the
    # final SELECT must contain only A, B, C. Filter/join columns may still be
    # used internally but must not leak into the answer projection.
    require_exact_direct_projection: bool = False
    exact_direct_output_columns: list[str] = field(default_factory=list)

    # V26 generic column-role contract. A schema column may be needed in the
    # SQL without being user-visible. These roles keep projection, filters,
    # ordering and explicit exclusions separate instead of inferring output
    # merely because a column name appears somewhere in the question.
    column_roles: dict[str, set[str]] = field(default_factory=dict)
    negated_output_columns: set[str] = field(default_factory=set)

    # Generic relational-scope semantics.  These flags do not encode any
    # particular EPC value or question.  They describe two recurring language
    # contracts that must later be checked against the LIVE foreign-key graph.
    require_scoped_relationship_integrity: bool = False
    require_peer_comparison: bool = False
    # A scoped full-details request (for example, 'all details related to X')
    # is different from the legacy global wildcard contract. In a mixed-scope
    # UNION answer we must enumerate the anchor entity's live columns so every
    # branch can align without pretending sibling-branch data belongs to X.
    require_scoped_anchor_full_details: bool = False

    # Strict full-row wildcard contract.  When the user asks for "all
    # details", "all values", "all information", etc., the final SQL
    # must use a wildcard projection rather than manually enumerating columns.
    # The target table may be known directly from the question or inferred
    # later from A3 grounded filters / SQL column ownership.
    require_full_row_wildcard: bool = False
    required_full_row_table: str | None = None
    # One or more tables whose complete rows must be returned with wildcard
    # projection.  A singleton request keeps required_full_row_table populated
    # for backward compatibility; multi-table requests use this set directly.
    required_full_row_tables: set[str] = field(default_factory=set)

    # Schema-wide row lookup contract. This is used for questions such as:
    # "show me all values of tables whose project_id is 1".
    # Unlike an explicitly named multi-table request, this means:
    # discover EVERY live database table that owns the requested column and
    # return each matching row independently, without creating a Cartesian join.
    require_schema_wide_column_lookup: bool = False
    schema_wide_lookup_column: str | None = None
    schema_wide_lookup_operator: str | None = None
    schema_wide_lookup_value: str | None = None
    schema_wide_lookup_value_is_text: bool = False

    # Relational full-row bundle contract. This covers conjunctions such as
    # "all values ... project_id = 2 ... expense amount = 8700000 ... vendor_id = 6".
    # The filters live on different relations, so a vendor-only answer is invalid
    # and the schema-declared bridge through purchase_orders is required.
    require_project_expense_vendor_bundle: bool = False
    # Selective projection sibling of the full-row bundle. This is used when
    # project_id + expense amount + vendor_id are FILTERS but the user asks to
    # return only explicit columns such as expense_category, expense_date and
    # location. Filter-only fields must never be promoted into SELECT output.
    require_project_expense_vendor_projection: bool = False
    bundle_project_id: str | None = None
    bundle_expense_amount: str | None = None
    bundle_vendor_id: str | None = None
    requested_output_order: list[str] = field(default_factory=list)

    required_filters: list[FilterRequirement] = field(default_factory=list)

    require_sum_expenses: bool = False
    require_group_by_project: bool = False
    require_left_join_project_expenses: bool = False
    require_zero_for_missing_expenses: bool = False

    order_by: str | None = None
    order_direction: str | None = None
    limit: int | None = None

    budget_ratio_operator: str | None = None
    budget_ratio_threshold: float | None = None
    require_budget_percentage_output: bool = False
    require_correct_budget_percentage_direction: bool = False
    rank_by_budget_percentage: bool = False

    require_distinct_projects: bool = False
    forbid_unrequested_entity_name_filters: bool = False

    require_top_expense_categories: int | None = None
    require_separate_po_expense_preaggregation: bool = False
    require_absolute_difference: bool = False
    require_lowest_vendor_active_project_stage: bool = False
    po_context_vendor_alias: bool = False

    # Derived/project-budget report semantics.
    require_remaining_budget: bool = False

    # Generic entity-by-aggregate ranking semantics.  These fields describe
    # questions such as "which vendor has the highest total PO value?",
    # "which project has the most purchase orders?", or "which project has
    # the most delayed construction activities?" without hard-coding a full
    # SQL template for any one question.
    require_aggregate_ranking: bool = False
    aggregate_rank_entity: str | None = None
    aggregate_rank_function: str | None = None
    aggregate_rank_column: str | None = None
    aggregate_rank_source_table: str | None = None
    aggregate_rank_direction: str | None = None

    # Material-delivery balance semantics.  These flags force quantity-based
    # completeness instead of trusting a textual delivery_status alone.
    require_material_delivery_balance: bool = False
    require_delivery_quantity_aggregation: bool = False

    # Current procurement/delivery-problem semantics.  A CURRENT delivery
    # problem is unresolved at the PO-item level: aggregated delivered quantity
    # is still below ordered quantity.  Historical late-but-complete deliveries
    # must not be treated as current problems merely because their event status
    # is non-null or not literally equal to "Delivered".
    require_current_delivery_problem: bool = False

    # SQLite database-metadata semantics. This is intentionally separate from
    # required_tables because sqlite_master/sqlite_schema are system metadata
    # objects, not EPC business tables returned by schema_reader.py.
    require_database_table_listing: bool = False

    # Direct row-listing semantics. These distinguish a table/topic phrase such
    # as "project expenses" from the projects entity and from an expense-category
    # filter value.
    require_project_expense_rows: bool = False
    forbid_unrequested_filters: bool = False

    # Explicit calendar-year semantics.  Example:
    # "purchase orders placed in 2026" must use purchase_orders.order_date
    # and must not invent an exact retrieved date or expected_delivery_date.
    required_temporal_column: str | None = None
    required_temporal_year: int | None = None
    forbid_other_temporal_columns: bool = False

    notes: list[str] = field(default_factory=list)

    @property
    def has_contract(self) -> bool:
        return bool(
            self.entity_filters
            or self.required_tables
            or self.required_output_columns
            or self.require_exact_direct_projection
            or self.column_roles
            or self.negated_output_columns
            or self.require_scoped_relationship_integrity
            or self.require_peer_comparison
            or self.require_scoped_anchor_full_details
            or self.require_full_row_wildcard
            or self.required_full_row_table is not None
            or self.required_full_row_tables
            or self.require_schema_wide_column_lookup
            or self.require_project_expense_vendor_bundle
            or self.require_project_expense_vendor_projection
            or self.required_filters
            or self.require_sum_expenses
            or self.require_group_by_project
            or self.order_by
            or self.limit is not None
            or self.budget_ratio_threshold is not None
            or self.require_budget_percentage_output
            or self.require_top_expense_categories is not None
            or self.require_separate_po_expense_preaggregation
            or self.require_lowest_vendor_active_project_stage
            or self.require_remaining_budget
            or self.require_aggregate_ranking
            or self.require_material_delivery_balance
            or self.require_delivery_quantity_aggregation
            or self.require_current_delivery_problem
            or self.require_database_table_listing
            or self.require_project_expense_rows
            or self.forbid_unrequested_filters
            or self.required_temporal_column is not None
            or self.required_temporal_year is not None
            or self.forbid_other_temporal_columns
        )

    def to_prompt(self) -> str:
        lines: list[str] = []

        if self.entity_filters:
            lines.append(entity_contract_prompt(self.entity_filters))

        for predicate in self.categorical_predicates:
            lines.append(f"Required predicate: {predicate.column} {predicate.operator} {predicate.value!r}.")
        for output in self.derived_outputs:
            lines.append(f"Required derived output: {output.alias} = {output.expression}; grain: {', '.join(output.grain) or 'whole selected set'}. Preserve this as a separate visible output.")
        if self.required_tables:
            lines.append(
                "Required tables: "
                + ", ".join(sorted(self.required_tables))
                + "."
            )

        if self.allowed_tables is not None:
            lines.append(
                "Allowed tables for this high-confidence question: "
                + ", ".join(sorted(self.allowed_tables))
                + ". Do not add unrelated tables."
            )

        if self.required_output_columns:
            lines.append(
                "Required output semantics: "
                + ", ".join(sorted(self.required_output_columns))
                + "."
            )

        if self.column_roles:
            role_parts: list[str] = []
            role_order = ("OUTPUT", "FILTER", "ORDER", "GROUP", "NEGATED_OUTPUT")
            for column in sorted(self.column_roles):
                roles = self.column_roles[column]
                ordered_roles = [role for role in role_order if role in roles]
                ordered_roles.extend(sorted(roles.difference(ordered_roles)))
                role_parts.append(f"{column}=[{', '.join(ordered_roles)}]")
            lines.append(
                "COLUMN ROLE CONTRACT: " + "; ".join(role_parts) + ". "
                "Only columns carrying OUTPUT may appear in the final answer projection. "
                "FILTER/ORDER/GROUP columns remain internal unless they also carry OUTPUT. "
                "NEGATED_OUTPUT explicitly forbids a column from the final projection."
            )

        if self.negated_output_columns:
            lines.append(
                "Explicitly excluded answer columns: "
                + ", ".join(sorted(self.negated_output_columns))
                + ". They may still be used internally for filtering/joining/ordering when required."
            )

        if self.require_exact_direct_projection:
            ordered_outputs = (
                self.exact_direct_output_columns
                or sorted(self.required_output_columns)
            )
            lines.append(
                "EXACT SELECTIVE PROJECTION: the user explicitly requested only "
                + ", ".join(ordered_outputs)
                + ". The FINAL SELECT must return exactly these answer fields "
                "(aliases/qualification are allowed). Columns used only for WHERE, "
                "JOIN, EXISTS, grouping, or relationship traversal must remain "
                "internal. Do NOT automatically add an identifier/name such as "
                "po_number, project_name, vendor_name, material_name, or an ID "
                "unless the user explicitly requested it."
            )

        if self.require_scoped_relationship_integrity:
            lines.append(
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
            )

        if self.require_peer_comparison:
            lines.append(
                "PEER-COMPARISON COVERAGE: the user explicitly asked to compare "
                "the target with the rest/other peers. Do not return only the "
                "filtered target. Derive the peer set from the target's relational "
                "context and return enough peer identity + metric evidence for the "
                "comparison."
            )

        if self.require_scoped_anchor_full_details:
            lines.append(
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
            )

        if self.require_schema_wide_column_lookup:
            value_sql = self.schema_wide_lookup_value or "<unknown>"
            if self.schema_wide_lookup_value_is_text:
                escaped = value_sql.replace("'", "''")
                value_sql = f"'{escaped}'"

            lines.append(
                "SCHEMA-WIDE COLUMN LOOKUP: the user requested ALL VALUES from "
                "EVERY live database table that contains column "
                f"{self.schema_wide_lookup_column}. Discover the owner tables "
                "from the live schema instead of choosing only one table. "
                "Filter every owner table independently with "
                f"{self.schema_wide_lookup_column} "
                f"{self.schema_wide_lookup_operator or '='} {value_sql}. "
                "Do NOT join unrelated owner tables together because that can "
                "multiply rows. Write ONE read-only query with one UNION ALL "
                "branch per owner table: SELECT '<table>' AS source_table, "
                "json_object('<column>', <column>, ...) AS row_json FROM <table> "
                "WHERE ... ; json_object must list EVERY live column of that "
                "table. If only one table owns the column, SELECT * FROM that "
                "table is enough."
            )

        if self.require_project_expense_vendor_bundle:
            lines.append(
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
            )

        if self.require_project_expense_vendor_projection:
            ordered_outputs = (
                self.requested_output_order
                or sorted(self.required_output_columns)
            )
            lines.append(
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
            )

        if self.require_full_row_wildcard:
            full_row_tables = set(self.required_full_row_tables)
            if self.required_full_row_table is not None:
                full_row_tables.add(self.required_full_row_table)

            if len(full_row_tables) > 1:
                ordered_tables = sorted(full_row_tables)
                wildcard_list = ", ".join(
                    f"{table}.*" for table in ordered_tables
                )
                lines.append(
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
            elif len(full_row_tables) == 1:
                table_name = next(iter(full_row_tables))
                lines.append(
                    "STRICT FULL-ROW WILDCARD: the user requested all details / "
                    "all values / all information for table "
                    f"{table_name}. The FINAL SELECT MUST use "
                    "SELECT * when this is the only returned base table, or "
                    f"SELECT {table_name}.* / the target alias.* "
                    "when a join is genuinely required. DO NOT manually enumerate "
                    "all columns, even if the list appears complete."
                )
            else:
                lines.append(
                    "STRICT FULL-ROW WILDCARD: the user requested all details / "
                    "all values / all information. Resolve the target table from "
                    "the grounded database value/filter and schema ownership, then "
                    "use SELECT * for that single target table (or target_table.* / "
                    "target_alias.* only if a join is genuinely required). DO NOT "
                    "fall back to a partial projection or manually enumerate columns."
                )
        elif self.required_full_row_table is not None:
            lines.append(
                "Full-row wildcard output is mandatory for table "
                f"{self.required_full_row_table}. Use SELECT * / target_table.* / "
                "target_alias.*; do not enumerate the columns manually."
            )

        if self.required_filters:
            lines.append(
                "Required grounded filters: "
                + "; ".join(item.to_sql_hint() for item in self.required_filters)
                + "."
            )

        if self.require_sum_expenses:
            lines.append(
                "Project spending means SUM(project_expenses.amount), not a single expense row."
            )

        if self.require_group_by_project:
            lines.append(
                "Aggregate project spending separately by project."
            )

        if self.require_left_join_project_expenses:
            lines.append(
                "Preserve every project when the wording is each/every project; use a LEFT JOIN or an equivalent preaggregated/correlated formulation."
            )

        if self.require_zero_for_missing_expenses:
            lines.append(
                "Projects with no recorded expense rows must be represented as 0, not omitted."
            )

        if self.order_by:
            direction = (self.order_direction or "ASC").upper()
            target = self.order_by
            if target == "total_expenses":
                target = "aggregated total expenses"
            elif target == "percentage_spent":
                target = "SUM(project_expenses.amount) / approved_budget * 100"
            lines.append(f"Required ranking/sorting target: {target} {direction}.")

        if self.limit is not None:
            lines.append(f"Required final/top selection size: {self.limit}.")

        if self.budget_ratio_threshold is not None:
            percentage = self.budget_ratio_threshold * 100.0
            operator = self.budget_ratio_operator or ">"
            lines.append(
                "Budget-utilisation condition must compare the aggregated project total "
                f"with approved_budget using {operator} {percentage:g}%. Use HAVING or an "
                "equivalent post-aggregation filter, never a row-level expense comparison."
            )

        if self.require_budget_percentage_output or self.require_correct_budget_percentage_direction:
            lines.append(
                "Budget percentage direction is mandatory: percentage_spent = total_expenses * 100.0 / approved_budget. Never calculate approved_budget / total_expenses."
            )

        if self.rank_by_budget_percentage:
            lines.append(
                "Rank projects by percentage_spent, not by absolute total_expenses."
            )

        if self.require_distinct_projects:
            lines.append(
                "Return each matching project once."
            )

        if self.forbid_unrequested_entity_name_filters:
            lines.append(
                "Do not invent project/vendor/material/activity name filters."
            )

        if self.require_top_expense_categories is not None:
            lines.append(
                f"After selecting the target project, aggregate by expense_category, order category totals DESC, and return up to {self.require_top_expense_categories} categories."
            )

        if self.require_separate_po_expense_preaggregation:
            lines.append(
                "purchase_orders and project_expenses are independent one-to-many children of projects. Aggregate each child separately before comparing totals; never raw-join both and then SUM."
            )

        if self.require_absolute_difference:
            lines.append(
                "Largest difference means ABS(total_purchase_order_amount - total_expenses), ordered DESC."
            )

        if self.require_lowest_vendor_active_project_stage:
            lines.append(
                "First find vendors supplying Active projects, then rank eligible vendors by performance_rating ASC and select one vendor before fetching that vendor's purchase orders/items/materials."
            )

        if self.po_context_vendor_alias:
            lines.append(
                "In purchase-order context, contractor/vendor means the linked vendor. purchase_orders has vendor_id, not contractor_id; do not join contractors unless construction activities are explicitly requested."
            )

        if self.require_remaining_budget:
            lines.append(
                "remaining_budget is a derived value: approved_budget - total_expenses. "
                "Use a COALESCE'd per-project expense total so projects with no expense rows "
                "calculate correctly. Do not add any percentage output unless the original "
                "question explicitly asks for one."
            )

        if self.require_aggregate_ranking:
            function_name = (self.aggregate_rank_function or "aggregate").upper()
            metric = self.aggregate_rank_column or "the requested metric"
            entity = self.aggregate_rank_entity or "entity"
            direction = (self.aggregate_rank_direction or "DESC").upper()
            source_table = self.aggregate_rank_source_table or "the metric table"
            if metric == "*":
                metric_text = f"rows from {source_table}"
                ownership_text = f"Count rows from {source_table}."
            else:
                metric_text = f"{source_table}.{metric}"
                ownership_text = (
                    f"The aggregate metric column {metric} belongs to {source_table}; "
                    "do not qualify it with a different joined table."
                )
            lines.append(
                f"Rank {entity} results by {function_name}({metric_text}) {direction}: "
                + ownership_text
                + " Aggregate at the entity grain, GROUP BY the entity, ORDER BY the aggregate "
                "metric (or its alias), and return the top row with LIMIT 1. Do not rank a raw "
                "row value or use MAX/MIN of an identifier as a substitute for the aggregate."
            )

        if self.require_material_delivery_balance:
            lines.append(
                "Not fully delivered must be decided from quantities: aggregate delivered_quantity by purchase_order_items.po_item_id, preserve items with no delivery rows, and keep rows where delivered total < ordered_quantity."
            )

        if self.require_current_delivery_problem:
            lines.append(
                "A CURRENT procurement delivery problem means an unresolved PO-item quantity shortage. "
                "Aggregate material_deliveries.delivered_quantity by po_item_id, COALESCE missing delivery totals to 0, and require delivered total < purchase_order_items.ordered_quantity. "
                "Do not classify an item as a current problem merely because delivery_status IS NOT NULL, delivery_status <> 'Delivered', or because a fully delivered item was historically late."
            )

        if self.require_delivery_quantity_aggregation:
            if self.require_material_delivery_balance:
                lines.append(
                    "delivered_quantity must be SUM(material_deliveries.delivered_quantity) per po_item_id (COALESCE to 0); remaining_quantity = ordered_quantity - delivered_quantity. Do not raw-join multiple delivery rows and return one row per delivery event."
                )
            else:
                lines.append(
                    "delivered_quantity must be SUM(material_deliveries.delivered_quantity) per po_item_id and COALESCE missing totals to 0. Do not raw-join multiple delivery rows and do not expose remaining_quantity unless the user asked for it."
                )

        if self.require_database_table_listing:
            lines.append(
                "This is a SQLite database-metadata request, not an EPC row-data request. "
                "Return only user-created table names from sqlite_master (or sqlite_schema): "
                "SELECT name, restrict type = 'table', and exclude SQLite internal objects "
                "whose names start with sqlite_. Do not answer by selecting rows from an EPC business table."
            )

        if self.require_project_expense_rows:
            lines.append(
                "This is a direct row-listing request for project_expenses. "
                "Return the expense records themselves (expense_id, project_id, expense_category, amount, "
                "or project_expenses.*). Do not replace the expense rows with project names, totals, or "
                "construction-activity rows."
            )

        if self.forbid_unrequested_filters:
            lines.append(
                "No row filter was requested. Do not add WHERE or HAVING conditions and do not reinterpret "
                "the topic phrase as a categorical database value."
            )

        if (
            self.required_temporal_column is not None
            and self.required_temporal_year is not None
        ):
            lines.append(
                "Temporal filter is mandatory: use "
                f"{self.required_temporal_column} for calendar year "
                f"{self.required_temporal_year}. "
                "Use a year predicate such as LIKE 'YYYY-%', "
                "STRFTIME('%Y', column) = 'YYYY', or an equivalent "
                "year-boundary range. Do not substitute an arbitrary exact "
                "date retrieved from the database."
            )

        if self.forbid_other_temporal_columns:
            lines.append(
                "Do not add filters on other date columns such as "
                "expected_delivery_date when the question refers to the "
                "purchase-order placement/order/issue date."
            )

        lines.extend(self.notes)

        if not lines:
            return (
                "No extra deterministic contract. Follow only the original question, "
                "database schema, retrieved values, and Alpha-SQL reasoning."
            )

        return "\n".join(f"- {line}" for line in lines)


def _is_single_typo_edit(token: str, target: str) -> bool:
    """Return True for one small typo edit, including adjacent transposition.

    This helper is deliberately used only for intent-control words, never for
    database values or entity names.
    """

    if token == target:
        return True

    if abs(len(token) - len(target)) > 1:
        return False

    if len(token) == len(target):
        mismatches = [
            index
            for index, (left, right) in enumerate(zip(token, target))
            if left != right
        ]
        if len(mismatches) == 1:
            return True
        if len(mismatches) == 2:
            first, second = mismatches
            return bool(
                second == first + 1
                and token[first] == target[second]
                and token[second] == target[first]
            )
        return False

    shorter, longer = (token, target) if len(token) < len(target) else (target, token)
    short_index = 0
    long_index = 0
    skipped = False

    while short_index < len(shorter) and long_index < len(longer):
        if shorter[short_index] == longer[long_index]:
            short_index += 1
            long_index += 1
            continue

        if skipped:
            return False
        skipped = True
        long_index += 1

    return True


def _closest_control_word(token: str, targets: tuple[str, ...]) -> str | None:
    """Return a unique one-edit control-word correction, otherwise None."""

    matches = [target for target in targets if _is_single_typo_edit(token, target)]
    if len(matches) == 1:
        return matches[0]
    return None


def _repair_intent_control_typos(normalized: str) -> str:
    """Repair conservative typos only where they control query meaning.

    The correction is context-sensitive instead of global.  That means
    ``all balues`` can become ``all values``, but a real database phrase such
    as ``Gate Valve`` is never rewritten to ``Gate Value``.
    """

    tokens = normalized.split()
    if not tokens:
        return normalized

    request_verbs = (
        "show",
        "list",
        "display",
        "return",
        "give",
        "get",
        "find",
        "include",
    )
    polite_lead = {
        "please",
        "can",
        "could",
        "would",
        "will",
        "you",
        "me",
    }

    # Repair the leading request verb only.  This fixes forms such as ``sshow``
    # or ``shwo`` without spell-correcting arbitrary entity/value text.
    for index in range(min(5, len(tokens))):
        token = tokens[index]
        if token in polite_lead:
            continue
        replacement = _closest_control_word(token, request_verbs)
        if replacement is not None:
            tokens[index] = replacement
        break

    full_row_nouns = (
        "details",
        "information",
        "values",
        "fields",
        "columns",
        "records",
        "rows",
    )

    # Repair full-row intent nouns only inside a short ALL/FULL/COMPLETE window.
    # Plural/control forms are intentional: they avoid the classic false positive
    # ``valve`` -> ``value`` while still fixing ``balues`` -> ``values``.
    for index, token in enumerate(list(tokens)):
        if token not in {"all", "full", "complete"}:
            continue

        start = index + 1
        stop = min(len(tokens), index + 6)
        for candidate_index in range(start, stop):
            candidate = tokens[candidate_index]
            if candidate == "the":
                continue
            replacement = _closest_control_word(candidate, full_row_nouns)
            if replacement is not None:
                tokens[candidate_index] = replacement
                break

    return " ".join(tokens)


def _strip_terminal_ui_role_artifact(question: str) -> str:
    """Remove a trailing chat/UI role marker accidentally appended to a query.

    Some frontend transcript paths can leak a final uppercase role token such
    as ``U`` / ``USER`` / ``AI`` / ``ASSISTANT`` into the raw question text.
    That token is transport/UI metadata, not a database filter value.  Strip it
    only when it appears as the final standalone *uppercase* token so normal
    lowercase database values remain untouched.
    """

    raw = question.strip()
    if not raw:
        return raw

    cleaned = re.sub(
        r"\s+(?:U|USER|AI|ASSISTANT)\s*$",
        "",
        raw,
    ).strip()
    return cleaned or raw


def _normalize(question: str) -> str:
    question = _strip_terminal_ui_role_artifact(question)
    normalized = " ".join(question.lower().strip().split())

    # Preserve the existing meaning-safe corrections used elsewhere in the
    # project, then apply context-sensitive fuzzy repair for intent words.
    replacements = {
        r"\bdetials?\b": "details",
        r"\bdeatils?\b": "details",
        r"\bpurchace\b": "purchase",
    }
    for pattern, replacement in replacements.items():
        normalized = re.sub(pattern, replacement, normalized)

    return _repair_intent_control_typos(normalized)


def _has(q: str, pattern: str) -> bool:
    return re.search(pattern, q, flags=re.IGNORECASE) is not None


def _contains_project_topic(q: str) -> bool:
    # In phrases such as "project expenses", the word "project" modifies the
    # expense-table topic; it does not independently request data from projects.
    without_expense_phrase = re.sub(
        r"\bproject\s+expenses?\b",
        " ",
        q,
        flags=re.IGNORECASE,
    )
    return _has(without_expense_phrase, r"\bprojects?\b")


def _contains_expense_topic(q: str) -> bool:
    """Return True for project-spending/expense semantics.

    ``standard cost`` is a materials attribute, not a project-expense topic.
    """

    if _has(
        q,
        r"\b(expense|expenses|spent|spending|expenditure|money)\b",
    ):
        return True

    without_material_standard_cost = re.sub(
        r"\bstandard\s+costs?\b",
        " ",
        q,
        flags=re.IGNORECASE,
    )

    return _has(without_material_standard_cost, r"\bcosts?\b")


def _percentage_threshold(q: str) -> tuple[str, float] | None:
    match = re.search(
        r"\b(more than|greater than|over|above|at least|less than|below|under|at most)\s+"
        r"(\d+(?:\.\d+)?)\s*%",
        q,
    )
    if not match:
        return None

    operator_map = {
        "more than": ">",
        "greater than": ">",
        "over": ">",
        "above": ">",
        "at least": ">=",
        "less than": "<",
        "below": "<",
        "under": "<",
        "at most": "<=",
    }
    return operator_map[match.group(1)], float(match.group(2)) / 100.0


def _detect_simple_budget_order(q: str) -> tuple[str, str] | None:
    if not _has(q, r"\b(approved\s+budget|budgets?)\b"):
        return None
    if not _has(
        q,
        r"\b(order(?:ed)?|sort(?:ed)?)\b|\bhighest\s+to\s+lowest\b|"
        r"\blowest\s+to\s+highest\b|\bdescending\b|\bascending\b",
    ):
        return None

    if _has(q, r"\b(lowest\s+to\s+highest|ascending)\b"):
        return "approved_budget", "ASC"
    if _has(q, r"\b(highest\s+to\s+lowest|descending)\b"):
        return "approved_budget", "DESC"
    if _has(q, r"\b(lowest|smallest|least)\b"):
        return "approved_budget", "ASC"
    return "approved_budget", "DESC"




def _detect_completion_percentage_order(q: str) -> tuple[str, str] | None:
    """Detect direct ranking over construction_activities.completion_percentage.

    completion_percentage is a stored schema column, so phrases such as
    "least-completed activity" are simple raw-column rankings rather than
    derived percentage/ratio calculations.
    """

    low_rank = _has(
        q,
        r"\bleast[-\s]+completed\b|"
        r"\blowest\s+completion\s+percent(?:age)?\b|"
        r"\bsmallest\s+completion\s+percent(?:age)?\b|"
        r"\bminimum\s+completion\s+percent(?:age)?\b|"
        r"\bmin(?:imum)?\s+completion\s+percent(?:age)?\b",
    )
    high_rank = _has(
        q,
        r"\bmost[-\s]+completed\b|"
        r"\bhighest\s+completion\s+percent(?:age)?\b|"
        r"\bgreatest\s+completion\s+percent(?:age)?\b|"
        r"\bmaximum\s+completion\s+percent(?:age)?\b|"
        r"\bmax(?:imum)?\s+completion\s+percent(?:age)?\b",
    )

    if low_rank and not high_rank:
        return "completion_percentage", "ASC"
    if high_rank and not low_rank:
        return "completion_percentage", "DESC"
    return None


def _detect_completion_percentage_filter(q: str) -> tuple[str, str] | None:
    """Detect an explicit numeric filter on construction activity completion.

    Examples:
        completion percent is 100
        completion percentage >= 75
        completion percentage equals 50%

    The metric is a WHERE/HAVING predicate unless it is separately present in
    the direct output scope.
    """

    match = re.search(
        r"\bcompletion\s+percent(?:age)?\b\s*"
        r"(?P<operator>is|equals?|equal\s+to|==|=|!=|<>|>=|<=|>|<)\s*"
        r"(?P<value>[-+]?\d+(?:\.\d+)?)\s*%?\b",
        q,
        flags=re.IGNORECASE,
    )
    if match is None:
        return None

    raw_operator = match.group("operator").lower().strip()
    operator_map = {
        "is": "=",
        "equal": "=",
        "equals": "=",
        "equal to": "=",
        "==": "=",
        "=": "=",
        "!=": "!=",
        "<>": "!=",
        ">=": ">=",
        "<=": "<=",
        ">": ">",
        "<": "<",
    }
    return operator_map.get(raw_operator, "="), match.group("value")


def _detect_alphabetical_name_order(q: str) -> tuple[str, str] | None:
    """
    Detect explicit alphabetical ordering for named EPC entities.

    Examples:
        "List all vendors alphabetically" -> vendor_name ASC
        "Show materials in reverse alphabetical order" -> material_name DESC
        "Give project names Z to A" -> project_name DESC
    """

    alphabetical_requested = _has(
        q,
        r"\balphabetic(?:al|ally)?\b|"
        r"\ba\s*(?:-|to)\s*z\b|"
        r"\bz\s*(?:-|to)\s*a\b|"
        r"\breverse\s+alphabetic(?:al|ally)?\b",
    )
    if not alphabetical_requested:
        return None

    direction = (
        "DESC"
        if _has(
            q,
            r"\breverse\s+alphabetic(?:al|ally)?\b|"
            r"\bz\s*(?:-|to)\s*a\b",
        )
        else "ASC"
    )

    entity_targets = (
        (r"\bvendors?\b|\bsuppliers?\b", "vendor_name"),
        (r"\bmaterials?\b", "material_name"),
        (r"\bprojects?\b", "project_name"),
        (r"\bcontractors?\b", "contractor_name"),
        (r"\b(?:construction\s+)?activit(?:y|ies)\b", "activity_name"),
        (r"\bmilestones?\b", "milestone_name"),
    )

    for pattern, column in entity_targets:
        if _has(q, pattern):
            return column, direction

    return None


def _is_po_context(q: str) -> bool:
    # "purchase order item" is an item-row topic, not automatically a
    # purchase_orders header-row request.  Header context is added separately
    # when PO id/number/amount/details are actually requested.
    return _has(
        q,
        r"\bpurchase\s+orders?\b(?!\s+items?\b)|"
        r"\bpo\s+(?:amount|number|numbers|details?|status)\b|"
        r"\border\s+date\b|"
        r"\bexpected\s+delivery\s+date\b",
    )


def _vendor_requested_in_po_context(q: str) -> bool:
    return bool(
        _is_po_context(q)
        and _has(
            q,
            r"\b(vendor|vendors|supplier|suppliers|contractor\s*/\s*vendor|contractor/vendor)\b",
        )
    )


def _detect_purchase_order_year_requirement(
    q: str,
) -> int | None:
    """Detect a calendar-year filter for POs placed/ordered/issued in that year."""

    if not _is_po_context(q):
        return None

    if not _has(q, r"\b(placed|ordered|issued)\b"):
        return None

    match = re.search(
        r"\b(?:in|during|for)\s+((?:19|20)\d{2})\b",
        q,
        flags=re.IGNORECASE,
    )

    if not match:
        return None

    return int(match.group(1))


def _is_material_delivery_balance_question(q: str) -> bool:
    """Return True for quantity-based outstanding material delivery questions."""

    material_topic = _has(q, r"\bmaterials?\b")
    delivery_topic = _has(q, r"\b(deliver(?:y|ies|ed)|remaining\s+quantity|ordered\s+quantity)\b")
    incomplete_phrase = _has(
        q,
        r"\b(not\s+(?:been\s+)?fully\s+delivered|not\s+fully\s+delivered|"
        r"partially\s+delivered|remaining\s+quantity|outstanding\s+(?:delivery|quantity|materials?))\b",
    )
    return bool(material_topic and delivery_topic and incomplete_phrase)


def _is_current_delivery_problem_question(q: str) -> bool:
    """Return True for unresolved/current procurement delivery-problem requests.

    This deliberately distinguishes CURRENT problems from historical delivery
    performance.  For a current problem, the authoritative signal is that the
    PO item is not yet fully delivered.
    """

    current_scope = _has(
        q,
        r"\b(current|currently|ongoing|unresolved|still)\b",
    )
    delivery_problem = _has(
        q,
        r"\b(?:delivery|deliveries)\s+(?:problems?|issues?|failures?|delays?|shortfalls?|shortages?)\b|"
        r"\b(?:problematic|failed|late|overdue)\s+(?:delivery|deliveries)\b",
    )
    procurement_scope = _has(
        q,
        r"\b(procurement|purchase\s+orders?|po(?:s)?|materials?|ordered\s+quantity|delivered\s+quantity)\b",
    )

    return bool(current_scope and delivery_problem and procurement_scope)


def _is_direct_project_expense_row_listing(q: str) -> bool:
    """Return True for unfiltered requests to show/list the project_expenses rows."""

    normalized = q.strip().rstrip("?.!")
    patterns = (
        r"^(?:show|list|display|give)(?:\s+me)?\s+(?:all\s+|the\s+)?project\s+expenses?$",
        r"^(?:show|list|display|give)(?:\s+me)?\s+(?:all\s+|the\s+)?project\s+expense\s+(?:rows?|records?)$",
        r"^(?:what\s+are|show\s+me)\s+(?:all\s+)?(?:the\s+)?project\s+expenses?$",
    )
    return any(_has(normalized, pattern) for pattern in patterns)


def _is_database_table_listing_question(q: str) -> bool:
    """
    Return True when the user is asking for the database's table names.

    Keep this intentionally narrow so wording such as "show the projects table"
    is not mistaken for a request to inspect SQLite metadata.
    """

    patterns = (
        r"\btable\s+names?\b",
        r"\b(?:database|db|schema)\s+tables?\b",
        r"\btables?\s+(?:in|inside|from|of)\s+(?:the\s+)?(?:database|db|schema)\b",
        r"\b(?:show|list|display|give|what|which)\b[\s\S]*\b(?:all|entire|every)\s+(?:database\s+)?tables?\b",
        r"\bwhat\s+tables?\s+(?:are|exist|do)\b[\s\S]*\b(?:database|db|schema)\b",
    )

    return any(_has(q, pattern) for pattern in patterns)


def _detect_generic_aggregate_ranking(q: str) -> dict[str, str] | None:
    """
    Detect a reusable "rank an entity by an aggregate metric" contract.

    This intentionally describes semantic components rather than emitting SQL.
    The supported EPC metric families are schema-grounded and reusable across
    wording variants:
      - vendor/project ranked by total purchase-order value;
      - project ranked by number of purchase orders;
      - material ranked by total ordered quantity;
      - project ranked by number of construction activities (optionally delayed).
    """

    high_rank = _has(q, r"\b(highest|largest|greatest|biggest|most|maximum|max)\b")
    low_rank = _has(q, r"\b(lowest|smallest|least|minimum|min)\b")
    if not (high_rank or low_rank):
        return None

    direction = "ASC" if low_rank and not high_rank else "DESC"

    entity: str | None = None
    output_column: str | None = None
    if _has(q, r"\b(vendor|vendors|supplier|suppliers)\b"):
        entity = "vendor"
        output_column = "vendor_name"
    elif _has(q, r"\bmaterials?\b"):
        entity = "material"
        output_column = "material_name"
    elif _contains_project_topic(q):
        entity = "project"
        output_column = "project_name"

    if entity is None or output_column is None:
        return None

    po_context = _is_po_context(q)
    construction_activity_topic = _has(
        q,
        r"\b(construction\s+activities|construction\s+activity|activities|activity)\b",
    )

    # Monetary PO total: SUM(purchase_orders.total_amount) per entity.
    po_value_metric = bool(
        po_context
        and _has(q, r"\b(total\s+value|total\s+amount|purchase\s+order\s+value|po\s+value|value|amount)\b")
        and entity in {"vendor", "project"}
    )
    if po_value_metric:
        return {
            "entity": entity,
            "output_column": output_column,
            "function": "sum",
            "column": "total_amount",
            "source_table": "purchase_orders",
            "direction": direction,
        }

    # Number of POs: COUNT(purchase_orders rows) per project/vendor.
    po_count_metric = bool(
        po_context
        and entity in {"project", "vendor"}
        and (
            _has(q, r"\b(number|count)\s+of\s+purchase\s+orders?\b")
            or _has(q, r"\bmost\s+purchase\s+orders?\b")
            or _has(q, r"\bfewest\s+purchase\s+orders?\b")
        )
    )
    if po_count_metric:
        return {
            "entity": entity,
            "output_column": output_column,
            "function": "count",
            "column": "*",
            "source_table": "purchase_orders",
            "direction": direction,
        }

    # Material quantity: SUM(purchase_order_items.ordered_quantity) per material.
    ordered_quantity_metric = bool(
        entity == "material"
        and _has(q, r"\b(ordered\s+quantity|total\s+ordered|quantity\s+ordered)\b")
    )
    if ordered_quantity_metric:
        return {
            "entity": entity,
            "output_column": output_column,
            "function": "sum",
            "column": "ordered_quantity",
            "source_table": "purchase_order_items",
            "direction": direction,
        }

    # Activity count: COUNT(construction_activities rows) per project.
    activity_count_metric = bool(
        entity == "project"
        and construction_activity_topic
        and (
            _has(q, r"\bmost\b")
            or _has(q, r"\b(number|count)\s+of\b")
            or _has(q, r"\b(highest|largest|greatest|lowest|fewest)\b")
        )
    )
    if activity_count_metric:
        return {
            "entity": entity,
            "output_column": output_column,
            "function": "count",
            "column": "*",
            "source_table": "construction_activities",
            "direction": direction,
        }

    return None



def _is_full_row_wildcard_request(q: str) -> bool:
    """Return True only for wording that asks for every field of a record.

    ``show all vendors`` means all vendor rows and therefore does NOT trigger
    this contract.  ``show all details/all values/all information`` does.
    """

    return bool(
        _has(
            q,
            r"\ball(?:\s+the)?(?:\s+[a-z][a-z0-9_-]*){0,3}\s+"
            r"(?:details?|detials?|deatils?|information|values?|fields?|columns?)\b",
        )
        or _has(
            q,
            r"\b(?:full|complete)(?:\s+the)?(?:\s+[a-z][a-z0-9_-]*){0,3}\s+"
            r"(?:details?|detials?|deatils?|information|records?|rows?)\b",
        )
        or _has(q, r"\beverything\s+about\b")
        or _has(q, r"\b(?:entire|full|complete)\s+(?:record|row)\b")
    )


def _is_scoped_anchor_full_detail_request(q: str) -> bool:
    """Detect 'all details about/related to one anchored entity' wording.

    This deliberately differs from a request such as 'all values from tables
    A and B'.  In scoped relational questions, later mentions (materials, POs,
    vendors, etc.) are often examples of related information, not independent
    requests for every column of every mentioned table.
    """

    if not _is_full_row_wildcard_request(q):
        return False

    # Explicit table-bundle wording keeps the legacy multi-table wildcard
    # semantics instead of becoming an anchor-only detail request.
    if _has(
        q,
        r"\b(?:from|across)\s+(?:the\s+)?tables?\b|"
        r"\btables?\s+[a-z_][a-z0-9_]*(?:\s*(?:,|and)\s*[a-z_][a-z0-9_]*)+",
    ):
        return False

    return bool(
        _has(
            q,
            r"\b(?:all(?:\s+the)?(?:\s+[a-z][a-z0-9_-]*){0,3}\s+"
            r"(?:details?|information)|everything)\b",
        )
        and _has(
            q,
            r"\b(?:related\s+to|about|for|of)\b",
        )
    )


def _full_row_entity_table_patterns() -> tuple[tuple[str, str], ...]:
    """Return ordered EPC entity/table patterns used by full-row detection."""

    # Put multi-word/specialized tables before their parent entity words so
    # ``project expenses`` is not mistaken for ``projects`` and ``material
    # deliveries`` is not mistaken for ``materials``.
    return (
        (
            r"\bproject[_\s]+expenses?\b|\bexpense\s+records?\b",
            "project_expenses",
        ),
        (
            r"\bpurchase[_\s]+order[_\s]+items?\b|\bpo\s+items?\b",
            "purchase_order_items",
        ),
        (
            r"\bmaterial[_\s]+deliver(?:y|ies)\b",
            "material_deliveries",
        ),
        (
            r"\bconstruction[_\s]+activit(?:y|ies)\b",
            "construction_activities",
        ),
        (
            r"\bproject[_\s]+milestones?\b|\bmilestones?\b",
            "project_milestones",
        ),
        (
            r"\bsafety[_\s]+incidents?\b",
            "safety_incidents",
        ),
        (
            r"\bpurchase[_\s]+orders?\b|\bpo\s+(?:record|records|details?)\b",
            "purchase_orders",
        ),
        (
            r"\bvendors?\b|\bsuppliers?\b|\bvendor[_\s]+name\b",
            "vendors",
        ),
        (
            r"\bmaterials?\b|\bmaterial[_\s]+name\b",
            "materials",
        ),
        (
            r"\bcontractors?\b|\bcontractor[_\s]+name\b",
            "contractors",
        ),
        (
            r"\bdrawings?\b",
            "drawings",
        ),
        (
            r"\bprojects?\b|\bproject[_\s]+name\b",
            "projects",
        ),
    )


def _detect_full_row_tables(q: str) -> set[str]:
    """Detect every explicitly named table/entity in a wildcard-row request.

    This is intentionally plural.  A question such as
    ``from tables construction_activities and contractors get me all values``
    must require BOTH ``construction_activities.*`` and ``contractors.*``.
    """

    from app.database.project_profile import is_wrench_schema, mentioned_tables
    if is_wrench_schema():
        tables = mentioned_tables(q)
        return mentioned_tables(q)


    if not _is_full_row_wildcard_request(q):
        return set()

    detected: set[str] = set()
    for entity_pattern, table_name in _full_row_entity_table_patterns():
        if _has(q, entity_pattern):
            detected.add(table_name)

    return detected


def _detect_full_row_table(q: str) -> str | None:
    """Backward-compatible singleton full-row table detector."""

    from app.database.project_profile import is_wrench_schema, mentioned_tables
    if is_wrench_schema():
        tables = mentioned_tables(q)
        return next(iter(tables)) if len(tables) == 1 else None


    tables = _detect_full_row_tables(q)
    if len(tables) == 1:
        return next(iter(tables))
    return None




def _direct_output_scope(question: str) -> str:
    """Return the direct answer-field portion of a SHOW/LIST style question.

    Filter clauses introduced by WHERE/WHOSE/THAT HAS must not leak identifiers
    or filter metrics into the final SELECT list. Underscores are converted to
    spaces so chat-style names such as expense_catogery are still understood.
    """

    normalized = _normalize(question.replace("_", " "))

    request_match = re.search(
        r"\b(show|list|display|return|give|get|include|find)\b",
        normalized,
        flags=re.IGNORECASE,
    )
    if request_match is None:
        return normalized

    scope = normalized[request_match.start():]

    boundary_patterns = (
        r"\bfrom\s+(?:the\s+)?(?:table|tables)\s+whose\b",
        r"\bwhose\b",
        r"\bthat\s+(?:has|have|matches?|satisfies?)\b",
    )

    boundary_positions: list[int] = []
    for pattern in boundary_patterns:
        match = re.search(pattern, scope, flags=re.IGNORECASE)
        if match is not None:
            boundary_positions.append(match.start())

    # ``where`` is normally a filter boundary, but natural output lists also
    # use relative phrases such as "the PO item ids where it appears, the
    # corresponding PO ids and vendor ids".  Cutting at that relative WHERE
    # loses real requested output columns and can make A6 replace vendor_id
    # with vendor_name.  Ignore only these narrow reference-style WHERE
    # phrases; ordinary predicates such as "where status is Active" remain
    # hard output-scope boundaries.
    for match in re.finditer(r"\bwhere\b", scope, flags=re.IGNORECASE):
        where_tail = scope[match.start():]
        relative_reference = bool(
            re.match(
                r"where\s+(?:"
                r"it\s+(?:appears?|occurs?|is\s+used)|"
                r"they\s+(?:appear|occur|are\s+used)|"
                r"(?:this|that|the)\s+(?:material|item|value|record)\s+"
                r"(?:appears?|occurs?|is\s+used)"
                r")\b",
                where_tail,
                flags=re.IGNORECASE,
            )
        )
        if not relative_reference:
            boundary_positions.append(match.start())
            break

    # ``for`` / ``of`` can introduce a filter target even when natural
    # language omits an explicit comparator, e.g. ``for location Kochi, Kerala``
    # or ``for vendor ElectroTech Systems``.  Such filter text must not leak
    # into the direct SELECT projection.  Keep relationship prose intact unless
    # the preposition is followed by a controlled schema/entity target or by an
    # explicit comparison predicate.
    prepositional_filter_target = re.compile(
        r"(?:for|of)\s+(?:the\s+)?(?:"
        r"location|project(?:\s+name|\s+status)?|"
        r"vendor(?:\s+name|\s+category)?|supplier(?:\s+name)?|"
        r"contractor(?:\s+name)?|material(?:\s+name)?|"
        r"activity(?:\s+name|\s+status)?|milestone(?:\s+name)?|"
        r"purchase\s+order(?:\s+number|\s+status)?|po(?:\s+number|\s+status)?|"
        r"completion\s+percent(?:age)?|delay\s+reason|"
        r"ordered\s+quantity|delivered\s+quantity|"
        r"performance\s+rating|approved\s+budget|"
        r"expense\s+(?:amount|date|category)|order\s+date|"
        r"expected\s+delivery\s+date|actual\s+delivery\s+date"
        r")\b",
        flags=re.IGNORECASE,
    )

    for match in re.finditer(r"\b(?:for|of)\b", scope, flags=re.IGNORECASE):
        relation_tail = scope[match.start():]
        named_filter_target = bool(
            prepositional_filter_target.match(relation_tail)
        )
        # V17: use the same controlled schema typo matcher as direct
        # projection detection. This catches filter boundaries such as
        # ``for completion percentag 72`` without globally spell-correcting
        # user/database values.
        fuzzy_named_filter_target = _prepositional_schema_filter_target_match(
            relation_tail
        )
        comparator_filter = bool(
            re.match(
                r"(?:for|of)\s+[a-z][a-z0-9_\- ]{0,60}?\s+"
                r"(?:is|equals?|equal\s+to|==|=|!=|<>|>=|<=|>|<)\s+"
                r"(?:['\"]?[-+]?[a-z0-9][a-z0-9_.%\- ]*['\"]?)",
                relation_tail,
                flags=re.IGNORECASE,
            )
        )
        if named_filter_target or fuzzy_named_filter_target or comparator_filter:
            boundary_positions.append(match.start())
            break

    # V27: WITH is ambiguous: it can introduce either another requested
    # output ("show A with B") or a predicate ("show A with B = 10").
    # Do not cut merely because a schema field follows WITH.  Cut only when
    # the WITH phrase contains predicate/value evidence for that leading field.
    # This keeps B visible in "show A, B with B = 10" while preventing a
    # filter-only B from leaking into SELECT in "show A with B = 10".
    for match in re.finditer(r"\bwith\b", scope, flags=re.IGNORECASE):
        relation_tail = scope[match.start():]
        if _with_starts_filter_clause(relation_tail):
            boundary_positions.append(match.start())
            break

    if boundary_positions:
        scope = scope[: min(boundary_positions)]

    return scope.strip()


def _direct_output_scopes(question: str) -> list[str]:
    """Return every explicit answer-field scope in a question.

    The primary scope is still handled by ``_direct_output_scope`` so WHERE/WHOSE
    filter text cannot leak into the SELECT contract.  Some natural questions,
    however, put the requested projection *after* that filter, for example::

        Show all purchase-order items whose actual delivery was late,
        including PO number, material name, expected date and actual date.

    The old parser stopped at ``whose`` and never examined the trailing
    ``including ...`` list.  That made correct SQL look as if it returned
    unrequested columns, reducing semantic quality by 0.12 per column (capped
    at 0.36) and preventing confidence early-stop.

    Keep the scopes separate so filter predicates remain excluded while a
    trailing INCLUDE/INCLUDING projection can still be recognized.
    """

    normalized = _normalize(question.replace("_", " "))
    scopes: list[str] = []

    primary = _direct_output_scope(question)
    if primary:
        scopes.append(primary)

    for match in re.finditer(
        r"\b(?:including|include)\b",
        normalized,
        flags=re.IGNORECASE,
    ):
        trailing = normalized[match.start():].strip()
        if trailing and trailing not in scopes:
            scopes.append(trailing)

    return scopes


_DIRECT_PROJECTION_ALIASES: tuple[tuple[tuple[str, ...], str], ...] = (
    (("expense category", "expense catogery", "expence category", "expence catogery"), "expense_category"),
    (("expense date", "expence date"), "expense_date"),
    (("location",), "location"),
    (("expense amount", "expence amount", "expense amont", "expence amont", "amount"), "amount"),
    (("description",), "description"),
    (("project id", "project ids"), "project_id"),
    (("expense id", "expense ids"), "expense_id"),
    (("project name", "project", "projects"), "project_name"),
    (("approved budget",), "approved_budget"),
    (("project status",), "project_status"),
    (("order date",), "order_date"),
    (("start date",), "start_date"),
    (("planned end date", "planned completion date"), "planned_end_date"),
    (("actual end date", "actual completion date"), "actual_end_date"),
    (("client name", "client"), "client_name"),
    (("vendor id", "vendor ids"), "vendor_id"),
    (("vendor name",), "vendor_name"),
    (("vendor category",), "vendor_category"),
    (("contact email",), "contact_email"),
    (("performance rating",), "performance_rating"),
    (("material id", "material ids"), "material_id"),
    (("material category",), "material_category"),
    (("material unit",), "unit"),
    (("material name",), "material_name"),
    (("standard cost",), "standard_cost"),
    (("contractor id", "contractor ids"), "contractor_id"),
    (("contractor name", "contractor", "contractors"), "contractor_name"),
    (("specialisation", "specialization", "specilisation", "specilization"), "specialisation"),
    (("activity id", "activity ids"), "activity_id"),
    (("activity status",), "activity_status"),
    (("delay reason", "delay reasons"), "delay_reason"),
    (("activity name", "activity", "activities"), "activity_name"),
    (("milestone id", "milestone ids"), "milestone_id"),
    (("milestone name", "milestone", "milestones"), "milestone_name"),
    (("milestone planned date",), "planned_date"),
    (("milestone actual date",), "actual_date"),
    (("milestone status",), "milestone_status"),
    (("po item id", "po item ids", "purchase order item id", "purchase order item ids"), "po_item_id"),
    (("po id", "po ids", "purchase order id", "purchase order ids"), "po_id"),
    (("po number", "po numbers", "purchase order number", "purchase order numbers"), "po_number"),
    (("po status", "purchase order status"), "po_status"),
    (("total amount", "po total amount", "purchase order total amount"), "total_amount"),
    (("affected purchase order",), "po_number"),
    (("ordered quantity",), "ordered_quantity"),
    (("unit price", "price per unit"), "unit_price"),
    (("delivered quantity",), "delivered_quantity"),
    (("expected delivery date",), "expected_delivery_date"),
    (("actual delivery date",), "actual_delivery_date"),
    (("delivery id", "delivery ids"), "delivery_id"),
    (("delivery status",), "delivery_status"),
    (("inspection status",), "inspection_status"),
    (("average completion percentage", "avg completion percentage"), "average_completion_percentage"),
    (("completion percentage", "completion percent"), "completion_percentage"),
)


# Canonical ownership for explicit answer/filter fields. This is schema
# vocabulary, not a list of typo spellings or query-specific values.
_DIRECT_COLUMN_OWNER_TABLES: dict[str, str] = {
    "project_id": "projects",
    "project_name": "projects",
    "approved_budget": "projects",
    "project_status": "projects",
    "start_date": "projects",
    "planned_end_date": "projects",
    "actual_end_date": "projects",
    "client_name": "projects",
    "location": "projects",
    "vendor_id": "vendors",
    "vendor_name": "vendors",
    "vendor_category": "vendors",
    "contact_email": "vendors",
    "performance_rating": "vendors",
    "material_id": "materials",
    "material_name": "materials",
    "material_category": "materials",
    "unit": "materials",
    "standard_cost": "materials",
    "contractor_id": "contractors",
    "contractor_name": "contractors",
    "specialisation": "contractors",
    "activity_name": "construction_activities",
    "activity_status": "construction_activities",
    "delay_reason": "construction_activities",
    "completion_percentage": "construction_activities",
    "activity_id": "construction_activities",
    "expense_id": "project_expenses",
    "expense_category": "project_expenses",
    "expense_date": "project_expenses",
    "description": "project_expenses",
    "milestone_id": "project_milestones",
    "milestone_name": "project_milestones",
    "milestone_status": "project_milestones",
    "planned_date": "project_milestones",
    "actual_date": "project_milestones",
    "po_id": "purchase_orders",
    "po_number": "purchase_orders",
    "po_status": "purchase_orders",
    "order_date": "purchase_orders",
    "expected_delivery_date": "purchase_orders",
    "total_amount": "purchase_orders",
    "po_item_id": "purchase_order_items",
    "ordered_quantity": "purchase_order_items",
    "unit_price": "purchase_order_items",
    "delivery_id": "material_deliveries",
    "delivery_status": "material_deliveries",
    "inspection_status": "material_deliveries",
    "actual_delivery_date": "material_deliveries",
    "delivered_quantity": "material_deliveries",
}


def _schema_token_is_close(user_token: str, canonical_token: str) -> bool:
    """Cheap edit-distance check for controlled schema/intent vocabulary.

    This intentionally reuses the same Levenshtein idea as the Value Retrieval
    module, but only against a tiny in-memory schema vocabulary. No LSH,
    embeddings, database scan, or LLM call is performed here.
    """

    user_token = user_token.lower().strip()
    canonical_token = canonical_token.lower().strip()
    if user_token == canonical_token:
        return True
    if not user_token or not canonical_token:
        return False

    # Never fuzz tiny control tokens such as PO / ID / AS.
    if min(len(user_token), len(canonical_token)) <= 3:
        return False

    # Treat a single adjacent transposition as one typo. Standard
    # Levenshtein counts a swap as two edits, which previously caused
    # schema words such as ``statsu`` -> ``status`` to miss the projection
    # vocabulary even though the intent is unambiguous.
    if (
        len(user_token) == len(canonical_token)
        and len(user_token) >= 4
    ):
        differences = [
            index
            for index, (left, right) in enumerate(
                zip(user_token, canonical_token, strict=True)
            )
            if left != right
        ]
        if (
            len(differences) == 2
            and differences[1] == differences[0] + 1
        ):
            first, second = differences
            if (
                user_token[first] == canonical_token[second]
                and user_token[second] == canonical_token[first]
            ):
                return True

    distance = Levenshtein.distance(user_token, canonical_token)
    maximum_length = max(len(user_token), len(canonical_token), 1)
    similarity = 1.0 - (distance / maximum_length)

    max_distance = 1 if maximum_length <= 5 else 2
    minimum_similarity = 0.70
    return distance <= max_distance and similarity >= minimum_similarity


def _fuzzy_phrase_match(
    text: str,
    phrase: str,
) -> tuple[int, int] | None:
    """Find a controlled schema phrase with typo tolerance.

    Only contiguous word windows with the same token count are considered.
    This prevents arbitrary user/database value text from being spell-corrected.
    """

    word_matches = list(re.finditer(r"[a-z0-9]+", text.lower()))
    target_tokens = re.findall(r"[a-z0-9]+", phrase.lower())
    if not word_matches or not target_tokens:
        return None

    width = len(target_tokens)
    if width > len(word_matches):
        return None

    best: tuple[int, int, int] | None = None
    for start_index in range(0, len(word_matches) - width + 1):
        window = word_matches[start_index:start_index + width]
        window_tokens = [item.group(0) for item in window]
        if not all(
            _schema_token_is_close(user_token, target_token)
            for user_token, target_token in zip(window_tokens, target_tokens, strict=True)
        ):
            continue

        total_distance = sum(
            Levenshtein.distance(user_token, target_token)
            for user_token, target_token in zip(window_tokens, target_tokens, strict=True)
        )
        candidate = (total_distance, window[0].start(), window[-1].end())
        if best is None or candidate < best:
            best = candidate

    if best is None:
        return None
    return best[1], best[2]


def _find_projection_alias(
    scope: str,
    alias: str,
) -> tuple[int, int] | None:
    exact = re.search(
        rf"\b{re.escape(alias)}\b",
        scope,
        flags=re.IGNORECASE,
    )
    if exact is not None:
        return exact.start(), exact.end()

    # V26: never fuzzy-match a one-token output alias against arbitrary prose.
    # A single schema word such as ``project`` can be only two edits away from
    # a database VALUE such as ``reject``. Treating that as an output column is
    # exactly how value/filter text leaked into SELECT. Multi-token schema
    # labels retain typo tolerance because their structure is far less ambiguous.
    if len(re.findall(r"[a-z0-9]+", alias.lower())) == 1:
        return None

    return _fuzzy_phrase_match(scope, alias)


def _leading_schema_column_match(
    text: str,
    *,
    filterable_only: bool = False,
) -> tuple[str, int] | None:
    """Return the most specific schema column that starts ``text``.

    This is a structural helper, not a value matcher.  Longer aliases win over
    shorter overlapping aliases (for example ``project status`` before the bare
    entity word ``project``).  When ``filterable_only`` is true, only columns
    that can sensibly lead a WHERE-style predicate are considered.
    """

    normalized = text.lstrip()
    filterable_columns = {
        "location", "project_name", "project_status",
        "vendor_name", "vendor_category", "contractor_name",
        "material_name", "activity_name", "activity_status",
        "milestone_name", "po_number", "po_status",
        "completion_percentage", "delay_reason",
        "ordered_quantity", "delivered_quantity",
        "performance_rating", "approved_budget", "amount",
        "expense_date", "expense_category", "order_date",
        "expected_delivery_date", "actual_delivery_date",
        "inspection_status", "delivery_status", "unit_price",
        "total_amount", "client_name", "contact_email",
        "specialisation", "standard_cost",
    }

    candidates: list[tuple[int, str]] = []
    for aliases, column_name in _DIRECT_PROJECTION_ALIASES:
        if filterable_only and column_name not in filterable_columns:
            continue
        for alias in aliases:
            alias_match = _find_projection_alias(normalized, alias)
            if alias_match is None or alias_match[0] != 0:
                continue
            candidates.append((alias_match[1], column_name))

    if not candidates:
        return None

    # Longest leading alias wins.  This prevents nested aliases such as
    # ``amount`` from beating ``total amount`` and bare entity nouns from
    # beating qualified fields such as ``project status``.
    end, column_name = max(candidates, key=lambda item: item[0])
    return column_name, end


def _starts_with_another_schema_field(text: str) -> bool:
    """Return True when a connector is followed by another output-like field."""

    remainder = text.lstrip(" ,;/")
    remainder = re.sub(r"^(?:and|or)\s+", "", remainder, flags=re.IGNORECASE)
    return _leading_schema_column_match(remainder, filterable_only=False) is not None


def _with_starts_filter_clause(relation_tail: str) -> bool:
    """Disambiguate output-conjunction WITH from predicate/filter WITH.

    Generic examples::

        show A with B                    -> B is an output
        show A with B and C              -> B/C are outputs
        show A with B = 10               -> B is a filter
        show A, B with B = 10            -> B is output + filter
        show A with B Active             -> B is a shorthand filter

    The function never looks at database values.  It only checks the grammar
    immediately following a schema field, so it remains value-agnostic and
    reusable across tables/columns.
    """

    match = re.match(
        r"with\s+(?:the\s+)?(?P<tail>.*)",
        relation_tail.strip(),
        flags=re.IGNORECASE,
    )
    if match is None:
        return False

    tail = match.group("tail").strip()
    leading_match = _leading_schema_column_match(tail, filterable_only=True)
    if leading_match is None:
        return False

    _column_name, field_end = leading_match
    remainder = tail[field_end:].strip()

    # No value/predicate follows the field: "with B" is an output conjunction.
    if not remainder:
        return False

    # Another schema field joined by AND/OR/comma means an output list:
    # "with B and C" / "with B, C".  Predicate evidence on B would have
    # appeared before that connector and is handled below.
    if re.match(r"^(?:,|and\b|or\b)", remainder, flags=re.IGNORECASE):
        if _starts_with_another_schema_field(remainder):
            return False

    # Structural clauses after the field do not turn that field into a filter.
    # Examples: "with B ordered by C", "with B where C = 10".
    if re.match(
        r"^(?:where\b|whose\b|for\b|of\b|from\b|inside\b|including\b|include\b|"
        r"related\s+to\b|associated\s+with\b|"
        r"(?:order(?:ed)?|sort(?:ed)?|group(?:ed)?|rank(?:ed)?)\s+by\b)",
        remainder,
        flags=re.IGNORECASE,
    ):
        return False

    # Explicit predicate syntax is unambiguous.
    if re.match(
        r"^(?:is\b|is\s+not\b|equals?\b|equal\s+to\b|==|=|!=|<>|>=|<=|>|<|"
        r"like\b|contains?\b|starts?\s+with\b|ends?\s+with\b|"
        r"in\b|not\s+in\b|between\b|not\s+between\b|"
        r"is\s+null\b|is\s+not\s+null\b)",
        remainder,
        flags=re.IGNORECASE,
    ):
        return True

    # A literal/value immediately after the field is natural shorthand for a
    # predicate: "with status Active", "with quantity 80", "with reason 'x'".
    if re.match(r"^(?:[-+]?\d|['\"]|null\b|true\b|false\b)", remainder, flags=re.IGNORECASE):
        return True

    # If the next words begin another known schema field, treat WITH as an
    # output connector rather than assuming the first field owns a text value.
    if _starts_with_another_schema_field(remainder):
        return False

    # Remaining free text after a recognized filterable field is a shorthand
    # value phrase (e.g. "with project status Active" or "with delay reason
    # valve reject").  This does not canonicalize the value; A3/value retrieval
    # remains responsible for that.
    return True


def _prepositional_schema_filter_target_match(relation_tail: str) -> bool:
    """Return True when FOR/OF/WITH begins a controlled schema-field filter.

    Matching is typo tolerant only against the small schema vocabulary.  The
    field must begin immediately after the preposition (optionally ``the``),
    so unrelated prose is not treated as a filter boundary.
    """

    match = re.match(
        r"(?:for|of|with)\s+(?:the\s+)?(?P<tail>.*)",
        relation_tail.strip(),
        flags=re.IGNORECASE,
    )
    if match is None:
        return False

    tail = match.group("tail").strip()
    # Only the leading few words can name the filter field. Keeping this
    # window small prevents distant answer text from matching accidentally.
    leading_words = re.findall(r"[a-z0-9]+", tail.lower())[:4]
    leading = " ".join(leading_words)
    if not leading:
        return False

    filterable_columns = {
        "location", "project_name", "project_status",
        "vendor_name", "vendor_category", "contractor_name",
        "material_name", "activity_name", "activity_status",
        "milestone_name", "po_number", "po_status",
        "completion_percentage", "delay_reason",
        "ordered_quantity", "delivered_quantity",
        "performance_rating", "approved_budget", "amount",
        "expense_date", "expense_category", "order_date",
        "expected_delivery_date", "actual_delivery_date",
    }

    for aliases, column_name in _DIRECT_PROJECTION_ALIASES:
        if column_name not in filterable_columns:
            continue
        for alias in aliases:
            alias_match = _find_projection_alias(leading, alias)
            if alias_match is not None and alias_match[0] == 0:
                return True
    return False


def _resolve_direct_column_owner_table(
    column_name: str,
    normalized_question: str,
    requested_outputs: list[str] | tuple[str, ...] | set[str],
) -> str | None:
    """Resolve the base-table owner for a requested schema column.

    Some live-schema column names are intentionally duplicated across tables.
    ``contact_email`` exists for both vendors and contractors, so a global
    one-column -> one-table mapping is unsafe. Resolve ambiguous ownership from
    the co-requested entity/context and otherwise fail open (no invented table).
    """

    if column_name != "contact_email":
        return _DIRECT_COLUMN_OWNER_TABLES.get(column_name)

    outputs = set(requested_outputs)
    contractor_context = "contractor_name" in outputs
    vendor_context = "vendor_name" in outputs

    # Also consider an explicitly mentioned owner even when its name is only a
    # filter, using the same tiny typo-tolerant schema vocabulary.
    if not contractor_context:
        contractor_context = any(
            _find_projection_alias(normalized_question, alias) is not None
            for alias in ("contractor", "contractor name")
        )
    if not vendor_context:
        vendor_context = any(
            _find_projection_alias(normalized_question, alias) is not None
            for alias in ("vendor", "vendor name")
        )

    if contractor_context and not vendor_context:
        return "contractors"
    if vendor_context and not contractor_context:
        return "vendors"

    # Ambiguous/no owner context: do not force an unrelated relation. Other
    # requested fields or deterministic filters can still establish the table.
    return None


def _detect_numeric_schema_filters(
    question: str,
) -> list[tuple[str, str, str]]:
    """Detect numeric WHERE-style predicates with typo-tolerant schema terms.

    Example: ``orded quantit is 20`` resolves to ``ordered_quantity = 20``.
    The numeric literal is never hard-coded; it is read from the question.
    """

    normalized = _normalize(question.replace("_", " "))
    results: list[tuple[str, str, str]] = []
    comparator_pattern = re.compile(
        r"(?P<operator>is|equals?|equal\s+to|==|=|!=|<>|>=|<=|>|<)\s*"
        r"(?P<value>[-+]?\d+(?:\.\d+)?)\b",
        flags=re.IGNORECASE,
    )
    operator_map = {
        "is": "=",
        "equal": "=",
        "equals": "=",
        "equal to": "=",
        "==": "=",
        "=": "=",
        "!=": "!=",
        "<>": "!=",
        ">=": ">=",
        "<=": "<=",
        ">": ">",
        "<": "<",
    }

    # IDs and numeric/amount/quantity/percentage fields are safe numeric filter
    # candidates. Text/status/name fields remain grounded through the normal
    # value-retrieval path instead of this helper.
    numeric_filter_columns = {
        "project_id", "vendor_id", "material_id", "contractor_id",
        "activity_id", "milestone_id", "po_item_id", "po_id",
        "approved_budget", "amount", "performance_rating", "standard_cost",
        "ordered_quantity", "delivered_quantity", "completion_percentage",
    }

    for comparison in comparator_pattern.finditer(normalized):
        left_text = re.split(r"\b(?:where|whose|and|with)\b|[,;]", normalized[:comparison.start()])[-1].rstrip()
        candidates: list[tuple[int, int, str]] = []

        for aliases, column_name in _DIRECT_PROJECTION_ALIASES:
            if column_name not in numeric_filter_columns:
                continue
            for alias in aliases:
                match = _find_projection_alias(left_text, alias)
                if match is None:
                    continue
                start, end = match
                # Prefer the schema phrase closest to the comparator, then the
                # longer phrase when two aliases end at the same point.
                gap = len(left_text) - end
                if gap > 12:
                    continue
                candidates.append((gap, -(end - start), column_name))

        if not candidates:
            continue

        candidates.sort()
        column_name = candidates[0][2]
        raw_operator = " ".join(comparison.group("operator").lower().split())
        operator = operator_map.get(raw_operator, "=")
        value = comparison.group("value")
        item = (column_name, operator, value)
        if item not in results:
            results.append(item)

    # Natural shorthand often omits ``is``/``=`` after a filter preposition,
    # e.g. ``for completion percentag 72``. Detect this generically against
    # controlled numeric schema fields; the number itself always comes from
    # the user question.
    shorthand_pattern = re.compile(
        r"\b(?:for|of|with)\s+(?P<label>[a-z][a-z0-9_\- ]{0,48}?)\s+"
        r"(?P<value>[-+]?\d+(?:\.\d+)?)\s*%?\b",
        flags=re.IGNORECASE,
    )
    for shorthand in shorthand_pattern.finditer(normalized):
        label = " ".join(shorthand.group("label").split())
        candidates: list[tuple[int, int, str]] = []
        for aliases, column_name in _DIRECT_PROJECTION_ALIASES:
            if column_name not in numeric_filter_columns:
                continue
            for alias in aliases:
                alias_match = _find_projection_alias(label, alias)
                if alias_match is None:
                    continue
                start, end = alias_match
                # The schema phrase must consume the shorthand label rather
                # than matching a distant word inside it.
                if start > 0 or len(label) - end > 2:
                    continue
                candidates.append((start, -(end - start), column_name))

        if not candidates:
            continue
        candidates.sort()
        column_name = candidates[0][2]
        item = (column_name, "=", shorthand.group("value"))
        if item not in results:
            results.append(item)

    return results



def _detect_text_schema_filters(
    question: str,
) -> list[tuple[str, str, str]]:
    """Detect explicit text predicates using typo-tolerant schema labels.

    This is the text sibling of ``_detect_numeric_schema_filters``.  It keeps
    filter values out of the answer projection and prevents phrases such as
    ``for expense catogry is labour`` from being mistaken for a named EPC
    entity.  Both the schema label and the literal come from the user question;
    no database value is hard-coded here.  Exact DB-value grounding is still
    enforced later by the normal Value Retrieval / semantic-validation layer.
    """

    normalized = _normalize(question.replace("_", " "))
    results: list[tuple[str, str, str]] = []

    # Restrict this deterministic parser to text-valued schema concepts.  Name
    # values are still verified against Value Retrieval before SQL is accepted.
    text_filter_columns = {
        "project_name", "project_status", "client_name", "location",
        "vendor_name", "vendor_category", "contact_email",
        "material_name", "contractor_name", "specialisation",
        "activity_name", "activity_status", "delay_reason",
        "milestone_name", "po_number", "po_status",
        "delivery_status", "inspection_status", "expense_category",
        "description",
    }

    pattern = re.compile(
        r"\b(?:for|where|whose|with)\s+"
        r"(?P<label>[a-z][a-z0-9_\- ]{0,56}?)\s+"
        r"(?P<operator>is|equals?|equal\s+to|==|=)\s*"
        r"(?P<value>['\"]?[^,;]+?['\"]?)"
        r"(?=\s+(?:and|then)\b|\s+inside\s+(?:my\s+|the\s+)?database\b|$)",
        flags=re.IGNORECASE,
    )

    for match in pattern.finditer(normalized):
        label = " ".join(match.group("label").split())
        raw_value = match.group("value").strip()
        # Trailing sentence punctuation can sit outside the closing quote
        # ("ElectroTech Systems".), so strip quotes and punctuation together.
        value = raw_value.strip(" '\".?!")
        if not value:
            continue

        candidates: list[tuple[int, int, str]] = []
        for aliases, column_name in _DIRECT_PROJECTION_ALIASES:
            if column_name not in text_filter_columns:
                continue
            for alias in aliases:
                alias_match = _find_projection_alias(label, alias)
                if alias_match is None:
                    continue
                start, end = alias_match
                # The schema label should explain essentially the whole left
                # side; this prevents a distant output word from becoming a
                # filter owner.
                if start > 0 or len(label) - end > 3:
                    continue
                # "contractor id" is the contractor_id column, not a short
                # form of contractor_name.
                leftover = label[end:].split()
                if leftover and leftover[0] in {"id", "ids", "no", "number", "code"}:
                    continue
                candidates.append((start, -(end - start), column_name))

        if not candidates:
            continue
        candidates.sort()
        column_name = candidates[0][2]
        item = (column_name, "=", value)
        if item not in results:
            results.append(item)

    return results


def _explicit_only_projection_scope(question: str) -> str | None:
    """Return the answer-field span governed by an explicit ``only`` modifier.

    ``only`` is a projection operator in questions such as::

        show the project names only for active projects ordered by budget
        show only project names for active projects ordered by budget

    Terms appearing after that output list can still be filters, relationship
    context, grouping keys, or ordering keys.  They must not be promoted into
    the FINAL SELECT merely because they are valid schema columns.

    This is deliberately generic: it operates on the live projection alias
    vocabulary and never hardcodes a project/material/vendor value.
    """

    normalized = _normalize(question.replace("_", " "))
    request_match = re.search(
        r"\b(show|list|display|return|give|get|include|find)\b",
        normalized,
        flags=re.IGNORECASE,
    )
    if request_match is None:
        return None

    request_scope = normalized[request_match.start():]
    only_matches = list(
        re.finditer(r"\bonly\b", request_scope, flags=re.IGNORECASE)
    )
    if not only_matches:
        return None

    def contains_projection_alias(text: str) -> bool:
        for aliases, _column_name in _DIRECT_PROJECTION_ALIASES:
            for alias in aliases:
                if _find_projection_alias(text, alias) is not None:
                    return True
        return False

    # Suffix form: ``show project names only ...``.  Everything after ONLY is
    # context, not another requested output.  This is the most reliable form
    # because at least one recognized output must occur before ONLY.
    for only_match in only_matches:
        before_only = request_scope[:only_match.start()].strip()
        if contains_projection_alias(before_only):
            return before_only

    # Prefix form: ``show only project names ...`` / ``give me only unit price``.
    # Capture the field list following ONLY, then stop at ordinary context
    # boundaries.  ORDER/SORT/GROUP/RANK clauses are especially important:
    # their columns control result presentation but are not answer columns.
    only_match = only_matches[0]
    after_only = request_scope[only_match.end():].strip()
    if not after_only:
        return None

    boundary_patterns = (
        r"\bwhere\b",
        r"\bwhose\b",
        r"\bthat\s+(?:has|have|matches?|satisfies?)\b",
        r"\b(?:for|of|from)\b",
        r"\b(?:order(?:ed)?|sort(?:ed)?|group(?:ed)?|rank(?:ed)?)\s+by\b",
        r"\bin\s+(?:ascending|descending|asc|desc)\s+order\s+(?:by|of)\b",
        r"\binside\s+(?:the\s+)?database\b",
    )
    positions: list[int] = []
    for pattern in boundary_patterns:
        match = re.search(pattern, after_only, flags=re.IGNORECASE)
        if match is not None:
            positions.append(match.start())

    candidate = (
        after_only[:min(positions)] if positions else after_only
    ).strip(" ,.;:-")

    if candidate and contains_projection_alias(candidate):
        return candidate

    return None


def _columns_mentioned_in_scope(scope: str) -> list[str]:
    """Return schema columns explicitly named in a small semantic text span.

    This helper intentionally uses exact alias matching only.  Negation spans
    such as ``do not include project name`` are control language, so fuzzy
    matching arbitrary nearby words would be unsafe.
    """

    matches: list[tuple[int, int, str]] = []
    for aliases, column_name in _DIRECT_PROJECTION_ALIASES:
        for alias in aliases:
            match = re.search(
                rf"\b{re.escape(alias)}\b",
                scope,
                flags=re.IGNORECASE,
            )
            if match is None:
                continue
            matches.append((match.start(), -(match.end() - match.start()), column_name))
            break

    matches.sort()
    ordered: list[str] = []
    for _start, _length, column_name in matches:
        if column_name not in ordered:
            ordered.append(column_name)
    return ordered


def _explicit_requested_projection_scope(question: str) -> str | None:
    """Capture an authoritative explicit output list in correction/follow-up prose.

    Examples of the generic grammar handled here include ``I only requested A,
    B and C`` and ``I asked only for A and B``.  The field list is cut before
    filter/relationship/order context, so a later WHERE-style column cannot
    leak back into SELECT.
    """

    normalized = _normalize(question.replace("_", " "))
    patterns = (
        r"\bonly\s+(?:requested|wanted|needed|required|asked\s+for)\s+",
        r"\b(?:requested|wanted|needed|required|asked\s+for)\s+only\s+",
    )
    start: int | None = None
    for pattern in patterns:
        match = re.search(pattern, normalized, flags=re.IGNORECASE)
        if match is not None:
            start = match.end()
            break
    if start is None:
        return None

    tail = normalized[start:]
    boundary_patterns = (
        r"\bwhere\b",
        r"\bwhose\b",
        r"\bwith\b",
        r"\bfor\s+(?:the\s+)?(?:records?|rows?|entries?)\b",
        r"\brelated\s+to\b",
        r"\bassociated\s+with\b",
        r"\b(?:order(?:ed)?|sort(?:ed)?|group(?:ed)?|rank(?:ed)?)\s+by\b",
        r"\binside\s+(?:my\s+|the\s+)?database\b",
        r"\bwhy\b",
    )
    positions: list[int] = []
    for pattern in boundary_patterns:
        match = re.search(pattern, tail, flags=re.IGNORECASE)
        if match is not None:
            positions.append(match.start())

    candidate = tail[:min(positions)] if positions else tail
    candidate = candidate.strip(" ,.;:-")
    return candidate or None


def detect_negated_projection_columns(question: str) -> set[str]:
    """Return columns the user explicitly says must NOT be shown.

    Negation is treated as a projection role, not as absence of a schema
    mention.  This prevents sentences such as ``I didn't ask for project name``
    from being misread as a positive request merely because ``project name``
    occurs in the text.
    """

    normalized = _normalize(question.replace("_", " "))
    spans: list[str] = []
    patterns = (
        # "I didn't ask for A or B ..."
        r"\b(?:i\s+)?(?:didn['’]?t|did\s+not|do\s+not|don['’]?t)\s+"
        r"(?:ask\s+for|request|want|need|include|show|return|display)\s+"
        r"(?P<body>[^.;?!]+)",
        # "without A/B in the output"
        r"\bwithout(?:\s+(?:including|showing|returning|displaying))?\s+"
        r"(?P<body>[^.;?!]+)",
        # "exclude/omit A and B"
        r"\b(?:exclude|excluding|omit|omitting)\s+(?P<body>[^.;?!]+)",
    )

    for pattern in patterns:
        for match in re.finditer(pattern, normalized, flags=re.IGNORECASE):
            body = match.group("body")
            # Stop a negated span before a later positive correction clause.
            split = re.split(
                r"\b(?:but|however|instead|only\s+requested|only\s+wanted|"
                r"only\s+needed|only\s+asked\s+for|why)\b",
                body,
                maxsplit=1,
                flags=re.IGNORECASE,
            )[0]
            if split.strip():
                spans.append(split.strip())

    excluded: set[str] = set()
    for span in spans:
        excluded.update(_columns_mentioned_in_scope(span))
    return excluded


def detect_filter_role_columns(question: str) -> set[str]:
    """Detect schema columns mentioned in filter-only language.

    This does not invent or canonicalize a database VALUE.  It records only the
    structural role of the schema field so A5 can know that a column belongs in
    WHERE/EXISTS rather than SELECT while Value Retrieval remains authoritative
    for the literal value.
    """

    normalized = _normalize(question.replace("_", " "))
    columns: set[str] = set()
    introducer = re.compile(
        r"\b(?P<introducer>where|whose|with|for|of|related\s+to|associated\s+with)\b\s+(?:the\s+)?",
        flags=re.IGNORECASE,
    )

    for match in introducer.finditer(normalized):
        introducer_name = match.group("introducer").lower()
        if introducer_name == "with":
            # V27: WITH can join requested outputs. Only label its leading
            # schema field as FILTER when predicate/value evidence exists.
            relation_tail = normalized[match.start():]
            if not _with_starts_filter_clause(relation_tail):
                continue

        tail = normalized[match.end():]
        # The filter field must occur close to the clause introducer.  Limiting
        # the window prevents unrelated later answer words from being promoted.
        words = list(re.finditer(r"[a-z0-9]+", tail.lower()))[:6]
        if not words:
            continue
        leading = tail[:words[-1].end()]

        candidates: list[tuple[int, int, str]] = []
        for aliases, column_name in _DIRECT_PROJECTION_ALIASES:
            for alias in aliases:
                alias_match = _find_projection_alias(leading, alias)
                if alias_match is None:
                    continue
                start, end = alias_match
                # Schema label should begin the clause (allowing generic row
                # nouns such as "records with" to be skipped by the nested WITH
                # match rather than matching a distant term here).
                if start > 2:
                    continue
                candidates.append((start, -(end - start), column_name))

        if candidates:
            candidates.sort()
            columns.add(candidates[0][2])

    return columns


def detect_direct_projection_columns(question: str) -> list[str]:
    """Return explicitly requested output columns in user-specified order.

    The parser considers both the normal SHOW/LIST answer scope and any
    trailing INCLUDE/INCLUDING projection list that appears after a WHOSE/WHERE
    condition.  Bare entity nouns are accepted only inside these explicit
    output scopes, which avoids turning filter-only mentions into answer fields.

    Short date labels such as ``expected date`` and ``actual date`` are mapped
    to delivery dates only when the question itself is clearly about delivery
    or purchase-order-item delivery.  This prevents a generic ``actual date``
    phrase in another domain from being silently treated as a delivery field.
    """

    from app.database.project_profile import is_wrench_schema
    if is_wrench_schema():
        from app.alpha_sql.wrench_contract import build_intent
        return build_intent(question).requested_output_order


    # Coordinated labels retain the same schema owner (names and statuses).
    from app.alpha_sql.entity_contract import entity_catalog
    for table, column in entity_catalog():
        prefix=column.removesuffix('_name').replace('_',' ')
        question=re.sub(rf"\b{re.escape(prefix)}\s+names?\s+and\s+statuses\b",f"{prefix} names and {prefix} status",question,flags=re.I)
    question=re.sub(r"\balong\s+with\b", "including",question,flags=re.I)
    only_scope = (
        _explicit_requested_projection_scope(question)
        or _explicit_only_projection_scope(question)
    )
    scopes = [only_scope] if only_scope else _direct_output_scopes(question)
    if not scopes:
        return []

    normalized_question = _normalize(question.replace("_", " "))
    material_context = bool(
        re.search(r"\bmaterials?\b", normalized_question, flags=re.IGNORECASE)
    )
    project_context = bool(
        re.search(r"\bprojects?\b", normalized_question, flags=re.IGNORECASE)
    )
    delivery_context = bool(
        re.search(
            r"\b(?:deliver(?:y|ies|ed)|purchase[-\s]+order\s+items?|po\s+items?)\b",
            normalized_question,
            flags=re.IGNORECASE,
        )
    )

    ordered: list[str] = []

    for scope in scopes:
        matches: list[tuple[int, int, str]] = []

        for aliases, column_name in _DIRECT_PROJECTION_ALIASES:
            best: tuple[int, int, str] | None = None
            for alias in aliases:
                alias_match = _find_projection_alias(scope, alias)
                if alias_match is None:
                    continue
                match_start, match_end = alias_match

                # Bare entity nouns are useful output shorthand in phrases such
                # as "show project, contractor, activity and milestone", but the
                # same words can identify a filter target after a preposition,
                # e.g. "give planned and actual dates for project Gamma".  Do
                # not let a target entity leak into the SELECT projection.
                if alias in {
                    "project", "projects",
                    "contractor", "contractors",
                    "activity", "activities",
                    "milestone", "milestones",
                }:
                    before = scope[:match_start]
                    if re.search(r"\b(?:for|of)\s+(?:the\s+)?$", before, flags=re.IGNORECASE):
                        continue
                    # Do not treat the bare entity token nested inside a more
                    # specific field phrase as a second output.  For example,
                    # ``activity id`` means activity_id, not activity_id +
                    # activity_name; the same rule applies to project id/status
                    # and other qualified entity fields.
                    after = scope[match_end:]
                    from app.alpha_sql.table_contract import contract_schema
                    prefix = alias.rstrip('s') + '_'
                    suffixes = [name[len(prefix):].replace('_',' ') for name in contract_schema()['tables'] if name.startswith(prefix)]
                    if any(re.match(r"\s+"+re.escape(suffix)+r"\b",after,re.I) for suffix in suffixes):
                        continue
                    if re.match(
                        r"\s+(?:ids?|names?|status|category|rating|email|"
                        r"specialisation|specialization|percentage|reason)\b",
                        after,
                        flags=re.IGNORECASE,
                    ):
                        continue

                candidate = (
                    match_start,
                    -(match_end - match_start),
                    column_name,
                )
                if best is None or candidate < best:
                    best = candidate
            if best is not None:
                matches.append(best)

        # V26: when one recognized schema label is fully contained inside a
        # longer recognized label at the same position, keep the longer label.
        # Example: ``total amount`` must not also create a second generic
        # ``amount`` output. This is structural overlap resolution, not a
        # question-specific exception. Contextual multi-output shorthand added
        # below (planned/actual date pairs) is intentionally handled afterward.
        if matches:
            resolved_alias_matches: list[tuple[int, int, str]] = []
            for candidate in sorted(matches):
                start, neg_length, _column = candidate
                end = start + (-neg_length)
                contained = False
                for kept_start, kept_neg_length, _kept_column in resolved_alias_matches:
                    kept_end = kept_start + (-kept_neg_length)
                    if kept_start <= start and end <= kept_end:
                        contained = True
                        break
                if not contained:
                    resolved_alias_matches.append(candidate)
            matches = resolved_alias_matches

        # "correct name" is common in typo-correction material lookups, e.g.
        # "show its material id and correct name".  Bind it to material_name
        # only when the question is clearly about a material and the same output
        # scope explicitly asks for a material id; this avoids treating a bare
        # ambiguous "correct name" as an arbitrary entity name.
        if material_context and re.search(
            r"\bmaterial\s+ids?\b",
            scope,
            flags=re.IGNORECASE,
        ):
            correct_name_match = re.search(
                r"\bcorrect\s+(?:material\s+)?name\b",
                scope,
                flags=re.IGNORECASE,
            )
            if correct_name_match is not None:
                matches.append(
                    (
                        correct_name_match.start(),
                        -(correct_name_match.end() - correct_name_match.start()),
                        "material_name",
                    )
                )

        # Contextual coordinated date shorthand.  Project-level end dates and
        # milestone schedule dates are different schema concepts:
        #   - "planned/actual END (or completion) dates" -> projects.*_end_date
        #   - bare "planned and actual dates for project X" -> milestone rows
        #     (project_milestones.planned_date / actual_date), with milestone_name
        #     included so multiple returned dates are intelligible.
        # Do not silently convert a bare date pair into project end dates.
        if project_context:
            project_pair = re.search(
                r"\bplanned(?P<planned_qual>\s+(?:end|completion))?\s*"
                r"(?:and|&|vs\.?|versus|/)\s*actual"
                r"(?P<actual_qual>\s+(?:end|completion))?\s+dates?\b",
                scope,
                flags=re.IGNORECASE,
            )
            repeated_pair = re.search(
                r"\bplanned\s+date\s*(?:and|&|vs\.?|versus|/)\s*"
                r"actual\s+date\b",
                scope,
                flags=re.IGNORECASE,
            )

            if project_pair is not None:
                explicit_project_end = bool(
                    project_pair.group("planned_qual")
                    or project_pair.group("actual_qual")
                )
                if explicit_project_end:
                    matches.append((project_pair.start(), -len(project_pair.group(0)), "planned_end_date"))
                    matches.append((project_pair.start() + 1, -len(project_pair.group(0)), "actual_end_date"))
                else:
                    matches.append((project_pair.start(), -len(project_pair.group(0)), "milestone_name"))
                    matches.append((project_pair.start() + 1, -len(project_pair.group(0)), "planned_date"))
                    matches.append((project_pair.start() + 2, -len(project_pair.group(0)), "actual_date"))
            elif repeated_pair is not None:
                matches.append((repeated_pair.start(), -len(repeated_pair.group(0)), "milestone_name"))
                matches.append((repeated_pair.start() + 1, -len(repeated_pair.group(0)), "planned_date"))
                matches.append((repeated_pair.start() + 2, -len(repeated_pair.group(0)), "actual_date"))

        if delivery_context:
            delivery_pair = re.search(
                r"\bexpected\s*(?:and|&|vs\.?|versus|/)\s*actual"
                r"(?:\s+delivery)?\s+dates?\b",
                scope,
                flags=re.IGNORECASE,
            )
            if delivery_pair is not None:
                matches.append((delivery_pair.start(), -len(delivery_pair.group(0)), "expected_delivery_date"))
                matches.append((delivery_pair.start() + 1, -len(delivery_pair.group(0)), "actual_delivery_date"))

        # Contextual short forms used naturally in delivery questions.
        if delivery_context:
            expected_match = re.search(
                r"\bexpected\s+date\b",
                scope,
                flags=re.IGNORECASE,
            )
            if expected_match is not None:
                matches.append(
                    (
                        expected_match.start(),
                        -(expected_match.end() - expected_match.start()),
                        "expected_delivery_date",
                    )
                )

            actual_match = re.search(
                r"\bactual\s+date\b",
                scope,
                flags=re.IGNORECASE,
            )
            if actual_match is not None:
                matches.append(
                    (
                        actual_match.start(),
                        -(actual_match.end() - actual_match.start()),
                        "actual_delivery_date",
                    )
                )

        # In PO-header context, a bare "delivery date" means the PO's expected
        # delivery date unless the user explicitly says actual delivery date.
        # Fuzzy matching handles forms such as "delivy date" without enumerating
        # typo spellings.
        po_header_context = bool(
            _find_projection_alias(scope, "po status")
            or _find_projection_alias(scope, "order date")
            or re.search(r"\bpurchase\s+orders?\b", scope, flags=re.IGNORECASE)
        )
        if po_header_context:
            bare_delivery_match = _find_projection_alias(scope, "delivery date")
            actual_delivery_match = _find_projection_alias(scope, "actual delivery date")
            expected_delivery_match = _find_projection_alias(scope, "expected delivery date")
            if (
                bare_delivery_match is not None
                and actual_delivery_match is None
                and expected_delivery_match is None
            ):
                start, end = bare_delivery_match
                matches.append((start, -(end - start), "expected_delivery_date"))

        matches.sort()

        for _position, _neg_length, column_name in matches:
            if column_name not in ordered:
                ordered.append(column_name)

    # "average completion percentage" is one derived output phrase.  Do not
    # also infer the nested shorter phrase "completion percentage" as a second
    # raw output requirement.
    if (
        "average_completion_percentage" in ordered
        and "completion_percentage" in ordered
    ):
        ordered.remove("completion_percentage")

    # V26: explicit negative projection language wins over a mere schema-word
    # occurrence. The column can still be used later as a FILTER/JOIN/ORDER
    # dependency; it is removed only from the user-visible answer list.
    negated_outputs = detect_negated_projection_columns(question)
    if negated_outputs:
        ordered = [column for column in ordered if column not in negated_outputs]

    return ordered


def _detect_project_expense_vendor_bundle(
    question: str,
) -> tuple[str, str, str] | None:
    """Detect the project_id + expense amount + vendor_id filter bundle.

    The same three filters can drive either an all-values answer or a selective
    projection. The detector is tolerant of common spelling variants seen in
    chat, including ``expence amont`` as well as ``expense amount``.
    """

    q = _normalize(question)

    project_match = re.search(
        r"\bproject[_\s]*id\b\s*(?:=|==|is|equals?|of)?\s*"
        r"(?P<value>\d+)\b",
        q,
        flags=re.IGNORECASE,
    )

    amount_match = re.search(
        r"\b(?:expense|expence|expenditure|cost)\s+"
        r"(?:amount|amont|value)\b\s*(?:=|==|is|equals?|of)?\s*"
        r"(?P<value>\d+(?:\.\d+)?)\b",
        q,
        flags=re.IGNORECASE,
    )

    vendor_match = re.search(
        r"\bvendor[_\s]*id\b\s*(?:=|==|is|equals?|of)?\s*"
        r"(?P<value>\d+)\b",
        q,
        flags=re.IGNORECASE,
    )

    if not (project_match and amount_match and vendor_match):
        return None

    return (
        project_match.group("value"),
        amount_match.group("value"),
        vendor_match.group("value"),
    )

def _detect_schema_wide_column_lookup(
    question: str,
) -> tuple[str, str, str, bool] | None:
    """Detect requests to search every table that owns a filtered column.

    Example:
        show me all values of tables column values whose project_id is 1

    Returns:
        (column, operator, value, value_is_text)

    Explicitly named table requests are intentionally excluded. They continue
    to use the existing multi-table wildcard JOIN contract.
    """

    q = _normalize(question)

    if not _is_full_row_wildcard_request(q):
        return None

    if _detect_full_row_tables(q):
        return None

    if not _has(
        q,
        r"\b(?:all\s+)?tables?\b|\bacross\s+(?:the\s+)?database\b|"
        r"\bevery\s+table\b|\ball\s+database\s+tables\b",
    ):
        return None

    # Accept SQL-like "=" and natural-language "is"/"equals".
    # The identifier must look like a real SQL column name.
    match = re.search(
        r"\b(?P<column>[a-zA-Z_][a-zA-Z0-9_]*)\s*"
        r"(?P<operator>=|==|\bis\b|\bequals?\b)\s*"
        r"(?P<value>"
        r"'[^']*'|\"[^\"]*\"|-?\d+(?:\.\d+)?|[a-zA-Z][a-zA-Z0-9_.-]*"
        r")",
        question,
        flags=re.IGNORECASE,
    )

    if match is None:
        return None

    column = match.group("column").strip().lower()
    raw_operator = match.group("operator").strip().lower()
    raw_value = match.group("value").strip()

    operator = "=" if raw_operator in {"=", "==", "is", "equal", "equals"} else "="

    value_is_text = (
        (raw_value.startswith("'") and raw_value.endswith("'"))
        or (raw_value.startswith('"') and raw_value.endswith('"'))
        or re.fullmatch(r"-?\d+(?:\.\d+)?", raw_value) is None
    )

    if (
        (raw_value.startswith("'") and raw_value.endswith("'"))
        or (raw_value.startswith('"') and raw_value.endswith('"'))
    ):
        value = raw_value[1:-1]
    else:
        value = raw_value

    return column, operator, value, value_is_text

def _detect_project_date_scope(question: str) -> str | None:
    """Resolve project date wording to project-end vs milestone schedule scope.

    Returns:
        "project_end" for explicit end/completion date wording.
        "milestone" for bare planned/actual date pairs in project context.
        None when this rule does not apply.
    """

    q = _normalize(question.replace("_", " "))
    if not _contains_project_topic(q):
        return None

    explicit_end_pair = re.search(
        r"\bplanned(?P<planned_qual>\s+(?:end|completion))?\s*"
        r"(?:and|&|vs\.?|versus|/)\s*actual"
        r"(?P<actual_qual>\s+(?:end|completion))?\s+dates?\b",
        q,
        flags=re.IGNORECASE,
    )
    if explicit_end_pair is not None:
        if explicit_end_pair.group("planned_qual") or explicit_end_pair.group("actual_qual"):
            return "project_end"
        return "milestone"

    if re.search(
        r"\bplanned\s+date\s*(?:and|&|vs\.?|versus|/)\s*actual\s+date\b",
        q,
        flags=re.IGNORECASE,
    ):
        return "milestone"

    # Fully spelled explicit project end-date pairs should remain project-level.
    if (
        re.search(r"\bplanned\s+(?:end|completion)\s+date\b", q)
        and re.search(r"\bactual\s+(?:end|completion)\s+date\b", q)
    ):
        return "project_end"

    return None



def _requests_scoped_relationship_integrity(question: str) -> bool:
    """Detect possessive/relationship wording that claims entity-specific data.

    This is intentionally schema-agnostic.  The semantic validator later uses
    live foreign keys to decide whether the requested relationship is actually
    supported at that scope.
    """

    q = _normalize(question)
    return bool(
        _has(
            q,
            r"\b(?:its|their|his|her)\b|"
            r"\b(?:related|linked|associated)\s+(?:to|with)\b|"
            r"\bbelong(?:s|ing)?\s+to\b|"
            r"\bused\s+(?:by|for)\b|"
            r"\bfor\s+(?:this|that)\s+(?:specific\s+)?"
            r"(?:record|entity|item|activity|project|vendor|material|"
            r"contractor|purchase\s+order)\b",
        )
    )


def _requests_peer_comparison(question: str) -> bool:
    """Detect explicit target-vs-peer comparison wording."""

    q = _normalize(question)
    return bool(
        _has(q, r"\bcompar(?:e|ed|ing|ison)\b")
        and _has(
            q,
            r"\b(?:the\s+)?rest\b|"
            r"\bothers?\b|"
            r"\bother\s+(?:rows?|items?|activities|projects|vendors|"
            r"materials|contractors|orders?)\b|"
            r"\bpeers?\b",
        )
    )


def detect_relational_detail_outputs(question: str) -> set[str]:
    """Infer answer fields from natural relationship-detail phrasing.

    The normal projection parser is intentionally conservative and focuses on
    explicit SHOW/LIST output scopes.  Compound questions also use natural
    forms such as "its contractor", "materials used", "the purchase order",
    and "its progress".  These are answer requests, not filter values.
    """

    q = _normalize(question.replace("_", " "))
    outputs: set[str] = set()

    if _has(
        q,
        r"\bmaterials?\s+used\b|"
        r"\b(?:its|their)\s+materials?\b|"
        r"\bmaterials?\s+(?:related|linked|associated)\s+(?:to|with)\b",
    ):
        outputs.add("material_name")

    if _has(
        q,
        r"\b(?:its|their)\s+contractors?\b|"
        r"\bcontractors?\s+(?:for|of)\s+(?:this|that|the)\b",
    ):
        outputs.add("contractor_name")

    if _has(
        q,
        r"\b(?:its|their|the)\s+(?:purchase|purchace)\s+orders?\b|"
        r"\b(?:its|their|the)\s+po\b|"
        r"\b(?:purchase|purchace)\s+orders?\s+"
        r"(?:number|numbers|details?)\b",
    ):
        outputs.add("po_number")

    if _has(
        q,
        r"\b(?:its|their)\s+progress\b|"
        r"\bprogress\s+(?:of|for)\b|"
        r"\bcompletion\s+percent(?:age)?\b",
    ):
        outputs.add("completion_percentage")

    # A peer comparison needs peer identity plus the progress metric when the
    # comparison is explicitly framed around activity/progress semantics.
    if _requests_peer_comparison(question) and _has(
        q,
        r"\b(?:construction\s+)?activit(?:y|ies)\b|\bprogress\b",
    ):
        outputs.update({"activity_name", "completion_percentage"})

    return outputs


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
            column
            for column in intent.requested_output_order
            if column not in excluded
        ]

    # Every return path retains later explicit output clauses.
    intent.required_output_columns.update(detect_direct_projection_columns(intent.question))
    intent.required_output_columns.update(detect_relational_detail_outputs(" ".join(_direct_output_scopes(intent.question))))
    if intent.require_exact_direct_projection:
        intent.exact_direct_output_columns += [c for c in sorted(intent.required_output_columns) if c not in intent.exact_direct_output_columns]
    intent.required_output_columns.difference_update(intent.negated_output_columns)
    from app.alpha_sql.contract_completion import complete_predicates
    complete_predicates(intent)
    if 'activity_name' in detect_direct_projection_columns(intent.question):
        intent.require_distinct_projects = False
    intent.entity_filters = extract_entity_filters(intent.question, intent.required_filters)
    from app.alpha_sql.derived_contract import populate_derived_outputs
    populate_derived_outputs(intent)
    if intent.derived_outputs and ',' in intent.question and re.search(r"\b(show|list|give|display)\b",intent.question,re.I) and not (intent.require_full_row_wildcard or intent.require_scoped_relationship_integrity or intent.require_aggregate_ranking):
        from app.alpha_sql.table_contract import contract_schema
        physical={c['column_name'] for info in contract_schema()['tables'].values() for c in info['columns']}
        explicit=set(detect_direct_projection_columns(intent.question)) | detect_relational_detail_outputs(" ".join(_direct_output_scopes(intent.question)))
        intent.required_output_columns.difference_update(physical-explicit)
        intent.require_exact_direct_projection=True
        intent.exact_direct_output_columns=sorted(intent.required_output_columns)
    from app.alpha_sql.semantic_contract import populate_structured_contract
    populate_structured_contract(intent)
    from app.alpha_sql.table_contract import derive_table_contract
    return derive_table_contract(intent)


def build_question_intent(question: str) -> QuestionIntent:
    active = _active_contract.get()
    if active is not None and active.question == question:
        return active
    return _build_question_intent(question)


def _build_question_intent(question: str) -> QuestionIntent:

    from app.database.project_profile import is_wrench_schema
    if is_wrench_schema():
        from app.alpha_sql.wrench_contract import build_intent
        return build_intent(question)

    clean_question = _strip_terminal_ui_role_artifact(question)
    q = re.sub(r"\bat\s+(?:least|most)\s+(?:one|\d+)\b", "", _normalize(clean_question))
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
    full_row_table = (
        next(iter(full_row_tables))
        if len(full_row_tables) == 1
        else None
    )

    # ------------------------------------------------------------------
    # SQLite metadata: list the user-created database table names.
    # ------------------------------------------------------------------
    if database_table_listing:
        intent.require_database_table_listing = True
        intent.required_output_columns.add("name")
        intent.required_filters.append(
            FilterRequirement("type", "=", "table")
        )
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
        generic_delivery_topic
        and not expected_delivery_date_requested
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

    if _has(q, r"\b(construction\s+activities|construction\s+activity|activities|activity)\b"):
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
            not direct_projection_columns
            or "project_name" in direct_projection_columns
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
        _has(q, r"\bmaterial[_\s]+ids?\b")
        and not _has(q, r"\bmaterial\s+names?\b")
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
            or _has(q, r"\bpurchase\s+orders?\b[\s\S]*\b(associated|details?|along\s+with)\b")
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
    active_project_phrase = _has(q, r"\bactive\s+projects?\b|\bcurrently\s+active\s+projects?\b")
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
        intent.required_filters.append(FilterRequirement("project_status", "=", "Active"))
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
    if project_topic and _has(q, r"\b(behind\s+schedule|delayed\s+projects?|projects?\s+delayed)\b"):
        intent.required_tables.update({"projects", "construction_activities"})
        intent.required_output_columns.add("project_name")
        intent.required_filters.append(FilterRequirement("activity_status", "=", "Delayed"))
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
        intent.required_output_columns.update({"po_number", "vendor_name", "project_name"})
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
            {"vendors", "purchase_orders", "projects", "purchase_order_items", "materials"}
        )
        intent.allowed_tables = set(intent.required_tables)
        intent.required_output_columns.update(
            {"vendor_name", "performance_rating", "po_number", "project_name", "material_name"}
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
        per_project_total
        or total_expense_requested
        or ranked_highest_expense
        or ranked_lowest_expense
        or percentage_threshold is not None
        or budget_percentage_phrase
    ) and project_topic and expense_topic:
        intent.required_tables.update({"projects", "project_expenses"})
        intent.require_sum_expenses = True
        intent.require_group_by_project = True
        if intent.allowed_tables is None:
            intent.allowed_tables = {"projects", "project_expenses"}

    if per_project_total:
        intent.required_output_columns.update({"project_name", "total_expenses"})
        intent.require_left_join_project_expenses = True
        intent.require_zero_for_missing_expenses = True

    if (
        per_project_total
        and _has(q, r"\bapproved\s+budget\b")
    ):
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

        intent.required_tables.update({"projects", "purchase_orders", "project_expenses"})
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
        intent.required_output_columns.update(
            {"project_name", "difference"}
        )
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
