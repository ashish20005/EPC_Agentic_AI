"""Intent data model: ``FilterRequirement`` and the ``QuestionIntent`` dataclass
(including its ``to_prompt`` renderer). Used by the intent pipeline and, via
the ``question_intent`` facade, by the semantic validator.
"""

from __future__ import annotations

from dataclasses import dataclass, field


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
            self.required_tables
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

        if self.required_tables:
            lines.append(
                "Required tables: " + ", ".join(sorted(self.required_tables)) + "."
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
            ordered_outputs = self.exact_direct_output_columns or sorted(
                self.required_output_columns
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
                "multiply rows. The backend will normalize this request into one "
                "read-only UNION ALL result containing source_table and row_json, "
                "with every row_json built from every live column of its source "
                "table."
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
            ordered_outputs = self.requested_output_order or sorted(
                self.required_output_columns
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
                wildcard_list = ", ".join(f"{table}.*" for table in ordered_tables)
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
            lines.append("Aggregate project spending separately by project.")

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

        if (
            self.require_budget_percentage_output
            or self.require_correct_budget_percentage_direction
        ):
            lines.append(
                "Budget percentage direction is mandatory: percentage_spent = total_expenses * 100.0 / approved_budget. Never calculate approved_budget / total_expenses."
            )

        if self.rank_by_budget_percentage:
            lines.append(
                "Rank projects by percentage_spent, not by absolute total_expenses."
            )

        if self.require_distinct_projects:
            lines.append("Return each matching project once.")

        if self.forbid_unrequested_entity_name_filters:
            lines.append("Do not invent project/vendor/material/activity name filters.")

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
