"""Intent data model: ``FilterRequirement`` and the ``QuestionIntent`` dataclass
(its ``to_prompt`` renderer lives in ``intent.render``). Used by the intent
pipeline and, via the ``question_intent`` facade, by the semantic validator.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from app.alpha_sql.intent.render import render_intent_prompt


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
        """Render this contract as LLM prompt text (see ``intent.render``)."""
        return render_intent_prompt(self)
