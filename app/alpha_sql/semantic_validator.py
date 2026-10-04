"""Facade kept during refactoring Phase 4; removed in step 4.9. Import from app.alpha_sql.validation instead."""

from __future__ import annotations

# Unused here; kept so importing this module still loads query_planner as before.
from app.alpha_sql.query_planner import build_query_plan  # noqa: F401
from app.alpha_sql.validation.quality import (  # noqa: F401
    calculate_semantic_quality,
)
from app.alpha_sql.validation.rules.contract_budget import (  # noqa: F401
    _validate_po_expense_preaggregation,
)
from app.alpha_sql.validation.rules.filters import (  # noqa: F401
    extract_filter_requirements,
)
from app.alpha_sql.validation.rules.joins import (  # noqa: F401
    detect_required_topic_tables,
    validate_join_on_clause_coverage,
    validate_join_relationships,
    validate_question_topic_alignment,
    validate_tautological_column_comparisons,
)
from app.alpha_sql.validation.rules.projection import (  # noqa: F401
    build_project_expense_vendor_projection_sql,
    detect_direct_requested_output_columns,
    detect_required_identifier_columns,
)
from app.alpha_sql.validation.rules.schema_lookup import (  # noqa: F401
    build_schema_wide_column_lookup_sql,
    build_schema_wide_column_lookup_statements,
    get_schema_wide_lookup_owner_tables,
)
from app.alpha_sql.validation.rules.scope import (  # noqa: F401
    build_relationship_scope_contract,
)
from app.alpha_sql.validation.rules.wildcards import (  # noqa: F401
    build_full_row_wildcard_constraint,
    force_full_row_wildcard_projection,
    infer_full_row_wildcard_table,
    infer_full_row_wildcard_tables,
)
from app.alpha_sql.validation.sql_relations import (  # noqa: F401
    extract_cte_relation_sources,
    extract_derived_relation_sources,
    extract_qualified_column_equalities,
)
from app.alpha_sql.validation.sql_structure import (  # noqa: F401
    extract_cte_names,
    extract_derived_selected_output_aliases,
    extract_group_by_clause,
    extract_order_by_clause,
    extract_referenced_tables,
    extract_select_clause,
    extract_simple_selected_columns,
    extract_table_aliases,
    extract_where_clause,
    normalize_select_expression,
    normalize_sql_fragment,
    split_select_expressions,
    strip_table_qualifier,
)
from app.alpha_sql.validation.validator import (  # noqa: F401
    validate_sql_semantics,
)
