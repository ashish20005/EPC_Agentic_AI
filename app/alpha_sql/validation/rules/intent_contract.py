"""Question-intent contract rule: runs every contract check for a QuestionIntent.

Holds the table/filter/exact-projection checks and the dispatcher
validate_question_intent_contract. Used by validator.py.
"""

from __future__ import annotations

import re

from app.alpha_sql.intent.model import QuestionIntent
from app.alpha_sql.intent.pipeline import build_question_intent
from app.alpha_sql.validation.result_columns import _final_result_column_names
from app.alpha_sql.validation.rules.contract_aggregation import (
    _validate_contract_expense_aggregation,
    _validate_generic_aggregate_ranking,
)
from app.alpha_sql.validation.rules.contract_budget import (
    _validate_budget_percentage_ranking_stage,
    _validate_contract_budget_ratio,
    _validate_contract_distinct_projects,
    _validate_contract_percentage_output,
    _validate_correct_budget_percentage_direction,
    _validate_po_expense_preaggregation,
    _validate_remaining_budget,
    _validate_top_expense_categories,
)
from app.alpha_sql.validation.rules.contract_listing import (
    _validate_contractor_completion_projection_grain,
    _validate_database_table_listing,
    _validate_explicit_year_temporal_contract,
    _validate_project_expense_row_listing,
)
from app.alpha_sql.validation.rules.contract_procurement import (
    _validate_current_delivery_problem,
    _validate_lowest_vendor_active_stage,
    _validate_material_delivery_balance,
    _validate_po_contractor_vendor_context,
)
from app.alpha_sql.validation.sql_structure import (
    extract_referenced_tables,
    extract_simple_selected_columns,
    extract_where_clause,
    normalize_sql_fragment,
)


def _sql_has_required_filter(
    sql: str,
    column: str,
    operator: str,
    value: str,
    *,
    value_is_text: bool,
) -> bool:
    normalized_sql = normalize_sql_fragment(sql)
    bare_column = column.split(".")[-1]
    qualified_column = rf"(?:[a-z_][a-z0-9_]*\.)?{re.escape(bare_column)}"
    operator_pattern = re.escape(operator)

    if value_is_text:
        value_pattern = re.escape(value.lower())
        return bool(
            re.search(
                rf"\b{qualified_column}\s*{operator_pattern}\s*['\"]{value_pattern}['\"]",
                normalized_sql,
                flags=re.IGNORECASE,
            )
        )

    return bool(
        re.search(
            rf"\b{qualified_column}\s*{operator_pattern}\s*{re.escape(value)}\b",
            normalized_sql,
            flags=re.IGNORECASE,
        )
    )


def _validate_contract_tables(sql: str, intent: QuestionIntent) -> list[str]:
    referenced = extract_referenced_tables(sql)
    errors: list[str] = []

    for table in sorted(intent.required_tables):
        if table not in referenced:
            errors.append(
                f"The question-intent contract requires table {table}, but the SQL does not use it."
            )

    if intent.allowed_tables is not None:
        extras = sorted(referenced - intent.allowed_tables)
        if extras:
            errors.append(
                "The SQL adds unrelated table(s) that are not needed for this question: "
                + ", ".join(extras)
                + ". Remove them to avoid row multiplication/fan-out errors."
            )

    return errors


def _validate_contract_filters(sql: str, intent: QuestionIntent) -> list[str]:
    errors: list[str] = []

    for requirement in intent.required_filters:
        if not _sql_has_required_filter(
            sql,
            requirement.column,
            requirement.operator,
            requirement.value,
            value_is_text=requirement.value_is_text,
        ):
            errors.append(
                "The SQL is missing the required grounded filter: "
                + requirement.to_sql_hint()
                + "."
            )

    if intent.forbid_unrequested_entity_name_filters:
        where_clause = normalize_sql_fragment(extract_where_clause(sql))
        if re.search(
            r"\b(project_name|vendor_name|material_name|activity_name|milestone_name)\s*=\s*['\"]",
            where_clause,
        ):
            errors.append(
                "The SQL invents an entity-name filter even though the user did not request a specific entity."
            )

    if intent.forbid_unrequested_filters:
        where_clause = normalize_sql_fragment(extract_where_clause(sql))
        has_having = re.search(r"\bhaving\b", normalize_sql_fragment(sql)) is not None
        if where_clause or has_having:
            errors.append(
                "The user requested all rows without a filter, but the SQL adds a WHERE/HAVING condition."
            )

    return errors


def _validate_exact_direct_projection(
    sql: str,
    intent: QuestionIntent,
) -> list[str]:
    """Require exactly the fields explicitly requested for selective answers.

    This is intentionally about the FINAL answer projection only. Filter/join
    columns remain free to appear in WHERE/ON/EXISTS/GROUP BY as needed.
    """

    if not intent.require_exact_direct_projection:
        return []

    expected_order = list(intent.exact_direct_output_columns)
    expected = set(expected_order)
    if not expected:
        return []

    final_columns = _final_result_column_names(sql)
    if not final_columns:
        # Fall back to the simple parser for ordinary SELECTs if CTE resolution
        # cannot infer the final schema.
        final_columns = set(extract_simple_selected_columns(sql))

    errors: list[str] = []
    if "*" in final_columns:
        errors.append(
            "Exact selective projection error: the user named specific output "
            "fields, so SELECT * is not allowed. Return only: "
            + ", ".join(expected_order)
            + "."
        )
        return errors

    missing = sorted(expected - final_columns)
    extras = sorted(final_columns - expected)

    if missing:
        errors.append(
            "Exact selective projection error: the final SELECT is missing "
            "requested output field(s): " + ", ".join(missing) + "."
        )

    if extras:
        errors.append(
            "Exact selective projection error: the final SELECT exposes "
            "unrequested output field(s): " + ", ".join(extras) + ". "
            "Keep filter/join fields internal and do not add identity columns "
            "unless the user explicitly requested them."
        )

    return errors


def validate_question_intent_contract(sql: str, question: str) -> list[str]:
    """Validate high-confidence semantics extracted directly from the question."""

    intent = build_question_intent(question)
    if not intent.has_contract:
        return []

    errors: list[str] = []
    errors.extend(_validate_database_table_listing(sql, intent))
    errors.extend(_validate_contract_tables(sql, intent))
    errors.extend(_validate_contract_filters(sql, intent))
    errors.extend(_validate_exact_direct_projection(sql, intent))
    errors.extend(_validate_explicit_year_temporal_contract(sql, intent))
    errors.extend(_validate_project_expense_row_listing(sql, intent))
    errors.extend(_validate_contract_expense_aggregation(sql, intent))
    errors.extend(_validate_generic_aggregate_ranking(sql, intent))
    errors.extend(_validate_contract_budget_ratio(sql, intent))
    errors.extend(_validate_contract_percentage_output(sql, intent))
    errors.extend(_validate_correct_budget_percentage_direction(sql, intent))
    errors.extend(_validate_budget_percentage_ranking_stage(sql, intent))
    errors.extend(_validate_top_expense_categories(sql, intent))
    errors.extend(_validate_remaining_budget(sql, intent))
    errors.extend(_validate_current_delivery_problem(sql, intent))
    errors.extend(_validate_material_delivery_balance(sql, intent))
    errors.extend(_validate_po_expense_preaggregation(sql, intent))
    errors.extend(_validate_lowest_vendor_active_stage(sql, intent))
    errors.extend(_validate_po_contractor_vendor_context(sql, intent))
    errors.extend(_validate_contract_distinct_projects(sql, intent))
    errors.extend(_validate_contractor_completion_projection_grain(sql, question))
    return errors
