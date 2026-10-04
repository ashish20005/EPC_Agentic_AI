"""validate_sql_semantics: runs every semantic rule and builds the result.

Defines SQLSemanticValidationResult. Used by reward.py, action_executor.py and
research/ (via the semantic_validator facade).
"""

from __future__ import annotations

from dataclasses import dataclass, field

from app.alpha_sql.intent.pipeline import build_question_intent
from app.alpha_sql.validation.quality import calculate_semantic_quality
from app.alpha_sql.validation.rules.aggregation import (
    validate_project_spending_aggregation_shape,
    validate_required_aggregation,
)
from app.alpha_sql.validation.rules.filters import (
    validate_forbidden_unrequested_active_filter,
    validate_requested_ordering,
    validate_required_filters,
)
from app.alpha_sql.validation.rules.intent_contract import (
    validate_question_intent_contract,
)
from app.alpha_sql.validation.rules.joins import (
    validate_join_on_clause_coverage,
    validate_join_relationships,
    validate_question_topic_alignment,
    validate_tautological_column_comparisons,
)
from app.alpha_sql.validation.rules.projection import (
    validate_project_expense_vendor_projection,
    validate_required_output_columns,
    validate_select_clause,
)
from app.alpha_sql.validation.rules.schema_lookup import (
    validate_schema_wide_column_lookup,
)
from app.alpha_sql.validation.rules.scope import (
    validate_peer_comparison_coverage,
    validate_scoped_anchor_full_details,
    validate_scoped_relationship_integrity,
    validate_target_peer_scope_separation,
)
from app.alpha_sql.validation.rules.temporal import validate_relative_time_filter


@dataclass
class SQLSemanticValidationResult:
    """
    Result of checking whether executable SQL still
    matches the reasoning and user question.

    errors:
        Hard semantic failures. A candidate with errors
        should not be treated as valid.

    warnings:
        Quality issues such as unnecessary columns or
        unnecessary ordering. These do not invalidate an
        otherwise correct query, but they lower reward.

    quality_score:
        Value from 0.0 to 1.0 used by reward.py.
    """

    is_valid: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    quality_score: float = 1.0


def _deduplicate_errors(errors: list[str]) -> list[str]:
    seen: set[str] = set()
    unique: list[str] = []
    for error in errors:
        key = " ".join(error.split()).lower()
        if key in seen:
            continue
        seen.add(key)
        unique.append(error)
    return unique


def validate_sql_semantics(
    sql: str,
    question: str,
    identified_values: str | None = None,
    identified_functions: str | None = None,
) -> SQLSemanticValidationResult:
    """
    Check executable SQL against the user question and
    earlier Alpha-SQL reasoning.

    Hard correctness issues populate errors.

    Soft relevance/efficiency issues populate warnings and
    reduce quality_score without automatically rejecting an
    otherwise valid SQL query.
    """

    del identified_functions

    intent = build_question_intent(question)

    # Schema-wide lookup is a special heterogeneous-result contract. It is
    # validated against a deterministic SQL statement built from the LIVE
    # schema, so normal single-table projection/topic validators must not
    # collapse it back to projects or reject its additional owner tables.
    if intent.require_schema_wide_column_lookup:
        schema_wide_errors = validate_schema_wide_column_lookup(
            sql=sql,
            question=question,
        )

        return SQLSemanticValidationResult(
            is_valid=not schema_wide_errors,
            errors=_deduplicate_errors(schema_wide_errors),
            warnings=[],
            quality_score=0.0 if schema_wide_errors else 1.0,
        )

    if intent.require_project_expense_vendor_projection:
        projection_errors = validate_project_expense_vendor_projection(
            sql=sql,
            question=question,
        )

        return SQLSemanticValidationResult(
            is_valid=not projection_errors,
            errors=_deduplicate_errors(projection_errors),
            warnings=[],
            quality_score=0.0 if projection_errors else 1.0,
        )

    errors: list[str] = []

    errors.extend(
        validate_question_intent_contract(
            sql=sql,
            question=question,
        )
    )

    errors.extend(validate_select_clause(sql))

    errors.extend(
        validate_required_filters(
            sql=sql,
            identified_values=(identified_values),
        )
    )

    errors.extend(
        validate_requested_ordering(
            sql=sql,
            question=question,
        )
    )

    errors.extend(
        validate_required_output_columns(
            sql=sql,
            question=question,
            identified_values=identified_values,
        )
    )

    errors.extend(
        validate_scoped_anchor_full_details(
            sql=sql,
            question=question,
            identified_values=identified_values,
        )
    )

    errors.extend(
        validate_question_topic_alignment(
            sql=sql,
            question=question,
        )
    )

    errors.extend(
        validate_tautological_column_comparisons(
            sql=sql,
        )
    )

    errors.extend(
        validate_join_on_clause_coverage(
            sql=sql,
        )
    )

    errors.extend(
        validate_join_relationships(
            sql=sql,
        )
    )

    errors.extend(
        validate_required_aggregation(
            sql=sql,
            question=question,
        )
    )

    errors.extend(
        validate_project_spending_aggregation_shape(
            sql=sql,
            question=question,
        )
    )

    errors.extend(
        validate_relative_time_filter(
            sql=sql,
            question=question,
        )
    )

    errors.extend(
        validate_forbidden_unrequested_active_filter(
            sql=sql,
            question=question,
        )
    )

    errors.extend(
        validate_scoped_relationship_integrity(
            sql=sql,
            question=question,
            identified_values=identified_values,
        )
    )

    errors.extend(
        validate_peer_comparison_coverage(
            sql=sql,
            question=question,
            identified_values=identified_values,
        )
    )

    errors.extend(
        validate_target_peer_scope_separation(
            sql=sql,
            question=question,
        )
    )

    (
        quality_score,
        warnings,
    ) = calculate_semantic_quality(
        sql=sql,
        question=question,
        identified_values=(identified_values),
    )

    errors = _deduplicate_errors(errors)

    if errors:
        quality_score = 0.0

    return SQLSemanticValidationResult(
        is_valid=not errors,
        errors=errors,
        warnings=warnings,
        quality_score=quality_score,
    )
