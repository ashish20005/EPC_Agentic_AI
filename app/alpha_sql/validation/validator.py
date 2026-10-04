"""validate_sql_semantics: runs the ordered semantic rules and builds the result.

Defines SQLSemanticValidationResult. Used by scoring/terminal_reward.py, action_handlers/ and
research/ (via the semantic_validator facade).
"""

from __future__ import annotations

from collections.abc import Callable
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
        Value from 0.0 to 1.0 used by scoring/terminal_reward.py.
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


@dataclass(frozen=True)
class _RuleInputs:
    """The arguments every semantic rule reads, bundled so rules share one signature."""

    sql: str
    question: str
    identified_values: str | None


# A rule takes the shared inputs and returns its error messages (possibly empty).
_Rule = Callable[[_RuleInputs], list[str]]


def _short_circuit_result(errors: list[str]) -> SQLSemanticValidationResult:
    """Build the result for a special contract that replaces all normal rules."""
    return SQLSemanticValidationResult(
        is_valid=not errors,
        errors=_deduplicate_errors(errors),
        warnings=[],
        quality_score=0.0 if errors else 1.0,
    )


# Each lambda looks its validator up in this module's globals at CALL time, so
# a monkeypatch of e.g. ``validator.validate_select_clause`` still takes effect.
# Keyword vs positional argument forms are copied verbatim from the original.
# ORDER IS LOAD-BEARING: errors are concatenated in this order and then
# de-duplicated keeping the FIRST occurrence, so reordering changes output.
_ERROR_RULES: tuple[_Rule, ...] = (
    lambda c: validate_question_intent_contract(sql=c.sql, question=c.question),
    lambda c: validate_select_clause(c.sql),
    lambda c: validate_required_filters(
        sql=c.sql, identified_values=c.identified_values
    ),
    lambda c: validate_requested_ordering(sql=c.sql, question=c.question),
    lambda c: validate_required_output_columns(
        sql=c.sql, question=c.question, identified_values=c.identified_values
    ),
    lambda c: validate_scoped_anchor_full_details(
        sql=c.sql, question=c.question, identified_values=c.identified_values
    ),
    lambda c: validate_question_topic_alignment(sql=c.sql, question=c.question),
    lambda c: validate_tautological_column_comparisons(sql=c.sql),
    lambda c: validate_join_on_clause_coverage(sql=c.sql),
    lambda c: validate_join_relationships(sql=c.sql),
    lambda c: validate_required_aggregation(sql=c.sql, question=c.question),
    lambda c: validate_project_spending_aggregation_shape(
        sql=c.sql, question=c.question
    ),
    lambda c: validate_relative_time_filter(sql=c.sql, question=c.question),
    lambda c: validate_forbidden_unrequested_active_filter(
        sql=c.sql, question=c.question
    ),
    lambda c: validate_scoped_relationship_integrity(
        sql=c.sql, question=c.question, identified_values=c.identified_values
    ),
    lambda c: validate_peer_comparison_coverage(
        sql=c.sql, question=c.question, identified_values=c.identified_values
    ),
    lambda c: validate_target_peer_scope_separation(sql=c.sql, question=c.question),
)


def _run_error_rules(inputs: _RuleInputs) -> list[str]:
    """Run every normal rule in order and concatenate their errors (not yet de-duplicated)."""
    errors: list[str] = []
    for rule in _ERROR_RULES:
        errors.extend(rule(inputs))
    return errors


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
        return _short_circuit_result(
            validate_schema_wide_column_lookup(
                sql=sql,
                question=question,
            )
        )

    if intent.require_project_expense_vendor_projection:
        return _short_circuit_result(
            validate_project_expense_vendor_projection(
                sql=sql,
                question=question,
            )
        )

    errors = _run_error_rules(
        _RuleInputs(
            sql=sql,
            question=question,
            identified_values=identified_values,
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
