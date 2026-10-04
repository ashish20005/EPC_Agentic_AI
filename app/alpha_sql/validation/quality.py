"""Semantic quality score (0.0-1.0) and its penalty logic.

calculate_semantic_quality applies ordered penalty components. Used by validator.py and reward
scoring (via the facade).
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass

from app.alpha_sql.intent.model import QuestionIntent
from app.alpha_sql.intent.pipeline import build_question_intent
from app.alpha_sql.validation.result_columns import _final_result_column_names
from app.alpha_sql.validation.rules.filters import (
    detect_requested_ordering,
    get_filter_columns,
)
from app.alpha_sql.validation.rules.projection import (
    detect_direct_requested_output_columns,
    detect_explicit_output_columns,
)
from app.alpha_sql.validation.rules.scope import (
    _anchor_tables_from_identified_values,
    _anchor_tables_from_sql,
    _relationship_scope_requirements,
    _scope_label,
)
from app.alpha_sql.validation.rules.wildcards import (
    infer_full_row_wildcard_tables,
    selects_required_wildcards,
)
from app.alpha_sql.validation.schema import _schema_column_names_for_table
from app.alpha_sql.validation.sql_structure import (
    extract_derived_selected_output_aliases,
    extract_group_by_clause,
    extract_order_by_clause,
    extract_select_clause,
    extract_simple_selected_columns,
    normalize_select_expression,
    normalize_sql_fragment,
    split_select_expressions,
    strip_table_qualifier,
)


# A component returns the (penalty, warning) pairs it applies, in order. The
# caller subtracts each penalty from the running score one at a time, exactly as
# the original inline ``score -= ...`` statements did (float subtraction is not
# associative, so penalties are never pre-summed).
_Penalties = list[tuple[float, str]]


@dataclass
class _QualityInputs:
    """Everything the penalty components read, computed once in the original order."""

    sql: str
    question: str
    intent: QuestionIntent
    selected_columns: list[str]
    selected_column_set: set[str]
    requested_columns: set[str]
    full_row_wildcard_tables: set[str]
    filter_columns: set[str]
    allowed_columns: set[str]


def _add_scope_requested_columns(
    requested_columns: set[str],
    sql: str,
    question: str,
    identified_values: str | None,
    intent: QuestionIntent,
) -> None:
    """Allow result_scope and the parent-scope aliases the hard scope validator requires."""
    # Scope-separated UNION results intentionally expose a discriminator so
    # broader parent-level fallback rows cannot be mistaken for entity rows.
    if intent.require_scoped_relationship_integrity:
        requested_columns.add("result_scope")

        # A relationship-scope fallback intentionally renames unsupported
        # entity-specific outputs to their truthful parent scope.  Example:
        #   material_name -> project_material_name
        #   po_number     -> project_po_number
        #
        # These aliases are REQUIRED by the hard scope validator, so treating
        # them as "unrequested extra columns" here is contradictory.  That old
        # contradiction capped otherwise-correct mixed-scope SQL at 0.76/0.80,
        # which in turn made the controller's >=0.95 convergence gate
        # impossible to satisfy and forced all 12 rollouts + recovery.
        _anchors, unsafe_scope_outputs, _safe_scope_outputs = (
            _relationship_scope_requirements(
                question=question,
                identified_values=identified_values,
                sql=sql,
            )
        )
        for output_name, (_owner_table, parent_table) in unsafe_scope_outputs.items():
            requested_columns.add(f"{_scope_label(parent_table)}_{output_name}".lower())

    if intent.require_scoped_anchor_full_details:
        anchors = _anchor_tables_from_identified_values(identified_values)
        if not anchors:
            anchors = _anchor_tables_from_sql(sql)
        for anchor in anchors:
            requested_columns.update(_schema_column_names_for_table(anchor))


def _build_quality_inputs(
    sql: str,
    question: str,
    identified_values: str | None,
) -> _QualityInputs:
    """Resolve the requested/allowed column sets the penalties are measured against."""
    selected_columns = extract_simple_selected_columns(sql)

    selected_column_set = set(selected_columns)

    requested_columns = detect_explicit_output_columns(question)
    intent = build_question_intent(question)

    # Keep the soft-quality output contract aligned with the hard validator.
    # Direct answer wording such as:
    #   "Show only the project names and approved budgets."
    # commonly pluralizes raw field names.  The broad legacy detector above
    # does not reliably recognize those plurals, while
    # detect_direct_requested_output_columns() intentionally does.
    #
    # Without this merge, a genuinely requested raw output such as
    # approved_budget can be misclassified as an unnecessary column and
    # incorrectly receive the standard -0.12 extra-column penalty.
    requested_columns.update(detect_direct_requested_output_columns(question))

    # The deterministic intent contract may recognize derived/semantic
    # outputs (for example total_expenses, remaining_budget, po_number or
    # delivered_quantity) that the older phrase-to-column mapper does not.
    # Those requested fields must never be penalized as unnecessary.
    requested_columns.update(intent.required_output_columns)
    if intent.require_exact_direct_projection:
        requested_columns.update(intent.exact_direct_output_columns)

    _add_scope_requested_columns(
        requested_columns, sql, question, identified_values, intent
    )

    # Resolve strict full-row wildcard targets dynamically, including
    # explicitly requested multi-table outputs.
    full_row_wildcard_tables = infer_full_row_wildcard_tables(
        question=question,
        identified_values=identified_values,
        sql=sql,
    )

    for full_row_table in full_row_wildcard_tables:
        requested_columns.update(_schema_column_names_for_table(full_row_table))

    filter_columns = get_filter_columns(identified_values)

    # For exact selective projection, filter columns are allowed inside SQL but
    # are NOT allowed in the final SELECT. For broader/legacy contracts retain
    # the historical requested+filter allow-list behavior.
    if intent.require_exact_direct_projection:
        allowed_columns = set(intent.exact_direct_output_columns)
    else:
        allowed_columns = requested_columns | filter_columns

    return _QualityInputs(
        sql=sql,
        question=question,
        intent=intent,
        selected_columns=selected_columns,
        selected_column_set=selected_column_set,
        requested_columns=requested_columns,
        full_row_wildcard_tables=full_row_wildcard_tables,
        filter_columns=filter_columns,
        allowed_columns=allowed_columns,
    )


def _wildcard_penalties(q: _QualityInputs) -> _Penalties:
    """Penalise SELECT * unless it is an exact full-row or scoped-CTE wildcard."""
    sql = q.sql
    intent = q.intent
    full_row_wildcard_is_exact = bool(
        q.full_row_wildcard_tables
        and selects_required_wildcards(
            sql=sql,
            table_names=q.full_row_wildcard_tables,
        )
    )

    # Scope-separated answers frequently use a final ``SELECT *`` from a
    # deliberately shaped CTE (or aligned scope CTEs).  The hard semantic
    # validators already verify the target-detail columns, parent-scoped
    # aliases and result_scope discriminator.  Penalising that final CTE
    # wildcard by -0.20 was therefore another false quality penalty.
    #
    # Fail closed: the exemption applies only when the RESOLVED final
    # result schema is non-empty and every exposed column is already in
    # the semantic allow-list.  A broad/base-table SELECT * that leaks
    # extra columns still receives the normal penalty.
    resolved_final_columns = _final_result_column_names(sql)
    scoped_cte_wildcard_is_exact = bool(
        (
            intent.require_scoped_relationship_integrity
            or intent.require_scoped_anchor_full_details
        )
        and resolved_final_columns
        and "result_scope" in resolved_final_columns
        and resolved_final_columns.issubset(q.allowed_columns)
    )

    if (
        not intent.require_project_expense_rows
        and not full_row_wildcard_is_exact
        and not scoped_cte_wildcard_is_exact
    ):
        return [
            (
                0.20,
                ("SELECT * returns more columns than the user explicitly requested."),
            )
        ]
    return []


def _extra_raw_column_penalties(q: _QualityInputs) -> _Penalties:
    """Penalise raw columns in the SELECT that are outside the allow-list."""
    allowed_columns = q.allowed_columns
    extra_columns = [
        column
        for column in q.selected_columns
        if (allowed_columns and column not in allowed_columns)
    ]

    if extra_columns:
        penalty = min(
            0.12 * len(extra_columns),
            0.36,
        )

        return [
            (
                penalty,
                (
                    "The query selects unnecessary "
                    "column(s): " + ", ".join(extra_columns) + "."
                ),
            )
        ]
    return []


def _projection_penalties(q: _QualityInputs) -> _Penalties:
    """Apply the SELECT * penalty, or else the extra-raw-column penalty (never both)."""
    if "*" in q.selected_column_set:
        return _wildcard_penalties(q)
    return _extra_raw_column_penalties(q)


def _extra_derived_output_penalties(q: _QualityInputs) -> _Penalties:
    """Penalise calculated outputs exposed in the final SELECT but never requested."""
    # The raw-column check intentionally ignores functions and arithmetic.
    # Inspect their top-level aliases separately so helper calculations
    # required for ranking/filtering can remain internal without being
    # exposed as extra answer fields.
    requested_columns = q.requested_columns
    derived_output_aliases = extract_derived_selected_output_aliases(q.sql)

    extra_derived_outputs = [
        alias
        for alias in derived_output_aliases
        if (requested_columns and alias not in requested_columns)
    ]

    if extra_derived_outputs:
        penalty = min(
            0.12 * len(extra_derived_outputs),
            0.36,
        )

        return [
            (
                penalty,
                "The query exposes unrequested derived output(s): "
                + ", ".join(extra_derived_outputs)
                + ". These values may be used internally for calculation or "
                "ranking without returning them in the final SELECT.",
            )
        ]
    return []


def _ungrouped_selected_columns(
    select_expressions: list[str],
    normalized_group_expressions: list[str],
) -> list[str]:
    """List raw selected columns of an aggregate query that GROUP BY does not cover."""
    grouped_qualified = set(normalized_group_expressions)
    grouped_bare = {
        strip_table_qualifier(expression) for expression in normalized_group_expressions
    }

    ungrouped_selected_columns: list[str] = []

    for expression in select_expressions:
        normalized_expression = normalize_select_expression(expression)
        normalized_expression = re.sub(
            r"^distinct\s+",
            "",
            normalized_expression,
        ).strip()

        # Aggregate/arithmetic/CASE expressions are handled by semantic
        # correctness checks elsewhere.  This quality rule only targets
        # obvious raw-column projections.
        if not re.fullmatch(
            r"(?:[a-z_][a-z0-9_]*\.)?[a-z_][a-z0-9_]*",
            normalized_expression,
        ):
            continue

        bare_expression = strip_table_qualifier(normalized_expression)
        if (
            normalized_expression not in grouped_qualified
            and bare_expression not in grouped_bare
        ):
            ungrouped_selected_columns.append(bare_expression)

    return ungrouped_selected_columns


def _aggregate_grouping_penalties(q: _QualityInputs) -> _Penalties:
    """Small soft penalties for duplicate GROUP BY keys and ungrouped raw columns."""
    # SQLite is permissive about selecting a non-aggregate column that is
    # not explicitly present in GROUP BY.  In this EPC project that can be
    # deterministic when another grouped key functionally identifies the
    # row, but the SQL is less explicit/portable than grouping every selected
    # non-aggregate output.  Apply only a small soft penalty.
    sql = q.sql
    penalties: _Penalties = []
    select_clause = extract_select_clause(sql)
    select_expressions = split_select_expressions(select_clause)
    group_by_clause = extract_group_by_clause(sql)
    group_expressions = split_select_expressions(group_by_clause)

    has_aggregate_expression = any(
        re.search(
            r"\b(?:count|sum|avg|min|max|group_concat|total)\s*\(",
            normalize_sql_fragment(expression),
        )
        for expression in select_expressions
    )

    if has_aggregate_expression and group_expressions:
        normalized_group_expressions = [
            normalize_select_expression(expression) for expression in group_expressions
        ]

        # Duplicate GROUP BY expressions add no information and make two
        # otherwise equivalent candidates unnecessarily verbose.
        duplicate_group_count = len(normalized_group_expressions) - len(
            set(normalized_group_expressions)
        )
        if duplicate_group_count > 0:
            penalty = min(0.02 * duplicate_group_count, 0.06)
            penalties.append(
                (
                    penalty,
                    "The GROUP BY clause repeats an expression that is already grouped.",
                )
            )

        ungrouped_selected_columns = _ungrouped_selected_columns(
            select_expressions, normalized_group_expressions
        )

        if ungrouped_selected_columns:
            # Keep this intentionally small: SQLite can still return a
            # deterministic result when the grouped key functionally
            # determines the selected value.  This is a ranking-quality
            # signal, not a rejection rule.
            penalty = min(
                0.05 * len(set(ungrouped_selected_columns)),
                0.15,
            )
            penalties.append(
                (
                    penalty,
                    "The aggregate query selects non-aggregate column(s) without "
                    "explicitly grouping them: "
                    + ", ".join(sorted(set(ungrouped_selected_columns)))
                    + ". SQLite permits this in some cases, but explicitly grouping "
                    "the selected columns is clearer and more portable.",
                )
            )

    return penalties


def _unrequested_ordering_penalties(q: _QualityInputs) -> _Penalties:
    """Penalise unrequested ORDER BY, plus extra if it sorts by a fixed filter column."""
    intent = q.intent
    penalties: _Penalties = []
    requested_ordering = detect_requested_ordering(q.question)

    order_by_clause = normalize_sql_fragment(extract_order_by_clause(q.sql))

    if (
        requested_ordering is None
        and order_by_clause
        and not intent.require_material_delivery_balance
        and not intent.require_aggregate_ranking
    ):
        penalties.append(
            (
                0.12,
                (
                    "The query adds ORDER BY even though the user did not request sorting."
                ),
            )
        )

        for filter_column in q.filter_columns:
            if filter_column in order_by_clause:
                penalties.append(
                    (
                        0.05,
                        (
                            "The query orders by "
                            f"{filter_column}, but that "
                            "column is already fixed by "
                            "the WHERE filter."
                        ),
                    )
                )

                break

    return penalties


# ORDER IS LOAD-BEARING: penalties are subtracted from the running score and
# warnings appended in exactly this order (same float operations as before).
_PENALTY_COMPONENTS: tuple[Callable[[_QualityInputs], _Penalties], ...] = (
    _projection_penalties,
    _extra_derived_output_penalties,
    _aggregate_grouping_penalties,
    _unrequested_ordering_penalties,
)


def calculate_semantic_quality(
    sql: str,
    question: str,
    identified_values: str | None = None,
) -> tuple[float, list[str]]:
    """
    Calculate a soft semantic quality score from 0.0 to
    1.0.

    Hard semantic failures are handled separately by
    validate_sql_semantics(). This function penalizes
    unnecessary but executable SQL.

    Penalties currently target:

    - SELECT * when not necessary;
    - extra raw columns not asked for;
    - extra calculated/derived outputs not asked for;
    - aggregate queries that select a non-aggregate column without
      explicitly grouping that column;
    - duplicate GROUP BY expressions;
    - ORDER BY when the question did not request ordering;
    - ordering by a filter column where every returned row
      has the same value.
    """

    score = 1.0
    warnings: list[str] = []

    inputs = _build_quality_inputs(sql, question, identified_values)

    for component in _PENALTY_COMPONENTS:
        for penalty, warning in component(inputs):
            score -= penalty
            warnings.append(warning)

    return (
        round(
            min(
                max(score, 0.0),
                1.0,
            ),
            6,
        ),
        warnings,
    )
