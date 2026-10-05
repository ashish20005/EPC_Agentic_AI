"""
A6 SQL-revision prompt builders (first attempt and retry). Called by the
executor. Prompt text is load-bearing (golden snapshots).
"""

from __future__ import annotations

from app.alpha_sql.validation.rules.scope import build_relationship_scope_contract
from app.alpha_sql.validation.rules.wildcards import build_full_row_wildcard_constraint
from app.alpha_sql.state import ReasoningState
from app.alpha_sql.action_handlers.grounding import (
    get_value_retrieval_context,
)
from app.alpha_sql.action_handlers.prompt_builders import (
    build_question_intent_constraints,
    build_structured_query_plan,
    build_universal_result_grain_contract,
)
from app.alpha_sql.action_handlers.column_ownership import (
    _column_owner_repair_hint,
)


def build_sql_revision_prompt(
    state: ReasoningState,
) -> str:
    """
    Build the focused A6 SQL repair prompt.

    The prompt is assembled from small section builders, in order; the
    resulting text is a frozen contract (golden snapshots).
    """

    failed_sql = state.current_sql()

    if not failed_sql:
        failed_sql = "No valid SQL was produced by A5."

    semantic_warnings = _collect_semantic_warnings(state)
    feedback = _build_revision_feedback(state, semantic_warnings)

    retrieved_values = get_value_retrieval_context(state)

    # ORDER IS LOAD-BEARING: section order is the prompt layout, and the
    # section builders that call planning/scope/ownership code run in this order.
    return _assemble_revision_prompt(
        [
            f"ORIGINAL USER QUESTION:\n\n{state.question}",
            _revision_intent_section(state),
            _revision_wildcard_section(state, failed_sql),
            _revision_query_plan_section(state),
            _revision_result_grain_section(state),
            _revision_relationship_scope_section(state, failed_sql),
            f"DATABASE SCHEMA:\n\n{state.database_schema}",
            f"RETRIEVED DATABASE VALUES:\n\n{retrieved_values}",
            f"A3 REQUIRED FILTERS:\n\n{state.identified_values or 'No filters identified.'}",
            f"A4 REQUIRED OPERATIONS:\n\n{state.identified_functions or 'No operations identified.'}",
            f"FAILED SQL OR A5 RESULT:\n\n{failed_sql}",
            f"DATABASE OR SEMANTIC ERROR:\n\n{feedback}",
            _revision_column_owner_hint_section(failed_sql, feedback),
            _repair_requirements_section(),
        ]
    )


# ----------------------------------------------------------------------
# A6 repair feedback
# ----------------------------------------------------------------------


def _collect_semantic_warnings(state: ReasoningState) -> list[str]:
    """Quality warnings from the last execution, which A6 should also repair."""

    semantic_warnings: list[str] = []
    if state.execution_result:
        semantic_warnings = list(state.execution_result.get("semantic_warnings") or [])
    return semantic_warnings


def _build_revision_feedback(
    state: ReasoningState,
    semantic_warnings: list[str],
) -> str:
    """The error A6 must fix: execution error first, then warnings, else 'keep it'."""

    if state.execution_error:
        feedback = state.execution_error
    elif semantic_warnings:
        feedback = (
            "The SQL is executable and semantically valid, but it has "
            "quality warnings that should be repaired: " + "; ".join(semantic_warnings)
        )
    else:
        feedback = (
            "The current SQL is already executable and semantically valid "
            "with no reported semantic warnings. Preserve its meaning and "
            "do not add unnecessary joins, filters, ordering, grouping or columns."
        )
    return feedback


# ----------------------------------------------------------------------
# Prompt assembly and context sections
# ----------------------------------------------------------------------


def _assemble_revision_prompt(sections: list[str]) -> str:
    """Join sections with one blank line and strip, like the old single template."""

    return "\n\n".join(sections).strip()


def _revision_intent_section(state: ReasoningState) -> str:
    """Deterministic semantic contract the repair must keep."""

    return f"CURRENT QUESTION INTENT CONSTRAINTS:\n\n{build_question_intent_constraints(state.question)}"


def _revision_wildcard_section(state: ReasoningState, failed_sql: str) -> str:
    """Full-row wildcard contract, evaluated against the failed SQL."""

    wildcard_constraint = build_full_row_wildcard_constraint(
        question=state.question,
        identified_values=state.identified_values,
        sql=failed_sql,
    )
    return f"RUNTIME FULL-ROW WILDCARD CONTRACT:\n\n{wildcard_constraint}"


def _revision_query_plan_section(state: ReasoningState) -> str:
    """Deterministic staged plan the repair must follow."""

    return f"STRUCTURED QUERY PLAN:\n\n{build_structured_query_plan(state.question)}"


def _revision_result_grain_section(state: ReasoningState) -> str:
    """Cardinality contract so the repair cannot fan out answer rows."""

    return f"UNIVERSAL RESULT-GRAIN / JOIN-CARDINALITY CONTRACT:\n\n{build_universal_result_grain_contract(state.question)}"


def _revision_relationship_scope_section(
    state: ReasoningState,
    failed_sql: str,
) -> str:
    """Scope contract, evaluated against the failed SQL."""

    scope_contract = build_relationship_scope_contract(
        question=state.question,
        identified_values=state.identified_values,
        sql=failed_sql,
    )
    return f"RELATIONSHIP-SCOPE RUNTIME CONTRACT:\n\n{scope_contract}"


def _revision_column_owner_hint_section(failed_sql: str, feedback: str) -> str:
    """Schema-derived hint naming the real owner of a misattributed column."""

    return f"SCHEMA-DERIVED COLUMN OWNERSHIP HINT:\n\n{_column_owner_repair_hint(failed_sql, feedback)}"


# ----------------------------------------------------------------------
# Repair rules (prompt text is a frozen contract)
# ----------------------------------------------------------------------


def _repair_requirements_section() -> str:
    """The full A6 repair rule list, kept in its original order."""

    # ORDER IS LOAD-BEARING: the parts are consecutive slices of one rule list.
    return "\n".join(
        [
            _repair_requirements_contracts(),
            _repair_requirements_scope(),
            _repair_requirements_grounding_and_shape(),
        ]
    )


def _repair_requirements_contracts() -> str:
    """Repair rules, part 1: fix every error and honour the wildcard/plan/grain contracts."""

    return """REPAIR REQUIREMENTS:

- Produce a complete corrected SQL query.
- Correct every reported error.
- Re-read ORIGINAL USER QUESTION before repairing the SQL.
- Follow CURRENT QUESTION INTENT CONSTRAINTS exactly when they apply.
- Follow RUNTIME FULL-ROW WILDCARD CONTRACT exactly. If it is mandatory, the
  repaired projection MUST be SELECT * for a single target table (or
  target_alias.* / target_table.* when a join is genuinely required). If the
  user explicitly requested all values from MULTIPLE tables, the repaired
  SELECT MUST contain one qualified wildcard for EVERY requested table, e.g.
  SELECT construction_activities.*, contractors.* (or aliases ca.*, c.*).
  Do NOT return only one table's wildcard and do NOT manually enumerate columns.
- Follow STRUCTURED QUERY PLAN and repair any missing stage, dependency, pre-aggregation, ranking metric, top-N step, or join path.
- Apply UNIVERSAL RESULT-GRAIN / JOIN-CARDINALITY CONTRACT. A filter-only or
  bridge relation must not fan out the requested answer rows. Prefer EXISTS when
  possible; otherwise use DISTINCT/GROUP BY only when that preserves the requested
  grain without collapsing legitimate detail-level multiplicity.
- SQL grammar rule: HAVING belongs to the SAME query block as its GROUP BY/aggregate.
- If SUM/COUNT/AVG/MIN/MAX was already calculated in a CTE/subquery, use WHERE on that aggregate alias in the outer non-aggregate query; do not use outer HAVING.
- Never place SUM/COUNT/AVG/MIN/MAX directly in WHERE.
- Never reverse a requested ratio. For percentage of approved budget spent, expenses are the numerator and approved_budget is the denominator.
- Remove any table, filter, value, aggregate or ordering not justified by the current question.
- Use only tables and columns from the schema."""


def _repair_requirements_scope() -> str:
    """Repair rules, part 2: keep anchored filters, requested outputs and result scopes."""

    return """- Include all valid A3 filters. Never repair a query by deleting the user's
  anchored entity filter just to make another join/projection validate.
- Preserve every required answer semantic from CURRENT QUESTION INTENT
  CONSTRAINTS. A6 may change SQL shape, but it must not silently drop requested
  material, purchase-order, contractor, progress, status, comparison, or other
  outputs.
- Follow RELATIONSHIP-SCOPE RUNTIME CONTRACT. If a requested output exists only
  at a broader parent scope, explicitly label that scope. When entity/peer and
  broader-scope outputs are both requested, keep them in separate result
  branches with a result_scope discriminator instead of creating a Cartesian
  entity × parent-detail association.
- If RELATIONSHIP-SCOPE RUNTIME CONTRACT contains SCOPED FULL-DETAILS, preserve
  EVERY live anchor-table column for the anchored TARGET branch while repairing
  SQL. If peer comparison is also active, use TWO distinct result scopes: a
  target_entity_details branch for the named/filtered target and a peer_comparison
  branch for the other peers. The peer branch should carry only identity +
  comparison fields and NULL placeholders for target-only details. Broader-scope
  branches must use the same aligned projection with NULL placeholders as needed.
- If peer comparison is required, preserve a separate peer scan/context lookup;
  a repair that returns only the named target is incomplete, and a repair that
  combines target + peers under one result_scope is also incomplete."""


def _repair_requirements_grounding_and_shape() -> str:
    """Repair rules, part 3: grounded literals, exact projection and output format."""

    return """- Use exact values from RETRIEVED DATABASE VALUES for filter literals.
- Never substitute a natural-language synonym, misspelling, abbreviation, or
  raw user entity text for a retrieved database value.
- Typo repair must happen through the grounded RETRIEVED DATABASE VALUES, not
  through SQL fuzziness. Unless the ORIGINAL USER QUESTION explicitly requests
  substring/contains/partial matching, do NOT introduce LIKE, wildcard patterns,
  LOWER(...)=LOWER(...), or similar fuzzy predicates as a repair.
- Never introduce bind placeholders such as ? or :name; return directly
  executable SQLite SQL with grounded literals.
- Preserve exact selective projection: filter-only/join-only columns stay out of
  SELECT unless the user requested them. Do not add identity columns as a repair.
- Follow ordering required by the original question and CURRENT QUESTION INTENT CONTRACT.
- Remove unrelated joins.
- Remove repeated selected columns.
- Remove ASC or DESC expressions from SELECT.
- ASC and DESC may only occur inside ORDER BY.
- Use the minimum number of tables. Use the minimum columns only when a
  full-row wildcard request is NOT active.
- Return one corrected SQLite SELECT query.
- Do not return explanations.
- Do not use Markdown code fences."""


def build_sql_revision_retry_prompt(
    state: ReasoningState,
    *,
    rejected_sql: str | None,
    rejection_reason: str,
) -> str:
    """
    Build a second-pass A6 prompt only when the first repair
    attempt failed or repeated the same invalid SQL.

    The retry is intentionally more constrained than the normal
    A6 prompt and explicitly states what was rejected.
    """

    base_prompt = build_sql_revision_prompt(state)

    rejected_sql_text = rejected_sql or "No usable SQL was produced."

    return f"""
{base_prompt}

FIRST A6 REPAIR ATTEMPT WAS REJECTED:

{rejected_sql_text}

REJECTION REASON:

{rejection_reason}

SCHEMA-DERIVED HINT FOR THE REJECTED REPAIR:

{_column_owner_repair_hint(rejected_sql_text, rejection_reason)}

SECOND-PASS REPAIR RULES:

- Do NOT return the rejected SQL unchanged.
- Make a real structural correction that addresses the rejection
  reason.
- Re-check the ORIGINAL USER QUESTION.
- Re-check every A3 filter and A4 operation.
- Re-check every JOIN against the schema foreign keys.
- Re-check aggregate shape: SUM/GROUP BY/HAVING/ORDER BY/LIMIT where
  required.
- HAVING must be in the same query block as GROUP BY/aggregation.
- If a CTE/subquery already computed the aggregate, filter its alias in
  the outer query with WHERE, not HAVING.
- Never put an aggregate function directly in WHERE.
- Re-check date-column semantics where relevant.
- Return exactly one corrected SQLite SELECT or WITH query.
- Return SQL only.
""".strip()
