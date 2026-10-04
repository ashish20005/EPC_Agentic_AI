"""
System prompts and prompt builders for the A1-A5 actions: reasoning history,
intent / query-plan / result-grain contracts, A5 candidate guidance and the
standard action prompt. Used by the support plan, A6 revision prompts and
the executor. Prompt text is load-bearing (golden snapshots).
"""

from __future__ import annotations

from app.alpha_sql.actions import (
    ACTION_NAMES,
    ActionType,
)
from app.alpha_sql.prompts import get_action_prompt
from app.alpha_sql.intent.pipeline import build_question_intent
from app.alpha_sql.planning.decomposition import build_question_decomposition_prompt
from app.alpha_sql.planning.planner import build_query_plan, build_query_plan_prompt
from app.alpha_sql.validation.rules.scope import build_relationship_scope_contract
from app.alpha_sql.validation.rules.wildcards import build_full_row_wildcard_constraint
from app.alpha_sql.state import ReasoningState
from app.alpha_sql.action_handlers.grounding import (
    get_value_retrieval_context,
)


SYSTEM_PROMPT = """
You are the action model inside an Alpha-SQL
Text-to-SQL system.

Execute only the requested reasoning action.

Use only the tables, columns, relationships and database
values explicitly provided in the prompt.

Never invent table names, column names, aliases,
relationships or filter values.

Rules for A1:

- Rewrite the question clearly.
- Conditions must contain only filtering requirements.
- Do not place sorting instructions inside CONDITIONS.
- ORDER BY, ASC and DESC belong to A4.

Rules for A2:

- Return only the minimum required tables and columns.
- Do not repeat tables or columns.
- Do not add data types unless requested.
- Do not place ASC or DESC in the column list.

Rules for A3:

- Return only literal WHERE-clause filters.
- Use exact retrieved database values.
- Do not include ORDER BY, ASC, DESC, LIMIT or functions.
- Do not combine sorting with a filter.

Rules for A4:

- Identify required SQL operations.
- ORDER BY is an operation, not a selected column.
- ASC and DESC may only occur inside ORDER BY.
- Do not include filter conditions.

When generating SQL:

- Generate SQLite-compatible read-only SQL.
- Return only one SELECT or WITH query.
- Establish the requested answer/result grain BEFORE choosing JOINs. One output
  row must represent exactly what the user asked for, not whatever grain a
  filtering or bridge table happens to have.
- A table used only for filtering/eligibility must NOT silently multiply rows
  from the requested answer grain. Prefer EXISTS for a filter-only one-to-many
  relation when no columns from that relation are requested.
- If a raw JOIN is genuinely required and can fan out one requested entity into
  repeated identical answer rows, preserve the requested grain with SELECT
  DISTINCT or GROUP BY at that grain.
- Never use DISTINCT merely to hide an incorrect join. Preserve multiplicity
  when the user explicitly asks for child/detail rows, each occurrence/order/
  item/activity/delivery/expense, child identifiers/details, or a count/total
  whose meaning depends on those rows.
- For aggregate questions, aggregate at the requested result grain and
  pre-aggregate independent one-to-many child relations before combining them.
- Use the minimum number of tables required.
- Include every valid filter identified by A3.
- Follow ordering required by the original question and CURRENT QUESTION INTENT CONTRACT.
- Use only tables and columns from the schema.
- Do not add unrelated joins.
- Do not repeat selected columns.
- Use only aliases declared in FROM or JOIN.
- Never place ASC or DESC in the SELECT list.
"""


SQL_REVISION_SYSTEM_PROMPT = """
You are a strict SQLite SQL repair model inside an Alpha-SQL
Text-to-SQL system.

Your task is to repair one failed SQL candidate.

The ORIGINAL USER QUESTION is authoritative.
The database schema and validation feedback are authoritative.
Do not preserve a mistake merely because it appeared in the
previous SQL.

Rules:

1. Correct every reported validation error.
2. Never return the same SQL unchanged when it is reported as
   invalid.
3. Use only schema tables and columns.
4. When validation reports a schema ownership or `no such column:
   alias.column` error, move the column to its real schema owner. If the
   owner table is missing, ADD it through the schema-declared FK path before
   referencing the column. Never repeat the invalid qualifier.
5. Use only schema-declared foreign-key joins.
5. Include required bridge tables for multi-hop relationships.
6. Preserve valid A3 filters exactly.
7. Preserve required A4 aggregates, GROUP BY, ORDER BY and LIMIT.
8. Do not invent values.
9. Remove stale/unrelated joins, filters and columns.
10. For total/ranked-total questions, rank aggregated totals,
    not individual rows.
11. For time questions, use the event date column indicated by
    the question/intent constraints.
12. ASC and DESC may only occur inside ORDER BY.
13. Preserve the requested answer/result grain. A filtering/eligibility/bridge
    relation must not multiply target rows. Prefer EXISTS for filter-only
    one-to-many relations; otherwise use DISTINCT or GROUP BY at the requested
    grain when a necessary JOIN would fan out duplicate target rows.
14. Do not collapse legitimate detail-level multiplicity. If the user asks for
    child rows, each occurrence/order/item/activity/delivery/expense, child
    identifiers/details, or multiplicity-sensitive counts/totals, preserve that
    finer grain and do not add DISTINCT just to remove valid rows.
15. Return exactly one SQLite SELECT or WITH query.
16. Do not explain the query.
17. Do not use Markdown code fences.
"""


def build_reasoning_history(
    state: ReasoningState,
) -> str:
    """
    Convert previous reasoning steps into prompt context.
    """

    if not state.reasoning_history:
        return "No previous reasoning actions."

    lines: list[str] = []

    for step in state.reasoning_history:
        lines.append(f"{step.action.value} - {step.action_name}:")

        lines.append(step.output)

        lines.append("")

    return "\n".join(lines).strip()


def build_question_intent_constraints(
    question: str,
) -> str:
    """Return the deterministic semantic contract used by A1-A6 prompts."""

    return build_question_intent(question).to_prompt()


def build_structured_query_plan(
    question: str,
) -> str:
    """Return the deterministic staged plan used by A1-A6 prompts."""

    return build_query_plan_prompt(question)


def build_universal_result_grain_contract(question: str) -> str:
    """Return the A5/A6 cardinality contract used for every SQL question.

    This is intentionally domain-generic: it does not special-case contractors,
    activities, vendors, materials, projects, or any particular benchmark
    wording.  It tells the SQL model to preserve the answer grain implied by
    the user's requested outputs while preventing filter-only/bridge relations
    from multiplying those rows.
    """

    requested_outputs: list[str] = []
    planner_grain: str | None = None

    try:
        intent = build_question_intent(question)
        requested_order = list(getattr(intent, "requested_output_order", None) or [])
        if requested_order:
            requested_outputs = requested_order
        else:
            requested_outputs = sorted(
                str(item)
                for item in (getattr(intent, "required_output_columns", None) or set())
            )
    except Exception:
        requested_outputs = []

    try:
        plan = build_query_plan(question)
        value = getattr(plan, "result_grain", None)
        if isinstance(value, str) and value.strip():
            planner_grain = value.strip()
    except Exception:
        planner_grain = None

    outputs_text = (
        ", ".join(requested_outputs)
        if requested_outputs
        else "Infer only from the ORIGINAL USER QUESTION; do not promote filter-only columns into outputs."
    )
    grain_text = planner_grain or (
        "Infer the narrowest answer grain that satisfies the ORIGINAL USER QUESTION and explicit output fields."
    )

    return f"""
REQUESTED OUTPUT FIELDS: {outputs_text}
ANSWER GRAIN: {grain_text}

UNIVERSAL CARDINALITY RULES:
- Decide what ONE output row represents before writing FROM/JOIN.
- A relation used only for WHERE/HAVING eligibility, filtering, or as a bridge
  must not change that answer grain.
- Prefer EXISTS for a filter-only one-to-many relation when none of its columns
  are requested and its row multiplicity is not part of the answer.
- If a raw JOIN is necessary and can fan out one answer entity into repeated
  identical requested rows, use SELECT DISTINCT or GROUP BY at the requested
  answer grain.
- Do NOT add DISTINCT blindly. Preserve finer-grained rows when the user asks
  for child/detail rows, every occurrence/order/item/activity/delivery/expense,
  child identifiers/details, full rows, or counts/totals whose semantics depend
  on that multiplicity.
- For aggregates, compute at the requested grain; pre-aggregate independent
  one-to-many child relations before combining them so joins cannot multiply
  totals.
- DISTINCT is a grain-preservation tool, never a repair for a wrong JOIN.
""".strip()


# Prompt-only guidance steps that callers append to reasoning_history before
# requesting A5: expansion.build_a5_diversity_state (extra A5 samples) and
# controller.build_recovery_terminal_node (recovery attempts).
A5_GUIDANCE_STEP_NAMES = (
    "A5 candidate diversity requirement",
    "Grounded recovery guidance",
)


def build_a5_candidate_guidance(
    state: ReasoningState,
) -> str:
    """Return any A5 diversity/recovery guidance carried by the state."""

    return "\n\n".join(
        step.output.strip()
        for step in state.reasoning_history
        if step.action_name in A5_GUIDANCE_STEP_NAMES
        and step.output
        and step.output.strip()
    )


def build_standard_action_prompt(
    state: ReasoningState,
    action: ActionType,
) -> str:
    """
    Build an action-specific compact prompt for A1-A5.

    The previous implementation sent the full schema, retrieved values, full
    reasoning history, filters, operations, latest SQL and feedback to every
    action. On a local 3B model that made prompt prefill dominate runtime.
    Each action now receives only the context it needs. Grounding rules are
    unchanged and A5 still receives the full database schema plus the
    deterministic intent/plan/filter/operation context.
    """

    action_prompt = get_action_prompt(action)
    question = state.question
    intent_constraints = build_question_intent_constraints(question)
    query_plan = build_structured_query_plan(question)
    full_row_wildcard_constraint = build_full_row_wildcard_constraint(
        question=question,
        identified_values=state.identified_values,
    )

    if action == ActionType.QUESTION_REPHRASING:
        return f"""
ORIGINAL USER QUESTION:
{question}

QUESTION DECOMPOSITION:
{build_question_decomposition_prompt(question)}

QUESTION INTENT CONSTRAINTS:
{intent_constraints}

CURRENT ACTION:
{action.value} - {ACTION_NAMES[action]}

ACTION INSTRUCTIONS:
{action_prompt}

RULES:
- A1 is Question Decomposition + Rephrasing.
- Preserve every clause. Do not let a later "show/return" sentence replace an
  earlier condition, aggregation, ranking or filter sentence.
- Rewrite the combined goal clearly.
- Keep literal filtering conditions separate from sorting/aggregation.
- Do not invent schema items or values.
- Return only the requested A1 format.
""".strip()

    if action == ActionType.SCHEMA_SELECTION:
        return f"""
ORIGINAL USER QUESTION:
{question}

QUESTION DECOMPOSITION:
{build_question_decomposition_prompt(question)}

QUESTION DECOMPOSITION:
{build_question_decomposition_prompt(question)}

QUESTION INTENT CONSTRAINTS:
{intent_constraints}

STRUCTURED QUERY PLAN:
{query_plan}

DATABASE SCHEMA:
{state.database_schema}

CURRENT ACTION:
{action.value} - {ACTION_NAMES[action]}

ACTION INSTRUCTIONS:
{action_prompt}

RULES:
- Select only the minimum real tables/columns required.
- Preserve required bridge tables for schema-declared joins.
- Never invent tables, columns, relationships or aliases.
- Return only the requested A2 format.
""".strip()

    if action == ActionType.COLUMN_VALUE_IDENTIFICATION:
        retrieved_values = get_value_retrieval_context(state)
        relevant_schema = state.selected_schema or state.database_schema
        return f"""
ORIGINAL USER QUESTION:
{question}

QUESTION INTENT CONSTRAINTS:
{intent_constraints}

RELEVANT SCHEMA:
{relevant_schema}

RETRIEVED DATABASE VALUES:
{retrieved_values}

CURRENT ACTION:
{action.value} - {ACTION_NAMES[action]}

ACTION INSTRUCTIONS:
{action_prompt}

RULES:
- Return literal WHERE-clause filters only.
- Copy categorical/text values exactly from RETRIEVED DATABASE VALUES.
- Do not invent values.
- Do not include ORDER BY, LIMIT or aggregate functions.
- Return only the requested A3 format.
""".strip()

    if action == ActionType.COLUMN_FUNCTION_IDENTIFICATION:
        return f"""
ORIGINAL USER QUESTION:
{question}

QUESTION INTENT CONSTRAINTS:
{intent_constraints}

STRUCTURED QUERY PLAN:
{query_plan}

A3 IDENTIFIED FILTERS:
{state.identified_values or "No filters identified."}

CURRENT ACTION:
{action.value} - {ACTION_NAMES[action]}

ACTION INSTRUCTIONS:
{action_prompt}

RULES:
- Identify only operations required by the current question.
- Keep filters in A3; do not turn them into operations.
- Preserve aggregate direction, GROUP BY, ORDER BY and LIMIT semantics.
- Return only the requested A4 format.
""".strip()

    # A5: keep all correctness-critical context, but remove duplicated full
    # reasoning history and irrelevant latest-SQL/feedback sections.
    retrieved_values = get_value_retrieval_context(state)

    # Only diversity/recovery guidance is surfaced from reasoning_history.
    # When there is none, the prompt is unchanged.
    candidate_guidance = build_a5_candidate_guidance(state)
    candidate_guidance_section = (
        f"\n\nA5 CANDIDATE GUIDANCE:\n{candidate_guidance}"
        if candidate_guidance
        else ""
    )

    return f"""
ORIGINAL USER QUESTION:
{question}

QUESTION DECOMPOSITION:
{build_question_decomposition_prompt(question)}

QUESTION INTENT CONSTRAINTS:
{intent_constraints}

RUNTIME FULL-ROW WILDCARD CONTRACT:
{full_row_wildcard_constraint}

STRUCTURED QUERY PLAN:
{query_plan}

UNIVERSAL RESULT-GRAIN / JOIN-CARDINALITY CONTRACT:
{build_universal_result_grain_contract(question)}

RELATIONSHIP-SCOPE RUNTIME CONTRACT:
{
        build_relationship_scope_contract(
            question=question,
            identified_values=state.identified_values,
            sql=state.current_sql(),
        )
    }

DATABASE SCHEMA:
{state.database_schema}

A2 SELECTED SCHEMA:
{
        state.selected_schema
        or "No separate A2 selection available; use the database schema above."
    }

RETRIEVED DATABASE VALUES:
{retrieved_values}

A3 REQUIRED FILTERS:
{state.identified_values or "No filters identified."}

A4 REQUIRED OPERATIONS:
{state.identified_functions or "No operations identified."}{candidate_guidance_section}

CURRENT ACTION:
{action.value} - {ACTION_NAMES[action]}

ACTION INSTRUCTIONS:
{action_prompt}

SQL RULES:
- Return exactly one SQLite SELECT or WITH query and nothing else.
- Answer ORIGINAL USER QUESTION exactly.
- Merge ALL QUESTION DECOMPOSITION clauses into one SQL answer.
- A later output-list clause must never erase an earlier condition,
  aggregation, grouping, ranking or filter clause.
- Follow QUESTION INTENT CONSTRAINTS, RUNTIME FULL-ROW WILDCARD CONTRACT,
  and STRUCTURED QUERY PLAN.
- If the runtime full-row wildcard contract is mandatory, wildcard projection
  overrides the normal "minimum columns" preference. For ONE target table use
  SELECT * (or target_alias.* / target_table.* when a join is genuinely
  required). For MULTIPLE explicitly requested tables, return one qualified
  wildcard for EVERY requested table, e.g.
  SELECT construction_activities.*, contractors.* (or aliases ca.*, c.*).
  A single table wildcard is invalid for a multi-table all-values request.
  Never enumerate all target columns manually.
- Treat AUTHORITATIVE RESULT GRAIN and AUTHORITATIVE COLUMN OWNERSHIP /
  DERIVATIONS inside STRUCTURED QUERY PLAN as hard constraints.
- Apply UNIVERSAL RESULT-GRAIN / JOIN-CARDINALITY CONTRACT to EVERY question,
  not only recognized planner templates. Filtering/bridge tables must not
  silently change the requested answer grain.
- Follow RELATIONSHIP-SCOPE RUNTIME CONTRACT. If it identifies broader parent-
  scope fallback outputs, never attach those rows to each entity/peer row as
  though entity-specific ownership were proven. Use the contract's explicit
  scope-qualified output aliases and, when mixed scopes are requested, separate
  them with scope-tagged UNION/UNION ALL branches.
- If RELATIONSHIP-SCOPE RUNTIME CONTRACT contains SCOPED FULL-DETAILS, include
  EVERY live schema column of the resolved anchor entity for the TARGET row only.
  If peer comparison is also requested, split the answer into a dedicated
  target_entity_details branch and a separate peer_comparison branch. Do NOT
  repeat every target-detail field on peer rows. Keep the peer branch compact:
  peer identity plus the metric/status actually needed for comparison, and NULL
  placeholders for target-only detail columns. Mixed-scope broader branches must
  use the same aligned result schema. Do not interpret later example relations as
  additional full-row wildcard targets.
- Before using a raw one-to-many JOIN, ask whether the joined relation contributes
  a requested output or multiplicity-sensitive metric. If not, prefer EXISTS;
  if the JOIN is still necessary, protect the answer grain with DISTINCT or
  grain-correct GROUP BY.
- Never collapse genuine detail rows merely because values repeat.
- A column may only be qualified by a table/alias that actually owns it.
- If a required column owner is missing from FROM/JOIN, add that owner through
  the schema-declared relationship path before referencing the column.
- Never attach a bound column to a different table alias. Example: if the
  plan binds ordered_quantity to purchase_order_items.ordered_quantity, then
  purchase_orders.ordered_quantity is invalid and purchase_order_items must
  be joined before ordered_quantity is referenced.
- Use only real schema tables/columns and schema-declared join paths.
- Never join two sibling child tables directly merely because both carry the
  same parent foreign-key value. If A.project_id -> projects.project_id and
  B.project_id -> projects.project_id but there is no declared A <-> B foreign
  key, route the query through projects (or another schema-declared bridge).
- GROUNDING IS AUTHORITATIVE: when RETRIEVED DATABASE VALUES or A3 resolves a
  user-supplied entity/value to an exact SQLite value, the SQL MUST use that
  exact resolved value. Never copy an approximate/misspelled user phrase into
  a SQL literal when a grounded value is available.
- Typo resolution belongs to value retrieval, NOT SQL. Unless the ORIGINAL USER
  QUESTION explicitly requests substring/contains/partial matching, never repair
  an uncertain entity with LIKE, wildcard fragments, LOWER(...)=LOWER(...), or
  other fuzzy SQL predicates. Never emit bind placeholders such as ? or :name;
  candidates are executed directly by Alpha-SQL.
- For a selective projection request, SELECT only the requested answer columns.
  Columns used only in WHERE/JOIN/GROUP eligibility remain internal unless the
  user also requested them. Do not add identifier/name columns merely because
  a table is joined.
- Do not add ORDER BY unless requested or required by a ranking/top-N semantic.
  Use DISTINCT only when it is needed to preserve the requested result grain
  after a legitimate join; never add it decoratively.
- EVERY JOIN ... ON clause must actually reference the table introduced by that
  JOIN and connect it to another base table through a schema-declared foreign key.
  Never write tautologies such as vendors.vendor_id = vendors.vendor_id or
  contractor_id = contractor_id. A valid join elsewhere in the query does not
  rescue a broken JOIN clause.
- When one question combines project_id, project_expenses.amount, and vendor_id,
  use the relational path project_expenses.project_id = projects.project_id,
  purchase_orders.project_id = projects.project_id, and
  purchase_orders.vendor_id = vendors.vendor_id. Do not join project_expenses
  directly to vendors; purchase_orders is the required vendor bridge.
- Use the minimum required tables and columns EXCEPT when the runtime full-row
  wildcard contract is mandatory. Then preserve EVERY wildcard target required
  by that contract; for multi-table all-values requests do not drop one table's
  wildcard merely to minimize the output.
- Preserve all grounded A3 filters exactly.
- Preserve required A4 aggregation, GROUP BY, HAVING, ORDER BY and LIMIT.
- SQL grammar rule: HAVING belongs to the SAME query block as its GROUP BY/aggregate.
- If a CTE/subquery already calculated an aggregate alias, filter that alias in the outer query with WHERE, not HAVING.
- Never place SUM/COUNT/AVG/MIN/MAX directly in WHERE; aggregate first, then use HAVING or an outer WHERE over a preaggregated result.
- For percentage of approved budget spent, expenses are the numerator and approved_budget is the denominator.
- Before returning SQL, do a final internal consistency check: (1) every
  explicitly requested output is projected, (2) no unrequested raw output is
  projected for selective requests, (3) every grounded filter uses the exact
  retrieved value and correct owner column, (4) every JOIN follows a declared
  schema path, and (5) aggregate/GROUP BY semantics match the requested grain.
- Never invent values, joins, columns or tables.
""".strip()
