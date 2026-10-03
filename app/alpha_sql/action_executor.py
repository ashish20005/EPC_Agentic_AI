from __future__ import annotations

print('[AlphaSQL patch] fail-closed-entity-v2 action_executor loaded')
print('[AlphaSQL patch] typo-aware-entity-failclosed-v13 action_executor loaded')
print('[AlphaSQL patch] sql-generation-grounding-v14 action_executor loaded')
print('[AlphaSQL patch] filter-vs-entity-disambiguation-v15 action_executor loaded')
print('[AlphaSQL patch] text-predicate-disambiguation-v18 action_executor loaded')
print('[AlphaSQL patch] sibling-fk-path-prompt-v18 action_executor loaded')
print('[AlphaSQL patch] universal-result-grain-v1 action_executor loaded')
print('[AlphaSQL patch] relational-scope-runtime-v4 action_executor loaded')
print('[AlphaSQL patch] scoped-full-details-runtime-v2 action_executor loaded')
print('[AlphaSQL patch] action-observability-v24 action_executor loaded')

import re
import threading
from copy import deepcopy
from functools import lru_cache

from app.alpha_sql.actions import (
    ACTION_NAMES,
    ActionType,
)
from app.alpha_sql.prompts import get_action_prompt
from app.alpha_sql.question_intent import build_question_intent
from app.alpha_sql.query_planner import (
    build_query_plan,
    build_query_plan_hard_constraints_prompt,
    build_query_plan_prompt,
    build_question_decomposition_prompt,
)
from app.alpha_sql.semantic_validator import (
    build_full_row_wildcard_constraint,
    build_project_expense_vendor_projection_sql,
    build_relationship_scope_contract,
    build_schema_wide_column_lookup_sql,
    build_schema_wide_column_lookup_statements,
    force_full_row_wildcard_projection,
    validate_sql_semantics,
)
from app.alpha_sql.state import ReasoningState
from app.alpha_sql.action_trace import (
    trace_action_error,
    trace_action_result,
    trace_action_start,
    trace_shared_support_plan,
)
from app.database.query_executor import execute_safe_query
from app.database.schema_reader import read_database_schema
from app.llm.client import generate_chat_completion
from app.llm.response_parser import extract_sql_from_response
from app.value_retrieval.retriever import (
    detect_referenced_tables,
    format_retrieved_values_for_prompt,
    is_strong_entity_grounding_candidate,
    retrieve_relevant_values,
)


# ------------------------------------------------------------------
# Per-search LLM support-action caches
# ------------------------------------------------------------------
# A1-A4 are support/reasoning actions.  On a local 3B model, generating them
# independently can dominate latency before A5 is even reached.  Complex
# searches may therefore prepare ONE shared support plan containing A1-A4.
# Individual MCTS actions still exist and still appear in paths; they simply
# consume their section of the shared plan instead of issuing another LLM
# request. A5/A6 are never served from the shared support-plan cache.
_INTERMEDIATE_ACTION_RESPONSE_CACHE: dict[tuple[str, ...], str] = {}
_SHARED_SUPPORT_PLAN_CACHE: dict[
    tuple[str, str, str],
    dict[ActionType, str],
] = {}
_SHARED_SUPPORT_PLAN_FAILED_KEYS: set[tuple[str, str, str]] = set()
# A1-A4 may be read by three parallel rollout workers. The controller normally
# pre-builds the shared plan before workers start; this re-entrant lock makes the
# fallback path safe too. A5/A6 never take this lock and remain fully parallel.
_SUPPORT_CACHE_LOCK = threading.RLock()


def _intermediate_cache_key(
    state: ReasoningState,
    action: ActionType,
) -> tuple[str, ...]:
    question_key = " ".join(
        state.question.strip().lower().split()
    )

    if action == ActionType.QUESTION_REPHRASING:
        return (action.value, question_key)

    if action == ActionType.SCHEMA_SELECTION:
        return (
            action.value,
            question_key,
            state.database_schema or "",
        )

    if action == ActionType.COLUMN_VALUE_IDENTIFICATION:
        return (
            action.value,
            question_key,
            state.selected_schema or state.database_schema or "",
            get_value_retrieval_context(state),
        )

    if action == ActionType.COLUMN_FUNCTION_IDENTIFICATION:
        return (
            action.value,
            question_key,
            state.identified_values or "",
        )

    # A5/A6 are intentionally not served from this cache. This fallback key
    # exists only for defensive completeness.
    return (
        action.value,
        question_key,
        state.current_sql() or "",
    )


def _shared_support_plan_key(
    state: ReasoningState,
) -> tuple[str, str, str]:
    """Return a per-question/schema/value key for the shared A1-A4 plan."""

    question_key = " ".join(
        state.question.strip().lower().split()
    )
    schema_key = state.database_schema or ""
    retrieved_key = get_value_retrieval_context(state)
    return (
        question_key,
        schema_key,
        retrieved_key,
    )


def _build_shared_support_plan_prompt(
    state: ReasoningState,
) -> str:
    """
    Build one compact prompt that plans A1-A4 together.

    The deterministic intent/query-plan layers and retrieved DB values remain
    authoritative.  The LLM is not asked to generate SQL here.
    """

    return f"""
ORIGINAL USER QUESTION:
{state.question}

QUESTION DECOMPOSITION:
{build_question_decomposition_prompt(state.question)}

QUESTION INTENT CONSTRAINTS:
{build_question_intent_constraints(state.question)}

STRUCTURED QUERY PLAN:
{build_structured_query_plan(state.question)}

HARD PLANNER CONTRACT:
{build_query_plan_hard_constraints_prompt(state.question)}

DATABASE SCHEMA:
{state.database_schema}

RETRIEVED DATABASE VALUES:
{get_value_retrieval_context(state)}

Produce all four support-action outputs in EXACTLY these tagged blocks:

<A1>
REPHRASED_QUESTION:
<clear rewrite>

CONDITIONS:
- <only literal/filtering conditions, or None>
</A1>

<A2>
TABLES:
- <minimum required table>

COLUMNS:
- <required table.column>

RELATIONSHIPS:
- <required schema-declared relationship, or None>
</A2>

<A3>
FILTERS:
- <grounded literal WHERE filter, or None>
</A3>

<A4>
FUNCTIONS:
- <required SQL operation, or None>
</A4>

RULES:
- Do not generate SQL.
- Use only real tables/columns/relationships from DATABASE SCHEMA.
- A3 text values must come from RETRIEVED DATABASE VALUES or an exact
  deterministic question-intent requirement.
- Numeric A3 filters must be explicitly requested by the user.
- Keep aggregation, GROUP BY, HAVING, ORDER BY and LIMIT in A4.
- Keep ordinary row filters in A3.
- HARD PLANNER CONTRACT is authoritative for result grain, column ownership,
  aggregation ownership and derived expressions.
- In A2, preserve the owner-qualified columns from HARD PLANNER CONTRACT.
- In A4, preserve its aggregation grain and derived-expression requirements.
- Never move a bound column to a different table merely because the column
  name sounds plausible.
- Do not invent values, dates, joins, tables or columns.
- Return all four tagged blocks and nothing else.
""".strip()


def _parse_shared_support_plan(
    output: str | None,
) -> dict[ActionType, str] | None:
    """Parse the exact tagged A1-A4 shared-plan response."""

    if not isinstance(output, str) or not output.strip():
        return None

    mapping = {
        "A1": ActionType.QUESTION_REPHRASING,
        "A2": ActionType.SCHEMA_SELECTION,
        "A3": ActionType.COLUMN_VALUE_IDENTIFICATION,
        "A4": ActionType.COLUMN_FUNCTION_IDENTIFICATION,
    }

    parsed: dict[ActionType, str] = {}

    for tag, action in mapping.items():
        match = re.search(
            rf"<{tag}>\s*(.*?)\s*</{tag}>",
            output,
            flags=re.IGNORECASE | re.DOTALL,
        )
        if match is None:
            return None

        section = match.group(1).strip()
        if not section:
            return None

        parsed[action] = section

    return parsed


def _build_deterministic_complex_support_plan(
    state: ReasoningState,
) -> dict[ActionType, str] | None:
    """
    Build A1-A4 from deterministic intent/query-plan facts for recognized
    complex/compound questions.  A1-A4 remain real MCTS actions and still
    appear in reasoning paths; this only removes the redundant PLAN LLM call.
    """

    try:
        intent = build_question_intent(
            state.question
        )
    except Exception:
        return None

    if intent.require_project_expense_vendor_projection:
        filters = [
            requirement.to_sql_hint()
            for requirement in intent.required_filters
        ]
        outputs = (
            intent.requested_output_order
            or sorted(intent.required_output_columns)
        )

        return {
            ActionType.QUESTION_REPHRASING: "\n".join(
                [
                    "REPHRASED_QUESTION:",
                    "Return only the explicitly requested expense/project fields "
                    "for a row satisfying all three relational filters.",
                    "",
                    "OUTPUTS:",
                    *[f"- {column}" for column in outputs],
                    "",
                    "CONDITIONS:",
                    *[f"- {item}" for item in filters],
                ]
            ),
            ActionType.SCHEMA_SELECTION: "\n".join(
                [
                    "TABLES:",
                    "- project_expenses",
                    "- projects",
                    "- purchase_orders",
                    "",
                    "COLUMNS / OWNERSHIP:",
                    "- expense_category -> project_expenses.expense_category",
                    "- expense_date -> project_expenses.expense_date",
                    "- location -> projects.location",
                    "- project_id filter -> projects.project_id",
                    "- expense amount filter -> project_expenses.amount",
                    "- vendor_id filter -> purchase_orders.vendor_id",
                    "",
                    "RELATIONSHIPS:",
                    "- project_expenses.project_id = projects.project_id",
                    "- vendor existence uses purchase_orders.project_id = projects.project_id",
                    "- do not join project_expenses directly to vendors",
                ]
            ),
            ActionType.COLUMN_VALUE_IDENTIFICATION: "\n".join(
                [
                    "FILTERS:",
                    *[f"- {item}" for item in filters],
                ]
            ),
            ActionType.COLUMN_FUNCTION_IDENTIFICATION: "\n".join(
                [
                    "FUNCTIONS:",
                    "- relational existence filter through purchase_orders",
                    "- no aggregation",
                    "- no ordering",
                    "- no wildcard projection",
                ]
            ),
        }

    try:
        plan = build_query_plan(
            state.question
        )
    except Exception:
        return None

    if not plan.is_complex:
        return None

    filters = [
        requirement.to_sql_hint()
        for requirement in intent.required_filters
    ]

    decomposition = (
        build_question_decomposition_prompt(
            state.question
        )
    )

    a1 = [
        "REPHRASED_QUESTION:",
        "Decompose and satisfy every instruction below as one database answer:",
        decomposition,
        "",
        "CONDITIONS:",
    ]
    a1.extend(
        [f"- {item}" for item in filters]
        if filters
        else ["- None"]
    )

    tables = sorted(
        plan.allowed_tables
        or intent.required_tables
    )
    a2 = [
        "TABLES:",
        *(
            [f"- {table}" for table in tables]
            if tables
            else ["- None"]
        ),
        "",
        "COLUMNS / OWNERSHIP:",
    ]

    if getattr(plan, "column_bindings", None):
        a2.extend(
            f"- {binding.to_prompt()}"
            for binding in plan.column_bindings
        )
    elif intent.required_output_columns:
        a2.extend(
            f"- {column}"
            for column in sorted(
                intent.required_output_columns
            )
        )
    else:
        a2.append("- None")

    a2.extend(
        [
            "",
            "RELATIONSHIPS:",
        ]
    )
    a2.extend(
        [
            f"- {edge.to_prompt()}"
            for edge in plan.required_join_edges
        ]
        if plan.required_join_edges
        else ["- None"]
    )

    a3 = [
        "FILTERS:",
        *(
            [f"- {item}" for item in filters]
            if filters
            else ["- None"]
        ),
    ]

    operations: list[str] = []
    for stage in plan.stages:
        for operation in stage.operations:
            if operation not in operations:
                operations.append(
                    operation
                )

    a4 = [
        "FUNCTIONS:",
        *(
            [f"- {item}" for item in operations]
            if operations
            else ["- None"]
        ),
    ]

    hard_contract = (
        build_query_plan_hard_constraints_prompt(
            state.question
        )
    )
    if (
        hard_contract
        and hard_contract
        != "No additional hard planner constraints."
    ):
        a2.extend(
            [
                "",
                "PLANNER HARD CONTRACT:",
                hard_contract,
            ]
        )
        a4.extend(
            [
                "",
                "PLANNER HARD CONTRACT:",
                hard_contract,
            ]
        )

    return {
        ActionType.QUESTION_REPHRASING: "\n".join(a1),
        ActionType.SCHEMA_SELECTION: "\n".join(a2),
        ActionType.COLUMN_VALUE_IDENTIFICATION: "\n".join(a3),
        ActionType.COLUMN_FUNCTION_IDENTIFICATION: "\n".join(a4),
    }


def prepare_shared_support_plan(
    state: ReasoningState,
) -> bool:
    """
    Prepare one reusable A1-A4 support plan.

    Returns True when a complete plan is available.  If generation or parsing
    fails, callers simply fall back to the existing per-action LLM path.
    """

    cache_key = _shared_support_plan_key(state)

    if cache_key in _SHARED_SUPPORT_PLAN_CACHE:
        return True

    if cache_key in _SHARED_SUPPORT_PLAN_FAILED_KEYS:
        return False

    deterministic_plan = (
        _build_deterministic_complex_support_plan(
            state
        )
    )
    if deterministic_plan is not None:
        _SHARED_SUPPORT_PLAN_CACHE[
            cache_key
        ] = deterministic_plan
        print(
            "[AlphaSQL performance] shared A1-A4 plan | "
            "source=deterministic-complex-plan | llm_call=false"
        )
        trace_shared_support_plan(
            question=state.question,
            source="deterministic-complex-plan",
            intent_constraints=build_question_intent_constraints(state.question),
            structured_plan=build_structured_query_plan(state.question),
            retrieved_values=get_value_retrieval_context(state),
            action_outputs=deterministic_plan,
        )
        return True

    try:
        response = generate_chat_completion(
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are the support-planning model inside an "
                        "Alpha-SQL Text-to-SQL system. Plan A1-A4 only. "
                        "Do not generate SQL. Follow the requested tagged "
                        "format exactly."
                    ),
                },
                {
                    "role": "user",
                    "content": _build_shared_support_plan_prompt(state),
                },
            ],
            temperature=0.0,
            max_tokens=420,
            request_label="PLAN",
        )
    except Exception as error:
        _SHARED_SUPPORT_PLAN_FAILED_KEYS.add(cache_key)
        print(
            "[AlphaSQL performance] shared A1-A4 plan unavailable | "
            f"generation_error={error}"
        )
        return False

    parsed = _parse_shared_support_plan(response)
    if parsed is None:
        _SHARED_SUPPORT_PLAN_FAILED_KEYS.add(cache_key)
        print(
            "[AlphaSQL performance] shared A1-A4 plan unavailable | "
            "parse_failed=true"
        )
        return False

    hard_contract = build_query_plan_hard_constraints_prompt(
        state.question
    )
    if (
        hard_contract
        and hard_contract != "No additional hard planner constraints."
    ):
        parsed[ActionType.SCHEMA_SELECTION] = (
            parsed[ActionType.SCHEMA_SELECTION].rstrip()
            + "\n\nPLANNER HARD CONTRACT:\n"
            + hard_contract
        )
        parsed[ActionType.COLUMN_FUNCTION_IDENTIFICATION] = (
            parsed[ActionType.COLUMN_FUNCTION_IDENTIFICATION].rstrip()
            + "\n\nPLANNER HARD CONTRACT:\n"
            + hard_contract
        )

    _SHARED_SUPPORT_PLAN_CACHE[cache_key] = parsed
    trace_shared_support_plan(
        question=state.question,
        source="llm-shared-support-plan",
        intent_constraints=build_question_intent_constraints(state.question),
        structured_plan=build_structured_query_plan(state.question),
        retrieved_values=get_value_retrieval_context(state),
        action_outputs=parsed,
    )
    return True


def _get_shared_support_action_response(
    state: ReasoningState,
    action: ActionType,
) -> str | None:
    """Return one A1-A4 section from the shared plan when available."""

    if action not in {
        ActionType.QUESTION_REPHRASING,
        ActionType.SCHEMA_SELECTION,
        ActionType.COLUMN_VALUE_IDENTIFICATION,
        ActionType.COLUMN_FUNCTION_IDENTIFICATION,
    }:
        return None

    if not prepare_shared_support_plan(state):
        return None

    return _SHARED_SUPPORT_PLAN_CACHE[
        _shared_support_plan_key(state)
    ].get(action)


def clear_intermediate_action_cache() -> None:
    """Clear all per-search support-action caches."""
    with _SUPPORT_CACHE_LOCK:
        _INTERMEDIATE_ACTION_RESPONSE_CACHE.clear()
        _SHARED_SUPPORT_PLAN_CACHE.clear()
        _SHARED_SUPPORT_PLAN_FAILED_KEYS.clear()


def _generate_chat_completion_text(
    *,
    messages: list[dict[str, str]],
    temperature: float,
    max_tokens: int,
    request_label: str,
) -> str:
    """Call the LLM and guarantee a non-empty text response.

    Some local-server failures can surface as ``None`` instead of an exception.
    Retry once, then raise a controlled RuntimeError instead of crashing later
    with ``NoneType has no attribute strip``.
    """

    last_problem = "LLM returned no text."

    for attempt in range(2):
        response = generate_chat_completion(
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            request_label=request_label,
        )

        if isinstance(response, str) and response.strip():
            return response

        if response is not None:
            converted = str(response)
            if converted.strip():
                return converted

        last_problem = (
            f"{request_label} LLM returned an empty/None response "
            f"on attempt {attempt + 1}."
        )

    raise RuntimeError(last_problem)


def _generate_or_reuse_action_response(
    *,
    state: ReasoningState,
    action: ActionType,
    system_prompt: str,
    user_prompt: str,
    temperature: float,
    max_tokens: int,
) -> str:
    deterministic_actions = {
        ActionType.QUESTION_REPHRASING,
        ActionType.SCHEMA_SELECTION,
        ActionType.COLUMN_VALUE_IDENTIFICATION,
        ActionType.COLUMN_FUNCTION_IDENTIFICATION,
    }

    messages = [
        {
            "role": "system",
            "content": system_prompt.strip(),
        },
        {
            "role": "user",
            "content": user_prompt.strip(),
        },
    ]

    if action in deterministic_actions:
        # Only support actions are serialized. This avoids duplicate A1-A4
        # fallback calls when multiple tree-parallel workers revisit the same
        # state. SQL-generating A5 and repair A6 calls bypass this lock.
        with _SUPPORT_CACHE_LOCK:
            cache_key = _intermediate_cache_key(
                state,
                action,
            )
            cached = _INTERMEDIATE_ACTION_RESPONSE_CACHE.get(
                cache_key
            )
            if isinstance(cached, str) and cached.strip():
                return cached

            # Prefer the one-call shared support plan. If it is unavailable,
            # retain the per-action LLM generation fallback.
            shared_response = _get_shared_support_action_response(
                state,
                action,
            )
            if isinstance(shared_response, str) and shared_response.strip():
                _INTERMEDIATE_ACTION_RESPONSE_CACHE[cache_key] = shared_response
                return shared_response

            response = _generate_chat_completion_text(
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                request_label=action.value,
            )
            _INTERMEDIATE_ACTION_RESPONSE_CACHE[cache_key] = response
            return response

    return _generate_chat_completion_text(
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
        request_label=action.value,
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


def remove_sorting_from_conditions(
    output: str,
) -> str:
    """
    Remove sorting instructions from the A1
    CONDITIONS section.
    """

    lines = output.splitlines()

    rephrased_lines: list[str] = []
    condition_lines: list[str] = []

    inside_conditions = False

    for line in lines:
        stripped = line.strip()

        if stripped.upper().startswith(
            "REPHRASED_QUESTION:"
        ):
            inside_conditions = False

            text_after_heading = stripped.split(
                ":",
                maxsplit=1,
            )[1].strip()

            rephrased_lines.append(
                "REPHRASED_QUESTION:"
            )

            if text_after_heading:
                rephrased_lines.append(
                    text_after_heading
                )

            continue

        if stripped.upper().startswith(
            "CONDITIONS:"
        ):
            inside_conditions = True
            continue

        if inside_conditions:
            if not stripped.startswith("-"):
                continue

            condition = stripped[1:].strip()
            normalized_condition = condition.lower()

            contains_sorting = (
                "order by" in normalized_condition
                or "ordered by" in normalized_condition
                or "sort by" in normalized_condition
                or "sorted by" in normalized_condition
                or re.search(
                    r"\b(?:asc|desc)\b",
                    normalized_condition,
                )
                is not None
            )

            if contains_sorting:
                continue

            if (
                condition
                and condition not in condition_lines
            ):
                condition_lines.append(
                    condition
                )

        elif stripped:
            rephrased_lines.append(
                line.rstrip()
            )

    if not rephrased_lines:
        rephrased_lines = [
            "REPHRASED_QUESTION:",
            output.strip(),
        ]

    cleaned_lines = list(
        rephrased_lines
    )

    cleaned_lines.append("")
    cleaned_lines.append(
        "CONDITIONS:"
    )

    if condition_lines:
        for condition in condition_lines:
            cleaned_lines.append(
                f"- {condition}"
            )
    else:
        cleaned_lines.append(
            "- None"
        )

    return "\n".join(
        cleaned_lines
    ).strip()


def clean_filter_expression(
    expression: str,
) -> str:
    """
    Remove sorting accidentally attached to an
    A3 filter expression.
    """

    cleaned = expression.strip()

    sorting_patterns = [
        r"\s+AND\s+ORDER\s+BY\b.*$",
        (
            r"\s+AND\s+"
            r"[a-zA-Z_][a-zA-Z0-9_.]*"
            r"\s+(?:ASC|DESC)\b.*$"
        ),
        r"\s+ORDER\s+BY\b.*$",
        (
            r"\s+"
            r"[a-zA-Z_][a-zA-Z0-9_.]*"
            r"\s+(?:ASC|DESC)\b.*$"
        ),
    ]

    for pattern in sorting_patterns:
        cleaned = re.sub(
            pattern,
            "",
            cleaned,
            flags=re.IGNORECASE,
        ).strip()

    return cleaned


def sanitize_a3_output(
    output: str,
    *,
    question: str,
    retrieved_context: str,
) -> str:
    """
    Validate and clean A3 filters.

    Text equality values must be grounded in values retrieved
    from the real SQLite database.

    Numeric comparison literals may be used only when the
    number appears explicitly in the user's question.
    """

    filter_pattern = re.compile(
        (
            r"^"
            r"("
            r"(?:"
            r"[a-zA-Z_][a-zA-Z0-9_]*\."
            r")?"
            r"[a-zA-Z_][a-zA-Z0-9_]*"
            r")"
            r"\s*"
            r"(=|!=|<>|>=|<=|>|<)"
            r"\s*"
            r"("
            r"'[^']*'"
            r'|"[^"]*"'
            r"|-?\d+(?:\.\d+)?"
            r")"
            r"$"
        ),
        flags=re.IGNORECASE,
    )

    retrieved_value_map = (
        extract_retrieved_value_map(
            retrieved_context
        )
    )

    question_numbers = set(
        re.findall(
            r"(?<![\w.])-?\d+(?:\.\d+)?(?![\w.])",
            question,
        )
    )

    forbidden_ungrounded_values = {
        "all",
        "all vendor",
        "all vendors",
        "all material",
        "all materials",
        "all project",
        "all projects",
        "everything",
        "every",
        "any",
        "none",
        "null",
        "last year",
        "this year",
        "previous year",
        "last month",
        "this month",
        "previous month",
        "today",
        "yesterday",
        "tomorrow",
        "above",
        "below",
        "greater than",
        "less than",
        "at least",
        "at most",
    }

    cleaned_filters: list[str] = []

    for line in output.splitlines():
        stripped = line.strip()

        if not stripped.startswith("-"):
            continue

        expression = stripped[1:].strip()

        if expression.lower() == "none":
            continue

        expression = clean_filter_expression(
            expression
        )

        match = filter_pattern.match(
            expression
        )

        if not match:
            continue

        column = match.group(1)
        operator = match.group(2)
        raw_value = match.group(3)

        normalized_column = column.lower()
        bare_column = (
            normalized_column.split(".")[-1]
        )

        # Quoted values are categorical/text values.
        if (
            raw_value.startswith("'")
            or raw_value.startswith('"')
        ):
            value = raw_value[1:-1].strip()

            if not value:
                continue

            if (
                value.casefold()
                in forbidden_ungrounded_values
            ):
                continue

            # Retrieved dates are not automatically user-requested filters.
            # A full date may be used only when the user explicitly supplied
            # that same YYYY-MM-DD value.  Year-level temporal requirements
            # are handled by the deterministic question-intent contract.
            if (
                bare_column.endswith("_date")
                or bare_column == "date"
            ):
                if re.fullmatch(
                    r"\d{4}-\d{2}-\d{2}",
                    value,
                ):
                    if value not in question:
                        continue

            allowed_values = (
                retrieved_value_map.get(
                    normalized_column
                )
                or retrieved_value_map.get(
                    bare_column
                )
            )

            # A3 may not invent string literals.
            if not allowed_values:
                continue

            canonical_lookup = {
                allowed_value.casefold(): allowed_value
                for allowed_value in allowed_values
            }

            canonical_value = canonical_lookup.get(
                value.casefold()
            )

            if canonical_value is None:
                continue

            # For categorical values we currently allow
            # equality / inequality only.
            if operator not in {"=", "!=", "<>"}:
                continue

            escaped_value = (
                canonical_value.replace(
                    "'",
                    "''",
                )
            )

            normalized_expression = (
                f"{column} {operator} "
                f"'{escaped_value}'"
            )

        # Unquoted values are numeric literals.
        else:
            numeric_value = raw_value.strip()

            # Numeric filters must be explicitly grounded in
            # a number written by the user.
            if numeric_value not in question_numbers:
                continue

            normalized_expression = (
                f"{column} {operator} "
                f"{numeric_value}"
            )

        if (
            normalized_expression
            not in cleaned_filters
        ):
            cleaned_filters.append(
                normalized_expression
            )

    # Add exact high-confidence filters from the deterministic question
    # contract even if the small model omitted A3 or used a synonym.
    intent = build_question_intent(question)
    for requirement in intent.required_filters:
        expression = requirement.to_sql_hint()
        if expression not in cleaned_filters:
            cleaned_filters.append(expression)

    if not cleaned_filters:
        return "FILTERS:\n- None"

    lines = ["FILTERS:"]

    for filter_expression in cleaned_filters:
        lines.append(
            f"- {filter_expression}"
        )

    return "\n".join(lines)

def sanitize_a4_output(
    output: str,
    *,
    question: str,
) -> str:
    """
    Clean A4 output and add deterministic operations required by the
    question-intent contract.

    The LLM may still contribute operations for questions that are not covered
    by a high-confidence contract.  Contract operations replace contradictory
    ordering/aggregation instructions instead of merely appending to them.
    """

    operations: list[str] = []
    allowed_operation_pattern = re.compile(
        r"^(?:COUNT\b.*|SUM\b.*|AVG\b.*|MIN\b.*|MAX\b.*|"
        r"GROUP\s+BY\b.*|HAVING\b.*|ORDER\s+BY\b.*|LIMIT\b.*|STRFTIME\b.*|"
        r"LOWER\b.*|UPPER\b.*|SUBSTR\b.*|DERIVED\b.*|TOP\b.*|PREAGGREGATE\b.*|"
        r"ABS\b.*|ELIGIBLE\b.*|RANK\b.*|THEN\b.*|None)$",
        flags=re.IGNORECASE,
    )

    for line in output.splitlines():
        stripped = line.strip()
        if not stripped.startswith("-"):
            continue
        operation = stripped[1:].strip()
        if not operation or not allowed_operation_pattern.match(operation):
            continue
        if operation.lower() == "none":
            continue
        if operation not in operations:
            operations.append(operation)

    intent = build_question_intent(question)

    def remove_prefix(prefix: str) -> None:
        nonlocal operations
        operations = [
            item for item in operations
            if not item.lower().startswith(prefix.lower())
        ]

    def add(operation: str) -> None:
        if operation not in operations:
            operations.append(operation)

    if intent.require_sum_expenses:
        # Remove misleading MAX/MIN of individual expense rows.
        operations = [
            item for item in operations
            if not re.match(
                r"^(?:MAX|MIN)\s*\(\s*(?:project_expenses\.)?amount\s*\)",
                item,
                flags=re.IGNORECASE,
            )
        ]
        if not any(item.lower().startswith("sum(") for item in operations):
            add("SUM(project_expenses.amount)")

    if intent.require_group_by_project:
        remove_prefix("GROUP BY")
        add("GROUP BY projects.project_id, projects.project_name")

    if intent.budget_ratio_threshold is not None:
        remove_prefix("HAVING")
        operator = intent.budget_ratio_operator or ">"
        threshold = f"{intent.budget_ratio_threshold:g}"
        add(
            "HAVING SUM(project_expenses.amount) "
            f"{operator} projects.approved_budget * {threshold}"
        )

    if intent.require_correct_budget_percentage_direction:
        add("DERIVED percentage_spent = SUM(project_expenses.amount) * 100.0 / projects.approved_budget")

    if intent.require_top_expense_categories is not None:
        add("GROUP BY selected project, project_expenses.expense_category")
        add("SUM(project_expenses.amount) AS category_expense")
        add(f"TOP {intent.require_top_expense_categories} categories by category_expense DESC")

    if intent.require_separate_po_expense_preaggregation:
        add("PREAGGREGATE purchase_orders: SUM(total_amount) GROUP BY project_id")
        add("PREAGGREGATE project_expenses: SUM(amount) GROUP BY project_id")
        add("ABS(total_po_amount - total_expenses) AS difference")

    if intent.require_lowest_vendor_active_project_stage:
        add("ELIGIBLE vendors via projects.project_status = 'Active'")
        add("RANK eligible vendors by vendors.performance_rating ASC and select one vendor")
        add("THEN fetch selected vendor purchase_orders -> purchase_order_items -> materials")

    if intent.require_remaining_budget:
        add(
            "DERIVED remaining_budget = projects.approved_budget - "
            "COALESCE(SUM(project_expenses.amount), 0)"
        )

    if (
        intent.required_temporal_column is not None
        and intent.required_temporal_year is not None
    ):
        remove_prefix("STRFTIME")
        add(
            "STRFTIME('%Y', "
            f"{intent.required_temporal_column}) = "
            f"'{intent.required_temporal_year}'"
        )

    if intent.require_delivery_quantity_aggregation:
        add(
            "PREAGGREGATE material_deliveries: "
            "SUM(delivered_quantity) GROUP BY po_item_id"
        )
        add(
            "DERIVED remaining_quantity = "
            "purchase_order_items.ordered_quantity - delivered_quantity"
        )
        add(
            "THEN keep rows where delivered_quantity < "
            "purchase_order_items.ordered_quantity"
        )

    if intent.order_by:
        remove_prefix("ORDER BY")
        direction = (intent.order_direction or "ASC").upper()
        if intent.order_by == "total_expenses":
            add(f"ORDER BY SUM(project_expenses.amount) {direction}")
        elif intent.order_by == "percentage_spent":
            add(
                "ORDER BY (SUM(project_expenses.amount) * 100.0 / "
                f"projects.approved_budget) {direction}"
            )
        elif intent.order_by == "difference":
            add(f"ORDER BY difference {direction}")
        else:
            add(f"ORDER BY {intent.order_by} {direction}")

    if intent.limit is not None:
        remove_prefix("LIMIT")
        add(f"LIMIT {intent.limit}")

    if not operations:
        return "FUNCTIONS:\n- None"

    return "FUNCTIONS:\n" + "\n".join(
        f"- {operation}" for operation in operations
    )


def safely_extract_sql(
    output: str,
) -> tuple[str | None, str | None]:
    """
    Extract SQL without allowing malformed LLM output
    to crash the complete MCTS search.
    """

    try:
        sql = extract_sql_from_response(
            output
        )

    except Exception as error:
        return (
            None,
            (
                "No SELECT or WITH query was found "
                "in the LLM response. "
                f"Parser error: {error}"
            ),
        )

    if not sql or not sql.strip():
        return (
            None,
            (
                "No SELECT or WITH query was found "
                "in the LLM response."
            ),
        )

    return sql.strip(), None


def record_failed_sql_generation(
    state: ReasoningState,
    *,
    action: ActionType,
    raw_output: str,
    error_message: str,
) -> None:
    """
    Record an unsuccessful A5 or A6 response without
    crashing the complete MCTS search.

    If A6 fails but A5 already produced a valid SQL query,
    preserve the successful A5 execution instead of
    incorrectly turning the candidate into a failed one.
    """

    previous_sql = state.current_sql()
    previous_execution = state.execution_result

    if (
        action == ActionType.SQL_REVISION
        and previous_sql
    ):
        previous_was_valid = bool(
            previous_execution
            and previous_execution.get("success")
            and previous_execution.get(
                "semantic_success",
                True,
            )
            and not state.execution_error
        )

        if previous_was_valid:
            # A6 failed to produce a replacement, but A5
            # had already produced a valid SQL query.
            state.revised_sql = None
            state.execution_result = previous_execution
            state.execution_error = None
            return

        # A5 was invalid and A6 also failed.
        state.revised_sql = previous_sql

        state.execution_result = {
            "success": False,
            "message": error_message,
            "sql": previous_sql,
            "columns": [],
            "rows": [],
            "row_count": 0,
            "semantic_success": False,
            "semantic_errors": [
                error_message,
            ],
        }

        state.execution_error = error_message
        return

    # A5 produced no usable SQL.
    state.generated_sql = None

    state.execution_result = {
        "success": False,
        "message": error_message,
        "sql": raw_output,
        "columns": [],
        "rows": [],
        "row_count": 0,
        "semantic_success": False,
        "semantic_errors": [
            error_message,
        ],
    }

    state.execution_error = error_message


def build_reasoning_history(
    state: ReasoningState,
) -> str:
    """
    Convert previous reasoning steps into prompt context.
    """

    if not state.reasoning_history:
        return (
            "No previous reasoning actions."
        )

    lines: list[str] = []

    for step in state.reasoning_history:
        lines.append(
            f"{step.action.value} - "
            f"{step.action_name}:"
        )

        lines.append(
            step.output
        )

        lines.append("")

    return "\n".join(
        lines
    ).strip()


@lru_cache(maxsize=128)
def get_cached_value_retrieval_context(
    question: str,
) -> str:
    """
    Retrieve ranked database values once per unique
    normalized question.

    Alpha-SQL can execute several actions and rollouts for
    the same question. Caching prevents the value-retrieval
    pipeline from repeating identical work for every action.
    """

    try:
        return (
            format_retrieved_values_for_prompt(
                question=question,
            )
        )

    except Exception as error:
        return (
            "Value retrieval failed. "
            "Do not invent database values. "
            f"Error: {error}"
        )


def get_value_retrieval_context(
    state: ReasoningState,
) -> str:
    """
    Return cached retrieved-value context for the current
    user question.
    """

    normalized_question = " ".join(
        state.question.strip().split()
    )

    return get_cached_value_retrieval_context(
        normalized_question
    )


def extract_retrieved_value_map(
    retrieved_context: str,
) -> dict[str, set[str]]:
    """
    Parse retrieved database values from the value-retrieval
    prompt context.

    Expected lines look like:

    - material_deliveries.delivery_status = 'Delayed'
      [edit_rank=1, ...]

    Both fully-qualified and bare column names are indexed.
    """

    value_map: dict[str, set[str]] = {}

    pattern = re.compile(
        (
            r"^\s*-\s*"
            r"([a-zA-Z_][a-zA-Z0-9_]*"
            r"(?:\.[a-zA-Z_][a-zA-Z0-9_]*)?)"
            r"\s*=\s*"
            r"['\"]([^'\"]+)['\"]"
        ),
        flags=re.MULTILINE,
    )

    for match in pattern.finditer(
        retrieved_context
    ):
        full_column = match.group(1).lower()
        bare_column = full_column.split(".")[-1]
        value = match.group(2)

        value_map.setdefault(
            full_column,
            set(),
        ).add(value)

        value_map.setdefault(
            bare_column,
            set(),
        ).add(value)

    return value_map


def extract_sql_text_filters(
    sql: str,
) -> list[tuple[str, str, str]]:
    """
    Extract simple text equality and LIKE filters.

    Supported forms include:

        table.column = 'value'
        table.column LIKE '%value%'
        LOWER(table.column) LIKE '%value%'
        UPPER(table.column) = 'VALUE'

    Returning the operator prevents an LLM from bypassing exact value
    grounding simply by changing ``=`` into ``LIKE``.
    """

    pattern = re.compile(
        (
            r"(?:(?:LOWER|UPPER)\s*\(\s*)?"
            r"\b("
            r"[a-zA-Z_][a-zA-Z0-9_]*"
            r"(?:\.[a-zA-Z_][a-zA-Z0-9_]*)?"
            r")"
            r"\s*\)?\s*"
            r"(=|LIKE)\s*"
            r"(['\"])(.*?)\3"
        ),
        flags=re.IGNORECASE | re.DOTALL,
    )

    return [
        (
            match.group(1),
            match.group(2).upper(),
            match.group(4),
        )
        for match in pattern.finditer(sql)
    ]


def _question_allows_like_filter(
    state: ReasoningState,
    sql_value: str,
) -> bool:
    """
    Return True only when the user explicitly requested substring/fuzzy
    matching and the LIKE fragment itself came from the user question.
    """

    normalized_question = " ".join(
        state.question.strip().casefold().split()
    )

    explicitly_fuzzy = bool(
        re.search(
            (
                r"\b("
                r"contains?|containing|"
                r"starts?\s+with|"
                r"ends?\s+with|"
                r"similar\s+to|"
                r"like"
                r")\b"
            ),
            normalized_question,
            flags=re.IGNORECASE,
        )
    )

    if not explicitly_fuzzy:
        return False

    literal_fragment = sql_value.replace("%", " " ).replace("_", " " )
    literal_fragment = " ".join(
        literal_fragment.strip().casefold().split()
    )

    if not literal_fragment:
        return False

    return literal_fragment in normalized_question


def _intent_allows_text_filter(
    state: ReasoningState,
    column: str,
    sql_value: str,
) -> bool:
    """Return True when a deterministic question-intent filter authorizes the literal."""

    intent = build_question_intent(state.question)
    bare_column = column.lower().split(".")[-1]
    normalized_value = " ".join(sql_value.strip().casefold().split())

    for requirement in intent.required_filters:
        if not requirement.value_is_text:
            continue
        if requirement.operator != "=":
            continue
        if requirement.column.lower().split(".")[-1] != bare_column:
            continue
        if " ".join(requirement.value.strip().casefold().split()) == normalized_value:
            return True

    return False


def validate_sql_value_grounding(
    state: ReasoningState,
    sql: str,
) -> list[str]:
    """
    Validate SQL string literals against retrieved SQLite values and reject
    obvious placeholder literals even when A3 was skipped.
    """

    retrieved_context = get_value_retrieval_context(state)
    value_map = extract_retrieved_value_map(retrieved_context)
    errors: list[str] = []
    intent = build_question_intent(state.question)

    placeholder_values = {
        "vendor_name",
        "project_name",
        "material_name",
        "activity_name",
        "milestone_name",
        "contractor_name",
        "vendor name",
        "project name",
        "material name",
        "activity name",
        "milestone name",
        "contractor name",
        "value",
        "name",
        "status",
    }

    for (
        column,
        operator,
        sql_value,
    ) in extract_sql_text_filters(sql):
        normalized_column = column.lower()
        bare_column = normalized_column.split(".")[-1]
        normalized_value = " ".join(sql_value.strip().lower().split())

        # Approximate natural-language text must first be resolved through the
        # custom value-retrieval pipeline.  Do not let A5/A6 evade that rule by
        # swapping an exact equality filter for LIKE '%user text%'.
        if operator == "LIKE":
            if _question_allows_like_filter(
                state=state,
                sql_value=sql_value,
            ):
                continue

            errors.append(
                f"Value grounding failed for {column}: SQL used LIKE "
                f"{sql_value!r}, but the user did not explicitly request "
                "substring/fuzzy matching. Resolve the user's approximate "
                "text through value retrieval and use the exact retrieved "
                "database value with '=' instead."
            )
            continue

        if (
            intent.required_temporal_column is not None
            and intent.required_temporal_year is not None
            and (
                bare_column.endswith("_date")
                or bare_column == "date"
            )
        ):
            required_date_column = (
                intent.required_temporal_column
                .lower()
                .split(".")[-1]
            )

            if bare_column != required_date_column:
                errors.append(
                    f"Value grounding failed for {column}: the user requested "
                    f"{intent.required_temporal_column} for calendar year "
                    f"{intent.required_temporal_year}, not {column}."
                )
                continue

            if re.fullmatch(
                r"\d{4}-\d{2}-\d{2}",
                sql_value.strip(),
            ):
                errors.append(
                    f"Value grounding failed for {column}: the user requested "
                    f"the whole year {intent.required_temporal_year}, so the SQL "
                    f"must not invent the exact date {sql_value!r}."
                )
                continue

        if normalized_value in placeholder_values or normalized_value == bare_column:
            errors.append(
                f"Value grounding failed for {column}: {sql_value!r} is a placeholder, not a real database value."
            )
            continue

        allowed_values = value_map.get(normalized_column) or value_map.get(bare_column)
        if not allowed_values:
            if _intent_allows_text_filter(
                state=state,
                column=column,
                sql_value=sql_value,
            ):
                continue

            errors.append(
                f"Value grounding failed for {column}: SQL used {sql_value!r}, "
                "but that text literal was not found in retrieved database values "
                "and is not a deterministic filter required by the user question."
            )
            continue

        allowed_lookup = {value.casefold(): value for value in allowed_values}
        if sql_value.casefold() in allowed_lookup:
            continue

        expected_values = ", ".join(repr(value) for value in sorted(allowed_values))
        errors.append(
            f"Value grounding failed for {column}: SQL used {sql_value!r}, "
            f"but value retrieval found database value(s) {expected_values}. "
            "Use the retrieved database spelling exactly."
        )

    return errors


ENTITY_LOOKUP_COLUMN_PATTERNS: tuple[tuple[str, str], ...] = (
    (r"\bmaterials?\b|\bmaterial[_\s]+(?:ids?|names?|cost)\b", "material_name"),
    (r"\bvendors?\b|\bsuppliers?\b|\bvendor[_\s]+(?:ids?|names?)\b", "vendor_name"),
    (r"\bcontractors?\b|\bcontractor[_\s]+(?:ids?|names?)\b", "contractor_name"),
    (r"\bprojects?\b|\bproject[_\s]+(?:ids?|names?)\b", "project_name"),
    (r"\bactivities?\b|\bactivity[_\s]+(?:ids?|names?)\b", "activity_name"),
    (r"\bmilestones?\b|\bmilestone[_\s]+(?:ids?|names?)\b", "milestone_name"),
)


_GENERIC_ENTITY_TARGET_WORDS = {
    "a", "all", "an", "any", "each", "every", "my", "that", "the", "this",
    "active", "activity", "activities", "completed", "contractor", "contractors",
    "delayed", "details", "highest", "id", "ids", "least", "lowest", "material",
    "materials", "milestone", "milestones", "most", "name", "names", "order",
    "orders", "project", "projects", "purchase", "responsible", "status", "vendor",
    "vendors",
}


_FILTER_PREDICATE_FIELD_WORDS = {
    "amount",
    "budget",
    "category",
    "completion",
    "cost",
    "count",
    "date",
    "duration",
    "email",
    "id",
    "ids",
    "location",
    "number",
    "percent",
    "percentage",
    "progress",
    "quantity",
    "rating",
    "reason",
    "specialisation",
    "specialization",
    "status",
}


_FILTER_PREDICATE_RELATION_WORDS = {
    "above",
    "after",
    "are",
    "before",
    "below",
    "between",
    "equal",
    "equals",
    "greater",
    "is",
    "less",
    "like",
    "over",
    "under",
}


def _looks_like_filter_predicate(text: str) -> bool:
    """Return True when a short ``of/for`` phrase is a filter, not a name.

    ``_detect_explicit_named_entity_lookup`` intentionally supports natural
    phrases such as ``details of FlowLine Piping Solutions``. A broad
    ``of/for <text>`` extractor, however, must not reinterpret ordinary filter
    clauses such as ``for completion percent is 100`` as a named contractor.

    This helper stays schema-agnostic: it looks for comparison syntax and for
    field-like words combined with a numeric/date value or a comparison word.
    It does not try to decide which table owns the filter.
    """

    cleaned = re.sub(r"^[\s'\"]+|[\s'\"]+$", "", text.strip())
    if not cleaned:
        return False

    if re.search(r"(?:!=|<>|>=|<=|=|>|<)", cleaned):
        return True

    tokens = [
        token.casefold()
        for token in re.findall(r"[A-Za-z0-9][A-Za-z0-9_-]*", cleaned)
    ]
    token_set = set(tokens)
    has_field_word = bool(token_set & _FILTER_PREDICATE_FIELD_WORDS)
    has_relation_word = bool(token_set & _FILTER_PREDICATE_RELATION_WORDS)
    has_numeric_value = bool(
        re.search(r"(?<![A-Za-z])[-+]?\d+(?:\.\d+)?%?(?![A-Za-z])", cleaned)
    )
    has_date_value = bool(
        re.search(r"\b\d{4}[-/]\d{1,2}[-/]\d{1,2}\b", cleaned)
    )

    # Natural text filters often omit ``is``: ``for location Kochi`` or
    # ``for status Active``. If the phrase starts with a known non-name field
    # and supplies at least one value token, it is a predicate rather than a
    # named EPC entity. This prevents the nearest-entity heuristic from turning
    # ``location Kochi`` into an activity_name lookup merely because
    # ``activity name`` appeared earlier in the SELECT list.
    starts_with_field = bool(
        tokens
        and tokens[0] in _FILTER_PREDICATE_FIELD_WORDS
        and len(tokens) >= 2
    )

    # A comparison word sitting between a left-hand phrase and a value is
    # itself strong predicate evidence even when the schema phrase is misspelled
    # (e.g. ``expense catogry is labour``).  Typed entity forms such as
    # ``vendor name is X`` are handled by the earlier dedicated ``name is``
    # extractor, which extracts only X, so this does not weaken fail-closed
    # entity grounding.
    has_infix_relation = any(
        token in _FILTER_PREDICATE_RELATION_WORDS
        and 0 < index < len(tokens) - 1
        for index, token in enumerate(tokens)
    )

    return bool(
        has_infix_relation
        or starts_with_field
        or (
            has_field_word
            and (has_relation_word or has_numeric_value or has_date_value)
        )
    )


def _looks_like_explicit_entity_value(text: str) -> bool:
    """Return True only for short literal-looking entity phrases.

    This deliberately stays conservative.  Its purpose is not to resolve the
    entity; the retrieval pipeline still does that.  It only detects that the
    user supplied a specific name-like value and therefore that removing the
    entity filter would change the question into an unfiltered query.
    """

    cleaned = re.sub(r"^[\s'\"]+|[\s'\"]+$", "", text.strip())
    cleaned = re.sub(
        r"\s+(?:inside|in)\s+(?:my|the)\s+database\s*$",
        "",
        cleaned,
        flags=re.IGNORECASE,
    ).strip()

    if not cleaned:
        return False

    # ``of`` and ``for`` can introduce a real entity name, but they also
    # introduce ordinary predicates. Never turn a predicate-looking phrase
    # into a mandatory named-entity filter.
    if _looks_like_filter_predicate(cleaned):
        return False

    tokens = re.findall(r"[A-Za-z0-9][A-Za-z0-9_-]*", cleaned)
    if not 1 <= len(tokens) <= 6:
        return False

    lowered = {token.casefold() for token in tokens}
    if lowered & _GENERIC_ENTITY_TARGET_WORDS:
        return False

    return any(re.search(r"[A-Za-z]", token) for token in tokens)


def _detect_explicit_named_entity_lookup(
    question: str,
) -> tuple[str, str] | None:
    """Detect a typed, explicit name lookup without guessing its DB value.

    The name phrase is detected first, then bound to the nearest entity field
    mentioned in the question.  This matters for queries such as:

        "Find FlowLe Pip Solutons and show its vendor id ... material ids ..."

    where the supplied name identifies the vendor, not the later material IDs.
    """

    compact = " ".join(question.strip().split())
    if not compact:
        return None

    extraction_patterns = (
        r"\bfind\s+(.+?)(?=\s+(?:and|then)\s+(?:show|give|list|display)\b|\s+show\b|,|$)",
        r"\b(?:named|called|name\s+is)\s+['\"]?(.+?)['\"]?(?=,|\s+(?:and|then)\b|$)",
        r"\b(?:of|for)\s+(.+?)(?=,|\s+(?:and|then)\s+(?:show|give|list|display)\b|$)",
    )

    target_match: re.Match[str] | None = None
    user_entity_text: str | None = None

    for pattern in extraction_patterns:
        match = re.search(pattern, compact, flags=re.IGNORECASE)
        if not match:
            continue

        candidate = match.group(1).strip()
        if _looks_like_explicit_entity_value(candidate):
            target_match = match
            user_entity_text = candidate
            break

    if target_match is None or user_entity_text is None:
        return None

    target_center = (target_match.start(1) + target_match.end(1)) / 2.0
    nearest: tuple[float, int, str] | None = None

    for priority, (pattern, column) in enumerate(ENTITY_LOOKUP_COLUMN_PATTERNS):
        for entity_match in re.finditer(pattern, compact, flags=re.IGNORECASE):
            entity_center = (entity_match.start() + entity_match.end()) / 2.0
            distance = abs(entity_center - target_center)
            candidate_key = (distance, priority, column)
            if nearest is None or candidate_key < nearest:
                nearest = candidate_key

    if nearest is None:
        # The explicit entity TYPE itself may be misspelled (for example
        # ``vender nam ...``). The value-retrieval layer already performs
        # conservative typo-aware table detection. Reuse that signal only as a
        # fail-closed fallback, and only when it identifies exactly ONE
        # name-bearing entity table. This prevents an unresolved named entity
        # from being weakened into LIKE/fuzzy SQL merely because the entity
        # label had a typo.
        table_to_name_column = {
            "materials": "material_name",
            "vendors": "vendor_name",
            "contractors": "contractor_name",
            "projects": "project_name",
            "construction_activities": "activity_name",
            "project_milestones": "milestone_name",
        }
        referenced_entity_columns = {
            table_to_name_column[table_name]
            for table_name in detect_referenced_tables(compact)
            if table_name in table_to_name_column
        }
        if len(referenced_entity_columns) != 1:
            return None
        return next(iter(referenced_entity_columns)), user_entity_text

    return nearest[2], user_entity_text


def validate_required_retrieved_entity_filter(
    state: ReasoningState,
    sql: str,
) -> list[str]:
    """
    Prevent A5/A6 from deleting a strongly grounded entity condition.

    MCTS paths are allowed to skip A3.  Therefore a strong entity value found
    directly by the custom LSH + lexical + embedding retrieval pipeline must
    still survive into the final SQL even when ``state.identified_values`` is
    empty.

    Only strong lexical/fuzzy evidence is promoted to a hard requirement; an
    embedding-only semantic match is not enough to force a filter.
    """

    try:
        # Inspect the full normal retrieval shortlist rather than only the
        # top five. A strong full entity match can otherwise be hidden behind
        # several weaker exact one-token values such as the category "Solar".
        candidates = retrieve_relevant_values(
            question=state.question,
            maximum_results=15,
        )
    except Exception:
        # The normal value-retrieval context already reports retrieval errors.
        # Do not turn a secondary safeguard into a new runtime failure.
        return []

    # Use exactly the same strong-entity definition as the retriever's final
    # ranking. This keeps prompt ranking and hard SQL validation consistent.
    strong_candidates = [
        candidate
        for candidate in candidates
        if is_strong_entity_grounding_candidate(candidate)
    ]

    explicit_lookup = _detect_explicit_named_entity_lookup(state.question)

    if explicit_lookup is not None:
        expected_lookup_column, user_entity_text = explicit_lookup

        # When the question names a specific typed entity (for example a
        # material) only a strong candidate from that entity-name column can
        # satisfy the lookup.  A strong incidental value from another column
        # must not mask a failed material/vendor/contractor lookup.
        typed_strong_candidates = [
            candidate
            for candidate in strong_candidates
            if candidate.column_name.strip().casefold()
            == expected_lookup_column
        ]

        if not typed_strong_candidates:
            return [
                (
                    "Explicit entity lookup could not be grounded. "
                    f"The question supplies the specific {expected_lookup_column} "
                    f"text {user_entity_text!r}, but value retrieval did not "
                    "produce a strong exact database entity candidate for that "
                    "column. Do not delete the entity condition, weaken it to an "
                    "unrelated filter, or return unfiltered rows. Keep this SQL "
                    "candidate invalid until value retrieval resolves the exact "
                    "database value."
                )
            ]

        strong_candidates = typed_strong_candidates

    if not strong_candidates:
        return []

    best = max(
        strong_candidates,
        key=lambda candidate: (
            candidate.edit_similarity,
            len(candidate.matched_phrase.split()),
            candidate.combined_rank_score,
            candidate.embedding_similarity,
            candidate.schema_context_score,
        ),
    )

    expected_column = best.column_name.strip().casefold()
    expected_value = str(best.value).strip().casefold()
    normalized_sql = " ".join(sql.casefold().split())

    if (
        expected_column in normalized_sql
        and expected_value in normalized_sql
    ):
        return []

    return [
        (
            "SQL dropped a strongly grounded entity condition. "
            f"The user's wording matched {best.qualified_column} = "
            f"{best.value!r} with lexical similarity "
            f"{best.edit_similarity:.3f}. Preserve that exact retrieved "
            "entity filter instead of deleting or weakening it."
        )
    ]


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
        requested_order = list(
            getattr(intent, "requested_output_order", None) or []
        )
        if requested_order:
            requested_outputs = requested_order
        else:
            requested_outputs = sorted(
                str(item)
                for item in (
                    getattr(intent, "required_output_columns", None) or set()
                )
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
{build_relationship_scope_contract(
    question=question,
    identified_values=state.identified_values,
    sql=state.current_sql(),
)}

DATABASE SCHEMA:
{state.database_schema}

A2 SELECTED SCHEMA:
{state.selected_schema or "No separate A2 selection available; use the database schema above."}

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



_SQL_ALIAS_STOP_WORDS = {
    "on", "where", "group", "order", "having", "limit", "join",
    "left", "right", "inner", "outer", "cross", "union", "except",
    "intersect", "window", "returning",
}


def _extract_base_table_aliases(sql: str) -> dict[str, str]:
    """Return alias -> base-table mappings for simple FROM/JOIN references."""

    aliases: dict[str, str] = {}
    pattern = re.compile(
        r"\b(?:from|join)\s+([a-z_][a-z0-9_]*)"
        r"(?:\s+(?:as\s+)?([a-z_][a-z0-9_]*))?",
        flags=re.IGNORECASE,
    )

    for match in pattern.finditer(sql):
        table_name = match.group(1).lower()
        alias = (match.group(2) or table_name).lower()
        if alias in _SQL_ALIAS_STOP_WORDS:
            alias = table_name
        aliases[alias] = table_name
        aliases.setdefault(table_name, table_name)

    return aliases


def _column_owner_for_referenced_tables(
    sql: str,
    column_name: str,
) -> tuple[str, str] | None:
    """
    Return (table, preferred_qualifier) when exactly one referenced base table
    owns the requested column according to the live SQLite schema.
    """

    aliases = _extract_base_table_aliases(sql)
    referenced_tables = set(aliases.values())
    if not referenced_tables:
        return None

    try:
        schema = read_database_schema()
    except Exception:
        return None

    owners: list[str] = []
    for table_name in sorted(referenced_tables):
        table_info = schema.get("tables", {}).get(table_name)
        if not table_info:
            continue
        columns = {
            str(column.get("column_name", "")).lower()
            for column in table_info.get("columns", [])
        }
        if column_name.lower() in columns:
            owners.append(table_name)

    if len(owners) != 1:
        return None

    owner = owners[0]
    preferred = owner
    for alias, table_name in aliases.items():
        if table_name == owner and alias != owner:
            preferred = alias
            break

    return owner, preferred



def _schema_column_owners(
    column_name: str,
) -> list[str]:
    """Return every live SQLite table that owns column_name."""

    try:
        schema = read_database_schema()
    except Exception:
        return []

    wanted = column_name.lower()
    owners: list[str] = []

    for table_name, table_info in schema.get(
        "tables",
        {},
    ).items():
        columns = {
            str(column.get("column_name", "")).lower()
            for column in table_info.get("columns", [])
        }
        if wanted in columns:
            owners.append(table_name.lower())

    return sorted(set(owners))


def _schema_fk_edges() -> list[
    tuple[str, str, str, str]
]:
    """
    Return FK edges as:
    child_table, child_column, parent_table, parent_column.
    """

    try:
        schema = read_database_schema()
    except Exception:
        return []

    edges: list[tuple[str, str, str, str]] = []

    for child_table, table_info in schema.get(
        "tables",
        {},
    ).items():
        for foreign_key in table_info.get(
            "foreign_keys",
            [],
        ):
            child_column = str(
                foreign_key.get("from_column", "")
            ).lower()
            parent_table = str(
                foreign_key.get("referenced_table", "")
            ).lower()
            parent_column = str(
                foreign_key.get("referenced_column", "")
            ).lower()

            if (
                child_column
                and parent_table
                and parent_column
            ):
                edges.append(
                    (
                        child_table.lower(),
                        child_column,
                        parent_table,
                        parent_column,
                    )
                )

    return edges


def _shortest_schema_join_path(
    start_tables: set[str],
    target_table: str,
) -> list[
    tuple[str, str, str, str]
] | None:
    """
    Find the shortest FK-connected path from any referenced table to target.
    """

    starts = {
        table.lower()
        for table in start_tables
        if table
    }
    target = target_table.lower()

    if target in starts:
        return []

    edges = _schema_fk_edges()
    adjacency: dict[
        str,
        list[
            tuple[
                str,
                tuple[str, str, str, str],
            ]
        ],
    ] = {}

    for edge in edges:
        child_table, _, parent_table, _ = edge
        adjacency.setdefault(
            child_table,
            [],
        ).append(
            (
                parent_table,
                edge,
            )
        )
        adjacency.setdefault(
            parent_table,
            [],
        ).append(
            (
                child_table,
                edge,
            )
        )

    queue: list[
        tuple[
            str,
            list[
                tuple[str, str, str, str]
            ],
        ]
    ] = [
        (
            start,
            [],
        )
        for start in sorted(starts)
        if start in adjacency
    ]
    visited = set(starts)

    while queue:
        current, path = queue.pop(0)

        for neighbor, edge in adjacency.get(
            current,
            [],
        ):
            if neighbor in visited:
                continue

            next_path = [
                *path,
                edge,
            ]

            if neighbor == target:
                return next_path

            visited.add(neighbor)
            queue.append(
                (
                    neighbor,
                    next_path,
                )
            )

    return None


def _format_fk_join_path(
    path: list[
        tuple[str, str, str, str]
    ] | None,
) -> str:
    """Format an FK path as exact equality facts."""

    if path is None:
        return "No schema-declared join path was found."

    if not path:
        return "The owner table is already present."

    return " -> ".join(
        (
            f"{child_table}.{child_column} = "
            f"{parent_table}.{parent_column}"
        )
        for (
            child_table,
            child_column,
            parent_table,
            parent_column,
        ) in path
    )


def _schema_wide_column_owner_hint(
    sql: str | None,
    column_name: str,
) -> str:
    """
    Give A6 an owner/join hint even when the correct owner table is absent.
    """

    if not sql or not column_name:
        return "None."

    owners = _schema_column_owners(
        column_name
    )

    if not owners:
        return (
            f"No live schema table owns column "
            f"{column_name}."
        )

    aliases = _extract_base_table_aliases(
        sql
    )
    referenced_tables = {
        table.lower()
        for table in aliases.values()
    }

    if len(owners) == 1:
        owner = owners[0]
        path = _shortest_schema_join_path(
            referenced_tables,
            owner,
        )
        return (
            f"{column_name} belongs uniquely to {owner}. "
            f"If {owner} is missing, add it through this schema-declared "
            f"FK path: {_format_fk_join_path(path)}. "
            f"Then reference {owner}.{column_name} or a declared alias "
            f"for {owner}."
        )

    return (
        f"{column_name} is not owned by the failing qualifier. "
        f"Live schema owners are: {', '.join(owners)}. "
        "Use the STRUCTURED QUERY PLAN and schema relationships to choose "
        "the correct owner. Do not keep the invalid qualifier."
    )


def _qualified_column_ownership_errors(
    sql: str,
) -> list[str]:
    """
    Reject obvious base-table alias.column ownership errors before SQLite.

    CTE / derived-table aliases are ignored because they are not present in
    read_database_schema().
    """

    try:
        schema = read_database_schema()
    except Exception:
        return []

    tables = schema.get(
        "tables",
        {},
    )
    aliases = _extract_base_table_aliases(
        sql
    )

    errors: list[str] = []
    seen: set[
        tuple[str, str]
    ] = set()

    for match in re.finditer(
        r"\b([a-z_][a-z0-9_]*)\.([a-z_][a-z0-9_]*)\b",
        sql,
        flags=re.IGNORECASE,
    ):
        qualifier = match.group(1).lower()
        column_name = match.group(2).lower()
        key = (
            qualifier,
            column_name,
        )

        if key in seen:
            continue
        seen.add(key)

        base_table = aliases.get(
            qualifier
        )
        if not base_table:
            continue

        table_info = tables.get(
            base_table
        )
        if not table_info:
            # Likely a CTE or derived table alias.
            continue

        columns = {
            str(column.get("column_name", "")).lower()
            for column in table_info.get(
                "columns",
                [],
            )
        }

        if column_name in columns:
            continue

        errors.append(
            (
                f"Schema ownership error: {qualifier}.{column_name} is "
                f"invalid because alias {qualifier} refers to "
                f"{base_table}. "
                + _schema_wide_column_owner_hint(
                    sql,
                    column_name,
                )
            )
        )

    return errors


def _repair_wrong_column_owner_from_feedback(
    sql: str | None,
    feedback: str | None,
) -> str | None:
    """
    Repair a SQLite `no such column: qualifier.column` error when the column
    has exactly one valid owner among the tables already referenced by SQL.

    This is intentionally narrow: ambiguous columns are never rewritten.
    """

    if not sql or not feedback:
        return sql

    match = re.search(
        r"no\s+such\s+column\s*:\s*"
        r"([a-z_][a-z0-9_]*)\.([a-z_][a-z0-9_]*)",
        feedback,
        flags=re.IGNORECASE,
    )
    if match is None:
        return sql

    wrong_qualifier = match.group(1)
    column_name = match.group(2)
    owner = _column_owner_for_referenced_tables(sql, column_name)
    if owner is None:
        return sql

    _, correct_qualifier = owner
    if wrong_qualifier.lower() == correct_qualifier.lower():
        return sql

    repaired = re.sub(
        rf"\b{re.escape(wrong_qualifier)}\.{re.escape(column_name)}\b",
        f"{correct_qualifier}.{column_name}",
        sql,
        flags=re.IGNORECASE,
    )
    return repaired


def _column_owner_repair_hint(
    sql: str | None,
    feedback: str | None,
) -> str:
    """Return a concise schema-derived A6 hint for a wrong column owner."""

    if not sql or not feedback:
        return "None."

    match = re.search(
        r"no\s+such\s+column\s*:\s*"
        r"([a-z_][a-z0-9_]*)\.([a-z_][a-z0-9_]*)",
        feedback,
        flags=re.IGNORECASE,
    )
    if match is None:
        return "None."

    column_name = match.group(2)
    owner = _column_owner_for_referenced_tables(
        sql,
        column_name,
    )
    if owner is not None:
        table_name, qualifier = owner
        return (
            f"{column_name} belongs to {table_name}. "
            f"Use {qualifier}.{column_name} in this SQL shape."
        )

    return _schema_wide_column_owner_hint(
        sql,
        column_name,
    )


def build_sql_revision_prompt(
    state: ReasoningState,
) -> str:
    """
    Build the focused A6 SQL repair prompt.
    """

    failed_sql = state.current_sql()

    if not failed_sql:
        failed_sql = (
            "No valid SQL was produced by A5."
        )

    semantic_warnings: list[str] = []
    if state.execution_result:
        semantic_warnings = list(
            state.execution_result.get("semantic_warnings")
            or []
        )

    if state.execution_error:
        feedback = state.execution_error
    elif semantic_warnings:
        feedback = (
            "The SQL is executable and semantically valid, but it has "
            "quality warnings that should be repaired: "
            + "; ".join(semantic_warnings)
        )
    else:
        feedback = (
            "The current SQL is already executable and semantically valid "
            "with no reported semantic warnings. Preserve its meaning and "
            "do not add unnecessary joins, filters, ordering, grouping or columns."
        )

    retrieved_values = (
        get_value_retrieval_context(
            state
        )
    )

    return f"""
ORIGINAL USER QUESTION:

{state.question}

CURRENT QUESTION INTENT CONSTRAINTS:

{build_question_intent_constraints(state.question)}

RUNTIME FULL-ROW WILDCARD CONTRACT:

{build_full_row_wildcard_constraint(
    question=state.question,
    identified_values=state.identified_values,
    sql=failed_sql,
)}

STRUCTURED QUERY PLAN:

{build_structured_query_plan(state.question)}

UNIVERSAL RESULT-GRAIN / JOIN-CARDINALITY CONTRACT:

{build_universal_result_grain_contract(state.question)}

RELATIONSHIP-SCOPE RUNTIME CONTRACT:

{build_relationship_scope_contract(
    question=state.question,
    identified_values=state.identified_values,
    sql=failed_sql,
)}

DATABASE SCHEMA:

{state.database_schema}

RETRIEVED DATABASE VALUES:

{retrieved_values}

A3 REQUIRED FILTERS:

{state.identified_values or "No filters identified."}

A4 REQUIRED OPERATIONS:

{state.identified_functions or "No operations identified."}

FAILED SQL OR A5 RESULT:

{failed_sql}

DATABASE OR SEMANTIC ERROR:

{feedback}

SCHEMA-DERIVED COLUMN OWNERSHIP HINT:

{_column_owner_repair_hint(failed_sql, feedback)}

REPAIR REQUIREMENTS:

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
- Use only tables and columns from the schema.
- Include all valid A3 filters. Never repair a query by deleting the user's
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
  combines target + peers under one result_scope is also incomplete.
- Use exact values from RETRIEVED DATABASE VALUES for filter literals.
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
- Do not use Markdown code fences.
""".strip()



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

    base_prompt = build_sql_revision_prompt(
        state
    )

    rejected_sql_text = (
        rejected_sql
        or "No usable SQL was produced."
    )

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


def try_sql_revision_once(
    state: ReasoningState,
    *,
    system_prompt: str,
    user_prompt: str,
    max_tokens: int,
) -> tuple[str | None, str | None, str]:
    """
    Run one deterministic A6 model call and parse one SQL query.

    Returns:
        sql,
        extraction_error,
        raw_output
    """

    response = _generate_chat_completion_text(
        messages=[
            {
                "role": "system",
                "content": system_prompt.strip(),
            },
            {
                "role": "user",
                "content": user_prompt.strip(),
            },
        ],
        temperature=0.0,
        max_tokens=max_tokens,
        request_label="A6-retry",
    )

    raw_output = response.strip()

    sql, extraction_error = safely_extract_sql(
        raw_output
    )

    return (
        sql,
        extraction_error,
        raw_output,
    )



def _find_top_level_sql_keyword(
    sql: str,
    keyword: str,
    *,
    start: int = 0,
) -> int:
    """
    Find a SQL keyword only at parenthesis depth zero.

    This avoids confusing GROUP BY/HAVING/WHERE inside a CTE or derived
    subquery with the clauses of the outer SELECT.
    """

    lower = sql.lower()
    target = keyword.lower()
    depth = 0
    quote: str | None = None
    index = max(0, start)

    while index <= len(sql) - len(target):
        char = sql[index]

        if quote is not None:
            if char == quote:
                # SQL escapes a quote by doubling it.
                if index + 1 < len(sql) and sql[index + 1] == quote:
                    index += 2
                    continue
                quote = None
            index += 1
            continue

        if char in {"'", '"'}:
            quote = char
            index += 1
            continue

        if char == "(":
            depth += 1
            index += 1
            continue

        if char == ")":
            depth = max(0, depth - 1)
            index += 1
            continue

        if depth == 0 and lower.startswith(target, index):
            before = lower[index - 1] if index > 0 else " "
            after_index = index + len(target)
            after = lower[after_index] if after_index < len(lower) else " "

            before_ok = not (before.isalnum() or before == "_")
            after_ok = not (after.isalnum() or after == "_")

            if before_ok and after_ok:
                return index

        index += 1

    return -1


def _next_top_level_clause_position(
    sql: str,
    *,
    after: int,
    keywords: tuple[str, ...],
) -> int:
    """Return the earliest requested outer-clause position after `after`."""

    positions = [
        position
        for keyword in keywords
        if (
            position := _find_top_level_sql_keyword(
                sql,
                keyword,
                start=after,
            )
        ) >= 0
    ]

    return min(positions) if positions else len(sql)


def _deterministic_required_aggregate_clauses(
    question: str,
) -> tuple[str | None, str | None]:
    """
    Reuse the existing deterministic A4 sanitizer to obtain required
    GROUP BY / HAVING clauses.

    This is not a prewritten SQL answer. It is the same generic semantic
    contract already used by A4, exposed here only for SQL grammar repair.
    """

    operations = sanitize_a4_output(
        "FUNCTIONS:\n- None",
        question=question,
    )

    group_by: str | None = None
    having: str | None = None

    for raw_line in operations.splitlines():
        line = raw_line.strip()
        if line.startswith("- "):
            line = line[2:].strip()

        upper = line.upper()

        if upper.startswith("GROUP BY "):
            group_by = line

        elif upper.startswith("HAVING "):
            having = line

    return group_by, having


def normalize_generated_aggregate_filter_shape(
    sql: str,
    *,
    question: str,
) -> str:
    """
    Repair generic SQLite aggregate-clause placement mistakes before A6.

    Two recurring grammar mistakes from small local models are:

    1. HAVING SUM(...) without an outer GROUP BY.
       -> insert the deterministic A4 GROUP BY.

    2. A derived/CTE relation already contains the aggregation, but the
       outer non-aggregate query uses HAVING aggregate_alias ...
       -> use outer WHERE instead.

    A third safe repair handles a WHERE whose entire outer predicate is an
    aggregate expression when A4 deterministically requires GROUP BY/HAVING.

    The routine never invents tables, joins, literal values or a full SQL
    answer. It only normalizes clause placement using the existing A4
    semantic contract.
    """

    intent = build_question_intent(question)

    if not intent.require_group_by_project:
        return sql

    required_group, required_having = (
        _deterministic_required_aggregate_clauses(
            question
        )
    )

    if required_group is None:
        return sql

    working = sql.strip().rstrip(";").strip()

    top_group = _find_top_level_sql_keyword(
        working,
        "group by",
    )
    top_having = _find_top_level_sql_keyword(
        working,
        "having",
    )
    top_where = _find_top_level_sql_keyword(
        working,
        "where",
    )

    aggregate_pattern = re.compile(
        r"\b(?:sum|count|avg|min|max)\s*\(",
        flags=re.IGNORECASE,
    )

    # --------------------------------------------------------
    # Case A: outer HAVING exists but no outer GROUP BY.
    # --------------------------------------------------------
    if top_having >= 0 and top_group < 0:
        having_end = _next_top_level_clause_position(
            working,
            after=top_having + len("having"),
            keywords=("order by", "limit", "union"),
        )
        having_condition = working[
            top_having + len("having"):having_end
        ].strip()

        # If HAVING itself still contains an aggregate, it belongs to an
        # aggregate outer query. Supply the GROUP BY required by A4.
        if aggregate_pattern.search(having_condition):
            # Remove an invalid aggregate-only outer WHERE when present.
            if 0 <= top_where < top_having:
                where_condition = working[
                    top_where + len("where"):top_having
                ].strip()

                if (
                    aggregate_pattern.search(where_condition)
                    and not re.search(
                        r"\b(?:and|or)\b",
                        where_condition,
                        flags=re.IGNORECASE,
                    )
                ):
                    working = (
                        working[:top_where].rstrip()
                        + " "
                        + working[top_having:].lstrip()
                    )
                    top_having = _find_top_level_sql_keyword(
                        working,
                        "having",
                    )

            working = (
                working[:top_having].rstrip()
                + "\n"
                + required_group
                + "\n"
                + working[top_having:].lstrip()
            )

            return working.strip()

        # No aggregate remains in the outer HAVING condition. This normally
        # means aggregation happened inside a CTE/derived table. HAVING is
        # illegal in that non-aggregate outer query; filter the aggregate
        # result with WHERE.
        if top_where < 0:
            working = (
                working[:top_having]
                + "WHERE"
                + working[top_having + len("having"):]
            )
            return working.strip()

    # --------------------------------------------------------
    # Case B: aggregate incorrectly placed in outer WHERE, with
    # no HAVING. If the whole WHERE is the aggregate predicate,
    # replace it with deterministic GROUP BY + HAVING.
    # --------------------------------------------------------
    if (
        top_where >= 0
        and top_having < 0
        and required_having is not None
    ):
        where_end = _next_top_level_clause_position(
            working,
            after=top_where + len("where"),
            keywords=("group by", "order by", "limit", "union"),
        )
        where_condition = working[
            top_where + len("where"):where_end
        ].strip()

        if (
            aggregate_pattern.search(where_condition)
            and not re.search(
                r"\b(?:and|or)\b",
                where_condition,
                flags=re.IGNORECASE,
            )
        ):
            suffix = working[where_end:].lstrip()

            # If a GROUP BY was already present after WHERE, don't duplicate.
            existing_group = _find_top_level_sql_keyword(
                suffix,
                "group by",
            )

            if existing_group >= 0:
                # HAVING must follow the existing GROUP BY clause, not
                # precede it. Insert it where that clause ends.
                group_end = _next_top_level_clause_position(
                    suffix,
                    after=existing_group + len("group by"),
                    keywords=("order by", "limit", "union"),
                )
                rest = suffix[group_end:].lstrip()

                working = (
                    working[:top_where].rstrip()
                    + "\n"
                    + suffix[:group_end].rstrip()
                    + "\n"
                    + required_having
                    + ("\n" + rest if rest else "")
                )

                return working.strip()

            replacement_group = required_group + "\n"

            working = (
                working[:top_where].rstrip()
                + "\n"
                + replacement_group
                + required_having
                + ("\n" + suffix if suffix else "")
            )

            return working.strip()

    return working.strip()


def execute_sql_and_update_state(
    state: ReasoningState,
    sql: str,
) -> None:
    """
    Validate retrieved database values, execute SQL and
    perform semantic validation.
    """

    intent = build_question_intent(state.question)

    # --------------------------------------------------------------
    # Schema-wide lookup special execution.
    # --------------------------------------------------------------
    # The displayed candidate is a deterministic batch of SELECT * statements,
    # one per live table that owns the requested column. We never pass that
    # multi-statement text to SQLite as a script. Instead, each safe SELECT is
    # executed independently with execute_safe_query(). This preserves every
    # table's native columns and avoids Cartesian joins.
    if intent.require_schema_wide_column_lookup:
        expected_sql = build_schema_wide_column_lookup_sql(
            question=state.question,
            identified_values=state.identified_values,
        )

        normalized_actual = re.sub(
            r"\s+",
            " ",
            (sql or "").strip(),
        ).lower()
        normalized_expected = re.sub(
            r"\s+",
            " ",
            (expected_sql or "").strip(),
        ).lower()

        if not expected_sql or normalized_actual != normalized_expected:
            message = (
                "Schema-wide lookup SQL did not match the deterministic live-"
                "schema SELECT * batch."
            )
            state.execution_result = {
                "success": False,
                "message": message,
                "sql": sql,
                "columns": [],
                "rows": [],
                "row_count": 0,
                "result_sets": [],
                "semantic_success": False,
                "semantic_errors": [message],
            }
            state.execution_error = message
            return

        statements = build_schema_wide_column_lookup_statements(
            question=state.question,
            identified_values=state.identified_values,
        )

        result_sets: list[dict[str, object]] = []
        flattened_rows: list[dict[str, object]] = []
        total_rows = 0

        for table_name, statement in statements:
            table_result = execute_safe_query(
                sql=statement,
                row_limit=100,
            )

            if not table_result.get("success"):
                message = (
                    f"Schema-wide lookup failed for table {table_name}: "
                    f"{table_result.get('message', 'Unknown execution error.')}"
                )
                state.execution_result = {
                    "success": False,
                    "message": message,
                    "sql": sql,
                    "columns": [],
                    "rows": flattened_rows,
                    "row_count": total_rows,
                    "result_sets": result_sets,
                    "semantic_success": False,
                    "semantic_errors": [message],
                }
                state.execution_error = message
                return

            table_rows = table_result.get("rows", [])
            if not isinstance(table_rows, list):
                table_rows = []

            table_columns = table_result.get("columns", [])
            if not isinstance(table_columns, list):
                table_columns = []

            table_row_count = int(
                table_result.get("row_count", len(table_rows))
                or 0
            )

            result_sets.append(
                {
                    "table_name": table_name,
                    "columns": table_columns,
                    "rows": table_rows,
                    "row_count": table_row_count,
                }
            )

            for row in table_rows:
                if isinstance(row, dict):
                    flattened_rows.append(
                        {
                            "source_table": table_name,
                            **row,
                        }
                    )

            total_rows += table_row_count

        semantic_result = validate_sql_semantics(
            sql=sql,
            question=state.question,
            identified_values=state.identified_values,
            identified_functions=state.identified_functions,
        )

        state.execution_result = {
            "success": semantic_result.is_valid,
            "message": (
                "Schema-wide lookup executed successfully."
                if semantic_result.is_valid
                else "Schema-wide lookup failed semantic validation."
            ),
            "sql": sql,
            "columns": [],
            "rows": flattened_rows,
            "row_count": total_rows,
            "result_sets": result_sets,
            "semantic_success": semantic_result.is_valid,
            "semantic_errors": semantic_result.errors,
            "semantic_warnings": semantic_result.warnings,
            "semantic_quality_score": semantic_result.quality_score,
            "value_grounding_success": True,
            "value_grounding_errors": [],
        }

        if semantic_result.is_valid:
            state.execution_error = None
        else:
            state.execution_error = (
                "Schema-wide lookup failed semantic validation: "
                + "; ".join(semantic_result.errors)
            )

        return

    ownership_errors = (
        _qualified_column_ownership_errors(
            sql
        )
    )

    if ownership_errors:
        message = "; ".join(
            ownership_errors
        )

        state.execution_result = {
            "success": False,
            "message": message,
            "sql": sql,
            "columns": [],
            "rows": [],
            "row_count": 0,
            "semantic_success": False,
            "semantic_errors": list(
                ownership_errors
            ),
            "schema_ownership_success": False,
            "schema_ownership_errors": list(
                ownership_errors
            ),
        }
        state.execution_error = message

        print(
            "[AlphaSQL schema preflight] rejected before SQLite | "
            + " ".join(message.split())
        )
        return

    grounding_errors: list[str] = []

    grounding_errors.extend(
        validate_sql_value_grounding(
            state=state,
            sql=sql,
        )
    )

    grounding_errors.extend(
        validate_required_retrieved_entity_filter(
            state=state,
            sql=sql,
        )
    )

    if grounding_errors:
        message = "; ".join(
            grounding_errors
        )

        state.execution_result = {
            "success": False,
            "message": message,
            "sql": sql,
            "columns": [],
            "rows": [],
            "row_count": 0,
            "semantic_success": False,
            "semantic_errors": list(
                grounding_errors
            ),
            "value_grounding_success": False,
            "value_grounding_errors": list(
                grounding_errors
            ),
        }

        state.execution_error = message
        return

    execution = execute_safe_query(
        sql=sql,
        row_limit=100,
    )

    state.execution_result = execution

    if not execution["success"]:
        state.execution_error = (
            execution["message"]
        )
        return

    execution[
        "value_grounding_success"
    ] = True

    execution[
        "value_grounding_errors"
    ] = []

    semantic_result = validate_sql_semantics(
        sql=sql,
        question=state.question,
        identified_values=(
            state.identified_values
        ),
        identified_functions=(
            state.identified_functions
        ),
    )

    execution["semantic_success"] = (
        semantic_result.is_valid
    )

    execution["semantic_errors"] = (
        semantic_result.errors
    )
    execution["semantic_warnings"] = (
        semantic_result.warnings
    )
    execution["semantic_quality_score"] = (
        semantic_result.quality_score
    )

    if semantic_result.is_valid:
        state.execution_error = None
        return

    formatted_errors = "; ".join(
        semantic_result.errors
    )

    state.execution_error = (
        "SQL executed successfully but failed "
        "semantic validation: "
        f"{formatted_errors}"
    )


def get_action_generation_settings(
    action: ActionType,
    requested_temperature: float,
) -> tuple[float, int]:
    """
    Return action-specific temperature and output-token
    limits.

    Intermediate reasoning actions are deterministic and concise.
    A5 follows the controller's fixed two-phase schedule and is hard-capped at
    0.55 so SQL-generation diversity cannot exceed the requested safety bound.
    """

    # These are output-token ceilings, not wall-clock timeouts. They keep
    # concise action outputs from wandering into explanations while leaving
    # enough room for multi-stage SQLite SQL.
    if action == ActionType.QUESTION_REPHRASING:
        return 0.0, 64

    if action == ActionType.SCHEMA_SELECTION:
        return 0.0, 96

    if (
        action
        == ActionType.COLUMN_VALUE_IDENTIFICATION
    ):
        return 0.0, 64

    if (
        action
        == ActionType.COLUMN_FUNCTION_IDENTIFICATION
    ):
        return 0.0, 80

    if action == ActionType.SQL_GENERATION:
        # Controller policy: R1-R6=0.25, R7-R12=0.55, recovery=0.55.
        # Clamp here as a second safety boundary so no caller can accidentally
        # reintroduce the old 0.85/1.00 SQL-generation temperatures.
        return min(max(requested_temperature, 0.0), 0.55), 200

    if action == ActionType.SQL_REVISION:
        return 0.0, 220

    return 0.0, 64


def _current_sql_is_cleanly_valid(
    state: ReasoningState,
) -> bool:
    """Return True when the current SQL has no HARD error requiring A6.

    Soft semantic warnings affect reward/ranking, but they are not worth a
    separate LLM repair call.  A6 is reserved for execution, grounding, or
    hard semantic failures.
    """

    sql = state.current_sql()
    execution = state.execution_result

    if not sql or not execution:
        return False

    if state.execution_error:
        return False

    if not execution.get("success"):
        return False

    if not execution.get("semantic_success", True):
        return False

    if not execution.get("value_grounding_success", True):
        return False

    return True


def _compact_sql_for_log(
    sql: str | None,
    *,
    max_length: int = 500,
) -> str:
    """Compact SQL for one-line A6 diagnostic logging."""

    if not sql:
        return "<none>"

    compact = " ".join(sql.strip().split())
    if len(compact) <= max_length:
        return compact
    return compact[: max_length - 3] + "..."



def _should_attempt_second_a6_repair(
    rejection_reason: str | None,
) -> bool:
    """Return True only when a second A6 call has a realistic repair target.

    Deterministic semantic-contract failures such as unresolved relationship
    scope or missing peer coverage are planning problems, not syntax accidents.
    Repeating the same general A6 call for those failures consumed ~10 seconds
    per rollout in the failing run.  Keep the second pass for concrete SQL /
    ownership / join / grounding failures where a local structural correction is
    plausible.
    """

    if not rejection_reason:
        return False

    reason = rejection_reason.lower()

    concrete_repair_markers = (
        "no such column",
        "no such table",
        "syntax",
        "incomplete input",
        "join coverage error",
        "invalid join relationship",
        "column ownership",
        "schema ownership",
        "value grounding",
        "grounding failed",
        "ambiguous column",
        "misuse of aggregate",
        "having",
        "group by",
        "order by term",
        "could not be parsed",
    )

    if any(marker in reason for marker in concrete_repair_markers):
        return True

    planning_only_markers = (
        "relationship-scope error",
        "relationship-scope separation error",
        "peer-comparison coverage error",
        "question-intent contract requires table",
        "missing a required output",
        "does not match the current question topic",
        "explicit entity lookup could not be grounded",
    )

    if any(marker in reason for marker in planning_only_markers):
        return False

    # Preserve historical behavior for other/unclassified failures.
    return True


def _execute_action_impl(
    state: ReasoningState,
    action: ActionType,
    temperature: float = 0.0,
) -> ReasoningState:
    """
    Execute one Alpha-SQL action and return the
    resulting reasoning state.
    """

    if action in state.used_actions:
        raise ValueError(
            f"Action {action.value} "
            "has already been used."
        )

    new_state = deepcopy(
        state
    )

    # A6 cannot manufacture a database entity that Value Retrieval failed to
    # resolve. Calling the LLM once or twice in this state only produces LIKE,
    # placeholders, or the user's raw typo and burns several seconds per
    # rollout. Preserve the fail-closed validation result and terminate this
    # trajectory cheaply; a later rollout/recovery attempt can only become
    # valid if grounding itself succeeds.
    if (
        action == ActionType.SQL_REVISION
        and state.execution_error
        and "explicit entity lookup could not be grounded"
        in state.execution_error.casefold()
    ):
        current_sql = state.current_sql() or ""
        new_state.revised_sql = current_sql
        new_state.execution_result = deepcopy(state.execution_result)
        new_state.execution_error = state.execution_error
        if new_state.execution_result:
            new_state.execution_result["message"] = new_state.execution_error

        print(
            "[AlphaSQL A6] skipped: unresolved explicit entity is a "
            "value-retrieval failure, not an SQL-revision target | sql="
            + _compact_sql_for_log(current_sql)
        )

        new_state.add_reasoning_step(
            action=action,
            action_name=ACTION_NAMES[action],
            output=current_sql,
        )
        return new_state

    # A6 is a hard-error repair action. If A5/current SQL already executes and
    # passes grounding + hard semantic validation, do not spend another LLM
    # call merely to remove soft warnings. Ranking can handle those warnings.
    if (
        action == ActionType.SQL_REVISION
        and _current_sql_is_cleanly_valid(state)
    ):
        clean_sql = state.current_sql()
        assert clean_sql is not None

        new_state.revised_sql = clean_sql
        new_state.execution_result = deepcopy(
            state.execution_result
        )
        new_state.execution_error = None

        print(
            "[AlphaSQL A6] skipped: current SQL has no hard "
            "execution/grounding/semantic error | sql="
            + _compact_sql_for_log(clean_sql)
        )

        new_state.add_reasoning_step(
            action=action,
            action_name=ACTION_NAMES[action],
            output=clean_sql,
        )
        return new_state

    # Before spending an A6 LLM call, repair an unambiguous wrong qualified
    # column owner directly from the live schema. If that fully fixes the SQL,
    # return immediately. If another error remains, feed the improved SQL and
    # fresh feedback into A6 instead of asking the model to rediscover the same
    # ownership fact.
    if action == ActionType.SQL_REVISION:
        current_sql = state.current_sql()
        owner_repaired_sql = _repair_wrong_column_owner_from_feedback(
            current_sql,
            state.execution_error,
        )
        if (
            owner_repaired_sql
            and current_sql
            and owner_repaired_sql.strip().lower() != current_sql.strip().lower()
        ):
            trial_state = deepcopy(state)
            trial_state.revised_sql = owner_repaired_sql
            execute_sql_and_update_state(
                state=trial_state,
                sql=owner_repaired_sql,
            )
            print(
                "[AlphaSQL A6] deterministic column-owner repair | sql="
                + _compact_sql_for_log(owner_repaired_sql)
            )

            if trial_state.execution_error is None:
                trial_state.add_reasoning_step(
                    action=action,
                    action_name=ACTION_NAMES[action],
                    output=owner_repaired_sql,
                )
                return trial_state

            state = trial_state
            new_state = deepcopy(trial_state)

    # A7 termination must not crash the entire MCTS
    # search because one rollout produced invalid SQL.
    if action == ActionType.TERMINATION:
        latest_sql = (
            new_state.current_sql()
        )

        if not latest_sql:
            latest_sql = (
                "-- No SQL candidate was generated."
            )

            if not new_state.execution_error:
                new_state.execution_error = (
                    "The rollout reached termination "
                    "without producing a valid SQL query."
                )

            if not new_state.execution_result:
                new_state.execution_result = {
                    "success": False,
                    "message": (
                        new_state.execution_error
                    ),
                    "sql": latest_sql,
                    "columns": [],
                    "rows": [],
                    "row_count": 0,
                    "semantic_success": False,
                    "semantic_errors": [
                        new_state.execution_error,
                    ],
                }

        new_state.is_terminal = True

        new_state.add_reasoning_step(
            action=action,
            action_name=(
                ACTION_NAMES[action]
            ),
            output=latest_sql,
        )

        return new_state

    # Selective project/expense/vendor filter bundles are deterministic.
    # The user explicitly named the output fields, while project_id, amount and
    # vendor_id are WHERE/existence filters. Bypass A5/A6 LLM generation so
    # filter-only fields cannot be promoted into SELECT output and repeated
    # ownership-repair loops cannot consume the 290-second backend budget.
    if action in {
        ActionType.SQL_GENERATION,
        ActionType.SQL_REVISION,
    }:
        selective_sql = build_project_expense_vendor_projection_sql(
            question=new_state.question,
        )

        if selective_sql is not None:
            if action == ActionType.SQL_GENERATION:
                new_state.generated_sql = selective_sql
            else:
                new_state.revised_sql = selective_sql

            execute_sql_and_update_state(
                state=new_state,
                sql=selective_sql,
            )

            print(
                "[AlphaSQL SQL deterministic] selective project/expense/vendor "
                "projection | "
                + _compact_sql_for_log(selective_sql)
            )

            new_state.add_reasoning_step(
                action=action,
                action_name=ACTION_NAMES[action],
                output=selective_sql,
            )
            return new_state

    # Schema-wide column lookup is fully deterministic from the original
    # question + live schema. Do not spend an A5/A6 LLM call guessing one table
    # or building a giant Cartesian join. Every rollout that reaches SQL
    # generation/revision receives the same complete read-only query.
    if action in {
        ActionType.SQL_GENERATION,
        ActionType.SQL_REVISION,
    }:
        schema_wide_sql = build_schema_wide_column_lookup_sql(
            question=new_state.question,
            identified_values=new_state.identified_values,
        )

        if schema_wide_sql is not None:
            if action == ActionType.SQL_GENERATION:
                new_state.generated_sql = schema_wide_sql
            else:
                new_state.revised_sql = schema_wide_sql

            execute_sql_and_update_state(
                state=new_state,
                sql=schema_wide_sql,
            )

            print(
                "[AlphaSQL SQL deterministic] schema-wide column lookup | "
                + _compact_sql_for_log(schema_wide_sql)
            )

            new_state.add_reasoning_step(
                action=action,
                action_name=ACTION_NAMES[action],
                output=schema_wide_sql,
            )
            return new_state

    (
        generation_temperature,
        max_tokens,
    ) = get_action_generation_settings(
        action=action,
        requested_temperature=temperature,
    )

    if action in {
        ActionType.SQL_GENERATION,
        ActionType.SQL_REVISION,
    }:
        try:
            runtime_plan = build_query_plan(
                state.question
            )
        except Exception:
            runtime_plan = None

        if (
            runtime_plan is not None
            and runtime_plan.is_complex
        ):
            # Output ceiling only. The backend deadline is unchanged.
            # Runtime evidence showed A5 reaching 200/200 tokens and then
            # failing with "incomplete input".
            max_tokens = max(
                max_tokens,
                320,
            )

    if action == ActionType.SQL_REVISION:
        system_prompt = (
            SQL_REVISION_SYSTEM_PROMPT
        )

        user_prompt = (
            build_sql_revision_prompt(
                state
            )
        )

    else:
        system_prompt = (
            SYSTEM_PROMPT
        )

        user_prompt = (
            build_standard_action_prompt(
                state=state,
                action=action,
            )
        )

    response = _generate_or_reuse_action_response(
        state=state,
        action=action,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        temperature=generation_temperature,
        max_tokens=max_tokens,
    )
    output = response.strip()

    # Clean intermediate reasoning before storing it.
    if (
        action
        == ActionType.QUESTION_REPHRASING
    ):
        output = remove_sorting_from_conditions(
            output
        )

    elif (
        action
        == ActionType.COLUMN_VALUE_IDENTIFICATION
    ):
        retrieved_context = (
            get_value_retrieval_context(
                new_state
            )
        )

        output = sanitize_a3_output(
            output,
            question=new_state.question,
            retrieved_context=retrieved_context,
        )

    elif (
        action
        == ActionType.COLUMN_FUNCTION_IDENTIFICATION
    ):
        output = sanitize_a4_output(
            output,
            question=new_state.question,
        )

    if (
        action
        == ActionType.QUESTION_REPHRASING
    ):
        new_state.rephrased_question = (
            output
        )

    elif (
        action
        == ActionType.SCHEMA_SELECTION
    ):
        new_state.selected_schema = (
            output
        )

    elif (
        action
        == ActionType.COLUMN_VALUE_IDENTIFICATION
    ):
        new_state.identified_values = (
            output
        )

    elif (
        action
        == ActionType.COLUMN_FUNCTION_IDENTIFICATION
    ):
        new_state.identified_functions = (
            output
        )

    elif (
        action
        == ActionType.SQL_GENERATION
    ):
        sql, extraction_error = safely_extract_sql(
            output
        )

        if extraction_error:
            record_failed_sql_generation(
                state=new_state,
                action=action,
                raw_output=output,
                error_message=(
                    "A5 SQL generation failed: "
                    f"{extraction_error}"
                ),
            )

        else:
            assert sql is not None

            normalized_sql = normalize_generated_aggregate_filter_shape(
                sql,
                question=new_state.question,
            )

            if normalized_sql != sql.strip().rstrip(";").strip():
                print(
                    "[AlphaSQL SQL normalize] A5 aggregate-clause repair | "
                    "before="
                    + _compact_sql_for_log(sql)
                    + " | after="
                    + _compact_sql_for_log(normalized_sql)
                )

            sql = normalized_sql
            wildcard_sql = force_full_row_wildcard_projection(
                sql=sql,
                question=new_state.question,
                identified_values=new_state.identified_values,
            )
            if wildcard_sql != sql:
                print(
                    "[AlphaSQL SQL normalize] A5 strict full-row wildcard | "
                    "before=" + _compact_sql_for_log(sql)
                    + " | after=" + _compact_sql_for_log(wildcard_sql)
                )
            sql = wildcard_sql
            new_state.generated_sql = sql

            execute_sql_and_update_state(
                state=new_state,
                sql=sql,
            )

    elif (
        action
        == ActionType.SQL_REVISION
    ):
        previous_sql = state.current_sql()
        original_feedback = (
            state.execution_error
            or "No hard validation error was recorded."
        )

        print(
            "[AlphaSQL A6] input | sql="
            + _compact_sql_for_log(previous_sql)
        )
        print(
            "[AlphaSQL A6] feedback | "
            + " ".join(original_feedback.split())
        )

        repaired_sql, extraction_error = safely_extract_sql(output)
        first_rejection_reason: str | None = None
        first_rejected_sql: str | None = repaired_sql

        if extraction_error:
            first_rejection_reason = (
                "A6 first repair could not be parsed as SQL: "
                f"{extraction_error}"
            )
            print(
                "[AlphaSQL A6] first repair rejected | "
                + first_rejection_reason
            )
        else:
            assert repaired_sql is not None

            owner_repaired_sql = _repair_wrong_column_owner_from_feedback(
                repaired_sql,
                original_feedback,
            )
            if owner_repaired_sql != repaired_sql:
                print(
                    "[AlphaSQL A6] schema column-owner normalization | "
                    "before=" + _compact_sql_for_log(repaired_sql)
                    + " | after=" + _compact_sql_for_log(owner_repaired_sql)
                )
                repaired_sql = owner_repaired_sql or repaired_sql

            normalized_repaired_sql = (
                normalize_generated_aggregate_filter_shape(
                    repaired_sql,
                    question=new_state.question,
                )
            )

            if (
                normalized_repaired_sql
                != repaired_sql.strip().rstrip(";").strip()
            ):
                print(
                    "[AlphaSQL SQL normalize] A6 aggregate-clause repair | "
                    "before="
                    + _compact_sql_for_log(repaired_sql)
                    + " | after="
                    + _compact_sql_for_log(normalized_repaired_sql)
                )

            repaired_sql = normalized_repaired_sql
            wildcard_repaired_sql = force_full_row_wildcard_projection(
                sql=repaired_sql,
                question=new_state.question,
                identified_values=new_state.identified_values,
            )
            if wildcard_repaired_sql != repaired_sql:
                print(
                    "[AlphaSQL SQL normalize] A6 strict full-row wildcard | "
                    "before=" + _compact_sql_for_log(repaired_sql)
                    + " | after=" + _compact_sql_for_log(wildcard_repaired_sql)
                )
            repaired_sql = wildcard_repaired_sql
            first_rejected_sql = repaired_sql
            new_state.revised_sql = repaired_sql
            execute_sql_and_update_state(
                state=new_state,
                sql=repaired_sql,
            )

            print(
                "[AlphaSQL A6] first repair | sql="
                + _compact_sql_for_log(repaired_sql)
            )

            if new_state.execution_error:
                first_rejection_reason = new_state.execution_error

                if (
                    previous_sql
                    and repaired_sql.strip().lower()
                    == previous_sql.strip().lower()
                ):
                    first_rejection_reason = (
                        "A6 repeated the same invalid SQL without repairing "
                        "the prior error. Validation feedback: "
                        + first_rejection_reason
                    )

                print(
                    "[AlphaSQL A6] first repair rejected | "
                    + " ".join(first_rejection_reason.split())
                )
            else:
                print(
                    "[AlphaSQL A6] first repair accepted"
                )
                output = repaired_sql

        # A bounded second pass is used only when the first A6 repair is
        # unusable or still fails grounding/execution/semantic validation.
        # The helper and retry prompt already existed in this file; this wires
        # them into the actual A6 runtime path.
        if (
            first_rejection_reason is not None
            and _should_attempt_second_a6_repair(
                first_rejection_reason
            )
        ):
            retry_prompt = build_sql_revision_retry_prompt(
                state,
                rejected_sql=first_rejected_sql,
                rejection_reason=first_rejection_reason,
            )

            retry_sql, retry_extraction_error, retry_raw_output = (
                try_sql_revision_once(
                    state,
                    system_prompt=SQL_REVISION_SYSTEM_PROMPT,
                    user_prompt=retry_prompt,
                    max_tokens=max_tokens,
                )
            )

            if retry_extraction_error:
                retry_error_message = (
                    "A6 second repair could not be parsed as SQL: "
                    f"{retry_extraction_error}. "
                    "First repair rejection: "
                    f"{first_rejection_reason}"
                )
                print(
                    "[AlphaSQL A6] retry rejected | "
                    + " ".join(retry_error_message.split())
                )

                record_failed_sql_generation(
                    state=new_state,
                    action=action,
                    raw_output=retry_raw_output,
                    error_message=retry_error_message,
                )
                output = retry_raw_output
            else:
                assert retry_sql is not None

                owner_repaired_retry_sql = _repair_wrong_column_owner_from_feedback(
                    retry_sql,
                    first_rejection_reason,
                )
                if owner_repaired_retry_sql != retry_sql:
                    print(
                        "[AlphaSQL A6-retry] schema column-owner normalization | "
                        "before=" + _compact_sql_for_log(retry_sql)
                        + " | after=" + _compact_sql_for_log(owner_repaired_retry_sql)
                    )
                    retry_sql = owner_repaired_retry_sql or retry_sql

                normalized_retry_sql = (
                    normalize_generated_aggregate_filter_shape(
                        retry_sql,
                        question=new_state.question,
                    )
                )

                if (
                    normalized_retry_sql
                    != retry_sql.strip().rstrip(";").strip()
                ):
                    print(
                        "[AlphaSQL SQL normalize] A6-retry aggregate-clause repair | "
                        "before="
                        + _compact_sql_for_log(retry_sql)
                        + " | after="
                        + _compact_sql_for_log(normalized_retry_sql)
                    )

                retry_sql = normalized_retry_sql
                new_state.revised_sql = retry_sql
                execute_sql_and_update_state(
                    state=new_state,
                    sql=retry_sql,
                )

                print(
                    "[AlphaSQL A6] retry repair | sql="
                    + _compact_sql_for_log(retry_sql)
                )

                if new_state.execution_error:
                    retry_validation_error = new_state.execution_error
                    new_state.execution_error = (
                        "A6 retry still failed after the first repair was "
                        "rejected. First rejection: "
                        f"{first_rejection_reason}; "
                        "Retry validation feedback: "
                        f"{retry_validation_error}"
                    )
                    if new_state.execution_result:
                        new_state.execution_result[
                            "message"
                        ] = new_state.execution_error

                    print(
                        "[AlphaSQL A6] retry rejected | "
                        + " ".join(new_state.execution_error.split())
                    )
                else:
                    print(
                        "[AlphaSQL A6] retry accepted"
                    )

                output = retry_sql

        elif first_rejection_reason is not None:
            # Keep the first failed repair and its deterministic validation
            # feedback.  Do not spend a second LLM call on a planning-level
            # contract that the same prompt is unlikely to resolve.
            print(
                "[AlphaSQL A6] retry skipped | reason=planning-level semantic "
                "contract; preserving first repair feedback"
            )
            if new_state.execution_error is None:
                new_state.execution_error = first_rejection_reason
            if new_state.execution_result:
                new_state.execution_result["message"] = (
                    new_state.execution_error
                )
            output = first_rejected_sql or output

    new_state.add_reasoning_step(
        action=action,
        action_name=(
            ACTION_NAMES[action]
        ),
        output=output,
    )

    return new_state


def execute_action(
    state: ReasoningState,
    action: ActionType,
    temperature: float = 0.0,
) -> ReasoningState:
    """Execute one Alpha-SQL action with diagnostic A1-A7 console tracing.

    The actual action implementation remains in ``_execute_action_impl``.
    This wrapper is deliberately observational: it logs before/after state and
    re-raises the same exceptions without changing search behavior.
    """

    trace_action_start(
        state,
        action,
        temperature,
    )
    try:
        result = _execute_action_impl(
            state,
            action,
            temperature,
        )
    except Exception as error:
        trace_action_error(
            state,
            action,
            temperature,
            error,
        )
        raise

    trace_action_result(
        state,
        result,
        action,
        temperature,
    )
    return result

