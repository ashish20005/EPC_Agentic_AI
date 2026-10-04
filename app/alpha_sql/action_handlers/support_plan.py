"""
Shared A1-A4 support plan and the per-search action-response caches, plus
the LLM text helper. Called by the controller (prepare_shared_support_plan),
the executor and A6 repair.
"""

from __future__ import annotations

import logging
import re
import threading

from app.alpha_sql.actions import ActionType
from app.alpha_sql.intent.pipeline import build_question_intent
from app.alpha_sql.planning.decomposition import build_question_decomposition_prompt
from app.alpha_sql.planning.planner import (
    build_query_plan,
    build_query_plan_hard_constraints_prompt,
)
from app.alpha_sql.state import ReasoningState
from app.alpha_sql.action_trace import trace_shared_support_plan
from app.container import get_llm
from app.alpha_sql.context import current_search_context
from app.alpha_sql.action_handlers.grounding import (
    get_value_retrieval_context,
)
from app.alpha_sql.action_handlers.prompt_builders import (
    build_question_intent_constraints,
    build_structured_query_plan,
)


logger = logging.getLogger(__name__)


# ------------------------------------------------------------------
# Per-search LLM support-action caches
# ------------------------------------------------------------------
# A1-A4 are support/reasoning actions.  On a local 3B model, generating them
# independently can dominate latency before A5 is even reached.  Complex
# searches may therefore prepare ONE shared support plan containing A1-A4.
# Individual MCTS actions still exist and still appear in paths; they simply
# consume their section of the shared plan instead of issuing another LLM
# request. A5/A6 are never served from the shared support-plan cache.
# The caches themselves live in the per-search SearchContext (app.alpha_sql.context).
# A1-A4 may be read by three parallel rollout workers. The controller normally
# pre-builds the shared plan before workers start; this re-entrant lock makes the
# fallback path safe too. A5/A6 never take this lock and remain fully parallel.
_SUPPORT_CACHE_LOCK = threading.RLock()


def _intermediate_cache_key(
    state: ReasoningState,
    action: ActionType,
) -> tuple[str, ...]:
    question_key = " ".join(state.question.strip().lower().split())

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

    question_key = " ".join(state.question.strip().lower().split())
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
        intent = build_question_intent(state.question)
    except Exception:
        return None

    if intent.require_project_expense_vendor_projection:
        filters = [requirement.to_sql_hint() for requirement in intent.required_filters]
        outputs = intent.requested_output_order or sorted(
            intent.required_output_columns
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
        plan = build_query_plan(state.question)
    except Exception:
        return None

    if not plan.is_complex:
        return None

    filters = [requirement.to_sql_hint() for requirement in intent.required_filters]

    decomposition = build_question_decomposition_prompt(state.question)

    a1 = [
        "REPHRASED_QUESTION:",
        "Decompose and satisfy every instruction below as one database answer:",
        decomposition,
        "",
        "CONDITIONS:",
    ]
    a1.extend([f"- {item}" for item in filters] if filters else ["- None"])

    tables = sorted(plan.allowed_tables or intent.required_tables)
    a2 = [
        "TABLES:",
        *([f"- {table}" for table in tables] if tables else ["- None"]),
        "",
        "COLUMNS / OWNERSHIP:",
    ]

    if getattr(plan, "column_bindings", None):
        a2.extend(f"- {binding.to_prompt()}" for binding in plan.column_bindings)
    elif intent.required_output_columns:
        a2.extend(f"- {column}" for column in sorted(intent.required_output_columns))
    else:
        a2.append("- None")

    a2.extend(
        [
            "",
            "RELATIONSHIPS:",
        ]
    )
    a2.extend(
        [f"- {edge.to_prompt()}" for edge in plan.required_join_edges]
        if plan.required_join_edges
        else ["- None"]
    )

    a3 = [
        "FILTERS:",
        *([f"- {item}" for item in filters] if filters else ["- None"]),
    ]

    operations: list[str] = []
    for stage in plan.stages:
        for operation in stage.operations:
            if operation not in operations:
                operations.append(operation)

    a4 = [
        "FUNCTIONS:",
        *([f"- {item}" for item in operations] if operations else ["- None"]),
    ]

    hard_contract = build_query_plan_hard_constraints_prompt(state.question)
    if hard_contract and hard_contract != "No additional hard planner constraints.":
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

    if cache_key in current_search_context().shared_support_plan_cache:
        return True

    if cache_key in current_search_context().shared_support_plan_failed_keys:
        return False

    deterministic_plan = _build_deterministic_complex_support_plan(state)
    if deterministic_plan is not None:
        current_search_context().shared_support_plan_cache[cache_key] = deterministic_plan
        logger.info(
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
        response = get_llm().complete(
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
        current_search_context().shared_support_plan_failed_keys.add(cache_key)
        logger.info(
            "[AlphaSQL performance] shared A1-A4 plan unavailable | "
            f"generation_error={error}"
        )
        return False

    parsed = _parse_shared_support_plan(response)
    if parsed is None:
        current_search_context().shared_support_plan_failed_keys.add(cache_key)
        logger.info(
            "[AlphaSQL performance] shared A1-A4 plan unavailable | parse_failed=true"
        )
        return False

    hard_contract = build_query_plan_hard_constraints_prompt(state.question)
    if hard_contract and hard_contract != "No additional hard planner constraints.":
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

    current_search_context().shared_support_plan_cache[cache_key] = parsed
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

    return current_search_context().shared_support_plan_cache[_shared_support_plan_key(state)].get(action)


def clear_intermediate_action_cache() -> None:
    """Clear all per-search support-action caches."""
    with _SUPPORT_CACHE_LOCK:
        current_search_context().action_response_cache.clear()
        current_search_context().shared_support_plan_cache.clear()
        current_search_context().shared_support_plan_failed_keys.clear()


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
        response = get_llm().complete(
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
            cached = current_search_context().action_response_cache.get(cache_key)
            if isinstance(cached, str) and cached.strip():
                return cached

            # Prefer the one-call shared support plan. If it is unavailable,
            # retain the per-action LLM generation fallback.
            shared_response = _get_shared_support_action_response(
                state,
                action,
            )
            if isinstance(shared_response, str) and shared_response.strip():
                current_search_context().action_response_cache[cache_key] = shared_response
                return shared_response

            response = _generate_chat_completion_text(
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                request_label=action.value,
            )
            current_search_context().action_response_cache[cache_key] = response
            return response

    return _generate_chat_completion_text(
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
        request_label=action.value,
    )
