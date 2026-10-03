from __future__ import annotations

print('[AlphaSQL patch] recovery-max12-top3-reward-v4 controller loaded')
print('[AlphaSQL patch] scope-aware-convergence-v5 controller loaded')
print('[AlphaSQL patch] round-tree-parallel-v14 controller loaded')
print('[AlphaSQL patch] fixed-temperature-recovery3-v14 controller loaded')
print('[AlphaSQL patch] parallel-recovery-v16 controller loaded')
print('[AlphaSQL patch] full-budget-hitl-fallback-v19 controller loaded')
print('[AlphaSQL patch] action-observability-v24 controller loaded')

import json
import math
import os
import random
import re
import time
from concurrent.futures import ThreadPoolExecutor
from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass
from functools import wraps
from typing import Any, Optional

from app.alpha_sql.action_executor import execute_action
from app.alpha_sql.actions import ActionType
from app.alpha_sql.action_trace import (
    begin_query_trace,
    clear_action_trace_context,
    set_action_trace_context,
    trace_rollout_summary,
)
from app.alpha_sql.expansion import create_state_fingerprint
from app.alpha_sql.node import MCTSNode
from app.alpha_sql.reward import (
    calculate_terminal_reward,
    clear_reward_cache,
    execution_result_is_valid,
    normalize_execution_result,
    question_requires_order_sensitive_result,
)
from app.alpha_sql.query_planner import build_query_plan
from app.alpha_sql.rollout import run_single_rollout
from app.alpha_sql.rollout_memory import (
    clear_previous_rollouts_prompt,
    set_previous_rollouts_prompt,
)
from app.alpha_sql.selection import DEFAULT_EXPLORATION_CONSTANT
from app.alpha_sql.semantic_validator import validate_sql_semantics
from app.alpha_sql.state import ReasoningState
from app.database.query_executor import execute_safe_query
from app.llm.client import (
    LLMDeadlineExceeded,
    clear_search_deadline,
    set_search_deadline,
)
from app.config import (
    MCTS_COMPLEX_EARLY_STOP_ENABLED,
    MCTS_COMPLEX_EARLY_STOP_MIN_MATCHING,
    MCTS_COMPLEX_EARLY_STOP_MIN_MATCH_RATIO,
    MCTS_COMPLEX_EARLY_STOP_MIN_ROLLOUTS,
    MCTS_COMPLEX_EARLY_STOP_MIN_SEMANTIC_QUALITY,
    MCTS_RUNTIME_EXPANSION_SAMPLES,
    MCTS_TIME_BUDGET_STOP_MIN_ROLLOUTS,
    MCTS_TIME_BUDGET_STOP_REMAINING_SECONDS,
)


DEFAULT_NUMBER_OF_ROLLOUTS = 12
DEFAULT_EXPANSION_SAMPLES = 3
DEFAULT_EXPANSION_TEMPERATURE = 0.25
DEFAULT_SIMULATION_TEMPERATURE = 0.25
DEFAULT_MAX_SIMULATION_STEPS = 10

REQUIRED_HITL_CANDIDATES = 3
FULL_BUDGET_TOTAL_ATTEMPTS = 15

# Runtime rollout / hard-stop policy.
#
# The global NORMAL MCTS budget remains 12 rollouts. They are executed as
# four round-synchronous batches of up to three parallel workers:
#   Round 1: R1-R3
#   Round 2: R4-R6
#   Round 3: R7-R9
#   Round 4: R10-R12
#
# Every worker inside a round starts from the same frozen tree snapshot. After
# the whole round completes, the coordinator merges each worker's tree delta
# into the global tree. Therefore workers do not race while mutating one tree,
# but the NEXT round benefits from the visits/rewards/children learned by every
# worker in previous rounds. This is a round-synchronous tree-parallel MCTS
# design rather than unsafe lock-free mutation of a shared Python tree.
#
# Temperature policy requested for SQL generation:
#   R1-R6   : exactly 0.25
#   R7-R12  : exactly 0.55
#   Recovery: exactly 0.55
#
# Grounded confidence is first eligible after six completed rollouts. With the
# three-worker barrier design, confidence is checked after rounds 2/3/4, i.e.
# after 6, 9 and 12 completed rollout attempts.
#
# Recovery starts only after all 12 normal rollouts finish without confidence
# and is capped at three genuine attempts.
MCTS_MAX_ROLLOUTS = 12
MCTS_CONVERGENCE_PHASE_ROLLOUTS = 6
MCTS_EARLY_STOP_MIN_ROLLOUTS = 6
MCTS_INITIAL_TEMPERATURE = 0.25
MCTS_MID_PHASE_MAX_TEMPERATURE = 0.55
MCTS_LATE_PHASE_MAX_TEMPERATURE = 0.55
MCTS_RECOVERY_MAX_TEMPERATURE = 0.55
MCTS_MAX_RECOVERY_ATTEMPTS = 3
MCTS_PARALLEL_WORKERS = max(1, min(3, int(os.getenv("MCTS_PARALLEL_WORKERS", "3"))))
MCTS_PARALLEL_ROUND_SIZE = 3
MCTS_RECOVERY_PARALLEL_WORKERS = max(
    1,
    min(
        MCTS_MAX_RECOVERY_ATTEMPTS,
        int(os.getenv("MCTS_RECOVERY_PARALLEL_WORKERS", "3")),
    ),
)
WRENCH_SAMPLING_PARAMS_ENABLED = os.getenv(
    "WRENCH_CHAT_SEND_OPTIONAL_PARAMS",
    "false",
).strip().lower() in {"1", "true", "yes", "on"}

# "Healthy" is deliberately weaker than the full confidence early-stop.
# It only prevents unnecessary temperature escalation while evidence is
# already converging. Full early-stop still uses the configured 5+ rollout,
# matching-count, match-ratio and independent-evidence requirements.
MCTS_HEALTHY_CONFIDENCE_MIN_MATCHING = 2
MCTS_HEALTHY_CONFIDENCE_MIN_MATCH_RATIO = 0.50

# Time-budget early stop (soft): once at least MCTS_TIME_BUDGET_STOP_MIN_ROLLOUTS
# (6) rollouts are done and only MCTS_TIME_BUDGET_STOP_REMAINING_SECONDS (105)
# or less remain of the backend budget, stop searching as soon as at least one
# high-quality validated candidate exists, instead of risking the hard
# deadline. Recovery is skipped in that case. Both values come from app.config.

# Earlier rounds' SQL and outcomes are summarised for the next round's prompt.
PREVIOUS_ROLLOUTS_PROMPT_MAX_ENTRIES = 6
PREVIOUS_ROLLOUTS_PROMPT_MAX_SQL_CHARS = 400


class MCTSSearchDeadlineExceeded(TimeoutError):
    """Raised when the Alpha-SQL search reaches its backend deadline."""


def _raise_if_search_deadline_exceeded(
    deadline_monotonic: float | None,
    *,
    stage: str,
) -> None:
    """Abort MCTS cooperatively when the request time budget is exhausted."""
    if deadline_monotonic is None:
        return

    if time.perf_counter() < deadline_monotonic:
        return

    raise MCTSSearchDeadlineExceeded(
        "Alpha-SQL backend time limit reached "
        f"during {stage}."
    )


def _search_deadline_passed(
    deadline_monotonic: float | None,
) -> bool:
    """Return True once the request time budget is exhausted."""
    return (
        deadline_monotonic is not None
        and time.perf_counter() >= deadline_monotonic
    )


ActionExecutor = Callable[
    [ReasoningState, ActionType, float],
    ReasoningState,
]


@dataclass
class RolloutResult:
    """
    Stores the output of one MCTS rollout.
    """

    rollout_number: int
    terminal_node: MCTSNode
    provisional_reward: float

    @property
    def sql(self) -> str:
        """
        Return the terminal SQL query.
        """

        return (
            self.terminal_node.state.current_sql()
            or ""
        )

    @property
    def execution_result(self) -> Any:
        """
        Return the SQL execution result.
        """

        return (
            self.terminal_node
            .state
            .execution_result
        )

    @property
    def execution_error(self) -> str | None:
        """
        Return the SQL execution error.
        """

        return (
            self.terminal_node
            .state
            .execution_error
        )

    @property
    def path(self) -> list[str]:
        """
        Return the action path used by the rollout.
        """

        return [
            action.value
            for action
            in self.terminal_node.get_path_actions()
        ]


@dataclass
class RankedCandidate:
    """
    Stores one ranked SQL candidate.
    """

    rank: int
    sql: str
    reward: float
    terminal_node: MCTSNode
    occurrence_count: int

    @property
    def execution_result(self) -> Any:
        return (
            self.terminal_node
            .state
            .execution_result
        )

    @property
    def execution_error(self) -> str | None:
        return (
            self.terminal_node
            .state
            .execution_error
        )

    @property
    def path(self) -> list[str]:
        return [
            action.value
            for action
            in self.terminal_node.get_path_actions()
        ]


@dataclass
class MCTSResult:
    """
    Stores the complete result of the MCTS search.
    """

    root: MCTSNode
    rollout_results: list[RolloutResult]
    terminal_nodes: list[MCTSNode]
    ranked_candidates: list[RankedCandidate]
    # True when the backend time limit stopped the search and the candidates
    # come from the rollouts completed before it.
    stopped_at_time_limit: bool = False


def remove_sql_comments(
    sql: str,
) -> str:
    """
    Remove SQL comments before candidate comparison.
    """

    without_single_line = re.sub(
        r"--.*?$",
        "",
        sql,
        flags=re.MULTILINE,
    )

    without_block = re.sub(
        r"/\\*.*?\\*/",
        "",
        without_single_line,
        flags=re.DOTALL,
    )

    return without_block.strip()


def get_single_table_reference(
    sql: str,
) -> tuple[str, str | None] | None:
    """
    Return (table_name, alias) when SQL uses exactly one
    base table and contains no JOIN.

    Qualifier removal is intentionally restricted to
    single-table queries. In JOIN queries, qualifiers can
    be semantically important.
    """

    cleaned = remove_sql_comments(sql)

    if re.search(
        r"\bjoin\b",
        cleaned,
        flags=re.IGNORECASE,
    ):
        return None

    from_match = re.search(
        (
            r"\bfrom\s+"
            r"([a-zA-Z_][a-zA-Z0-9_]*)"
            r"(?:\s+(?:as\s+)?"
            r"([a-zA-Z_][a-zA-Z0-9_]*))?"
        ),
        cleaned,
        flags=re.IGNORECASE,
    )

    if not from_match:
        return None

    table_name = from_match.group(1)
    alias = from_match.group(2)

    reserved_words = {
        "where",
        "group",
        "order",
        "limit",
        "having",
        "union",
        "intersect",
        "except",
    }

    if (
        alias
        and alias.lower()
        in reserved_words
    ):
        alias = None

    return table_name, alias


def normalize_sql(
    sql: str,
) -> str:
    """
    Create a canonical SQL fingerprint for duplicate
    detection.

    For simple one-table queries, cosmetic qualifiers are
    ignored. Therefore:

        SELECT project_name FROM projects

    and:

        SELECT projects.project_name FROM projects

    are considered equivalent.

    JOIN queries keep their qualifiers because removing
    them could change meaning.
    """

    normalized = remove_sql_comments(sql)

    while normalized.endswith(";"):
        normalized = normalized[:-1].rstrip()

    single_table = get_single_table_reference(
        normalized
    )

    if single_table is not None:
        table_name, alias = single_table

        qualifiers = [table_name]

        if alias:
            qualifiers.append(alias)

        for qualifier in qualifiers:
            normalized = re.sub(
                rf"\b{re.escape(qualifier)}\.",
                "",
                normalized,
                flags=re.IGNORECASE,
            )

        if alias:
            normalized = re.sub(
                (
                    rf"\bfrom\s+"
                    rf"{re.escape(table_name)}"
                    rf"\s+(?:as\s+)?"
                    rf"{re.escape(alias)}\b"
                ),
                f"FROM {table_name}",
                normalized,
                flags=re.IGNORECASE,
            )

    normalized = normalized.lower()

    normalized = re.sub(
        r"\s+",
        " ",
        normalized,
    )

    return normalized.strip()


def remove_final_semicolon(
    sql: str,
) -> str:
    """
    Remove the final SQL semicolon.
    """

    cleaned = sql.strip()

    while cleaned.endswith(";"):
        cleaned = cleaned[:-1].rstrip()

    return cleaned


def is_select_query(
    sql: str,
) -> bool:
    """
    Check whether the SQL is a SELECT or WITH query.
    """

    normalized = sql.lstrip().upper()

    return (
        normalized.startswith("SELECT")
        or normalized.startswith("WITH")
    )


def is_valid_real_execution_result(
    execution_result: dict[str, Any],
) -> bool:
    """
    Validate the dictionary returned by the real
    SQLite query executor.
    """

    return execution_result_is_valid(execution_result)


def is_valid_terminal_node(
    node: MCTSNode,
) -> bool:
    """
    Check whether a terminal node contains a usable,
    executed and semantically valid SQL query.

    Supports:

    - real dictionary execution results;
    - list or tuple results used by older unit tests.
    """

    state = node.state

    sql = state.current_sql()

    if not sql or not sql.strip():
        return False

    if not is_select_query(sql):
        return False

    if state.execution_error is not None:
        return False

    execution_result = state.execution_result

    if execution_result is None:
        return False

    if isinstance(execution_result, dict):
        return is_valid_real_execution_result(
            execution_result
        )

    if isinstance(
        execution_result,
        (list, tuple),
    ):
        return True

    return False


def choose_representative_node(
    matching_nodes: list[MCTSNode],
    terminal_nodes: list[MCTSNode],
) -> tuple[MCTSNode, float]:
    """
    Select the strongest representative from a group
    of nodes containing the same normalized SQL.
    """

    if not matching_nodes:
        raise ValueError(
            "matching_nodes cannot be empty."
        )

    scored_nodes: list[
        tuple[MCTSNode, float]
    ] = []

    for node in matching_nodes:
        reward = calculate_terminal_reward(
            node=node,
            terminal_nodes=terminal_nodes,
        )

        scored_nodes.append(
            (
                node,
                reward,
            )
        )

    scored_nodes.sort(
        key=lambda item: item[1],
        reverse=True,
    )

    return scored_nodes[0]


def rank_valid_distinct_candidates(
    terminal_nodes: list[MCTSNode],
) -> list[RankedCandidate]:
    """
    Rank every distinct valid SQL candidate by its final paper-style reward
    and return the three highest-scoring candidates for HITL.

    Repeated equivalent SQL executions are grouped together. The strongest
    representative of each distinct SQL group is evaluated with
    calculate_terminal_reward(). Every valid occurrence is evaluated with the final reward function. For
    each distinct normalized SQL, the occurrence with the highest final reward
    becomes that SQL group's representative. Only then do we sort all distinct
    SQL groups by final reward and take the top three. This guarantees that the
    HITL cards are the true top-3 by final reward, not a provisional shortlist.
    """

    if not terminal_nodes:
        return []

    valid_terminal_nodes = [
        node
        for node in terminal_nodes
        if is_valid_terminal_node(node)
    ]

    if not valid_terminal_nodes:
        return []

    grouped_nodes: dict[str, list[MCTSNode]] = {}

    for node in valid_terminal_nodes:
        sql = node.state.current_sql() or ""
        normalized_sql = normalize_sql(sql)

        if normalized_sql:
            grouped_nodes.setdefault(
                normalized_sql,
                [],
            ).append(node)

    candidate_data: list[
        tuple[MCTSNode, float, int]
    ] = []

    for matching_nodes in grouped_nodes.values():
        # Final reward, not provisional MCTS reward, decides which execution
        # represents this distinct normalized SQL. This is important when two
        # occurrences of the same SQL have different final reward evidence.
        representative, final_reward = choose_representative_node(
            matching_nodes=matching_nodes,
            terminal_nodes=terminal_nodes,
        )

        candidate_data.append(
            (
                representative,
                final_reward,
                len(matching_nodes),
            )
        )

    candidate_data.sort(
        key=lambda item: (item[1], item[2]),
        reverse=True,
    )

    top_three = candidate_data[
        :REQUIRED_HITL_CANDIDATES
    ]

    return [
        RankedCandidate(
            rank=rank,
            sql=node.state.current_sql() or "",
            reward=reward,
            terminal_node=node,
            occurrence_count=occurrence_count,
        )
        for rank, (node, reward, occurrence_count)
        in enumerate(top_three, start=1)
    ]


# Recovery starts only after all 12 normal MCTS rollouts finish without
# grounded convergence. Its three attempts run as one parallel batch and remain
# protected by the backend deadline as an independent safety ceiling.

def build_recovery_terminal_node(
    initial_state: ReasoningState,
    root: MCTSNode,
    action_executor: ActionExecutor,
    temperature: float,
    existing_sql_queries: list[str],
    recovery_attempt: int,
) -> MCTSNode | None:
    """
    Generate one genuine LLM recovery attempt.

    Recovery never injects a canonical/prewritten SQL query.  It reuses the
    original schema, question and custom value-retrieval grounding already
    carried by the ReasoningState, then asks A5/A6 for another grounded SQL
    formulation at the controller-selected adaptive temperature.
    """

    working_state = deepcopy(initial_state)

    existing_sql_text = "\n\n".join(existing_sql_queries[-3:])

    diversity_strategies = (
        (
            "Preserve the exact requested output fields and filters. Prefer the "
            "minimum schema-declared join path needed to answer the question."
        ),
        (
            "If another correct SQL formulation exists, vary only legitimate SQL "
            "structure while preserving the exact database answer."
        ),
        (
            "Re-check column ownership, join keys and grounded literal values. "
            "Do not invent a value, table, column, ordering clause or extra join."
        ),
        (
            "For aggregate/ranking questions, preserve the exact grouping, "
            "aggregate, ordering direction and LIMIT semantics."
        ),
    )

    strategy = diversity_strategies[
        recovery_attempt % len(diversity_strategies)
    ]

    guidance = (
        "RECOVERY MODE. Answer the ORIGINAL USER QUESTION exactly. "
        "Generate a real grounded SQLite candidate using only the live schema "
        "and retrieved database values. Preserve every explicitly requested "
        "output, filter, relationship, aggregation, date meaning, ordering "
        "direction and LIMIT requirement. Do not add dummy CTEs, marker "
        "columns, placeholder predicates, unrelated joins or structure-only "
        "wrappers."
        "\n\nRECOVERY STRATEGY:\n"
        f"{strategy}"
    )

    if existing_sql_text:
        guidance += (
            "\n\nPREVIOUS VALID SQL CANDIDATES:\n"
            f"{existing_sql_text}"
            "\n\nA repeated SQL is allowed when it is genuinely the best answer; "
            "repeated high-quality validated evidence can itself establish "
            "confidence."
        )

    working_state.add_reasoning_step(
        action=ActionType.QUESTION_REPHRASING,
        action_name="Grounded recovery guidance",
        output=guidance,
    )

    guidance_node = MCTSNode(
        state=working_state,
        parent=root,
        action=ActionType.QUESTION_REPHRASING,
    )

    try:
        generated_state = action_executor(
            working_state,
            ActionType.SQL_GENERATION,
            temperature,
        )
    except LLMDeadlineExceeded:
        raise
    except Exception as error:
        print(
            "[AlphaSQL recovery] "
            f"attempt={recovery_attempt + 1} | generation_error={error}"
        )
        return None

    generated_node = MCTSNode(
        state=generated_state,
        parent=guidance_node,
        action=ActionType.SQL_GENERATION,
    )

    current_state = generated_state
    current_node = generated_node

    if current_state.execution_error:
        try:
            revised_state = action_executor(
                current_state,
                ActionType.SQL_REVISION,
                0.0,
            )
        except LLMDeadlineExceeded:
            raise
        except Exception as error:
            print(
                "[AlphaSQL recovery] "
                f"attempt={recovery_attempt + 1} | revision_error={error}"
            )
            return None

        revised_node = MCTSNode(
            state=revised_state,
            parent=current_node,
            action=ActionType.SQL_REVISION,
        )
        current_state = revised_state
        current_node = revised_node

    try:
        terminal_state = action_executor(
            current_state,
            ActionType.TERMINATION,
            0.0,
        )
    except LLMDeadlineExceeded:
        raise
    except Exception as error:
        print(
            "[AlphaSQL recovery] "
            f"attempt={recovery_attempt + 1} | termination_error={error}"
        )
        return None

    terminal_node = MCTSNode(
        state=terminal_state,
        parent=current_node,
        action=ActionType.TERMINATION,
    )

    if not is_valid_terminal_node(terminal_node):
        # V19 fail-open HITL policy: an invalid recovery attempt is still a real
        # generated SQL attempt. Preserve it so the coordinator can surface it
        # to the human reviewer after the complete 12+3 budget is exhausted.
        # It does NOT count as valid confidence evidence and it is never
        # auto-approved.
        execution = terminal_node.state.execution_result
        if isinstance(execution, dict):
            execution["hitl_fallback_eligible"] = True
            execution["hitl_fallback_validation_bypassed"] = True
            execution["hitl_fallback_reason"] = (
                "Retained for human review after validation failure; "
                "not valid confidence evidence."
            )
        print(
            "[AlphaSQL recovery] "
            f"attempt={recovery_attempt + 1} | rejected=invalid | "
            "retained_for_hitl_fallback=True"
        )
        return terminal_node

    return terminal_node


def _high_quality_confidence_node(
    node: MCTSNode,
) -> float | None:
    """Return semantic quality only for validated high-quality evidence."""

    if not is_valid_terminal_node(node):
        return None

    execution = node.state.execution_result
    if not isinstance(execution, dict):
        return None

    raw_quality = execution.get("semantic_quality_score")
    if raw_quality is None:
        # Confidence must fail closed when semantic quality was not actually
        # computed. Never assume an unscored terminal candidate is perfect.
        return None

    try:
        quality = float(raw_quality)
    except (TypeError, ValueError):
        return None

    if quality < MCTS_COMPLEX_EARLY_STOP_MIN_SEMANTIC_QUALITY:
        return None

    return quality


def _normalize_confidence_value(value: Any) -> Any:
    """Normalize one execution value for deterministic confidence comparison."""

    if isinstance(value, dict):
        return {
            str(key).lower(): _normalize_confidence_value(item)
            for key, item in sorted(
                value.items(),
                key=lambda pair: str(pair[0]).lower(),
            )
        }

    if isinstance(value, (list, tuple)):
        return [
            _normalize_confidence_value(item)
            for item in value
        ]

    if isinstance(value, set):
        normalized = [
            _normalize_confidence_value(item)
            for item in value
        ]
        return sorted(
            normalized,
            key=lambda item: json.dumps(
                item,
                sort_keys=True,
                ensure_ascii=False,
                default=str,
            ),
        )

    if isinstance(value, float):
        # SQLite arithmetic can expose tiny binary-float noise even when two
        # SQL formulations represent the same database answer.
        return round(value, 12)

    return value


def _canonical_result_scope(value: Any) -> str:
    """Collapse cosmetic mixed-scope labels to stable semantic scope names."""

    normalized = re.sub(
        r"[^a-z0-9]+",
        "_",
        str(value or "").strip().lower(),
    ).strip("_")

    if not normalized:
        return ""

    tokens = set(normalized.split("_"))

    if "target" in tokens:
        return "target_entity_details"

    if "peer" in tokens:
        return "peer_comparison"

    # Preserve the actual parent scope while ignoring descriptive suffixes.
    # Examples:
    #   project_scope_materials_purchase_orders -> project_scope
    #   project_scope_fallback                  -> project_scope
    #   vendor_scope_fallback                   -> vendor_scope
    scope_match = re.search(
        r"(?:^|_)([a-z0-9]+)_scope(?:_|$)",
        normalized,
    )
    if scope_match is not None:
        return f"{scope_match.group(1)}_scope"

    if "fallback" in tokens or "broader" in tokens:
        return "broader_scope"

    return normalized


def _execution_rows_as_dicts(
    execution: dict[str, Any],
) -> list[dict[str, Any]] | None:
    """Return execution rows as lower-case-key dictionaries when possible."""

    rows = execution.get("rows", [])
    columns = execution.get("columns", [])

    if not isinstance(rows, list):
        return None

    normalized_columns = [
        str(column).strip().lower()
        for column in columns
    ] if isinstance(columns, list) else []

    result: list[dict[str, Any]] = []

    for row in rows:
        if isinstance(row, dict):
            result.append(
                {
                    str(key).strip().lower(): _normalize_confidence_value(value)
                    for key, value in row.items()
                }
            )
            continue

        if (
            isinstance(row, (list, tuple))
            and normalized_columns
            and len(row) == len(normalized_columns)
        ):
            result.append(
                {
                    normalized_columns[index]: _normalize_confidence_value(value)
                    for index, value in enumerate(row)
                }
            )
            continue

        return None

    return result


def _mixed_scope_execution_profile(
    node: MCTSNode,
) -> dict[str, list[dict[str, Any]]] | None:
    """Return scope-separated execution rows for validated mixed-scope answers."""

    execution = node.state.execution_result
    if not isinstance(execution, dict):
        return None

    rows = _execution_rows_as_dicts(execution)
    if rows is None or not rows:
        return None

    if not any("result_scope" in row for row in rows):
        return None

    profile: dict[str, list[dict[str, Any]]] = {}

    for row in rows:
        if "result_scope" not in row:
            return None

        scope = _canonical_result_scope(row.get("result_scope"))
        if not scope:
            return None

        payload = {
            key: value
            for key, value in row.items()
            if key != "result_scope"
        }
        profile.setdefault(scope, []).append(payload)

    return profile


def _mixed_scope_signature(
    profile: dict[str, list[dict[str, Any]]],
) -> tuple[tuple[str, int], ...]:
    """Return scope names plus row counts; differing cardinality is disagreement."""

    return tuple(
        sorted(
            (scope, len(rows))
            for scope, rows in profile.items()
        )
    )


def _informative_scope_columns(
    rows: list[dict[str, Any]],
) -> set[str]:
    """Return columns carrying at least one non-NULL value in one scope."""

    columns: set[str] = set()
    for row in rows:
        for key, value in row.items():
            if value is not None:
                columns.add(key)
    return columns


def _scope_profile_fingerprint(
    profile: dict[str, list[dict[str, Any]]],
    *,
    common_columns: dict[str, set[str]],
    preserve_row_order: bool,
) -> str:
    """Fingerprint only the semantic core shared by equivalent mixed-scope rows.

    High-quality validated SQL variants are allowed to expose additional
    context columns (for example peer contractor_name or project_id). Those
    optional supersets must not split convergence when every shared fact and
    every scope cardinality agrees.
    """

    payload: list[dict[str, Any]] = []

    for scope in sorted(profile):
        columns = sorted(common_columns.get(scope, set()))
        projected_rows = [
            {
                column: row.get(column)
                for column in columns
            }
            for row in profile[scope]
        ]

        if not preserve_row_order:
            projected_rows.sort(
                key=lambda row: json.dumps(
                    row,
                    sort_keys=True,
                    ensure_ascii=False,
                    default=str,
                )
            )

        payload.append(
            {
                "scope": scope,
                "rows": projected_rows,
            }
        )

    return json.dumps(
        payload,
        sort_keys=True,
        ensure_ascii=False,
        default=str,
    )


def _build_confidence_evidence_groups(
    terminal_nodes: list[MCTSNode],
) -> tuple[list[list[MCTSNode]], int, bool]:
    """Group high-quality evidence using exact or scope-aware answer agreement.

    Ordinary result sets preserve the historical exact execution fingerprint.
    Mixed-scope UNION answers use a safer semantic-core comparison:
      * scope names are canonicalized;
      * row counts per scope must match exactly;
      * only columns carrying non-NULL information in EVERY high-quality
        candidate of the same scope/cardinality family are compared;
      * extra validated context columns are treated as harmless supersets.

    Because every node admitted here has already passed semantic validation at
    the configured >=0.95 quality threshold, ignoring optional supersets does
    not weaken required-output validation. It only prevents cosmetically wider
    SQL from fragmenting convergence.
    """

    high_quality_nodes = [
        node
        for node in terminal_nodes
        if _high_quality_confidence_node(node) is not None
    ]

    if not high_quality_nodes:
        return [], 0, False

    exact_groups: dict[str, list[MCTSNode]] = {}
    mixed_partitions: dict[
        tuple[tuple[str, int], ...],
        list[tuple[MCTSNode, dict[str, list[dict[str, Any]]]]],
    ] = {}

    for node in high_quality_nodes:
        profile = _mixed_scope_execution_profile(node)
        if profile is None:
            execution = node.state.execution_result
            fingerprint = normalize_execution_result(
                execution,
                preserve_row_order=(
                    question_requires_order_sensitive_result(
                        node.state.question
                    )
                ),
            )
            if fingerprint is not None:
                exact_groups.setdefault(fingerprint, []).append(node)
            continue

        mixed_partitions.setdefault(
            _mixed_scope_signature(profile),
            [],
        ).append((node, profile))

    groups: list[list[MCTSNode]] = list(exact_groups.values())
    mixed_mode_used = False

    for _signature, entries in mixed_partitions.items():
        if not entries:
            continue

        # One mixed-scope candidate still counts as high-quality evidence, but
        # it cannot create convergence by itself.
        common_columns: dict[str, set[str]] = {}
        scopes = set(entries[0][1])

        for scope in scopes:
            per_candidate = [
                _informative_scope_columns(profile[scope])
                for _node, profile in entries
            ]
            if per_candidate:
                common = set(per_candidate[0])
                for columns in per_candidate[1:]:
                    common.intersection_update(columns)
                common_columns[scope] = common

        # Fail closed if any scope loses every informative column. This avoids
        # declaring agreement merely because candidates have the same row count.
        if any(
            not common_columns.get(scope)
            for scope in scopes
        ):
            for node, _profile in entries:
                execution = node.state.execution_result
                fingerprint = normalize_execution_result(
                    execution,
                    preserve_row_order=(
                        question_requires_order_sensitive_result(
                            node.state.question
                        )
                    ),
                )
                if fingerprint is not None:
                    exact_groups.setdefault(fingerprint, []).append(node)
            continue

        mixed_mode_used = True
        semantic_groups: dict[str, list[MCTSNode]] = {}

        for node, profile in entries:
            fingerprint = _scope_profile_fingerprint(
                profile,
                common_columns=common_columns,
                preserve_row_order=(
                    question_requires_order_sensitive_result(
                        node.state.question
                    )
                ),
            )
            semantic_groups.setdefault(fingerprint, []).append(node)

        groups.extend(semantic_groups.values())

    # exact_groups may have received fallback mixed nodes after groups was
    # initialized; append only groups not already represented.
    represented = {id(node) for group in groups for node in group}
    for group in exact_groups.values():
        missing = [node for node in group if id(node) not in represented]
        if missing:
            groups.append(missing)
            represented.update(id(node) for node in missing)

    return groups, len(high_quality_nodes), mixed_mode_used


def _best_confidence_group(
    terminal_nodes: list[MCTSNode],
) -> tuple[list[MCTSNode], int, bool]:
    """Return strongest high-quality agreement group and evidence diagnostics."""

    groups, total_high_quality, _mixed_mode_used = (
        _build_confidence_evidence_groups(terminal_nodes)
    )
    if not groups:
        return [], total_high_quality, False

    groups.sort(
        key=lambda group: (
            len(group),
            len({
                normalize_sql(node.state.current_sql() or "")
                for node in group
                if (node.state.current_sql() or "").strip()
            }),
        ),
        reverse=True,
    )

    best_group = groups[0]
    best_is_mixed_scope = bool(best_group) and all(
        _mixed_scope_execution_profile(node) is not None
        for node in best_group
    )

    return best_group, total_high_quality, best_is_mixed_scope


def _semantic_quality_for_confidence(
    node: MCTSNode,
) -> float | None:
    """Return the semantic quality used by confidence gating."""

    if not is_valid_terminal_node(node):
        return None

    execution = node.state.execution_result
    if not isinstance(execution, dict):
        return None

    raw_quality = execution.get("semantic_quality_score")
    if raw_quality is None:
        return None

    try:
        return float(raw_quality)
    except (TypeError, ValueError):
        return None


def _recovery_confidence_snapshot(
    terminal_nodes: list[MCTSNode],
    recovery_nodes: list[MCTSNode],
) -> dict[str, Any]:
    """Build recovery diagnostics using the same scope-aware evidence model."""

    recovery_qualities = [
        quality
        for node in recovery_nodes
        if (quality := _semantic_quality_for_confidence(node)) is not None
    ]
    high_quality_recovery = [
        node
        for node in recovery_nodes
        if _high_quality_confidence_node(node) is not None
    ]

    best_nodes, total_high_quality, mixed_scope_mode = (
        _best_confidence_group(terminal_nodes)
    )
    matching = len(best_nodes)
    match_ratio = (
        matching / total_high_quality
        if total_high_quality > 0
        else 0.0
    )
    distinct_sql = {
        normalize_sql(node.state.current_sql() or "")
        for node in best_nodes
        if (node.state.current_sql() or "").strip()
    }

    return {
        "recovery_valid": len(recovery_qualities),
        "recovery_high_quality": len(high_quality_recovery),
        "recovery_quality_max": (
            max(recovery_qualities) if recovery_qualities else None
        ),
        "recovery_quality_latest": (
            recovery_qualities[-1] if recovery_qualities else None
        ),
        "total_high_quality": total_high_quality,
        "matching": matching,
        "match_ratio": match_ratio,
        "distinct_sql": len(distinct_sql),
        "mixed_scope_mode": mixed_scope_mode,
    }


def _format_recovery_confidence_snapshot(
    snapshot: dict[str, Any],
) -> str:
    """Format one compact recovery-confidence diagnostic line."""

    quality_max = snapshot["recovery_quality_max"]
    quality_latest = snapshot["recovery_quality_latest"]
    return (
        f"recovery_valid={snapshot['recovery_valid']} | "
        f"recovery_high_quality={snapshot['recovery_high_quality']} | "
        f"latest_quality={quality_latest:.3f} | "
        if quality_latest is not None
        else (
            f"recovery_valid={snapshot['recovery_valid']} | "
            f"recovery_high_quality={snapshot['recovery_high_quality']} | "
            "latest_quality=n/a | "
        )
    ) + (
        f"max_quality={quality_max:.3f} | "
        if quality_max is not None
        else "max_quality=n/a | "
    ) + (
        f"threshold={MCTS_COMPLEX_EARLY_STOP_MIN_SEMANTIC_QUALITY:.2f} | "
        f"matching={snapshot['matching']}/{snapshot['total_high_quality']} | "
        f"match_ratio={snapshot['match_ratio']:.2f} | "
        f"distinct_sql={snapshot['distinct_sql']} | "
        f"scope_aware={snapshot.get('mixed_scope_mode', False)}"
    )


def should_stop_recovery_search_early(
    terminal_nodes: list[MCTSNode],
    *,
    recovery_nodes: list[MCTSNode],
) -> tuple[bool, str]:
    """
    Apply grounded confidence during recovery.

    This preserves the existing confidence policy, but every failure reason now
    carries enough evidence to explain why a valid recovery candidate did not
    count as high-quality convergence.
    """

    if not MCTS_COMPLEX_EARLY_STOP_ENABLED:
        return False, "disabled"

    snapshot = _recovery_confidence_snapshot(
        terminal_nodes,
        recovery_nodes,
    )
    diagnostic = _format_recovery_confidence_snapshot(snapshot)

    if snapshot["recovery_high_quality"] <= 0:
        return (
            False,
            "no-high-quality-recovery-evidence | " + diagnostic,
        )

    total_high_quality = snapshot["total_high_quality"]
    if total_high_quality <= 0:
        return (
            False,
            "no-high-quality-valid-results | " + diagnostic,
        )

    matching = snapshot["matching"]
    if matching < MCTS_COMPLEX_EARLY_STOP_MIN_MATCHING:
        return (
            False,
            "insufficient-result-agreement | " + diagnostic,
        )

    if snapshot["match_ratio"] < MCTS_COMPLEX_EARLY_STOP_MIN_MATCH_RATIO:
        return (
            False,
            "agreement-ratio-too-low | " + diagnostic,
        )

    if snapshot["distinct_sql"] < 2 and matching < 4:
        return (
            False,
            "needs-more-independent-evidence | " + diagnostic,
        )

    return True, diagnostic


@dataclass
class _ParallelRecoveryWorkerResult:
    attempt_number: int
    terminal_node: MCTSNode | None
    elapsed_seconds: float


def _run_parallel_recovery_worker(
    *,
    attempt_number: int,
    initial_state: ReasoningState,
    root: MCTSNode,
    action_executor: ActionExecutor,
    temperature: float,
    existing_sql_queries: list[str],
    deadline_monotonic: float | None,
) -> _ParallelRecoveryWorkerResult:
    """Run one recovery attempt independently inside the parallel batch.

    Recovery workers do not mutate the MCTS tree. They all start from the same
    post-R12 evidence and use distinct recovery strategy indexes. The LLM
    client's deadline is thread-local, so propagate the request deadline into
    every worker just like normal parallel MCTS workers.
    """

    started_at = time.perf_counter()

    set_action_trace_context(
        label=f"REC{attempt_number}",
        phase="RECOVERY",
        round_number=None,
    )

    if deadline_monotonic is not None:
        set_search_deadline(deadline_monotonic)

    try:
        terminal_node = build_recovery_terminal_node(
            initial_state=initial_state,
            root=root,
            action_executor=action_executor,
            temperature=temperature,
            existing_sql_queries=list(existing_sql_queries),
            recovery_attempt=attempt_number - 1,
        )
        if terminal_node is not None:
            trace_rollout_summary(
                label=f"REC{attempt_number}",
                phase="RECOVERY",
                path=[action.value for action in terminal_node.get_path_actions()],
                sql=terminal_node.state.current_sql(),
                execution_result=terminal_node.state.execution_result,
                execution_error=terminal_node.state.execution_error,
                reward=None,
                terminal_node=terminal_node,
            )
    finally:
        if deadline_monotonic is not None:
            clear_search_deadline()
        clear_action_trace_context()

    return _ParallelRecoveryWorkerResult(
        attempt_number=attempt_number,
        terminal_node=terminal_node,
        elapsed_seconds=(time.perf_counter() - started_at),
    )


def run_recovery_until_confident(
    initial_state: ReasoningState,
    root: MCTSNode,
    terminal_nodes: list[MCTSNode],
    action_executor: ActionExecutor,
    *,
    deadline_monotonic: float | None,
    starting_temperature: float,
) -> tuple[bool, float, int]:
    """Run the three recovery attempts as one synchronized parallel batch.

    Recovery still begins only after all 12 normal MCTS rollouts fail to
    converge. Attempts 1/2/3 now launch together at temperature 0.55 instead
    of waiting for attempt 1 before starting attempt 2, etc. All workers see
    the same validated evidence from the completed normal MCTS search. After
    the entire batch finishes, the coordinator combines the valid recovery
    nodes and evaluates the existing grounded confidence policy once.

    This intentionally mirrors round-synchronous parallel MCTS: independent
    workers first, one coordinator barrier second. We do not try to cancel
    already-running remote LLM calls when one worker finishes early.
    """

    existing_sql_queries: list[str] = []
    existing_normalized: set[str] = set()

    for node in terminal_nodes:
        if not is_valid_terminal_node(node):
            continue
        sql = node.state.current_sql() or ""
        normalized = normalize_sql(sql)
        if normalized and normalized not in existing_normalized:
            existing_normalized.add(normalized)
            existing_sql_queries.append(sql)

    del starting_temperature
    temperature = MCTS_RECOVERY_MAX_TEMPERATURE
    attempt_numbers = list(range(1, MCTS_MAX_RECOVERY_ATTEMPTS + 1))

    _raise_if_search_deadline_exceeded(
        deadline_monotonic,
        stage="before parallel recovery batch",
    )

    batch_started_at = time.perf_counter()
    print(
        "[AlphaSQL recovery parallel] "
        f"attempts={attempt_numbers} | "
        f"workers={min(MCTS_RECOVERY_PARALLEL_WORKERS, len(attempt_numbers))} | "
        f"temperature={temperature:.2f} | "
        "starting_from_same_post_R12_evidence=true"
    )

    worker_results: list[_ParallelRecoveryWorkerResult] = []
    with ThreadPoolExecutor(
        max_workers=min(MCTS_RECOVERY_PARALLEL_WORKERS, len(attempt_numbers)),
        thread_name_prefix="alphasql-recovery",
    ) as executor:
        futures = [
            executor.submit(
                _run_parallel_recovery_worker,
                attempt_number=attempt_number,
                initial_state=initial_state,
                root=root,
                action_executor=action_executor,
                temperature=temperature,
                existing_sql_queries=existing_sql_queries,
                deadline_monotonic=deadline_monotonic,
            )
            for attempt_number in attempt_numbers
        ]

        # Calls are already running concurrently. Collect in attempt-number
        # order only to keep diagnostics deterministic. An attempt cut off by
        # the hard deadline is dropped, but attempts that finished are kept.
        deadline_error: Exception | None = None
        for future in futures:
            try:
                worker_results.append(future.result())
            except (MCTSSearchDeadlineExceeded, LLMDeadlineExceeded) as error:
                deadline_error = deadline_error or error

    worker_results.sort(key=lambda item: item.attempt_number)

    recovery_nodes: list[MCTSNode] = []

    for worker_result in worker_results:
        terminal_node = worker_result.terminal_node
        if terminal_node is None:
            print(
                "[AlphaSQL recovery parallel] "
                f"attempt={worker_result.attempt_number} | accepted=False | "
                f"worker_elapsed={worker_result.elapsed_seconds:.2f}s"
            )
            continue

        terminal_nodes.append(terminal_node)
        recovery_is_valid = is_valid_terminal_node(terminal_node)
        if recovery_is_valid:
            recovery_nodes.append(terminal_node)

        sql = terminal_node.state.current_sql() or ""
        normalized = normalize_sql(sql)
        if normalized and normalized not in existing_normalized:
            existing_normalized.add(normalized)
            existing_sql_queries.append(sql)

        latest_quality = _semantic_quality_for_confidence(terminal_node)
        latest_high_quality = _high_quality_confidence_node(terminal_node) is not None
        quality_text = (
            f"{latest_quality:.3f}"
            if latest_quality is not None
            else "n/a"
        )

        print(
            "[AlphaSQL recovery parallel] "
            f"attempt={worker_result.attempt_number} | "
            f"accepted={recovery_is_valid} | "
            f"retained_for_hitl={not recovery_is_valid} | "
            f"worker_elapsed={worker_result.elapsed_seconds:.2f}s | "
            f"temperature={temperature:.2f} | "
            f"semantic_quality={quality_text} | "
            f"high_quality={latest_high_quality}"
        )

    attempts_completed = len(worker_results)
    batch_elapsed = time.perf_counter() - batch_started_at

    if deadline_error is not None:
        # Finished attempts are already in terminal_nodes, so the controller's
        # hard-deadline path ranks them together with the 12 rollouts for HITL.
        print(
            "[AlphaSQL recovery parallel] hard deadline during recovery | "
            f"attempts_kept={attempts_completed}/{MCTS_MAX_RECOVERY_ATTEMPTS}"
        )
        raise deadline_error

    stop_recovery, stop_reason = should_stop_recovery_search_early(
        terminal_nodes,
        recovery_nodes=recovery_nodes,
    )

    print(
        "[AlphaSQL recovery parallel] batch complete | "
        f"attempts_completed={attempts_completed}/{MCTS_MAX_RECOVERY_ATTEMPTS} | "
        f"valid_recovery_nodes={len(recovery_nodes)} | "
        f"wall_clock={batch_elapsed:.2f}s"
    )

    if stop_recovery:
        print(
            "[AlphaSQL performance] recovery confidence-stop | "
            f"parallel_batch=true | attempts={attempts_completed} | "
            f"elapsed={batch_elapsed:.2f}s | {stop_reason}"
        )
        return True, temperature, attempts_completed

    print(
        "[AlphaSQL recovery confidence] "
        f"parallel_batch=true | stop=False | reason={stop_reason}"
    )
    print(
        "[AlphaSQL performance] recovery attempt budget exhausted | "
        f"attempts={attempts_completed}/{MCTS_MAX_RECOVERY_ATTEMPTS} | "
        "confident=False | proceeding_to_candidate_ranking=True"
    )
    return False, temperature, attempts_completed

def strip_final_semicolon(
    sql: str,
) -> str:
    """
    Remove trailing SQL semicolons.
    """

    cleaned = sql.strip()

    while cleaned.endswith(";"):
        cleaned = cleaned[:-1].rstrip()

    return cleaned


def get_root_node(
    node: MCTSNode,
) -> MCTSNode:
    """
    Return the root of a candidate's MCTS path.
    """

    current = node

    while current.parent is not None:
        current = current.parent

    return current


def simple_column_name(
    expression: str,
) -> str | None:
    """
    Return the bare column name for a simple SQL column expression.
    """

    cleaned = expression.strip()

    cleaned = re.sub(
        r"\s+AS\s+[a-zA-Z_][a-zA-Z0-9_]*$",
        "",
        cleaned,
        flags=re.IGNORECASE,
    ).strip()

    cleaned = re.sub(
        r"\s+[a-zA-Z_][a-zA-Z0-9_]*$",
        "",
        cleaned,
    ).strip()

    match = re.fullmatch(
        (
            r"(?:[a-zA-Z_][a-zA-Z0-9_]*\.)?"
            r"([a-zA-Z_][a-zA-Z0-9_]*)"
        ),
        cleaned,
        flags=re.IGNORECASE,
    )

    if not match:
        return None

    return match.group(1).lower()


def split_top_level_select_items(
    select_clause: str,
) -> list[str]:
    """
    Split SELECT expressions on top-level commas.
    """

    items: list[str] = []
    current: list[str] = []
    depth = 0

    for character in select_clause:
        if character == "(":
            depth += 1
        elif character == ")":
            depth = max(
                depth - 1,
                0,
            )

        if (
            character == ","
            and depth == 0
        ):
            item = "".join(
                current
            ).strip()

            if item:
                items.append(item)

            current = []
            continue

        current.append(character)

    final_item = "".join(
        current
    ).strip()

    if final_item:
        items.append(final_item)

    return items


def build_projection_fallback_sql(
    sql: str,
) -> list[str]:
    """
    Build useful same-query projection alternatives.

    For non-aggregate SELECT queries, columns already used in
    WHERE or ORDER BY are good HITL alternatives to expose in the
    result table. Example:

        SELECT project_name, approved_budget ...
        WHERE project_status = 'Active'

    can produce:

        SELECT project_name, approved_budget, project_status ...

    The filtering and ordering semantics stay unchanged.
    """

    base = strip_final_semicolon(
        sql
    )

    if not re.match(
        r"^\s*SELECT\b",
        base,
        flags=re.IGNORECASE,
    ):
        return []

    match = re.match(
        (
            r"^\s*SELECT\s+"
            r"(.*?)"
            r"\s+FROM\s+"
            r"(.*)$"
        ),
        base,
        flags=(
            re.IGNORECASE
            | re.DOTALL
        ),
    )

    if not match:
        return []

    select_clause = match.group(1).strip()
    from_and_after = match.group(2).strip()

    # Do not rewrite aggregate/distinct/star projections here.
    # Structural fallbacks below handle those safely.
    if (
        "*" in select_clause
        or re.search(
            r"\b(?:SUM|COUNT|AVG|MIN|MAX)\s*\(",
            select_clause,
            flags=re.IGNORECASE,
        )
        or re.match(
            r"^DISTINCT\b",
            select_clause,
            flags=re.IGNORECASE,
        )
    ):
        return []

    selected_items = split_top_level_select_items(
        select_clause
    )

    selected_columns = {
        column
        for item in selected_items
        if (
            column
            := simple_column_name(item)
        )
        is not None
    }

    extra_expressions: list[str] = []
    seen_extra_columns: set[str] = set()

    where_match = re.search(
        (
            r"\bWHERE\b"
            r"(.*?)"
            r"(?=\bGROUP\s+BY\b|"
            r"\bORDER\s+BY\b|"
            r"\bLIMIT\b|$)"
        ),
        base,
        flags=(
            re.IGNORECASE
            | re.DOTALL
        ),
    )

    if where_match:
        where_clause = where_match.group(1)

        for column_match in re.finditer(
            (
                r"\b("
                r"(?:[a-zA-Z_][a-zA-Z0-9_]*\.)?"
                r"[a-zA-Z_][a-zA-Z0-9_]*"
                r")\s*"
                r"(?:=|!=|<>|>=|<=|>|<|\bLIKE\b|\bIS\b)"
            ),
            where_clause,
            flags=re.IGNORECASE,
        ):
            expression = column_match.group(1)
            bare = expression.split(".")[-1].lower()

            if (
                bare not in selected_columns
                and bare not in seen_extra_columns
            ):
                extra_expressions.append(
                    expression
                )
                seen_extra_columns.add(
                    bare
                )

    order_match = re.search(
        (
            r"\bORDER\s+BY\b"
            r"(.*?)"
            r"(?=\bLIMIT\b|$)"
        ),
        base,
        flags=(
            re.IGNORECASE
            | re.DOTALL
        ),
    )

    if order_match:
        for order_item in split_top_level_select_items(
            order_match.group(1)
        ):
            cleaned_order_item = re.sub(
                r"\s+(?:ASC|DESC)\b.*$",
                "",
                order_item.strip(),
                flags=re.IGNORECASE,
            ).strip()

            bare = simple_column_name(
                cleaned_order_item
            )

            if (
                bare
                and bare not in selected_columns
                and bare not in seen_extra_columns
            ):
                extra_expressions.append(
                    cleaned_order_item
                )
                seen_extra_columns.add(
                    bare
                )

    if not extra_expressions:
        return []

    variants: list[str] = []

    running_items = list(
        selected_items
    )

    for expression in extra_expressions[
        :2
    ]:
        running_items.append(
            expression
        )

        variant = (
            "SELECT "
            + ", ".join(running_items)
            + "\nFROM "
            + from_and_after
            + ";"
        )

        variants.append(
            variant
        )

    return variants


def build_exact_result_structural_sql(
    sql: str,
) -> list[str]:
    """
    Build structurally different read-only SQL alternatives whose
    outer query remains the original SQL.

    These are last-resort HITL candidates only. Because the original
    query remains unchanged after the WITH clause, filtering,
    aggregation, ordering and LIMIT semantics are preserved.

    Runtime execution is compared with the source candidate before a
    variant is accepted.
    """

    base = strip_final_semicolon(
        sql
    )

    return [
        (
            "WITH hitl_context AS (\n"
            "    SELECT 1 AS marker\n"
            ")\n"
            f"{base};"
        ),
        (
            "WITH hitl_context AS (\n"
            "    SELECT 1 AS marker\n"
            "),\n"
            "hitl_context_2 AS (\n"
            "    SELECT marker FROM hitl_context\n"
            ")\n"
            f"{base};"
        ),
    ]


def execution_payload_matches(
    left: Any,
    right: Any,
) -> bool:
    """
    Compare the actual result table returned by two queries.
    """

    if (
        not isinstance(left, dict)
        or not isinstance(right, dict)
    ):
        return False

    if (
        left.get("success") is not True
        or right.get("success") is not True
    ):
        return False

    return (
        left.get("columns", [])
        == right.get("columns", [])
        and left.get("rows", [])
        == right.get("rows", [])
    )


def build_fallback_candidate(
    source_candidate: RankedCandidate,
    sql: str,
    *,
    require_semantic_validation: bool,
) -> RankedCandidate | None:
    """
    Execute and validate one deterministic HITL fallback SQL.

    Projection variants pass the normal semantic validator.

    Structural exact-result variants are accepted only when they
    return exactly the same columns and rows as an already validated
    source candidate. This avoids trusting a syntactic rewrite merely
    because it executes.
    """

    cleaned_sql = sql.strip()

    if not cleaned_sql:
        return None

    execution = execute_safe_query(
        sql=cleaned_sql,
        row_limit=100,
    )

    if execution.get(
        "success"
    ) is not True:
        return None

    source_state = (
        source_candidate
        .terminal_node
        .state
    )

    if require_semantic_validation:
        semantic_result = (
            validate_sql_semantics(
                sql=cleaned_sql,
                question=source_state.question,
                semantic_contract=source_state.semantic_contract,
                identified_values=(
                    source_state.identified_values
                ),
                identified_functions=(
                    source_state.identified_functions
                ),
            )
        )

        if not semantic_result.is_valid:
            return None

        quality_score = (
            semantic_result.quality_score
        )
        semantic_warnings = list(
            semantic_result.warnings
        )

    else:
        if not execution_payload_matches(
            source_state.execution_result,
            execution,
        ):
            return None

        quality_score = 1.0
        semantic_warnings = []

    execution[
        "semantic_success"
    ] = True

    execution[
        "semantic_errors"
    ] = []

    execution[
        "semantic_warnings"
    ] = semantic_warnings

    execution[
        "semantic_quality_score"
    ] = quality_score

    execution[
        "value_grounding_success"
    ] = True

    execution[
        "value_grounding_errors"
    ] = []

    generated_state = deepcopy(
        source_state
    )

    generated_state.generated_sql = (
        cleaned_sql
    )
    generated_state.revised_sql = None
    generated_state.execution_result = (
        execution
    )
    generated_state.execution_error = None
    generated_state.is_terminal = False

    root = get_root_node(
        source_candidate.terminal_node
    )

    generated_node = MCTSNode(
        state=generated_state,
        parent=root,
        action=ActionType.SQL_GENERATION,
    )

    terminal_state = deepcopy(
        generated_state
    )
    terminal_state.is_terminal = True

    terminal_node = MCTSNode(
        state=terminal_state,
        parent=generated_node,
        action=ActionType.TERMINATION,
    )

    # Projection variants can change displayed columns, so reduce the
    # source score only by the deterministic semantic quality factor.
    # Exact-result structural variants inherit the source score because
    # their actual database answer is verified to be identical.
    reward = round(
        source_candidate.reward
        * max(
            min(
                quality_score,
                1.0,
            ),
            0.0,
        ),
        6,
    )

    return RankedCandidate(
        rank=0,
        sql=cleaned_sql,
        reward=reward,
        terminal_node=terminal_node,
        occurrence_count=1,
    )


def fill_with_independent_valid_rollouts(
    terminal_nodes: list[MCTSNode],
    candidates: list[RankedCandidate],
) -> list[RankedCandidate]:
    """
    Return up to three genuinely distinct validated candidates.

    No synthetic projection variants, dummy CTEs, subquery wrappers, or
    structure-only clones are created.  If MCTS converges on one correct SQL,
    the HITL layer receives one candidate; correctness is preferred over a
    cosmetically forced count of three.
    """

    del terminal_nodes

    distinct: list[RankedCandidate] = []
    seen_sql: set[str] = set()

    for candidate in candidates:
        normalized = normalize_sql(candidate.sql)
        if not normalized or normalized in seen_sql:
            continue
        if not is_valid_terminal_node(candidate.terminal_node):
            continue
        seen_sql.add(normalized)
        distinct.append(candidate)
        if len(distinct) >= REQUIRED_HITL_CANDIDATES:
            break

    for rank, candidate in enumerate(distinct, start=1):
        candidate.rank = rank

    return distinct


def _hitl_review_tiebreak(node: MCTSNode) -> tuple[int, float, int]:
    """Return non-reward evidence used only to break equal final scores.

    The displayed candidate score remains the existing final reward. This helper
    never promotes an invalid candidate above a higher-reward candidate; it only
    orders ties (which are commonly reward=0 when semantic validation rejects
    every attempt).
    """

    execution = node.state.execution_result
    executed_ok = 0
    quality = 0.0
    row_count = 0

    if isinstance(execution, dict):
        executed_ok = 1 if execution.get("success") is True else 0
        try:
            quality = float(execution.get("semantic_quality_score") or 0.0)
        except (TypeError, ValueError):
            quality = 0.0
        try:
            row_count = int(execution.get("row_count") or 0)
        except (TypeError, ValueError):
            row_count = 0

    return executed_ok, quality, row_count


def rank_full_budget_hitl_candidates(
    terminal_nodes: list[MCTSNode],
    *,
    full_budget: bool = True,
    fallback_reason: str = (
        "Full 15-attempt budget exhausted; surfaced for human review "
        "even if semantic/value-grounding validation rejected it."
    ),
) -> list[RankedCandidate]:
    """Fail-open HUMAN review ranking after the complete 12+3 budget.

    This function intentionally does *not* call ``is_valid_terminal_node`` as a
    gate. Once all 12 normal rollouts plus all 3 recovery attempts have finished,
    the user explicitly wants the highest-scoring generated SQL attempts surfaced
    to HITL even when semantic/value-grounding validation rejected them.

    Safety/correctness boundaries that remain:
    - candidate must contain a real SELECT SQL string;
    - no SQL is invented merely to fill a slot;
    - existing final reward is preserved as the displayed score;
    - validation failures remain attached to the execution payload for the human
      reviewer;
    - invalid candidates never count as confidence evidence or auto-approval.

    Diversity is preferred first. If fewer than three distinct SQL strings were
    actually generated, the remaining slots are filled by the next highest-scored
    real attempts, even if their SQL text duplicates another card. This honors the
    requested "always return top 3 after 15 attempts" behavior without creating
    synthetic SQL variants.
    """

    reviewable: list[tuple[MCTSNode, float, tuple[int, float, int], int]] = []

    normalized_counts: dict[str, int] = {}
    for node in terminal_nodes:
        sql = node.state.current_sql() or ""
        normalized = normalize_sql(sql)
        if not normalized or not is_select_query(sql):
            continue
        normalized_counts[normalized] = normalized_counts.get(normalized, 0) + 1

    for attempt_index, node in enumerate(terminal_nodes):
        sql = node.state.current_sql() or ""
        normalized = normalize_sql(sql)
        if not normalized or not is_select_query(sql):
            continue

        try:
            reward = float(
                calculate_terminal_reward(
                    node=node,
                    terminal_nodes=terminal_nodes,
                )
            )
        except Exception:
            reward = 0.0

        execution = node.state.execution_result
        if isinstance(execution, dict):
            execution["hitl_fallback_eligible"] = True
            execution["hitl_fallback_full_budget"] = full_budget
            execution["hitl_fallback_validation_bypassed"] = (
                not is_valid_terminal_node(node)
            )
            execution["hitl_fallback_reason"] = fallback_reason

        reviewable.append(
            (node, reward, _hitl_review_tiebreak(node), attempt_index)
        )

    reviewable.sort(
        key=lambda item: (item[1], item[2], -item[3]),
        reverse=True,
    )

    chosen: list[tuple[MCTSNode, float]] = []
    chosen_ids: set[int] = set()
    seen_sql: set[str] = set()

    # Prefer genuinely different SQL formulations first.
    for node, reward, _tie, _attempt_index in reviewable:
        normalized = normalize_sql(node.state.current_sql() or "")
        if normalized in seen_sql:
            continue
        chosen.append((node, reward))
        chosen_ids.add(id(node))
        seen_sql.add(normalized)
        if len(chosen) >= REQUIRED_HITL_CANDIDATES:
            break

    # Guarantee three real attempt cards when at least three SQL attempts exist.
    if len(chosen) < REQUIRED_HITL_CANDIDATES:
        for node, reward, _tie, _attempt_index in reviewable:
            if id(node) in chosen_ids:
                continue
            chosen.append((node, reward))
            chosen_ids.add(id(node))
            if len(chosen) >= REQUIRED_HITL_CANDIDATES:
                break

    ranked: list[RankedCandidate] = []
    for rank, (node, reward) in enumerate(chosen, start=1):
        sql = node.state.current_sql() or ""
        normalized = normalize_sql(sql)
        ranked.append(
            RankedCandidate(
                rank=rank,
                sql=sql,
                reward=reward,
                terminal_node=node,
                occurrence_count=normalized_counts.get(normalized, 1),
            )
        )

    return ranked


def rank_distinct_candidates(
    terminal_nodes: list[MCTSNode],
) -> list[RankedCandidate]:
    """
    Rank the real valid distinct MCTS candidates.

    No synthetic CTE/subquery variants are created here.
    """

    return rank_valid_distinct_candidates(
        terminal_nodes
    )


def get_runtime_expansion_samples(
    question: str,
    configured_samples: int,
    number_of_rollouts: int,
) -> int:
    """
    Bound A5 fan-out using the *actual adaptive rollout budget*.

    The previous implementation used build_query_plan(question).complexity,
    while alpha_sql_service independently chose 6 vs 12 rollouts with the
    Qwen complexity classifier. The runtime log showed a 12-rollout complex
    question still firing three A5 samples, proving those two signals could
    disagree. The adaptive rollout budget is now authoritative for fan-out.

    We keep genuine MCTS and genuine Qwen A5 generation; we simply avoid
    issuing multiple sibling A5 requests in one expansion because later
    rollouts already provide independent search opportunities.
    """

    if configured_samples <= 0:
        return configured_samples

    runtime_limit = max(1, MCTS_RUNTIME_EXPANSION_SAMPLES)

    if number_of_rollouts in {6, 12}:
        return min(configured_samples, runtime_limit)

    plan = build_query_plan(question)
    if plan.complexity in {"medium", "complex", "compound"}:
        return min(configured_samples, runtime_limit)

    return configured_samples


def _high_quality_result_fingerprint(
    node: MCTSNode,
) -> tuple[str, float] | None:
    """
    Return the executed-answer fingerprint plus semantic quality.

    Reuse reward.py's execution-result normalization so controller
    convergence and reward consistency agree on what counts as the same
    answer.

    For ordinary unordered questions, equivalent result sets are allowed to
    arrive in different SQLite row orders. For explicitly ordered/ranked
    questions, row order remains part of the answer.
    """

    quality = _high_quality_confidence_node(node)
    if quality is None:
        return None

    execution = node.state.execution_result
    if not isinstance(execution, dict):
        return None

    fingerprint = normalize_execution_result(
        execution,
        preserve_row_order=(
            question_requires_order_sensitive_result(
                node.state.question
            )
        ),
    )

    if fingerprint is None:
        return None

    return fingerprint, quality


def is_validated_confidence_healthy(
    terminal_nodes: list[MCTSNode],
    *,
    completed_rollouts: int | None,
) -> bool:
    """Return True when validated evidence is already converging.

    Ordinary queries preserve completed-rollout coverage. For mixed-scope
    answers, invalid rollouts are non-evidence: health is measured over
    high-quality validated evidence so optional projection differences do not
    force unnecessary temperature escalation.
    """

    best_nodes, total_high_quality, mixed_scope_mode = (
        _best_confidence_group(terminal_nodes)
    )
    matching = len(best_nodes)

    if matching <= 0:
        return False

    if mixed_scope_mode:
        denominator = total_high_quality
    else:
        denominator = (
            completed_rollouts
            if completed_rollouts is not None
            else total_high_quality
        )

    if denominator <= 0:
        return False

    match_ratio = matching / denominator

    return (
        matching >= MCTS_HEALTHY_CONFIDENCE_MIN_MATCHING
        and match_ratio >= MCTS_HEALTHY_CONFIDENCE_MIN_MATCH_RATIO
    )


def should_stop_for_time_budget(
    terminal_nodes: list[MCTSNode],
    *,
    completed_rollouts: int,
    deadline_monotonic: float | None,
) -> tuple[bool, str]:
    """Soft time-budget stop.

    Stops only when all of these hold:
      * at least 6 rollouts completed;
      * 105 seconds or less remain before the backend deadline;
      * at least one high-quality validated candidate exists (valid and
        executable SQL, semantic validation passed, value grounding passed,
        semantic quality >= the configured threshold).
    """

    if deadline_monotonic is None:
        return False, "no-deadline"

    if completed_rollouts < MCTS_TIME_BUDGET_STOP_MIN_ROLLOUTS:
        return False, "minimum-rollouts-not-reached"

    remaining_seconds = deadline_monotonic - time.perf_counter()
    if remaining_seconds > MCTS_TIME_BUDGET_STOP_REMAINING_SECONDS:
        return False, f"time-remaining={remaining_seconds:.1f}s"

    high_quality_count = sum(
        1
        for node in terminal_nodes
        if _high_quality_confidence_node(node) is not None
    )
    if high_quality_count <= 0:
        return (
            False,
            f"no-high-quality-candidate | time-remaining={remaining_seconds:.1f}s",
        )

    return (
        True,
        f"time-remaining={remaining_seconds:.1f}s "
        f"<= {MCTS_TIME_BUDGET_STOP_REMAINING_SECONDS:.0f}s, "
        f"completed_rollouts={completed_rollouts}, "
        f"high_quality_candidates={high_quality_count}",
    )


def should_stop_complex_search_early(
    terminal_nodes: list[MCTSNode],
    *,
    completed_rollouts: int,
) -> tuple[bool, str]:
    """Stop only after strong grounded answer agreement.

    Historical behavior is preserved for ordinary queries: matching evidence
    must cover >=60% of completed rollouts. Mixed-scope UNION answers use a
    scope-aware evidence denominator instead. Invalid SQL attempts are not
    treated as contradictory database evidence, and harmless optional context
    columns no longer fragment otherwise identical answers.

    Safety gates remain unchanged:
      * minimum completed rollouts (now at least 6),
      * at least the configured matching count (normally 3),
      * configured agreement ratio (normally 60%),
      * >=2 distinct SQL formulations, OR >=4 same-SQL occurrences.
    """

    if not MCTS_COMPLEX_EARLY_STOP_ENABLED:
        return False, "disabled"

    effective_min_rollouts = max(
        MCTS_COMPLEX_EARLY_STOP_MIN_ROLLOUTS,
        MCTS_EARLY_STOP_MIN_ROLLOUTS,
    )
    if completed_rollouts < effective_min_rollouts:
        return False, "minimum-rollouts-not-reached"

    best_nodes, total_high_quality, mixed_scope_mode = (
        _best_confidence_group(terminal_nodes)
    )

    if not best_nodes:
        return False, "no-high-quality-valid-results"

    matching = len(best_nodes)

    if matching < MCTS_COMPLEX_EARLY_STOP_MIN_MATCHING:
        return False, "insufficient-result-agreement"

    denominator = (
        total_high_quality
        if mixed_scope_mode
        else max(completed_rollouts, 1)
    )
    match_ratio = matching / max(denominator, 1)

    if match_ratio < MCTS_COMPLEX_EARLY_STOP_MIN_MATCH_RATIO:
        return False, "agreement-ratio-too-low"

    distinct_sql = {
        normalize_sql(node.state.current_sql() or "")
        for node in best_nodes
        if (node.state.current_sql() or "").strip()
    }

    if len(distinct_sql) < 2 and matching < 4:
        return False, "needs-more-independent-evidence"

    denominator_label = (
        "high_quality"
        if mixed_scope_mode
        else "completed"
    )
    reason = (
        f"matching={matching}/{denominator} {denominator_label}, "
        f"distinct_sql={len(distinct_sql)}, "
        f"min_quality={MCTS_COMPLEX_EARLY_STOP_MIN_SEMANTIC_QUALITY:.2f}, "
        f"scope_aware={mixed_scope_mode}"
    )
    return True, reason


def get_rollout_generation_temperatures(
    *,
    rollout_number: int,
    requested_rollouts: int,
    expansion_temperature: float,
    simulation_temperature: float,
    current_temperature: float | None = None,
    terminal_nodes: list[MCTSNode] | None = None,
    completed_rollouts: int = 0,
) -> tuple[float, float]:
    """Return the fixed two-phase SQL-generation temperature.

    R1-R6 use 0.25. R7-R12 use 0.55. Confidence controls whether more
    rollouts are needed; it no longer changes the temperature inside a phase.
    """

    del requested_rollouts
    del expansion_temperature
    del simulation_temperature
    del current_temperature
    del terminal_nodes
    del completed_rollouts

    temperature = (
        MCTS_INITIAL_TEMPERATURE
        if rollout_number <= MCTS_CONVERGENCE_PHASE_ROLLOUTS
        else MCTS_MID_PHASE_MAX_TEMPERATURE
    )
    return temperature, temperature


def _parallel_node_key(node: MCTSNode) -> tuple[Any, ...]:
    """Stable child identity used when merging worker-tree deltas."""

    return (
        node.action.value if node.action is not None else "ROOT",
        create_state_fingerprint(node.state),
    )


def _find_matching_child(
    parent: MCTSNode,
    source_child: MCTSNode,
) -> MCTSNode | None:
    key = _parallel_node_key(source_child)
    for child in parent.children:
        if _parallel_node_key(child) == key:
            return child
    return None


def _find_baseline_child(
    baseline_parent: MCTSNode | None,
    source_child: MCTSNode,
) -> MCTSNode | None:
    if baseline_parent is None:
        return None
    key = _parallel_node_key(source_child)
    for child in baseline_parent.children:
        if _parallel_node_key(child) == key:
            return child
    return None


def _clone_worker_subtree(
    source: MCTSNode,
    parent: MCTSNode,
) -> MCTSNode:
    """Clone a worker-only subtree without copying its old parent graph."""

    cloned = MCTSNode(
        state=deepcopy(source.state),
        parent=parent,
        action=source.action,
    )
    cloned.visits = source.visits
    cloned.total_reward = source.total_reward
    for child in source.children:
        cloned.children.append(
            _clone_worker_subtree(child, cloned)
        )
    return cloned


def _merge_worker_tree_delta(
    global_node: MCTSNode,
    baseline_node: MCTSNode | None,
    worker_node: MCTSNode,
) -> None:
    """Merge only one worker's NEW visits/reward/children into global tree.

    Each worker begins from the same frozen baseline tree. Subtracting baseline
    Q/N statistics prevents previous-round evidence from being counted again.
    """

    baseline_visits = baseline_node.visits if baseline_node is not None else 0
    baseline_reward = (
        baseline_node.total_reward if baseline_node is not None else 0.0
    )
    visit_delta = max(0, worker_node.visits - baseline_visits)
    reward_delta = worker_node.total_reward - baseline_reward

    if visit_delta:
        global_node.visits += visit_delta
        global_node.total_reward += reward_delta

    for worker_child in worker_node.children:
        baseline_child = _find_baseline_child(
            baseline_node,
            worker_child,
        )
        global_child = _find_matching_child(
            global_node,
            worker_child,
        )

        if global_child is None:
            if baseline_child is not None:
                # This should be rare: the global tree is expected to contain
                # every baseline child. Re-create it defensively, then merge.
                global_child = _clone_worker_subtree(
                    baseline_child,
                    global_node,
                )
                global_node.children.append(global_child)
                _merge_worker_tree_delta(
                    global_child,
                    baseline_child,
                    worker_child,
                )
            else:
                global_node.children.append(
                    _clone_worker_subtree(
                        worker_child,
                        global_node,
                    )
                )
            continue

        _merge_worker_tree_delta(
            global_child,
            baseline_child,
            worker_child,
        )


@dataclass(frozen=True)
class _RolloutAssignment:
    """The branch one parallel worker explores in a round.

    ``path`` is the child-index path from the round snapshot's root to the
    node to expand; ``action`` is the single action to expand there (None when
    the path ends at an already-terminal node).
    """

    path: tuple[int, ...]
    action: ActionType | None


def _virtual_uct_child_index(
    node: MCTSNode,
    virtual_visits: dict[int, int],
    random_generator: random.Random,
) -> int:
    """UCT child choice where planned-but-unfinished visits count as losses."""

    parent_visits = node.visits + virtual_visits.get(id(node), 0)
    scores: list[float] = []
    for child in node.children:
        visits = child.visits + virtual_visits.get(id(child), 0)
        if visits == 0 or parent_visits == 0:
            scores.append(float("inf"))
            continue
        # A virtual visit adds to the count but not to the reward, so a branch
        # another worker is already exploring looks worse to the next worker.
        scores.append(
            child.total_reward / visits
            + DEFAULT_EXPLORATION_CONSTANT
            * math.sqrt(math.log(parent_visits) / visits)
        )
    best = max(scores)
    return random_generator.choice(
        [index for index, score in enumerate(scores) if score == best]
    )


def plan_parallel_round(
    root: MCTSNode,
    *,
    worker_count: int,
    samples_per_action: int,
    random_generator: random.Random,
) -> list[_RolloutAssignment]:
    """Give each worker in a round its own branch (tree-parallel virtual loss).

    Workers are planned one after another on the frozen round tree:
    - at a node that still needs expansion, each worker reserves a different
      action (A5 first, so one worker always takes the direct SQL path);
    - when descending, UCT counts other workers' planned visits as losses, so
      the next worker is pushed towards a different branch.
    Only when no different branch exists do two workers share one.
    """

    virtual_visits: dict[int, int] = {}
    reserved_actions: dict[int, set[ActionType]] = {}
    assignments: list[_RolloutAssignment] = []

    for _ in range(worker_count):
        node = root
        visited = [root]
        path: list[int] = []
        action: ActionType | None = None

        while not node.is_terminal:
            needing = node.get_actions_needing_samples(samples_per_action)
            taken = reserved_actions.setdefault(id(node), set())
            free = [item for item in needing if item not in taken]
            if free:
                action = (
                    ActionType.SQL_GENERATION
                    if ActionType.SQL_GENERATION in free
                    else random_generator.choice(free)
                )
                taken.add(action)
                break
            if node.children:
                index = _virtual_uct_child_index(
                    node,
                    virtual_visits,
                    random_generator,
                )
                path.append(index)
                node = node.children[index]
                visited.append(node)
                continue
            # Every open action here is already taken and there is nothing to
            # descend into: share an action rather than stall the worker.
            action = random_generator.choice(needing) if needing else None
            break

        for item in visited:
            virtual_visits[id(item)] = virtual_visits.get(id(item), 0) + 1
        assignments.append(_RolloutAssignment(tuple(path), action))

    return assignments


def _describe_assignment(
    root: MCTSNode,
    assignment: _RolloutAssignment,
) -> str:
    node = root
    labels = ["ROOT"]
    for index in assignment.path:
        node = node.children[index]
        labels.append(node.action.value if node.action else "?")
    labels.append(
        f"expand {assignment.action.value}" if assignment.action else "terminal"
    )
    return " -> ".join(labels)


@dataclass
class _ParallelRolloutWorkerResult:
    rollout_number: int
    worker_root: MCTSNode
    terminal_node: MCTSNode
    provisional_reward: float
    elapsed_seconds: float


def _rollout_failure_reason(node: MCTSNode) -> str:
    state = node.state
    if not state.current_sql():
        return state.execution_error or "No SQL was produced."

    if state.execution_error:
        return state.execution_error

    execution = state.execution_result
    if isinstance(execution, dict):
        problems = [
            *(execution.get("semantic_errors") or []),
            *(execution.get("value_grounding_errors") or []),
        ]
        if problems:
            return "; ".join(str(problem) for problem in problems)
        if execution.get("message"):
            return str(execution["message"])

    return "Failed execution or validation."


def build_previous_rollouts_prompt(
    rollout_results: list[RolloutResult],
) -> str | None:
    """
    Summarise completed rollouts for the next round's A5 prompt.

    Equivalent SQL is listed once with every rollout that produced it. Only the
    most recent distinct SQL entries are kept so the prompt stays small.
    """

    entries: dict[str, dict[str, Any]] = {}

    for result in rollout_results:
        node = result.terminal_node
        sql = (node.state.current_sql() or "").strip()
        key = normalize_sql(sql) if sql else f"no-sql-{result.rollout_number}"

        entry = entries.pop(key, None) or {
            "rollouts": [],
            "sql": " ".join(sql.split()),
        }
        entry["rollouts"].append(result.rollout_number)

        if is_valid_terminal_node(node):
            execution = node.state.execution_result
            row_count = (
                execution.get("row_count")
                if isinstance(execution, dict)
                else None
            )
            entry["status"] = (
                f"VALID | rows={row_count}"
                if row_count is not None
                else "VALID"
            )
        else:
            reason = " ".join(_rollout_failure_reason(node).split())
            entry["status"] = f"FAILED | {reason[:240]}"

        # Re-insert so the dict keeps entries ordered by latest occurrence.
        entries[key] = entry

    if not entries:
        return None

    lines = ["PREVIOUS ROLLOUT RESULTS (earlier MCTS rounds, for reference):"]
    for entry in list(entries.values())[-PREVIOUS_ROLLOUTS_PROMPT_MAX_ENTRIES:]:
        labels = ", ".join(f"R{number}" for number in entry["rollouts"])
        lines.append(f"- {labels} | {entry['status']}")
        sql = entry["sql"]
        if sql:
            if len(sql) > PREVIOUS_ROLLOUTS_PROMPT_MAX_SQL_CHARS:
                sql = sql[:PREVIOUS_ROLLOUTS_PROMPT_MAX_SQL_CHARS] + " ..."
            lines.append(f"  {sql}")

    lines.extend(
        [
            "HOW TO USE THEM:",
            "- Do not repeat a FAILED SQL; fix the problem named in its error.",
            "- Reuse a VALID SQL only if it is genuinely the correct answer to "
            "the ORIGINAL USER QUESTION. Do not copy it just because it passed.",
        ]
    )
    return "\n".join(lines)


def _run_parallel_rollout_worker(
    *,
    rollout_number: int,
    round_root_snapshot: MCTSNode,
    prior_terminal_nodes: list[MCTSNode],
    action_executor: ActionExecutor,
    expansion_samples: int,
    temperature: float,
    max_simulation_steps: int,
    worker_seed: int,
    deadline_monotonic: float | None,
    assignment: _RolloutAssignment | None = None,
    previous_rollouts_prompt: str | None = None,
) -> _ParallelRolloutWorkerResult:
    """Run one rollout on a private snapshot for safe tree parallelism.

    The LLM client's request deadline is thread-local, so the request-thread
    deadline must be explicitly installed inside each worker. Without this, a
    slow parallel LLM call could outlive the Alpha-SQL backend budget.
    """

    started_at = time.perf_counter()
    worker_root = deepcopy(round_root_snapshot)
    worker_terminal_nodes = list(prior_terminal_nodes)
    worker_rng = random.Random(worker_seed)
    round_number = ((rollout_number - 1) // MCTS_PARALLEL_ROUND_SIZE) + 1

    set_action_trace_context(
        label=f"R{rollout_number}",
        phase="MCTS",
        round_number=round_number,
    )

    if deadline_monotonic is not None:
        set_search_deadline(deadline_monotonic)
    set_previous_rollouts_prompt(previous_rollouts_prompt)

    try:
        terminal_node, provisional_reward = run_single_rollout(
            root=worker_root,
            terminal_nodes=worker_terminal_nodes,
            action_executor=action_executor,
            expansion_samples=expansion_samples,
            expansion_temperature=temperature,
            simulation_temperature=temperature,
            max_simulation_steps=max_simulation_steps,
            random_generator=worker_rng,
            forced_path=assignment.path if assignment else None,
            forced_action=assignment.action if assignment else None,
        )
        trace_rollout_summary(
            label=f"R{rollout_number}",
            phase="MCTS",
            path=[action.value for action in terminal_node.get_path_actions()],
            sql=terminal_node.state.current_sql(),
            execution_result=terminal_node.state.execution_result,
            execution_error=terminal_node.state.execution_error,
            reward=provisional_reward,
            terminal_node=terminal_node,
        )
    finally:
        if deadline_monotonic is not None:
            clear_search_deadline()
        clear_action_trace_context()
        clear_previous_rollouts_prompt()

    return _ParallelRolloutWorkerResult(
        rollout_number=rollout_number,
        worker_root=worker_root,
        terminal_node=terminal_node,
        provisional_reward=provisional_reward,
        elapsed_seconds=(time.perf_counter() - started_at),
    )


def _run_mcts_search_impl(
    initial_state: ReasoningState,
    action_executor: ActionExecutor = execute_action,
    number_of_rollouts: int = DEFAULT_NUMBER_OF_ROLLOUTS,
    expansion_samples: int = DEFAULT_EXPANSION_SAMPLES,
    expansion_temperature: float = DEFAULT_EXPANSION_TEMPERATURE,
    simulation_temperature: float = DEFAULT_SIMULATION_TEMPERATURE,
    max_simulation_steps: int = DEFAULT_MAX_SIMULATION_STEPS,
    random_seed: Optional[int] = None,
    deadline_monotonic: float | None = None,
) -> MCTSResult:
    """Run round-synchronous tree-parallel Alpha-SQL MCTS.

    Policy:
    - Global normal budget: at most 12 rollouts.
    - Three workers execute one rollout each in parallel from a frozen tree
      snapshot; their tree deltas are merged at the end of the round.
    - R1-R6 use temperature 0.25.
    - R7-R12 use temperature 0.55.
    - Grounded high-quality confidence may stop search from rollout 6 onward.
      Because workers are synchronized in batches of three, checks occur after
      completed counts 6, 9 and 12 for a 12-rollout budget.
    - Recovery begins only after all 12 normal rollouts; attempts 1/2/3 run
      together as one synchronized parallel batch at temperature 0.55.
    - Before the full 15-attempt budget, HITL ranking returns only validated
      candidates as before. After all 12 normal + 3 recovery attempts finish,
      V19 fail-opens only the HITL display gate and surfaces the top 3 real SQL
      attempts by existing final reward, even if validators rejected them.
    - Time-budget early stop: after >=6 rollouts, if <=105s of the backend
      budget remain and at least one high-quality validated candidate exists,
      the search stops (recovery skipped) and ranks normally.
    - Hard time limit: once the backend deadline passes, the search stops and
      the top 3 real SQL attempts by final reward go to HITL (same fail-open
      display as the full-budget fallback). Only if no SQL was generated at
      all does the timeout error reach the user.
    """

    if number_of_rollouts <= 0:
        raise ValueError("number_of_rollouts must be greater than zero.")
    if expansion_samples <= 0:
        raise ValueError("expansion_samples must be greater than zero.")
    if max_simulation_steps <= 0:
        raise ValueError("max_simulation_steps must be greater than zero.")

    normal_rollout_budget = min(number_of_rollouts, MCTS_MAX_ROLLOUTS)

    _raise_if_search_deadline_exceeded(
        deadline_monotonic,
        stage="MCTS setup",
    )

    effective_expansion_samples = get_runtime_expansion_samples(
        question=initial_state.question,
        configured_samples=expansion_samples,
        number_of_rollouts=normal_rollout_budget,
    )
    if effective_expansion_samples != expansion_samples:
        print(
            "[AlphaSQL performance] A5 expansion fan-out: "
            f"samples reduced from {expansion_samples} to "
            f"{effective_expansion_samples}."
        )

    begin_query_trace(
        initial_state.question,
        initial_state.retrieval_snapshot,
    )
    clear_reward_cache()

    print(
        "[AlphaSQL performance] rollout policy | "
        f"max_mcts_budget={normal_rollout_budget} | "
        f"parallel_workers={MCTS_PARALLEL_WORKERS} | "
        f"round_size={MCTS_PARALLEL_ROUND_SIZE} | "
        "recovery_after_full_budget=True | max_recovery_attempts=3 | "
        f"recovery_parallel_workers={MCTS_RECOVERY_PARALLEL_WORKERS}"
    )

    print(
        "[AlphaSQL performance] fixed A1-A5 temperature | "
        "R1-R6=0.25 | R7-R12=0.55 | recovery=0.55 | "
        "A1-A4 sampled per node by the LLM (no shared plan)"
    )
    if not WRENCH_SAMPLING_PARAMS_ENABLED:
        print(
            "[AlphaSQL temperature WARNING] WRENCH_CHAT_SEND_OPTIONAL_PARAMS "
            "is disabled. The controller is requesting 0.25/0.55, but the "
            "remote Wrench chat endpoint will not receive temperature/max_tokens "
            "until optional sampling parameters are enabled and supported."
        )
    print(
        "[AlphaSQL performance] round-tree parallel MCTS | "
        "[R1 R2 R3] -> [R4 R5 R6] -> [R7 R8 R9] -> [R10 R11 R12]"
    )

    root = MCTSNode(state=initial_state)
    terminal_nodes: list[MCTSNode] = []
    rollout_results: list[RolloutResult] = []

    search_started_at = time.perf_counter()
    search_confident = False
    confidence_stop_reason = ""
    adaptive_temperature = MCTS_INITIAL_TEMPERATURE

    # Soft stop: little time left but a high-quality candidate already exists.
    time_budget_stopped = False
    # Hard stop: the backend deadline passed. Whatever rollouts finished are
    # ranked and the top 3 by reward go to HITL instead of a timeout error.
    hard_deadline_reached = False
    hard_deadline_stage = ""

    if random_seed is None:
        seed_base = random.SystemRandom().randint(1, 2_000_000_000)
    else:
        seed_base = int(random_seed)

    next_rollout_number = 1
    round_number = 0

    while next_rollout_number <= normal_rollout_budget:
        round_number += 1
        round_rollout_numbers = list(
            range(
                next_rollout_number,
                min(
                    next_rollout_number + MCTS_PARALLEL_ROUND_SIZE,
                    normal_rollout_budget + 1,
                ),
            )
        )
        next_rollout_number = round_rollout_numbers[-1] + 1

        if _search_deadline_passed(deadline_monotonic):
            hard_deadline_reached = True
            hard_deadline_stage = f"before parallel round {round_number}"
            break

        # Frozen round baseline: all same-round workers see exactly the evidence
        # from PREVIOUS rounds, never each other's partially completed mutations.
        round_root_snapshot = deepcopy(root)
        prior_terminal_nodes = list(terminal_nodes)
        # Earlier rounds' SQL/outcomes also reach the LLM, not only UCT.
        previous_rollouts_prompt = build_previous_rollouts_prompt(
            rollout_results
        )
        round_started_at = time.perf_counter()

        temperatures = {
            rollout_number: get_rollout_generation_temperatures(
                rollout_number=rollout_number,
                requested_rollouts=normal_rollout_budget,
                expansion_temperature=expansion_temperature,
                simulation_temperature=simulation_temperature,
            )[0]
            for rollout_number in round_rollout_numbers
        }

        print(
            "[AlphaSQL parallel] "
            f"round={round_number} | rollouts={round_rollout_numbers} | "
            "starting_from_shared_previous_round_tree=true"
        )

        # Virtual loss: plan a different branch for each worker before they
        # start, so parallel rollouts explore A, B, C instead of A, A, A.
        assignments = dict(
            zip(
                round_rollout_numbers,
                plan_parallel_round(
                    round_root_snapshot,
                    worker_count=len(round_rollout_numbers),
                    samples_per_action=effective_expansion_samples,
                    random_generator=random.Random(seed_base + round_number),
                ),
            )
        )
        print(
            "[AlphaSQL parallel] "
            f"round={round_number} | branch assignments: "
            + " | ".join(
                f"R{number}: "
                + _describe_assignment(round_root_snapshot, assignment)
                for number, assignment in assignments.items()
            )
        )

        worker_results: list[_ParallelRolloutWorkerResult] = []
        with ThreadPoolExecutor(
            max_workers=min(MCTS_PARALLEL_WORKERS, len(round_rollout_numbers)),
            thread_name_prefix="alphasql-mcts",
        ) as executor:
            futures = [
                executor.submit(
                    _run_parallel_rollout_worker,
                    rollout_number=rollout_number,
                    round_root_snapshot=round_root_snapshot,
                    prior_terminal_nodes=prior_terminal_nodes,
                    action_executor=action_executor,
                    expansion_samples=effective_expansion_samples,
                    temperature=temperatures[rollout_number],
                    max_simulation_steps=max_simulation_steps,
                    worker_seed=(seed_base + rollout_number * 1009),
                    deadline_monotonic=deadline_monotonic,
                    assignment=assignments[rollout_number],
                    previous_rollouts_prompt=previous_rollouts_prompt,
                )
                for rollout_number in round_rollout_numbers
            ]

            # Preserve deterministic rollout-number ordering in logs/result list
            # while still letting the actual LLM/database work run concurrently.
            # A worker cut off by the hard deadline is dropped; rollouts that
            # finished in the same round are still kept for HITL.
            for future in futures:
                try:
                    worker_results.append(future.result())
                except (MCTSSearchDeadlineExceeded, LLMDeadlineExceeded):
                    hard_deadline_reached = True
                    hard_deadline_stage = f"during parallel round {round_number}"

        worker_results.sort(key=lambda item: item.rollout_number)

        # Merge every worker's NEW tree evidence sequentially. The baseline is
        # subtracted so visits/rewards from earlier rounds are not double-counted.
        for worker_result in worker_results:
            _merge_worker_tree_delta(
                root,
                round_root_snapshot,
                worker_result.worker_root,
            )
            terminal_nodes.append(worker_result.terminal_node)
            rollout_results.append(
                RolloutResult(
                    rollout_number=worker_result.rollout_number,
                    terminal_node=worker_result.terminal_node,
                    provisional_reward=worker_result.provisional_reward,
                )
            )
            adaptive_temperature = temperatures[worker_result.rollout_number]

            print(
                "[AlphaSQL performance] "
                f"rollout={worker_result.rollout_number}/{normal_rollout_budget} | "
                f"worker_elapsed={worker_result.elapsed_seconds:.2f}s | "
                f"A5_temperature={adaptive_temperature:.2f} | "
                f"valid={is_valid_terminal_node(worker_result.terminal_node)} | "
                f"provisional_reward={worker_result.provisional_reward:.3f}"
            )

        completed_rollouts = len(rollout_results)
        round_elapsed = time.perf_counter() - round_started_at
        print(
            "[AlphaSQL parallel] "
            f"round={round_number} complete | "
            f"completed_rollouts={completed_rollouts}/{normal_rollout_budget} | "
            f"wall_clock={round_elapsed:.2f}s"
        )

        if hard_deadline_reached or _search_deadline_passed(deadline_monotonic):
            hard_deadline_reached = True
            hard_deadline_stage = (
                hard_deadline_stage
                or f"after parallel round {round_number}"
            )
            break

        stop_early, stop_reason = should_stop_complex_search_early(
            terminal_nodes,
            completed_rollouts=completed_rollouts,
        )

        if stop_early:
            search_confident = True
            confidence_stop_reason = stop_reason
            print(
                "[AlphaSQL performance] confidence early-stop after "
                f"{completed_rollouts}/{normal_rollout_budget} rollouts | "
                f"round={round_number} | {stop_reason}"
            )
            break

        time_stop, time_stop_reason = should_stop_for_time_budget(
            terminal_nodes,
            completed_rollouts=completed_rollouts,
            deadline_monotonic=deadline_monotonic,
        )

        if time_stop:
            time_budget_stopped = True
            confidence_stop_reason = (
                "time-budget early-stop | " + time_stop_reason
            )
            print(
                "[AlphaSQL performance] time-budget early-stop after "
                f"{completed_rollouts}/{normal_rollout_budget} rollouts | "
                f"round={round_number} | {time_stop_reason} | "
                "recovery skipped"
            )
            break

        if completed_rollouts >= MCTS_EARLY_STOP_MIN_ROLLOUTS:
            print(
                "[AlphaSQL confidence] "
                f"rollouts={completed_rollouts}/{normal_rollout_budget} | "
                f"stop=False | reason={stop_reason}"
            )

    completed_rollouts = len(rollout_results)

    recovery_attempts = 0
    if (
        not search_confident
        and not time_budget_stopped
        and not hard_deadline_reached
        and normal_rollout_budget == MCTS_MAX_ROLLOUTS
        and completed_rollouts == MCTS_MAX_ROLLOUTS
    ):
        confidence_stop_reason = "normal MCTS budget reached without convergence"

        if _search_deadline_passed(deadline_monotonic):
            hard_deadline_reached = True
            hard_deadline_stage = "before recovery mode"
        elif deadline_monotonic is None:
            print(
                "[AlphaSQL performance] recovery skipped because no backend "
                "deadline was supplied to this direct controller call."
            )
        else:
            print(
                "[AlphaSQL performance] normal MCTS budget exhausted | "
                f"rollouts={completed_rollouts} | "
                f"entering recovery mode; max_recovery_attempts="
                f"{MCTS_MAX_RECOVERY_ATTEMPTS}; recovery_temperature=0.55; "
                f"parallel_workers={MCTS_RECOVERY_PARALLEL_WORKERS}"
            )

            try:
                (
                    search_confident,
                    adaptive_temperature,
                    recovery_attempts,
                ) = run_recovery_until_confident(
                    initial_state=initial_state,
                    root=root,
                    terminal_nodes=terminal_nodes,
                    action_executor=action_executor,
                    deadline_monotonic=deadline_monotonic,
                    starting_temperature=MCTS_RECOVERY_MAX_TEMPERATURE,
                )
            except (MCTSSearchDeadlineExceeded, LLMDeadlineExceeded):
                hard_deadline_reached = True
                hard_deadline_stage = "during recovery"

            if search_confident:
                confidence_stop_reason = "grounded recovery convergence"
            elif recovery_attempts >= MCTS_MAX_RECOVERY_ATTEMPTS:
                confidence_stop_reason = (
                    f"recovery attempt budget exhausted at "
                    f"{MCTS_MAX_RECOVERY_ATTEMPTS} without convergence"
                )

    full_fifteen_attempt_budget_finished = bool(
        completed_rollouts >= MCTS_MAX_ROLLOUTS
        and recovery_attempts >= MCTS_MAX_RECOVERY_ATTEMPTS
    )

    # Once the requested 12+3 attempt budget has actually completed, ranking
    # must still run even if the wall-clock deadline is reached at that exact
    # boundary. The expensive LLM/database work is already finished; this
    # in-memory ranking step is the user's guaranteed HITL handoff.
    if (
        not full_fifteen_attempt_budget_finished
        and not hard_deadline_reached
        and _search_deadline_passed(deadline_monotonic)
    ):
        hard_deadline_reached = True
        hard_deadline_stage = "candidate ranking"

    ranking_started_at = time.perf_counter()

    if hard_deadline_reached and not full_fifteen_attempt_budget_finished:
        # Hard backend deadline: no more search is possible. Surface the top 3
        # real SQL attempts by final reward for HITL instead of an error.
        ranked_candidates = rank_full_budget_hitl_candidates(
            terminal_nodes,
            full_budget=False,
            fallback_reason=(
                "Backend time limit reached; surfaced for human review "
                "even if semantic/value-grounding validation rejected it."
            ),
        )
        confidence_stop_reason = (
            f"hard time limit reached {hard_deadline_stage}"
        )
        print(
            "[AlphaSQL HITL fallback] hard time limit reached "
            f"{hard_deadline_stage} | "
            f"rollouts_completed={len(rollout_results)} | "
            f"review_candidates={len(ranked_candidates)}"
        )

        if not ranked_candidates:
            # Nothing usable was generated before the deadline, so there is
            # nothing to review; keep the existing timeout error path.
            raise MCTSSearchDeadlineExceeded(
                "Alpha-SQL backend time limit reached "
                f"{hard_deadline_stage} before any SQL candidate was generated."
            )
    elif full_fifteen_attempt_budget_finished:
        ranked_candidates = rank_full_budget_hitl_candidates(terminal_nodes)
        print(
            "[AlphaSQL HITL fallback] full 15-attempt budget finished | "
            f"review_candidates={len(ranked_candidates)} | "
            "semantic/value-grounding validity no longer blocks HITL display"
        )
    else:
        ranked_candidates = rank_distinct_candidates(terminal_nodes)
        ranked_candidates = fill_with_independent_valid_rollouts(
            terminal_nodes=terminal_nodes,
            candidates=ranked_candidates,
        )

    total_elapsed = time.perf_counter() - search_started_at
    ranking_elapsed = time.perf_counter() - ranking_started_at

    print(
        "[AlphaSQL performance] "
        f"search_total={total_elapsed:.2f}s | "
        f"rollouts_completed={completed_rollouts} | "
        f"parallel_rounds={round_number} | "
        f"recovery_attempts={recovery_attempts} | "
        f"confident={search_confident} | "
        f"confidence_reason={confidence_stop_reason or 'none'} | "
        f"final_A5_temperature={adaptive_temperature:.2f} | "
        f"ranking={ranking_elapsed:.2f}s | "
        f"hitl_candidates={len(ranked_candidates)} | "
        f"full_budget_fallback={full_fifteen_attempt_budget_finished} | "
        f"time_budget_stop={time_budget_stopped} | "
        f"hard_time_limit={hard_deadline_reached}"
    )

    return MCTSResult(
        root=root,
        rollout_results=rollout_results,
        terminal_nodes=terminal_nodes,
        ranked_candidates=ranked_candidates,
        stopped_at_time_limit=hard_deadline_reached,
    )


@wraps(_run_mcts_search_impl)
def run_mcts_search(initial_state, *args, **kwargs):
    """Run the search with the request's value evidence and contract in place.

    Value retrieval runs once, before any worker starts. The API service
    prepares it; a direct call with the real action executor prepares it here.
    Calls with a stub executor (unit tests) do not need it.
    """

    from app.alpha_sql.retrieval_snapshot import prepare_value_retrieval
    from app.alpha_sql.question_intent import _active_contract
    from app.alpha_sql.action_executor import get_state_semantic_contract

    action_executor = kwargs.get("action_executor", args[0] if args else execute_action)
    if (
        initial_state.retrieval_snapshot is None
        and action_executor is execute_action
    ):
        prepare_value_retrieval(initial_state)

    token = _active_contract.set(get_state_semantic_contract(initial_state))
    try:
        return _run_mcts_search_impl(initial_state, *args, **kwargs)
    finally:
        _active_contract.reset(token)

