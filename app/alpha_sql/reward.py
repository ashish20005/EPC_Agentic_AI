from __future__ import annotations

import json
import re
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

from app.alpha_sql.action_executor import execute_action
from app.alpha_sql.actions import ActionType
from app.alpha_sql.node import MCTSNode
from app.alpha_sql.question_intent import build_question_intent
from app.alpha_sql.semantic_validator import validate_sql_semantics
from app.alpha_sql.state import ReasoningState


# ============================================================
# Alpha-SQL paper reward settings
# ============================================================
#
# Original paper:
#   N_reward = 5
#   T_reward = 1.0
#
# The paper states that, at the terminal node, the action
# (A5 or A6) that produced the final SQL is identified and
# that SQL-producing action is sampled N_reward times using
# T_reward. The sampled SQL execution results are compared
# with the terminal SQL execution result.
# ============================================================

DEFAULT_REWARD_SAMPLES = 5
DEFAULT_REWARD_TEMPERATURE = 1.0

# Keep paper-style offline sampling single-flight on a local GPU.
# Production ranking does not call paper sampling at all.
DEFAULT_REWARD_MAX_WORKERS = 1

# The paper filters invalid sampled SQL queries. With a small
# local model, an occasional malformed sample is possible.
# We allow a limited number of extra attempts to obtain the
# requested five valid samples.
DEFAULT_MAX_REWARD_SAMPLE_ATTEMPTS = DEFAULT_REWARD_SAMPLES

# Production reward weights. Semantic correctness remains the gate and
# dominant signal. Execution-result agreement is the main consensus signal.
# A small exact-SQL support term is used only as a tie-breaker among
# semantically valid candidates that reach the same answer through different
# SQL forms. This prevents every equivalent candidate from receiving the same
# final score while keeping duplicate frequency too weak to dominate quality.
RUNTIME_SEMANTIC_BASE_WEIGHT = 0.75
RUNTIME_CONSISTENCY_WEIGHT = 0.20
RUNTIME_SQL_SUPPORT_WEIGHT = 0.05

# Provisional consistency when a rollout has no earlier result to compare
# against (e.g. R1-R3 in the first parallel round). A rollout never counts as
# agreeing with itself, so "no evidence" is neutral rather than full agreement.
PROVISIONAL_NO_PEER_CONSISTENCY = 0.5


ActionExecutor = Callable[
    [ReasoningState, ActionType, float],
    ReasoningState,
]


# Reward cache.
#
# The cache key is based on effective SQL/reasoning context rather
# than only node_id. This means repeated equivalent terminal nodes
# reached by MCTS can reuse one N_reward=5 calculation.
_REWARD_CACHE: dict[str, float] = {}
_REWARD_SAMPLE_DETAILS: dict[
    str,
    list[dict[str, Any]],
] = {}


# ============================================================
# Generic normalization helpers
# ============================================================


def normalize_value(
    value: Any,
) -> Any:
    """
    Convert a value into a stable JSON-safe representation.
    """

    if isinstance(value, dict):
        return {
            str(key): normalize_value(item)
            for key, item in value.items()
        }

    if isinstance(value, list):
        return [
            normalize_value(item)
            for item in value
        ]

    if isinstance(value, tuple):
        return [
            normalize_value(item)
            for item in value
        ]

    if isinstance(value, set):
        normalized_items = [
            normalize_value(item)
            for item in value
        ]

        return sorted(
            normalized_items,
            key=lambda item: json.dumps(
                item,
                sort_keys=True,
                ensure_ascii=False,
                default=str,
            ),
        )

    if isinstance(value, float):
        return round(value, 8)

    return value


def execution_result_is_valid(
    execution_result: Any,
) -> bool:
    """
    Return True when an execution result can participate in
    Alpha-SQL execution-consistency scoring.

    Real project execution results are dictionaries.

    list/tuple support is retained for the project's older
    fake-controller unit tests.
    """

    if execution_result is None:
        return False

    if isinstance(execution_result, dict):
        if (
            execution_result.get("success")
            is not True
        ):
            return False

        if (
            execution_result.get(
                "semantic_success",
                True,
            )
            is not True
        ):
            return False

        if execution_result.get(
            "semantic_errors",
            [],
        ):
            return False

        grounding_success = execution_result.get(
            "value_grounding_success",
            True,
        )
        grounding_status = execution_result.get(
            "value_grounding_status"
        )

        # None means grounding was not required only when the producer says so
        # explicitly. A missing legacy field still defaults to True; explicit
        # failures and unknown None states remain invalid.
        grounding_is_valid = (
            grounding_success is True
            or (
                grounding_success is None
                and grounding_status == "not_required"
            )
        )
        if not grounding_is_valid:
            return False

        if execution_result.get(
            "value_grounding_errors",
            [],
        ):
            return False

        return True

    return isinstance(
        execution_result,
        (
            list,
            tuple,
            set,
            str,
            int,
            float,
            bool,
        ),
    )


def result_rows_as_values(
    execution_result: dict[str, Any],
) -> list[Any]:
    """
    Extract the actual database answer while ignoring SQL text, status
    messages and validation metadata.

    Two semantically equivalent SQL candidates may project the same answer
    columns in a different SELECT order, for example:

        SELECT project_name, percentage_spent ...
        SELECT percentage_spent, project_name ...

    Column order is not part of the user's answer semantics, so when reliable
    column metadata is available we canonicalize the projection order before
    fingerprinting.  Row order is kept unchanged here; normalize_execution_result()
    decides separately whether row order matters for the user's question.

    Column labels themselves are still not included in the final fingerprint,
    which preserves the existing behaviour that equivalent aliases do not
    automatically make two result sets disagree.
    """

    rows = execution_result.get(
        "rows",
        [],
    )

    columns = execution_result.get(
        "columns",
        [],
    )

    # Canonicalize projection order only when the column metadata is usable.
    # Duplicate labels are ambiguous (for example SELECT a.id, b.id), so keep
    # the original order in that rare case rather than guessing.
    canonical_indices: list[int] | None = None
    canonical_columns: list[Any] | None = None

    if isinstance(columns, (list, tuple)) and columns:
        normalized_column_names = [
            str(column).strip().lower()
            for column in columns
        ]

        if len(set(normalized_column_names)) == len(normalized_column_names):
            canonical_indices = sorted(
                range(len(columns)),
                key=lambda index: (
                    normalized_column_names[index],
                    index,
                ),
            )
            canonical_columns = [
                columns[index]
                for index in canonical_indices
            ]

    normalized_rows: list[Any] = []

    for row in rows:
        if isinstance(row, dict):
            if canonical_columns is not None:
                normalized_rows.append(
                    [
                        normalize_value(
                            row.get(column)
                        )
                        for column in canonical_columns
                    ]
                )
            elif columns:
                normalized_rows.append(
                    [
                        normalize_value(
                            row.get(column)
                        )
                        for column in columns
                    ]
                )
            else:
                normalized_rows.append(
                    [
                        normalize_value(value)
                        for value
                        in row.values()
                    ]
                )

        elif isinstance(
            row,
            (list, tuple),
        ):
            if (
                canonical_indices is not None
                and len(row) == len(columns)
            ):
                normalized_rows.append(
                    [
                        normalize_value(
                            row[index]
                        )
                        for index in canonical_indices
                    ]
                )
            else:
                normalized_rows.append(
                    [
                        normalize_value(value)
                        for value in row
                    ]
                )

        else:
            normalized_rows.append(
                normalize_value(row)
            )

    return normalized_rows


def extract_execution_answer(
    execution_result: Any,
) -> Any:
    """
    Extract the comparable database answer.
    """

    if not execution_result_is_valid(
        execution_result
    ):
        return None

    if isinstance(
        execution_result,
        dict,
    ):
        return result_rows_as_values(
            execution_result
        )

    return normalize_value(
        execution_result
    )


def question_requires_order_sensitive_result(
    question: str,
) -> bool:
    """
    Return True when row order is part of the user's requested answer.

    For ordinary listing/filtering questions, SQL row order is not semantic
    unless the user explicitly asks for ranking/sorting. Treating unordered
    answers as ordered caused equivalent SQL candidates to look inconsistent.
    """

    intent = build_question_intent(question)
    if intent.order_by is not None:
        return True

    normalized_question = " ".join(question.lower().split())
    return bool(
        re.search(
            r"\b(order(?:ed)?|sort(?:ed)?|ascending|descending|"
            r"alphabetical(?:ly)?|highest|lowest|largest|smallest|"
            r"most|least|top\s+\d+|bottom\s+\d+)\b",
            normalized_question,
        )
    )


def normalize_execution_result(
    execution_result: Any,
    *,
    preserve_row_order: bool = True,
) -> str | None:
    """
    Return a stable execution-result fingerprint.

    Row order is preserved only when it is semantically required. For ordinary
    unordered questions, the outer row collection is sorted deterministically
    before fingerprinting so equivalent result sets can agree even if SQLite
    happens to return them in a different physical order.
    """

    answer = extract_execution_answer(
        execution_result
    )

    if answer is None:
        return None

    if (
        not preserve_row_order
        and isinstance(answer, list)
    ):
        answer = sorted(
            answer,
            key=lambda row: json.dumps(
                normalize_value(row),
                sort_keys=True,
                ensure_ascii=False,
                default=str,
            ),
        )

    return json.dumps(
        answer,
        sort_keys=True,
        ensure_ascii=False,
        default=str,
    )


def get_result_fingerprint(
    node: MCTSNode,
) -> str | None:
    """
    Return the terminal node's execution-answer fingerprint.
    """

    state = node.state

    if not node.is_terminal:
        return None

    if not state.current_sql():
        return None

    if state.execution_error is not None:
        return None

    return normalize_execution_result(
        state.execution_result,
        preserve_row_order=(
            question_requires_order_sensitive_result(
                state.question
            )
        ),
    )


# ============================================================
# Find the SQL-producing action from the MCTS trajectory
# ============================================================


def find_sql_producing_node(
    terminal_node: MCTSNode,
) -> MCTSNode | None:
    """
    Walk backward from A7 and find the node whose incoming
    action produced the final SQL.

    According to Alpha-SQL, the final SQL-producing action is
    either:

        A5 - SQL Generation
        A6 - SQL Revision

    For a path:
        A3 -> A2 -> A5 -> A7

    this returns the A5 node.

    For a path:
        A2 -> A5 -> A6 -> A7

    this returns the A6 node.
    """

    current: MCTSNode | None = (
        terminal_node
    )

    while current is not None:
        action = getattr(
            current,
            "action",
            None,
        )

        if action in {
            ActionType.SQL_GENERATION,
            ActionType.SQL_REVISION,
        }:
            return current

        current = getattr(
            current,
            "parent",
            None,
        )

    return None


def get_reward_sampling_source(
    terminal_node: MCTSNode,
) -> tuple[
    ReasoningState,
    ActionType,
] | None:
    """
    Return:

        state immediately BEFORE the SQL-producing action,
        SQL-producing action (A5 or A6)

    This lets reward sampling re-run the SAME action from the
    SAME reasoning context, which is closer to Algorithm 1
    than issuing unrelated generic Text-to-SQL prompts.
    """

    producing_node = (
        find_sql_producing_node(
            terminal_node
        )
    )

    if producing_node is None:
        return None

    parent = getattr(
        producing_node,
        "parent",
        None,
    )

    if parent is None:
        return None

    action = getattr(
        producing_node,
        "action",
        None,
    )

    if action not in {
        ActionType.SQL_GENERATION,
        ActionType.SQL_REVISION,
    }:
        return None

    return (
        parent.state,
        action,
    )


# ============================================================
# Paper-style reward sampling
# ============================================================


def sample_sql_producing_action_once(
    source_state: ReasoningState,
    sql_action: ActionType,
    action_executor: ActionExecutor,
    temperature: float,
) -> dict[str, Any]:
    """
    Re-run the same A5/A6 action once from the same preceding
    reasoning state.

    execute_action() deep-copies the supplied state, so the
    original search-tree state is not mutated.
    """

    try:
        sampled_state = action_executor(
            source_state,
            sql_action,
            temperature,
        )

    except Exception as error:
        return {
            "valid": False,
            "sql": None,
            "execution_result": None,
            "error": (
                f"{type(error).__name__}: "
                f"{error}"
            ),
        }

    sql = (
        sampled_state.current_sql()
        or ""
    ).strip()

    execution_result = (
        sampled_state.execution_result
    )

    valid = bool(
        sql
        and sampled_state.execution_error
        is None
        and execution_result_is_valid(
            execution_result
        )
    )

    return {
        "valid": valid,
        "sql": sql or None,
        "execution_result": (
            execution_result
        ),
        "error": (
            sampled_state.execution_error
        ),
    }


def run_reward_sample_batch(
    source_state: ReasoningState,
    sql_action: ActionType,
    action_executor: ActionExecutor,
    batch_size: int,
    temperature: float,
    max_workers: int,
) -> list[dict[str, Any]]:
    """
    Generate one parallel batch of reward SQL samples.
    """

    if batch_size <= 0:
        return []

    worker_count = max(
        1,
        min(
            max_workers,
            batch_size,
        ),
    )

    results: list[
        dict[str, Any] | None
    ] = [
        None
        for _ in range(batch_size)
    ]

    with ThreadPoolExecutor(
        max_workers=worker_count
    ) as executor:
        future_to_index = {
            executor.submit(
                sample_sql_producing_action_once,
                source_state,
                sql_action,
                action_executor,
                temperature,
            ): index
            for index in range(
                batch_size
            )
        }

        for future in as_completed(
            future_to_index
        ):
            index = future_to_index[
                future
            ]

            try:
                results[index] = (
                    future.result()
                )

            except Exception as error:
                results[index] = {
                    "valid": False,
                    "sql": None,
                    "execution_result": None,
                    "error": (
                        f"{type(error).__name__}: "
                        f"{error}"
                    ),
                }

    return [
        result
        for result in results
        if result is not None
    ]


def generate_valid_reward_samples(
    terminal_node: MCTSNode,
    action_executor: ActionExecutor = (
        execute_action
    ),
    sample_count: int = (
        DEFAULT_REWARD_SAMPLES
    ),
    temperature: float = (
        DEFAULT_REWARD_TEMPERATURE
    ),
    max_attempts: int = (
        DEFAULT_MAX_REWARD_SAMPLE_ATTEMPTS
    ),
    max_workers: int = (
        DEFAULT_REWARD_MAX_WORKERS
    ),
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
]:
    """
    Generate up to N_reward VALID SQL samples by re-running
    the same A5/A6 action from the same reasoning context.

    Invalid samples are filtered, as described by Alpha-SQL.

    Returns:

        valid_samples,
        all_attempt_details
    """

    if sample_count <= 0:
        raise ValueError(
            "sample_count must be greater than zero."
        )

    if max_attempts < sample_count:
        raise ValueError(
            "max_attempts must be at least sample_count."
        )

    sampling_source = (
        get_reward_sampling_source(
            terminal_node
        )
    )

    if sampling_source is None:
        return [], []

    (
        source_state,
        sql_action,
    ) = sampling_source

    valid_samples: list[
        dict[str, Any]
    ] = []

    all_attempts: list[
        dict[str, Any]
    ] = []

    attempts_used = 0

    while (
        len(valid_samples)
        < sample_count
        and attempts_used
        < max_attempts
    ):
        remaining_needed = (
            sample_count
            - len(valid_samples)
        )

        remaining_attempts = (
            max_attempts
            - attempts_used
        )

        batch_size = min(
            remaining_needed,
            remaining_attempts,
        )

        batch = run_reward_sample_batch(
            source_state=source_state,
            sql_action=sql_action,
            action_executor=action_executor,
            batch_size=batch_size,
            temperature=temperature,
            max_workers=max_workers,
        )

        attempts_used += batch_size

        for sample in batch:
            sample_record = {
                "action": (
                    sql_action.value
                ),
                "sql": sample.get(
                    "sql"
                ),
                "valid": bool(
                    sample.get(
                        "valid"
                    )
                ),
                "error": sample.get(
                    "error"
                ),
            }

            all_attempts.append(
                sample_record
            )

            if not sample.get(
                "valid"
            ):
                continue

            valid_samples.append(
                sample
            )

            if (
                len(valid_samples)
                >= sample_count
            ):
                break

    return (
        valid_samples[
            :sample_count
        ],
        all_attempts,
    )


def calculate_paper_reward(
    node: MCTSNode,
    action_executor: ActionExecutor = (
        execute_action
    ),
    sample_count: int = (
        DEFAULT_REWARD_SAMPLES
    ),
    temperature: float = (
        DEFAULT_REWARD_TEMPERATURE
    ),
) -> tuple[
    float,
    list[dict[str, Any]],
]:
    """
    Compute Alpha-SQL self-supervised reward:

        R(y,q,D)
        =
        1/N * sum_i
        I[
            Execute(y,D)
            =
            Execute(y_i,D)
        ]

    y_i samples are generated by re-running the SAME A5/A6
    action from the SAME preceding reasoning state.

    Invalid sampled SQL queries are filtered and retried up to
    a limited attempt budget.

    If fewer than N valid samples are obtained, missing samples
    conservatively contribute zero by retaining N as the
    denominator.
    """

    target_fingerprint = (
        get_result_fingerprint(
            node
        )
    )

    if target_fingerprint is None:
        return 0.0, []

    (
        valid_samples,
        attempts,
    ) = generate_valid_reward_samples(
        terminal_node=node,
        action_executor=action_executor,
        sample_count=sample_count,
        temperature=temperature,
    )

    matches = 0

    valid_index = 0

    for attempt in attempts:
        if not attempt.get(
            "valid"
        ):
            attempt[
                "matches_terminal_result"
            ] = False
            continue

        if valid_index >= len(
            valid_samples
        ):
            attempt[
                "matches_terminal_result"
            ] = False
            continue

        sample = valid_samples[
            valid_index
        ]

        valid_index += 1

        sample_fingerprint = (
            normalize_execution_result(
                sample.get(
                    "execution_result"
                ),
                preserve_row_order=(
                    question_requires_order_sensitive_result(
                        node.state.question
                    )
                ),
            )
        )

        is_match = bool(
            sample_fingerprint
            is not None
            and sample_fingerprint
            == target_fingerprint
        )

        attempt[
            "matches_terminal_result"
        ] = is_match

        if is_match:
            matches += 1

    reward = matches / sample_count

    return (
        round(
            reward,
            6,
        ),
        attempts,
    )


# ============================================================
# Deterministic semantic-quality layer
# ============================================================

def normalize_sql_text(
    sql: str,
) -> str:
    """
    Normalize SQL for lightweight semantic checks and candidate support.

    Cosmetic whitespace and one trailing semicolon are ignored so equivalent
    SQL text is counted as the same exact candidate form.
    """

    normalized = sql.strip().rstrip(";").strip().lower()
    return " ".join(normalized.split())


def get_sql_candidate_fingerprint(
    node: MCTSNode,
) -> str | None:
    """Return a normalized fingerprint of the terminal candidate SQL."""

    if not node.is_terminal:
        return None

    sql = (node.state.current_sql() or "").strip()
    if not sql:
        return None

    return normalize_sql_text(sql)


def sql_contains_quoted_phrase(
    sql: str,
    phrase: str,
) -> bool:
    """
    Return True when a phrase appears as a quoted SQL literal.
    """

    escaped = re.escape(
        phrase.strip()
    )

    pattern = (
        rf"(?:'{escaped}'|\"{escaped}\")"
    )

    return (
        re.search(
            pattern,
            sql,
            flags=re.IGNORECASE,
        )
        is not None
    )


def question_has_numeric_comparison(
    question: str,
) -> bool:
    """
    Detect natural-language numeric comparison intent.
    """

    q = " ".join(
        question.lower().split()
    )

    return bool(
        re.search(
            (
                r"\b("
                r"above|greater than|more than|"
                r"over|higher than|"
                r"below|less than|under|lower than|"
                r"at least|at most"
                r")\s+-?\d+(?:\.\d+)?\b"
            ),
            q,
        )
    )


def sql_has_numeric_comparison_operator(
    sql: str,
) -> bool:
    """
    Detect a numeric comparison using >, <, >= or <=.
    """

    return bool(
        re.search(
            (
                r"(?:>=|<=|>|<)\s*"
                r"-?\d+(?:\.\d+)?\b"
            ),
            sql,
        )
    )


def question_requires_grouped_total(
    question: str,
) -> bool:
    """
    Detect questions such as:
      - how much has each project spent in total
      - total expenses for every project
    """

    q = " ".join(
        question.lower().split()
    )

    has_group_scope = bool(
        re.search(
            r"\b(each|every|per)\b",
            q,
        )
    )

    has_total = bool(
        re.search(
            r"\b(total|sum|spent|spending|expenses?|costs?)\b",
            q,
        )
    )

    return (
        has_group_scope
        and has_total
    )


def question_requires_ranked_total(
    question: str,
) -> bool:
    """
    Detect questions asking which entity has the greatest total
    amount, e.g. "Which project has spent the most money?"
    """

    q = " ".join(
        question.lower().split()
    )

    has_rank_word = bool(
        re.search(
            r"\b(most|highest|largest|greatest)\b",
            q,
        )
    )

    has_spending_word = bool(
        re.search(
            r"\b(spent|spending|expense|expenses|cost|costs|money)\b",
            q,
        )
    )

    return (
        has_rank_word
        and has_spending_word
    )


def calculate_semantic_quality_score(
    state: ReasoningState,
) -> tuple[float, list[str]]:
    """
    Return the single semantic quality score used by the runtime.

    Correctness is decided by semantic_validator.py.  reward.py no longer
    maintains a second, drifting set of semantic rules.
    """

    sql = (state.current_sql() or "").strip()
    if not sql:
        return 0.0, ["No SQL candidate was generated."]

    if not execution_result_is_valid(state.execution_result):
        return 0.0, ["Execution, grounding, or semantic validation failed."]

    if isinstance(state.execution_result, dict):
        cached_score = state.execution_result.get("semantic_quality_score")
        cached_warnings = state.execution_result.get("semantic_warnings", [])
        if cached_score is not None:
            return (
                round(min(max(float(cached_score), 0.0), 1.0), 6),
                list(cached_warnings),
            )

    result = validate_sql_semantics(
        sql=sql,
        question=state.question,
        identified_values=state.identified_values,
        identified_functions=state.identified_functions,
        semantic_contract=state.semantic_contract,
    )

    if not result.is_valid:
        return 0.0, list(result.errors)

    return result.quality_score, list(result.warnings)


def combine_paper_and_semantic_reward(
    paper_reward: float,
    semantic_score: float,
) -> float:
    """
    Preserve Alpha-SQL execution-consistency scoring while
    preventing semantically contradicted candidates from
    receiving a perfect reward.

    A candidate must be both self-consistent and semantically
    compatible with the user's question.
    """

    return round(
        paper_reward
        * semantic_score,
        6,
    )


# ============================================================
# Cache helpers
# ============================================================


def get_node_cache_key(
    node: MCTSNode,
) -> str:
    """
    Return a stable reward-cache key.

    Performance goal:
    repeated MCTS terminal nodes that represent the same final
    SQL produced from the same effective reasoning context should
    reuse the already-computed N_reward=5 result instead of
    launching five more local-LLM calls.

    The key intentionally includes:
    - original question;
    - final SQL;
    - SQL-producing action (A5/A6);
    - the parent reasoning state's schema/filter/function context;
    - terminal execution-result fingerprint.

    Therefore genuinely different reasoning contexts can still
    receive independently sampled rewards.
    """

    state = node.state

    final_sql = (
        state.current_sql()
        or ""
    ).strip()

    execution_fingerprint = (
        normalize_execution_result(
            state.execution_result
        )
        or ""
    )

    sampling_source = (
        get_reward_sampling_source(
            node
        )
    )

    if sampling_source is None:
        node_id = getattr(
            node,
            "node_id",
            None,
        )

        if node_id is not None:
            return (
                "node:"
                + str(node_id)
            )

        return (
            "object:"
            + str(id(node))
        )

    source_state, sql_action = (
        sampling_source
    )

    # Reward sampling ultimately measures whether alternative SQL
    # executions agree with the terminal answer. If multiple distinct
    # SQL strings answer the same question with the same execution
    # result, reuse one expensive N_reward=5 calculation instead of
    # paying for another identical local-LLM batch.
    cache_payload = {
        "question": source_state.question.strip(),
        "final_sql": normalize_sql_text(final_sql),
        "sql_action": sql_action.value,
        "selected_schema": normalize_value(source_state.selected_schema),
        "identified_values": normalize_value(source_state.identified_values),
        "identified_functions": normalize_value(source_state.identified_functions),
        "execution_fingerprint": execution_fingerprint,
    }

    return json.dumps(
        cache_payload,
        sort_keys=True,
        ensure_ascii=False,
        default=str,
    )

def get_cached_reward(
    node: MCTSNode,
) -> float | None:
    """
    Return a previously computed paper reward.
    """

    return _REWARD_CACHE.get(
        get_node_cache_key(node)
    )


def get_cached_reward_details(
    node: MCTSNode,
) -> list[dict[str, Any]]:
    """
    Return reward-sampling diagnostics.
    """

    return list(
        _REWARD_SAMPLE_DETAILS.get(
            get_node_cache_key(node),
            [],
        )
    )


def cache_reward(
    node: MCTSNode,
    reward: float,
    details: list[dict[str, Any]],
) -> None:
    """
    Cache reward and reward-sample details.
    """

    cache_key = (
        get_node_cache_key(node)
    )

    _REWARD_CACHE[
        cache_key
    ] = reward

    _REWARD_SAMPLE_DETAILS[
        cache_key
    ] = list(details)


def clear_reward_cache() -> None:
    """
    Clear cached MCTS rewards.

    Mostly useful for isolated tests.
    """

    _REWARD_CACHE.clear()
    _REWARD_SAMPLE_DETAILS.clear()


# ============================================================
# Legacy fake-test reward compatibility
# ============================================================


def calculate_legacy_test_reward(
    node: MCTSNode,
    terminal_nodes: list[MCTSNode],
) -> float:
    """
    Preserve compatibility with older unit tests whose fake
    execution results are list/tuple values rather than the
    real query-executor dictionary.

    Production/runtime dictionary results DO NOT use this
    fallback.
    """

    target_fingerprint = (
        normalize_execution_result(
            node.state.execution_result
        )
    )

    if target_fingerprint is None:
        return 0.0

    successful_fingerprints = [
        fingerprint
        for terminal_node
        in terminal_nodes
        if (
            fingerprint
            := normalize_execution_result(
                terminal_node
                .state
                .execution_result
            )
        )
        is not None
    ]

    if not successful_fingerprints:
        return 0.0

    matching_count = sum(
        1
        for fingerprint
        in successful_fingerprints
        if fingerprint
        == target_fingerprint
    )

    return round(
        matching_count
        / len(successful_fingerprints),
        6,
    )


def combine_runtime_reward(
    semantic_score: float,
    consistency: float,
    sql_support: float = 1.0,
) -> float:
    """
    Combine semantic quality, execution-result agreement and exact-SQL support.

    Hard semantic failures are handled before this function. The exact-SQL
    support term is deliberately small (5%): it breaks ties between different
    valid SQL forms when one form is reproduced more often across independent
    rollouts, but it cannot rescue a semantically weak candidate.
    """

    bounded_semantic = min(max(float(semantic_score), 0.0), 1.0)
    bounded_consistency = min(max(float(consistency), 0.0), 1.0)
    bounded_sql_support = min(max(float(sql_support), 0.0), 1.0)

    reward = bounded_semantic * (
        RUNTIME_SEMANTIC_BASE_WEIGHT
        + RUNTIME_CONSISTENCY_WEIGHT * bounded_consistency
        + RUNTIME_SQL_SUPPORT_WEIGHT * bounded_sql_support
    )

    return round(
        min(max(reward, 0.0), 1.0),
        6,
    )


# ============================================================
# Public reward API used by rollout.py and controller.py
# ============================================================


def calculate_provisional_rollout_reward(
    node: MCTSNode,
    terminal_nodes: list[MCTSNode] | None = None,
) -> float:
    """
    Calculate a fast deterministic reward for MCTS backpropagation.

    This intentionally avoids N_reward LLM sampling during every
    rollout. The expensive paper-style five-sample reward is reserved
    for the final distinct HITL candidates after all 12 rollouts.

    The provisional score uses:
    - execution/semantic validity;
    - deterministic semantic-quality checks;
    - agreement with execution results already seen in the search;
    - exact-SQL support (P) among those same results.

    Consistency and P are measured against OTHER terminal rollouts only. The
    node itself is excluded, so a rollout with no peers gets the neutral
    PROVISIONAL_NO_PEER_CONSISTENCY instead of an automatic 1.0 (P keeps its
    default of 1.0 when there is nothing to compare against).
    """

    if not node.is_terminal:
        raise ValueError(
            "Reward can only be calculated for a terminal MCTS node."
        )

    state = node.state

    if (
        not state.current_sql()
        or state.execution_error is not None
        or not execution_result_is_valid(state.execution_result)
    ):
        return 0.0

    semantic_score, _ = calculate_semantic_quality_score(state)

    if semantic_score <= 0.0:
        return 0.0

    target_fingerprint = get_result_fingerprint(node)

    if target_fingerprint is None:
        return round(0.7 * semantic_score, 6)

    peer_nodes = [
        item
        for item in (terminal_nodes or [])
        if (
            item is not node
            and get_result_fingerprint(item) is not None
            and calculate_semantic_quality_score(item.state)[0] > 0.0
        )
    ]

    if not peer_nodes:
        consistency = PROVISIONAL_NO_PEER_CONSISTENCY
    else:
        matching = sum(
            1
            for item in peer_nodes
            if get_result_fingerprint(item) == target_fingerprint
        )
        consistency = matching / len(peer_nodes)

    # P: share of comparable rollouts that produced this exact SQL, computed
    # the same way as the final ranking reward.
    target_sql_fingerprint = get_sql_candidate_fingerprint(node)

    if target_sql_fingerprint is None or not peer_nodes:
        sql_support = 1.0
    else:
        matching_sql = sum(
            1
            for item in peer_nodes
            if get_sql_candidate_fingerprint(item) == target_sql_fingerprint
        )
        sql_support = matching_sql / len(peer_nodes)

    return combine_runtime_reward(
        semantic_score=semantic_score,
        consistency=consistency,
        sql_support=sql_support,
    )


def calculate_terminal_reward(
    node: MCTSNode,
    terminal_nodes: list[MCTSNode] | None = None,
    action_executor: ActionExecutor = execute_action,
    *,
    force_recalculate: bool = False,
) -> float:
    """
    Calculate the production terminal reward without extra LLM sampling.

    The previous runtime re-ran A5/A6 five additional times for every final
    candidate.  That made one local 3B model handle a large burst of extra
    requests and caused multi-minute searches.  The 12 MCTS rollouts already
    provide independent candidate evidence, so production ranking now combines:

      1. hard semantic/grounding validity;
      2. semantic quality from semantic_validator.py;
      3. result agreement among already-completed terminal rollouts;
      4. small exact-SQL support tie-breaker across completed rollouts.

    The paper-style calculate_paper_reward() function remains available for
    offline experiments/tests, but it is not called by the normal runtime.
    """

    del action_executor

    if not node.is_terminal:
        raise ValueError("Reward can only be calculated for a terminal MCTS node.")

    # The final reward depends on the current peer terminal-node set because
    # consistency is calculated across those peers. Reusing a cached reward
    # from an earlier/smaller peer set can therefore be stale. Cache reuse is
    # safe only for the single-node form where no external peer context exists.
    if (
        not force_recalculate
        and terminal_nodes is None
    ):
        cached_reward = get_cached_reward(node)
        if cached_reward is not None:
            return cached_reward

    state = node.state
    if (
        not state.current_sql()
        or state.execution_error is not None
        or not execution_result_is_valid(state.execution_result)
    ):
        cache_reward(node=node, reward=0.0, details=[])
        return 0.0

    # Preserve old fake-test behaviour for non-dictionary execution payloads.
    if not isinstance(state.execution_result, dict):
        reward = calculate_legacy_test_reward(
            node=node,
            terminal_nodes=terminal_nodes or [node],
        )
        cache_reward(node=node, reward=reward, details=[])
        return reward

    semantic_score, semantic_messages = calculate_semantic_quality_score(state)
    if semantic_score <= 0.0:
        cache_reward(node=node, reward=0.0, details=[])
        return 0.0

    target_fingerprint = get_result_fingerprint(node)
    comparable = [
        item
        for item in (terminal_nodes or [node])
        if (
            item.state.execution_error is None
            and execution_result_is_valid(item.state.execution_result)
            and get_result_fingerprint(item) is not None
            # Executable-but-semantically-wrong candidates must not vote in
            # execution consensus. Otherwise a cluster of wrong SQL can inflate
            # another candidate's consistency score.
            and calculate_semantic_quality_score(item.state)[0] > 0.0
        )
    ]

    matching = 0
    if target_fingerprint is None or not comparable:
        consistency = 1.0
    else:
        matching = sum(
            1
            for item in comparable
            if get_result_fingerprint(item) == target_fingerprint
        )
        consistency = matching / len(comparable)

    target_sql_fingerprint = get_sql_candidate_fingerprint(node)
    matching_sql = 0

    if target_sql_fingerprint is None or not comparable:
        sql_support = 1.0
    else:
        matching_sql = sum(
            1
            for item in comparable
            if get_sql_candidate_fingerprint(item) == target_sql_fingerprint
        )
        sql_support = matching_sql / len(comparable)

    reward = combine_runtime_reward(
        semantic_score=semantic_score,
        consistency=consistency,
        sql_support=sql_support,
    )

    details = [
        {
            "action": "deterministic_runtime_reward",
            "sql": state.current_sql(),
            "semantic_score": semantic_score,
            "consistency": consistency,
            "sql_support": sql_support,
            "matching_semantic_terminals": matching,
            "matching_sql_terminals": matching_sql,
            "comparable_semantic_terminals": len(comparable),
            "semantic_base_weight": RUNTIME_SEMANTIC_BASE_WEIGHT,
            "consistency_weight": RUNTIME_CONSISTENCY_WEIGHT,
            "sql_support_weight": RUNTIME_SQL_SUPPORT_WEIGHT,
            "final_reward": reward,
            "messages": semantic_messages,
        }
    ]
    cache_reward(node=node, reward=reward, details=details)
    return reward


def score_terminal_nodes(
    terminal_nodes: list[MCTSNode],
    action_executor: ActionExecutor = (
        execute_action
    ),
) -> list[
    tuple[MCTSNode, float]
]:
    """
    Score terminal nodes and sort strongest first.

    Final scores are recomputed against the complete terminal-node set so
    consistency cannot be inherited from an earlier partial search state.
    """

    scored_nodes = [
        (
            node,
            calculate_terminal_reward(
                node=node,
                terminal_nodes=(
                    terminal_nodes
                ),
                action_executor=(
                    action_executor
                ),
            ),
        )
        for node in terminal_nodes
    ]

    return sorted(
        scored_nodes,
        key=lambda item: item[1],
        reverse=True,
    )
