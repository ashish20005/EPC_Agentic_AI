"""Recovery mode: extra parallel attempts after the normal MCTS budget finishes
without grounded confidence. Called by ``search.engine.run_mcts_search``.
"""

from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import dataclass

from app.alpha_sql.actions import (
    ActionType,
)
from app.alpha_sql.action_trace import (
    clear_action_trace_context,
    set_action_trace_context,
    trace_rollout_summary,
)
from app.alpha_sql.node import (
    MCTSNode,
)
from app.alpha_sql.state import (
    ReasoningState,
)
from app.llm.deadline import clear_search_deadline, set_search_deadline
from app.llm.errors import LLMDeadlineExceeded
from app.config import (
    MCTS_COMPLEX_EARLY_STOP_ENABLED,
    MCTS_COMPLEX_EARLY_STOP_MIN_MATCHING,
    MCTS_COMPLEX_EARLY_STOP_MIN_MATCH_RATIO,
)
from app.alpha_sql.search.policy import (
    ActionExecutor,
    MCTS_MAX_RECOVERY_ATTEMPTS,
    MCTS_RECOVERY_MAX_TEMPERATURE,
    MCTS_RECOVERY_PARALLEL_WORKERS,
    _raise_if_search_deadline_exceeded,
)
from app.alpha_sql.search.candidates import (
    is_valid_terminal_node,
    normalize_sql,
)
from app.alpha_sql.search.early_stop import (
    _format_recovery_confidence_snapshot,
    _high_quality_confidence_node,
    _recovery_confidence_snapshot,
    _semantic_quality_for_confidence,
)


logger = logging.getLogger(__name__)


# Recovery starts only after all 12 normal MCTS rollouts finish without
# grounded convergence. Its three attempts run as one parallel batch and remain
# protected by the backend deadline as an independent safety ceiling.


def _recovery_strategy_text(recovery_attempt: int) -> str:
    """Pick the diversity strategy so parallel attempts explore different formulations."""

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

    return diversity_strategies[recovery_attempt % len(diversity_strategies)]


def _build_recovery_guidance(
    existing_sql_queries: list[str],
    recovery_attempt: int,
) -> str:
    """Compose the recovery prompt guidance (frozen text) from strategy and prior SQL."""

    existing_sql_text = "\n\n".join(existing_sql_queries[-3:])

    strategy = _recovery_strategy_text(recovery_attempt)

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

    return guidance


def _run_recovery_step(
    action_executor: ActionExecutor,
    parent_node: MCTSNode,
    action: ActionType,
    temperature: float,
    *,
    recovery_attempt: int,
    error_label: str,
) -> MCTSNode | None:
    """Run one action on the parent's state and attach the result as its child.

    Returns None when the action fails with a non-deadline error (logged), which
    abandons the recovery attempt; a deadline error is re-raised unchanged.
    """

    try:
        next_state = action_executor(
            parent_node.state,
            action,
            temperature,
        )
    except LLMDeadlineExceeded:
        raise
    except Exception as error:
        logger.info(
            "[AlphaSQL recovery] "
            f"attempt={recovery_attempt + 1} | {error_label}={error}"
        )
        return None

    return MCTSNode(
        state=next_state,
        parent=parent_node,
        action=action,
    )


def _build_recovery_guidance_node(
    initial_state: ReasoningState,
    root: MCTSNode,
    existing_sql_queries: list[str],
    recovery_attempt: int,
) -> MCTSNode:
    """Copy the initial state, add the recovery guidance step and wrap it in a node."""

    working_state = deepcopy(initial_state)

    guidance = _build_recovery_guidance(existing_sql_queries, recovery_attempt)

    working_state.add_reasoning_step(
        action=ActionType.QUESTION_REPHRASING,
        action_name="Grounded recovery guidance",
        output=guidance,
    )

    return MCTSNode(
        state=working_state,
        parent=root,
        action=ActionType.QUESTION_REPHRASING,
    )


def _retain_invalid_recovery_for_hitl(
    terminal_node: MCTSNode,
    recovery_attempt: int,
) -> None:
    """Flag an invalid recovery result so the human reviewer can still see it."""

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
    logger.info(
        "[AlphaSQL recovery] "
        f"attempt={recovery_attempt + 1} | rejected=invalid | "
        "retained_for_hitl_fallback=True"
    )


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

    Steps: guidance (A1) -> generation (A5) -> revision (A6, only on an
    execution error) -> termination (A7). Any non-deadline step failure
    abandons the attempt and returns None.
    """

    guidance_node = _build_recovery_guidance_node(
        initial_state,
        root,
        existing_sql_queries,
        recovery_attempt,
    )

    current_node = _run_recovery_step(
        action_executor,
        guidance_node,
        ActionType.SQL_GENERATION,
        temperature,
        recovery_attempt=recovery_attempt,
        error_label="generation_error",
    )
    if current_node is None:
        return None

    if current_node.state.execution_error:
        current_node = _run_recovery_step(
            action_executor,
            current_node,
            ActionType.SQL_REVISION,
            0.0,
            recovery_attempt=recovery_attempt,
            error_label="revision_error",
        )
        if current_node is None:
            return None

    terminal_node = _run_recovery_step(
        action_executor,
        current_node,
        ActionType.TERMINATION,
        0.0,
        recovery_attempt=recovery_attempt,
        error_label="termination_error",
    )
    if terminal_node is None:
        return None

    if not is_valid_terminal_node(terminal_node):
        _retain_invalid_recovery_for_hitl(terminal_node, recovery_attempt)

    return terminal_node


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
    logger.info(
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
        # order only to keep diagnostics deterministic.
        for future in futures:
            worker_results.append(future.result())

    worker_results.sort(key=lambda item: item.attempt_number)

    recovery_nodes: list[MCTSNode] = []

    for worker_result in worker_results:
        terminal_node = worker_result.terminal_node
        if terminal_node is None:
            logger.info(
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
        quality_text = f"{latest_quality:.3f}" if latest_quality is not None else "n/a"

        logger.info(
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

    stop_recovery, stop_reason = should_stop_recovery_search_early(
        terminal_nodes,
        recovery_nodes=recovery_nodes,
    )

    logger.info(
        "[AlphaSQL recovery parallel] batch complete | "
        f"attempts_completed={attempts_completed}/{MCTS_MAX_RECOVERY_ATTEMPTS} | "
        f"valid_recovery_nodes={len(recovery_nodes)} | "
        f"wall_clock={batch_elapsed:.2f}s"
    )

    if stop_recovery:
        logger.info(
            "[AlphaSQL performance] recovery confidence-stop | "
            f"parallel_batch=true | attempts={attempts_completed} | "
            f"elapsed={batch_elapsed:.2f}s | {stop_reason}"
        )
        return True, temperature, attempts_completed

    logger.info(
        "[AlphaSQL recovery confidence] "
        f"parallel_batch=true | stop=False | reason={stop_reason}"
    )
    logger.info(
        "[AlphaSQL performance] recovery attempt budget exhausted | "
        f"attempts={attempts_completed}/{MCTS_MAX_RECOVERY_ATTEMPTS} | "
        "confident=False | proceeding_to_candidate_ranking=True"
    )
    return False, temperature, attempts_completed
