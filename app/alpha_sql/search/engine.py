"""MCTS search orchestration: ``run_mcts_search`` runs the rollout rounds, early stop,
recovery and candidate ranking. Called by ``app.services.alpha_sql_service``.
"""

from __future__ import annotations

import logging
import random
import time
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Optional

from app.alpha_sql.action_handlers.executor import execute_action
from app.alpha_sql.action_handlers.support_plan import prepare_shared_support_plan
from app.alpha_sql.node import (
    MCTSNode,
)
from app.alpha_sql.state import (
    ReasoningState,
)
from app.alpha_sql.context import (
    begin_search,
)
from app.alpha_sql.search.policy import (
    ActionExecutor,
    DEFAULT_EXPANSION_SAMPLES,
    DEFAULT_EXPANSION_TEMPERATURE,
    DEFAULT_MAX_SIMULATION_STEPS,
    DEFAULT_NUMBER_OF_ROLLOUTS,
    DEFAULT_SIMULATION_TEMPERATURE,
    MCTS_EARLY_STOP_MIN_ROLLOUTS,
    MCTS_INITIAL_TEMPERATURE,
    MCTS_MAX_RECOVERY_ATTEMPTS,
    MCTS_MAX_ROLLOUTS,
    MCTS_PARALLEL_ROUND_SIZE,
    MCTS_PARALLEL_WORKERS,
    MCTS_RECOVERY_MAX_TEMPERATURE,
    MCTS_RECOVERY_PARALLEL_WORKERS,
    WRENCH_SAMPLING_PARAMS_ENABLED,
    _raise_if_search_deadline_exceeded,
    get_rollout_generation_temperatures,
    get_runtime_expansion_samples,
)
from app.alpha_sql.search.candidates import (
    MCTSResult,
    RankedCandidate,
    RolloutResult,
    is_valid_terminal_node,
)
from app.alpha_sql.search.ranking import (
    fill_with_independent_valid_rollouts,
    rank_distinct_candidates,
    rank_full_budget_hitl_candidates,
)
from app.alpha_sql.search.early_stop import (
    should_stop_complex_search_early,
)
from app.alpha_sql.search.recovery import (
    run_recovery_until_confident,
)
from app.alpha_sql.search.tree_merge import (
    _merge_worker_tree_delta,
)
from app.alpha_sql.search.rounds import (
    _ParallelRolloutWorkerResult,
    _run_parallel_rollout_worker,
)


logger = logging.getLogger(__name__)


@dataclass
class _SearchRun:
    """Mutable search state handed from setup to the round loop, recovery and ranking."""

    normal_rollout_budget: int
    checkpoint_rollouts: int
    effective_expansion_samples: int
    root: MCTSNode
    search_started_at: float
    seed_base: int
    terminal_nodes: list[MCTSNode] = field(default_factory=list)
    rollout_results: list[RolloutResult] = field(default_factory=list)
    search_confident: bool = False
    confidence_stop_reason: str = ""
    adaptive_temperature: float = MCTS_INITIAL_TEMPERATURE
    round_number: int = 0
    recovery_attempts: int = 0


def run_mcts_search(
    initial_state: ReasoningState,
    action_executor: ActionExecutor = execute_action,
    number_of_rollouts: int = DEFAULT_NUMBER_OF_ROLLOUTS,
    expansion_samples: int = DEFAULT_EXPANSION_SAMPLES,
    expansion_temperature: float = DEFAULT_EXPANSION_TEMPERATURE,
    simulation_temperature: float = DEFAULT_SIMULATION_TEMPERATURE,
    max_simulation_steps: int = DEFAULT_MAX_SIMULATION_STEPS,
    random_seed: Optional[int] = None,
    deadline_monotonic: float | None = None,
    initial_checkpoint_rollouts: int | None = None,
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
    """

    # ORDER IS LOAD-BEARING: setup -> normal rounds -> recovery -> ranking.
    run = _set_up_search(
        initial_state=initial_state,
        number_of_rollouts=number_of_rollouts,
        expansion_samples=expansion_samples,
        max_simulation_steps=max_simulation_steps,
        random_seed=random_seed,
        deadline_monotonic=deadline_monotonic,
        initial_checkpoint_rollouts=initial_checkpoint_rollouts,
    )
    _run_normal_rounds(
        run,
        action_executor=action_executor,
        expansion_temperature=expansion_temperature,
        simulation_temperature=simulation_temperature,
        max_simulation_steps=max_simulation_steps,
        deadline_monotonic=deadline_monotonic,
    )
    completed_rollouts = len(run.rollout_results)
    _run_recovery_phase(
        run,
        initial_state=initial_state,
        action_executor=action_executor,
        completed_rollouts=completed_rollouts,
        deadline_monotonic=deadline_monotonic,
    )
    return _rank_and_finalise(
        run,
        completed_rollouts=completed_rollouts,
        deadline_monotonic=deadline_monotonic,
    )


# --- setup -------------------------------------------------------------------


def _validate_search_arguments(
    number_of_rollouts: int,
    expansion_samples: int,
    max_simulation_steps: int,
) -> None:
    """Reject non-positive budgets before any work, logging or deadline check."""
    if number_of_rollouts <= 0:
        raise ValueError("number_of_rollouts must be greater than zero.")
    if expansion_samples <= 0:
        raise ValueError("expansion_samples must be greater than zero.")
    if max_simulation_steps <= 0:
        raise ValueError("max_simulation_steps must be greater than zero.")


def _resolve_rollout_budgets(
    number_of_rollouts: int,
    initial_checkpoint_rollouts: int | None,
) -> tuple[int, int]:
    """Cap the normal budget at MCTS_MAX_ROLLOUTS and clamp the SIMPLE checkpoint into it."""
    normal_rollout_budget = min(number_of_rollouts, MCTS_MAX_ROLLOUTS)
    checkpoint_rollouts = (
        normal_rollout_budget
        if initial_checkpoint_rollouts is None
        else max(1, min(initial_checkpoint_rollouts, normal_rollout_budget))
    )
    return normal_rollout_budget, checkpoint_rollouts


def _resolve_expansion_samples(
    initial_state: ReasoningState,
    expansion_samples: int,
    normal_rollout_budget: int,
) -> int:
    """Apply the runtime A5 fan-out reduction and log when it changes the configured value."""
    effective_expansion_samples = get_runtime_expansion_samples(
        question=initial_state.question,
        configured_samples=expansion_samples,
        number_of_rollouts=normal_rollout_budget,
    )
    if effective_expansion_samples != expansion_samples:
        logger.info(
            "[AlphaSQL performance] A5 expansion fan-out: "
            f"samples reduced from {expansion_samples} to "
            f"{effective_expansion_samples}."
        )
    return effective_expansion_samples


def _log_rollout_policy(checkpoint_rollouts: int, normal_rollout_budget: int) -> None:
    """Record the budgets and worker counts this search will use."""
    logger.info(
        "[AlphaSQL performance] rollout policy | "
        f"initial_checkpoint={checkpoint_rollouts} | "
        f"max_mcts_budget={normal_rollout_budget} | "
        f"parallel_workers={MCTS_PARALLEL_WORKERS} | "
        f"round_size={MCTS_PARALLEL_ROUND_SIZE} | "
        "recovery_after_full_budget=True | max_recovery_attempts=3 | "
        f"recovery_parallel_workers={MCTS_RECOVERY_PARALLEL_WORKERS}"
    )


def _prepare_shared_plan(
    initial_state: ReasoningState,
    deadline_monotonic: float | None,
) -> None:
    """Prebuild A1-A4 once before threads start so workers never race on support caches."""
    # Prebuild A1-A4 once BEFORE threads start. This avoids three workers racing
    # to populate the same plain-dict support caches and ensures each worker in
    # the first round receives identical intent/schema/value planning evidence.
    _raise_if_search_deadline_exceeded(
        deadline_monotonic,
        stage="shared A1-A4 planning",
    )
    plan_started_at = time.perf_counter()
    shared_plan_ready = prepare_shared_support_plan(initial_state)
    plan_elapsed = time.perf_counter() - plan_started_at
    logger.info(
        "[AlphaSQL performance] shared A1-A4 plan | "
        f"ready={shared_plan_ready} | elapsed={plan_elapsed:.2f}s"
    )


def _log_temperature_policy() -> None:
    """Record the fixed A5 temperatures, warn if Wrench will ignore them, and log the round layout."""
    logger.info(
        "[AlphaSQL performance] fixed A5 temperature | "
        "R1-R6=0.25 | R7-R12=0.55 | recovery=0.55"
    )
    if not WRENCH_SAMPLING_PARAMS_ENABLED:
        logger.warning(
            "[AlphaSQL temperature WARNING] WRENCH_CHAT_SEND_OPTIONAL_PARAMS "
            "is disabled. The controller is requesting 0.25/0.55, but the "
            "remote Wrench chat endpoint will not receive temperature/max_tokens "
            "until optional sampling parameters are enabled and supported."
        )
    logger.info(
        "[AlphaSQL performance] round-tree parallel MCTS | "
        "[R1 R2 R3] -> [R4 R5 R6] -> [R7 R8 R9] -> [R10 R11 R12]"
    )


def _resolve_seed_base(random_seed: Optional[int]) -> int:
    """Use the caller's seed for reproducible worker seeds, else draw one from the OS."""
    if random_seed is None:
        return random.SystemRandom().randint(1, 2_000_000_000)
    return int(random_seed)


def _set_up_search(
    *,
    initial_state: ReasoningState,
    number_of_rollouts: int,
    expansion_samples: int,
    max_simulation_steps: int,
    random_seed: Optional[int],
    deadline_monotonic: float | None,
    initial_checkpoint_rollouts: int | None,
) -> _SearchRun:
    """Validate inputs, fix budgets, open the per-search context and build the empty run state."""
    # ORDER IS LOAD-BEARING: every log line, deadline check and the shared
    # A1-A4 plan (LLM calls) happen in exactly the original sequence.
    _validate_search_arguments(
        number_of_rollouts, expansion_samples, max_simulation_steps
    )
    normal_rollout_budget, checkpoint_rollouts = _resolve_rollout_budgets(
        number_of_rollouts, initial_checkpoint_rollouts
    )

    _raise_if_search_deadline_exceeded(
        deadline_monotonic,
        stage="MCTS setup",
    )

    effective_expansion_samples = _resolve_expansion_samples(
        initial_state, expansion_samples, normal_rollout_budget
    )

    # Fresh per-search caches (replaces clearing module-level caches).
    begin_search(deadline_monotonic)

    _log_rollout_policy(checkpoint_rollouts, normal_rollout_budget)
    _prepare_shared_plan(initial_state, deadline_monotonic)
    _log_temperature_policy()

    # The root is built and the search clock started before the seed is drawn,
    # as in the original single function.
    root = MCTSNode(state=initial_state)
    search_started_at = time.perf_counter()
    seed_base = _resolve_seed_base(random_seed)

    return _SearchRun(
        normal_rollout_budget=normal_rollout_budget,
        checkpoint_rollouts=checkpoint_rollouts,
        effective_expansion_samples=effective_expansion_samples,
        root=root,
        search_started_at=search_started_at,
        seed_base=seed_base,
    )


# --- normal rollout rounds ---------------------------------------------------


def _run_normal_rounds(
    run: _SearchRun,
    *,
    action_executor: ActionExecutor,
    expansion_temperature: float,
    simulation_temperature: float,
    max_simulation_steps: int,
    deadline_monotonic: float | None,
) -> None:
    """Run synchronized parallel rounds until the normal budget is spent or confidence stops it."""
    next_rollout_number = 1

    while next_rollout_number <= run.normal_rollout_budget:
        run.round_number += 1
        round_rollout_numbers = _round_rollout_numbers(
            next_rollout_number, run.normal_rollout_budget
        )
        next_rollout_number = round_rollout_numbers[-1] + 1

        round_worker_count = _run_parallel_round(
            run,
            round_rollout_numbers,
            action_executor=action_executor,
            expansion_temperature=expansion_temperature,
            simulation_temperature=simulation_temperature,
            max_simulation_steps=max_simulation_steps,
            deadline_monotonic=deadline_monotonic,
        )

        if _check_round_early_stop(
            run,
            round_worker_count=round_worker_count,
            deadline_monotonic=deadline_monotonic,
        ):
            break


def _round_rollout_numbers(
    next_rollout_number: int,
    normal_rollout_budget: int,
) -> list[int]:
    """Pick the next MCTS_PARALLEL_ROUND_SIZE rollout numbers, truncated at the budget."""
    return list(
        range(
            next_rollout_number,
            min(
                next_rollout_number + MCTS_PARALLEL_ROUND_SIZE,
                normal_rollout_budget + 1,
            ),
        )
    )


def _run_parallel_round(
    run: _SearchRun,
    round_rollout_numbers: list[int],
    *,
    action_executor: ActionExecutor,
    expansion_temperature: float,
    simulation_temperature: float,
    max_simulation_steps: int,
    deadline_monotonic: float | None,
) -> int:
    """Run one round of workers from a frozen tree snapshot, merge them, return the worker count."""
    _raise_if_search_deadline_exceeded(
        deadline_monotonic,
        stage=f"before parallel round {run.round_number}",
    )

    # Frozen round baseline: all same-round workers see exactly the evidence
    # from PREVIOUS rounds, never each other's partially completed mutations.
    round_root_snapshot = deepcopy(run.root)
    prior_terminal_nodes = list(run.terminal_nodes)
    round_started_at = time.perf_counter()

    temperatures = {
        rollout_number: get_rollout_generation_temperatures(
            rollout_number=rollout_number,
            requested_rollouts=run.normal_rollout_budget,
            expansion_temperature=expansion_temperature,
            simulation_temperature=simulation_temperature,
        )[0]
        for rollout_number in round_rollout_numbers
    }

    logger.info(
        "[AlphaSQL parallel] "
        f"round={run.round_number} | rollouts={round_rollout_numbers} | "
        "starting_from_shared_previous_round_tree=true"
    )

    worker_results = _execute_round_workers(
        run,
        round_rollout_numbers,
        round_root_snapshot=round_root_snapshot,
        prior_terminal_nodes=prior_terminal_nodes,
        temperatures=temperatures,
        action_executor=action_executor,
        max_simulation_steps=max_simulation_steps,
        deadline_monotonic=deadline_monotonic,
    )

    _merge_round_results(run, round_root_snapshot, worker_results, temperatures)

    completed_rollouts = len(run.rollout_results)
    round_elapsed = time.perf_counter() - round_started_at
    logger.info(
        "[AlphaSQL parallel] "
        f"round={run.round_number} complete | "
        f"completed_rollouts={completed_rollouts}/{run.normal_rollout_budget} | "
        f"wall_clock={round_elapsed:.2f}s"
    )
    return len(worker_results)


def _execute_round_workers(
    run: _SearchRun,
    round_rollout_numbers: list[int],
    *,
    round_root_snapshot: MCTSNode,
    prior_terminal_nodes: list[MCTSNode],
    temperatures: dict[int, float],
    action_executor: ActionExecutor,
    max_simulation_steps: int,
    deadline_monotonic: float | None,
) -> list[_ParallelRolloutWorkerResult]:
    """Run the round's rollouts concurrently and return their results in rollout-number order."""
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
                expansion_samples=run.effective_expansion_samples,
                temperature=temperatures[rollout_number],
                max_simulation_steps=max_simulation_steps,
                worker_seed=(run.seed_base + rollout_number * 1009),
                deadline_monotonic=deadline_monotonic,
            )
            for rollout_number in round_rollout_numbers
        ]

        # Preserve deterministic rollout-number ordering in logs/result list
        # while still letting the actual LLM/database work run concurrently.
        for future in futures:
            worker_results.append(future.result())

    worker_results.sort(key=lambda item: item.rollout_number)
    return worker_results


def _merge_round_results(
    run: _SearchRun,
    round_root_snapshot: MCTSNode,
    worker_results: list[_ParallelRolloutWorkerResult],
    temperatures: dict[int, float],
) -> None:
    """Fold each worker's new tree evidence and rollout into the global state, in rollout order."""
    # Merge every worker's NEW tree evidence sequentially. The baseline is
    # subtracted so visits/rewards from earlier rounds are not double-counted.
    for worker_result in worker_results:
        _merge_worker_tree_delta(
            run.root,
            round_root_snapshot,
            worker_result.worker_root,
        )
        run.terminal_nodes.append(worker_result.terminal_node)
        run.rollout_results.append(
            RolloutResult(
                rollout_number=worker_result.rollout_number,
                terminal_node=worker_result.terminal_node,
                provisional_reward=worker_result.provisional_reward,
            )
        )
        run.adaptive_temperature = temperatures[worker_result.rollout_number]

        logger.info(
            "[AlphaSQL performance] "
            f"rollout={worker_result.rollout_number}/{run.normal_rollout_budget} | "
            f"worker_elapsed={worker_result.elapsed_seconds:.2f}s | "
            f"A5_temperature={run.adaptive_temperature:.2f} | "
            f"valid={is_valid_terminal_node(worker_result.terminal_node)} | "
            f"provisional_reward={worker_result.provisional_reward:.3f}"
        )


def _check_round_early_stop(
    run: _SearchRun,
    *,
    round_worker_count: int,
    deadline_monotonic: float | None,
) -> bool:
    """After a round, decide whether grounded confidence ends normal search; log the checkpoint."""
    completed_rollouts = len(run.rollout_results)

    _raise_if_search_deadline_exceeded(
        deadline_monotonic,
        stage=f"after parallel round {run.round_number}",
    )

    stop_early, stop_reason = should_stop_complex_search_early(
        run.terminal_nodes,
        completed_rollouts=completed_rollouts,
        requested_rollouts=run.normal_rollout_budget,
    )

    if stop_early:
        run.search_confident = True
        run.confidence_stop_reason = stop_reason
        logger.info(
            "[AlphaSQL performance] confidence early-stop after "
            f"{completed_rollouts}/{run.normal_rollout_budget} rollouts | "
            f"round={run.round_number} | {stop_reason}"
        )
        return True

    if completed_rollouts >= MCTS_EARLY_STOP_MIN_ROLLOUTS:
        logger.info(
            "[AlphaSQL confidence] "
            f"rollouts={completed_rollouts}/{run.normal_rollout_budget} | "
            f"stop=False | reason={stop_reason}"
        )

    if (
        completed_rollouts >= run.checkpoint_rollouts
        and run.checkpoint_rollouts < run.normal_rollout_budget
        and completed_rollouts - round_worker_count < run.checkpoint_rollouts
    ):
        logger.info(
            "[AlphaSQL performance] SIMPLE checkpoint reached at "
            f"rollout {run.checkpoint_rollouts}; confidence not achieved, "
            f"continuing normal MCTS through rollout {run.normal_rollout_budget}. "
            "Recovery remains disabled until all 12 normal rollouts finish."
        )
    return False


# --- recovery ----------------------------------------------------------------


def _run_recovery_phase(
    run: _SearchRun,
    *,
    initial_state: ReasoningState,
    action_executor: ActionExecutor,
    completed_rollouts: int,
    deadline_monotonic: float | None,
) -> None:
    """Run the 3-attempt recovery batch only when the full 12-rollout budget ended unconfident."""
    if not (
        not run.search_confident
        and run.normal_rollout_budget == MCTS_MAX_ROLLOUTS
        and completed_rollouts == MCTS_MAX_ROLLOUTS
    ):
        return

    run.confidence_stop_reason = "normal MCTS budget reached without convergence"
    _raise_if_search_deadline_exceeded(
        deadline_monotonic,
        stage="before recovery mode",
    )

    if deadline_monotonic is None:
        logger.info(
            "[AlphaSQL performance] recovery skipped because no backend "
            "deadline was supplied to this direct controller call."
        )
        return

    logger.info(
        "[AlphaSQL performance] normal MCTS budget exhausted | "
        f"rollouts={completed_rollouts} | "
        f"entering recovery mode; max_recovery_attempts="
        f"{MCTS_MAX_RECOVERY_ATTEMPTS}; recovery_temperature=0.55; "
        f"parallel_workers={MCTS_RECOVERY_PARALLEL_WORKERS}"
    )

    (
        run.search_confident,
        run.adaptive_temperature,
        run.recovery_attempts,
    ) = run_recovery_until_confident(
        initial_state=initial_state,
        root=run.root,
        terminal_nodes=run.terminal_nodes,
        action_executor=action_executor,
        deadline_monotonic=deadline_monotonic,
        starting_temperature=MCTS_RECOVERY_MAX_TEMPERATURE,
    )

    if run.search_confident:
        run.confidence_stop_reason = "grounded recovery convergence"
    elif run.recovery_attempts >= MCTS_MAX_RECOVERY_ATTEMPTS:
        run.confidence_stop_reason = (
            f"recovery attempt budget exhausted at "
            f"{MCTS_MAX_RECOVERY_ATTEMPTS} without convergence"
        )


# --- ranking and result ------------------------------------------------------


def _rank_and_finalise(
    run: _SearchRun,
    *,
    completed_rollouts: int,
    deadline_monotonic: float | None,
) -> MCTSResult:
    """Rank HITL candidates (fail-open after the full 12+3 budget), log the summary, build the result."""
    full_fifteen_attempt_budget_finished = bool(
        completed_rollouts >= MCTS_MAX_ROLLOUTS
        and run.recovery_attempts >= MCTS_MAX_RECOVERY_ATTEMPTS
    )

    # Once the requested 12+3 attempt budget has actually completed, ranking
    # must still run even if the wall-clock deadline is reached at that exact
    # boundary. The expensive LLM/database work is already finished; this
    # in-memory ranking step is the user's guaranteed HITL handoff.
    if not full_fifteen_attempt_budget_finished:
        _raise_if_search_deadline_exceeded(
            deadline_monotonic,
            stage="candidate ranking",
        )

    ranking_started_at = time.perf_counter()
    ranked_candidates = _rank_candidates(
        run.terminal_nodes, full_fifteen_attempt_budget_finished
    )

    total_elapsed = time.perf_counter() - run.search_started_at
    ranking_elapsed = time.perf_counter() - ranking_started_at

    logger.info(
        "[AlphaSQL performance] "
        f"search_total={total_elapsed:.2f}s | "
        f"rollouts_completed={completed_rollouts} | "
        f"parallel_rounds={run.round_number} | "
        f"recovery_attempts={run.recovery_attempts} | "
        f"confident={run.search_confident} | "
        f"confidence_reason={run.confidence_stop_reason or 'none'} | "
        f"final_A5_temperature={run.adaptive_temperature:.2f} | "
        f"ranking={ranking_elapsed:.2f}s | "
        f"hitl_candidates={len(ranked_candidates)} | "
        f"full_budget_fallback={full_fifteen_attempt_budget_finished}"
    )

    return MCTSResult(
        root=run.root,
        rollout_results=run.rollout_results,
        terminal_nodes=run.terminal_nodes,
        ranked_candidates=ranked_candidates,
    )


def _rank_candidates(
    terminal_nodes: list[MCTSNode],
    full_fifteen_attempt_budget_finished: bool,
) -> list[RankedCandidate]:
    """Pick the fail-open full-budget ranking or the validated distinct ranking plus fill-ins."""
    if full_fifteen_attempt_budget_finished:
        ranked_candidates = rank_full_budget_hitl_candidates(terminal_nodes)
        logger.info(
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
    return ranked_candidates
