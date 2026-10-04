"""Search policy for the Alpha-SQL MCTS search: rollout budgets, temperatures,
parallel-worker limits, the backend-deadline check and runtime expansion samples.
Used by every other module in ``app.alpha_sql.search``.
"""

from __future__ import annotations

import time
from collections.abc import Callable

from app.alpha_sql.actions import (
    ActionType,
)
from app.alpha_sql.node import (
    MCTSNode,
)
from app.alpha_sql.query_planner import (
    build_query_plan,
)
from app.alpha_sql.state import (
    ReasoningState,
)
from app.config import (
    MCTS_RUNTIME_EXPANSION_SAMPLES,
)
from app.settings import (
    settings,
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
MCTS_PARALLEL_WORKERS = max(1, min(3, settings.mcts_parallel_workers))
MCTS_PARALLEL_ROUND_SIZE = 3
MCTS_RECOVERY_PARALLEL_WORKERS = max(
    1,
    min(
        MCTS_MAX_RECOVERY_ATTEMPTS,
        settings.mcts_recovery_parallel_workers,
    ),
)
WRENCH_SAMPLING_PARAMS_ENABLED = settings.wrench_chat_send_optional_params

# "Healthy" is deliberately weaker than the full confidence early-stop.
# It only prevents unnecessary temperature escalation while evidence is
# already converging. Full early-stop still uses the configured 5+ rollout,
# matching-count, match-ratio and independent-evidence requirements.
MCTS_HEALTHY_CONFIDENCE_MIN_MATCHING = 2
MCTS_HEALTHY_CONFIDENCE_MIN_MATCH_RATIO = 0.50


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
        f"Alpha-SQL backend time limit reached during {stage}."
    )


ActionExecutor = Callable[
    [ReasoningState, ActionType, float],
    ReasoningState,
]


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
