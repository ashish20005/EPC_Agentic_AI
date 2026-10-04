"""One parallel rollout worker for a round-synchronous MCTS round (runs on a
frozen tree snapshot). Called by ``search.engine.run_mcts_search``.
"""

from __future__ import annotations

import random
import time
from copy import deepcopy
from dataclasses import dataclass

from app.alpha_sql.action_trace import (
    clear_action_trace_context,
    set_action_trace_context,
    trace_rollout_summary,
)
from app.alpha_sql.node import (
    MCTSNode,
)
from app.alpha_sql.rollout import (
    run_single_rollout,
)
from app.llm.client import (
    clear_search_deadline,
    set_search_deadline,
)
from app.alpha_sql.search.policy import (
    ActionExecutor,
    MCTS_PARALLEL_ROUND_SIZE,
)


@dataclass
class _ParallelRolloutWorkerResult:
    rollout_number: int
    worker_root: MCTSNode
    terminal_node: MCTSNode
    provisional_reward: float
    elapsed_seconds: float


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
        )
        trace_rollout_summary(
            label=f"R{rollout_number}",
            phase="MCTS",
            path=[action.value for action in terminal_node.get_path_actions()],
            sql=terminal_node.state.current_sql(),
            execution_result=terminal_node.state.execution_result,
            execution_error=terminal_node.state.execution_error,
            reward=provisional_reward,
        )
    finally:
        if deadline_monotonic is not None:
            clear_search_deadline()
        clear_action_trace_context()

    return _ParallelRolloutWorkerResult(
        rollout_number=rollout_number,
        worker_root=worker_root,
        terminal_node=terminal_node,
        provisional_reward=provisional_reward,
        elapsed_seconds=(time.perf_counter() - started_at),
    )
