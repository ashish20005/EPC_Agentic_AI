from __future__ import annotations

print('[AlphaSQL patch] a5-single-use-v1 rollout loaded')

import random
from collections.abc import Callable
from typing import Optional

from app.alpha_sql.action_executor import execute_action
from app.alpha_sql.actions import ActionType
from app.alpha_sql.expansion import (
    DEFAULT_EXPANSION_SAMPLES,
    DEFAULT_EXPANSION_TEMPERATURE,
    expand_action,
    expand_node,
    get_samples_for_action,
)
from app.alpha_sql.node import MCTSNode
from app.alpha_sql.reward import (
    calculate_provisional_rollout_reward,
)
from app.alpha_sql.selection import (
    DEFAULT_EXPLORATION_CONSTANT,
    select_best_child,
    select_node_for_expansion,
)
from app.alpha_sql.simulation import (
    DEFAULT_MAX_SIMULATION_STEPS,
    DEFAULT_SIMULATION_TEMPERATURE,
    simulate_from_node,
)
from app.alpha_sql.state import ReasoningState


ActionExecutor = Callable[
    [ReasoningState, ActionType, float],
    ReasoningState,
]


def choose_expanded_child(
    selected_node: MCTSNode,
    created_children: list[MCTSNode],
    random_generator: Optional[
        random.Random
    ] = None,
) -> MCTSNode:
    """
    Choose the child from which simulation begins.

    Newly created unexplored children are preferred. When expansion has
    already created an A5 SQL-generation child, that expensive child is
    preferred so simulation does not throw away the generated SQL and call
    A5 again later in the same rollout.

    When expansion did not create a new child, an existing
    child is selected through the normal MCTS child-selection
    logic.
    """

    generator = (
        random_generator
        or random
    )

    if created_children:
        # If expansion already spent an LLM call on SQL generation, do not
        # randomly discard that expensive child and then generate SQL again
        # later in the same rollout during simulation. Prefer the newly
        # created A5 child and continue from it. This preserves cross-rollout
        # MCTS diversity while preventing duplicate A5 work inside one rollout.
        sql_generation_children = [
            child
            for child in created_children
            if child.action == ActionType.SQL_GENERATION
        ]

        if sql_generation_children:
            chosen = generator.choice(
                sql_generation_children
            )
            print(
                "[AlphaSQL performance] rollout child selection | "
                "reusing newly generated A5 child"
            )
            return chosen

        return generator.choice(
            created_children
        )

    if selected_node.children:
        return select_best_child(
            selected_node
        )

    raise RuntimeError(
        "The selected node has no child available "
        "for simulation."
    )


def run_single_rollout(
    root: MCTSNode,
    terminal_nodes: list[MCTSNode],
    action_executor: ActionExecutor = (
        execute_action
    ),
    expansion_samples: int = (
        DEFAULT_EXPANSION_SAMPLES
    ),
    expansion_temperature: float = (
        DEFAULT_EXPANSION_TEMPERATURE
    ),
    simulation_temperature: float = (
        DEFAULT_SIMULATION_TEMPERATURE
    ),
    exploration_constant: float = (
        DEFAULT_EXPLORATION_CONSTANT
    ),
    max_simulation_steps: int = (
        DEFAULT_MAX_SIMULATION_STEPS
    ),
    random_generator: Optional[
        random.Random
    ] = None,
    forced_path: Optional[tuple[int, ...]] = None,
    forced_action: Optional[ActionType] = None,
) -> tuple[MCTSNode, float]:
    """
    Execute one complete Alpha-SQL MCTS rollout.

    ``forced_path`` / ``forced_action`` let the parallel controller hand each
    worker a different branch (virtual-loss planning). ``forced_path`` is the
    child-index path from the root to the node to expand; ``forced_action`` is
    the single action this worker expands there. Without them, the normal
    UCT selection and expand-all behaviour is used.

    The four paper phases are:

    1. Selection
       Traverse the persistent tree using UCT.

    2. Expansion
       Sample valid next actions and add children.

    3. Simulation
       Continue the reasoning trajectory until A7.

    4. Backpropagation
       Calculate a fast deterministic provisional reward from
       execution/grounding/semantic validity plus agreement with
       terminal results already produced by the 12-rollout search,
       then propagate that reward back through the trajectory.

    Because controller.py passes the same root object into
    every rollout, the Q/N statistics updated here influence
    the UCT decisions in later rollouts.
    """

    if root.is_terminal:
        raise ValueError(
            "A rollout cannot start from a "
            "terminal root node."
        )

    # ========================================================
    # 1. SELECTION
    # ========================================================

    if forced_path is None:
        selected_node = (
            select_node_for_expansion(
                root=root,
                exploration_constant=(
                    exploration_constant
                ),
                samples_per_action=(
                    expansion_samples
                ),
            )
        )
    else:
        selected_node = root
        for child_index in forced_path:
            selected_node = selected_node.children[child_index]

    # ========================================================
    # 2. EXPANSION + 3. SIMULATION
    # ========================================================

    if selected_node.is_terminal:
        terminal_node = (
            selected_node
        )

    else:
        created_children: list[MCTSNode] = []

        if forced_action is not None:
            created_children = expand_action(
                node=selected_node,
                action=forced_action,
                samples=get_samples_for_action(
                    action=forced_action,
                    configured_samples=expansion_samples,
                ),
                temperature=expansion_temperature,
                action_executor=action_executor,
            )

        # No assignment, or the assigned action produced nothing new and
        # there is no existing child to continue from: expand normally.
        if forced_action is None or (
            not created_children
            and not selected_node.children
        ):
            created_children = expand_node(
                node=selected_node,
                samples_per_action=(
                    expansion_samples
                ),
                temperature=(
                    expansion_temperature
                ),
                action_executor=(
                    action_executor
                ),
            )

        simulation_start_node = (
            choose_expanded_child(
                selected_node=(
                    selected_node
                ),
                created_children=(
                    created_children
                ),
                random_generator=(
                    random_generator
                ),
            )
        )

        terminal_node = (
            simulate_from_node(
                start_node=(
                    simulation_start_node
                ),
                action_executor=(
                    action_executor
                ),
                temperature=(
                    simulation_temperature
                ),
                max_steps=(
                    max_simulation_steps
                ),
                random_generator=(
                    random_generator
                ),
            )
        )

    if not terminal_node.is_terminal:
        raise RuntimeError(
            "The rollout did not produce "
            "a terminal node."
        )

    if (
        terminal_node
        not in terminal_nodes
    ):
        terminal_nodes.append(
            terminal_node
        )

    # ========================================================
    # 4. FAST PROVISIONAL REWARD + BACKPROPAGATION
    # ========================================================
    #
    # Passing action_executor is important:
    #
    # - production uses execute_action;
    # - unit tests can pass their fake executor;
    # - production provisional reward does not launch extra LLM calls.
    # ========================================================

    reward = (
        calculate_provisional_rollout_reward(
            node=terminal_node,
            terminal_nodes=(
                terminal_nodes
            ),
        )
    )

    # Update the Q/N statistics on the complete path.
    #
    # The next rollout starts from the same root and therefore
    # sees the statistics updated here through UCT.
    terminal_node.backpropagate(
        reward
    )

    return (
        terminal_node,
        reward,
    )