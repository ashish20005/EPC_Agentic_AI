"""
Ported from scripts/test_mcts_rollout.py (plan step 0.7).

Checks one full MCTS rollout (select, expand, simulate, reward, backpropagate) with a fake executor.

The script only printed the result. The expected values below are the ones it
printed in the baseline run. The script's module-level sample counter is now
created fresh per test so the result does not depend on test order.
"""

from copy import deepcopy
import random

import pytest

from app.alpha_sql.actions import (
    ACTION_NAMES,
    ActionType,
)
from app.alpha_sql.node import MCTSNode
from app.alpha_sql.reward import clear_reward_cache
from app.alpha_sql.rollout import run_single_rollout
from app.alpha_sql.state import ReasoningState
from app.database.schema_reader import (
    format_schema_for_llm,
)

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def _fresh_reward_cache():
    # The script ran in a fresh process; clear the module-level reward cache.
    clear_reward_cache()
    yield
    clear_reward_cache()


EXPECTED_SQL = """
        SELECT
            project_name,
            approved_budget
        FROM projects
        WHERE project_status = 'Active'
        ORDER BY approved_budget DESC;
        """.strip()

EXPECTED_RESULT = [
    {
        "project_name": "Project Alpha",
        "approved_budget": 5000000,
    },
    {
        "project_name": "Project Beta",
        "approved_budget": 3500000,
    },
]


def make_fake_rollout_executor():
    """
    Simulate the complete Alpha-SQL action pipeline
    without calling the real language model.
    """

    sample_counter = 0

    def fake_rollout_executor(
        state: ReasoningState,
        action: ActionType,
        temperature: float,
    ) -> ReasoningState:
        nonlocal sample_counter

        sample_counter += 1

        child_state = deepcopy(state)

        output = (
            f"Simulated output {sample_counter} "
            f"for {action.value} "
            f"at temperature {temperature}"
        )

        if action == ActionType.QUESTION_REPHRASING:
            child_state.rephrased_question = (
                "List active projects ordered by "
                "approved budget in descending order."
            )

        elif action == ActionType.SCHEMA_SELECTION:
            child_state.selected_schema = (
                "projects("
                "project_name, "
                "approved_budget, "
                "project_status"
                ")"
            )

        elif (
            action
            == ActionType.COLUMN_VALUE_IDENTIFICATION
        ):
            child_state.identified_values = (
                "projects.project_status = 'Active'"
            )

        elif (
            action
            == ActionType.COLUMN_FUNCTION_IDENTIFICATION
        ):
            child_state.identified_functions = (
                "ORDER BY projects.approved_budget DESC"
            )

        elif action == ActionType.SQL_GENERATION:
            sql = """
        SELECT
            project_name,
            approved_budget
        FROM projects
        WHERE project_status = 'Active'
        ORDER BY approved_budget DESC;
        """.strip()

            child_state.generated_sql = sql

            child_state.execution_result = [
                {
                    "project_name": "Project Alpha",
                    "approved_budget": 5000000,
                },
                {
                    "project_name": "Project Beta",
                    "approved_budget": 3500000,
                },
            ]

            child_state.execution_error = None
            output = sql

        elif action == ActionType.SQL_REVISION:
            current_sql = child_state.current_sql()

            if not current_sql:
                raise ValueError(
                    "Cannot revise SQL because "
                    "no SQL query exists."
                )

            child_state.revised_sql = current_sql
            child_state.execution_error = None
            output = current_sql

        elif action == ActionType.TERMINATION:
            current_sql = child_state.current_sql()

            if not current_sql:
                raise ValueError(
                    "Cannot terminate because "
                    "no SQL query exists."
                )

            child_state.is_terminal = True
            output = current_sql

        child_state.add_reasoning_step(
            action=action,
            action_name=ACTION_NAMES[action],
            output=output,
        )

        return child_state

    return fake_rollout_executor


def test_single_rollout() -> None:
    root_state = ReasoningState(
        question=(
            "Show all active projects ordered "
            "by approved budget."
        ),
        database_schema=format_schema_for_llm(),
    )

    root = MCTSNode(
        state=root_state,
    )

    terminal_nodes: list[MCTSNode] = []

    random_generator = random.Random(7)

    terminal_node, reward = run_single_rollout(
        root=root,
        terminal_nodes=terminal_nodes,
        action_executor=make_fake_rollout_executor(),
        expansion_samples=3,
        expansion_temperature=0.8,
        simulation_temperature=0.8,
        max_simulation_steps=10,
        random_generator=random_generator,
    )

    assert terminal_node.is_terminal is True
    assert terminal_node.depth == 2
    assert [
        action.value
        for action
        in terminal_node.get_path_actions()
    ] == ["A5", "A7"]
    assert reward == 1.0
    assert len(terminal_nodes) == 1
    assert terminal_node.state.current_sql() == EXPECTED_SQL
    assert terminal_node.state.execution_error is None
    assert terminal_node.state.execution_result == EXPECTED_RESULT

    backpropagation = [
        (
            node.action.value if node.action is not None else "ROOT",
            node.visits,
            round(node.total_reward, 3),
            round(node.average_reward, 3),
        )
        for node in terminal_node.get_path_nodes()
    ]
    assert backpropagation == [
        ("ROOT", 1, 1.0, 1.0),
        ("A5", 1, 1.0, 1.0),
        ("A7", 1, 1.0, 1.0),
    ]

    assert len(root.children) == 5
    assert {
        action.value: root.count_children_for_action(action)
        for action in root.get_valid_actions()
    } == {"A1": 1, "A2": 1, "A3": 1, "A4": 1, "A5": 1}
