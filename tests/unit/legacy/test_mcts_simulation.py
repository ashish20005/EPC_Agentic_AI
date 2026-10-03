"""
Ported from scripts/test_mcts_simulation.py (plan step 0.7).

Checks simulate_from_node walks a fake-executor episode from the root to a terminal A7 node.

The script only printed the result. The expected values below are the ones it
printed in the baseline run (random.Random(7) makes the path deterministic).
"""

from copy import deepcopy
import random

import pytest

from app.alpha_sql.actions import (
    ACTION_NAMES,
    ActionType,
)
from app.alpha_sql.node import MCTSNode
from app.alpha_sql.simulation import simulate_from_node
from app.alpha_sql.state import ReasoningState
from app.database.schema_reader import format_schema_for_llm

pytestmark = pytest.mark.unit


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


def fake_simulation_executor(
    state: ReasoningState,
    action: ActionType,
    temperature: float,
) -> ReasoningState:
    """
    Simulate Alpha-SQL actions without calling
    the real language model.
    """

    child_state = deepcopy(state)

    output = (
        f"Simulated {ACTION_NAMES[action]} "
        f"at temperature {temperature}"
    )

    if action == ActionType.QUESTION_REPHRASING:
        child_state.rephrased_question = (
            "List active projects ordered by "
            "approved budget descending."
        )

    elif action == ActionType.SCHEMA_SELECTION:
        child_state.selected_schema = (
            "projects("
            "project_name, approved_budget, project_status"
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
                "Cannot revise SQL because no SQL exists."
            )

        child_state.revised_sql = current_sql
        child_state.execution_error = None
        output = current_sql

    elif action == ActionType.TERMINATION:
        current_sql = child_state.current_sql()

        if not current_sql:
            raise ValueError(
                "Cannot terminate because no SQL exists."
            )

        child_state.is_terminal = True
        output = current_sql

    child_state.add_reasoning_step(
        action=action,
        action_name=ACTION_NAMES[action],
        output=output,
    )

    return child_state


def test_simulation() -> None:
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

    random_generator = random.Random(7)

    terminal_node = simulate_from_node(
        start_node=root,
        action_executor=fake_simulation_executor,
        temperature=0.8,
        max_steps=10,
        random_generator=random_generator,
    )

    assert terminal_node.is_terminal is True
    assert terminal_node.depth == 4
    assert [
        action.value
        for action
        in terminal_node.get_path_actions()
    ] == ["A3", "A2", "A5", "A7"]
    # used_actions is a set; the script printed it in hash order.
    assert {
        action.value
        for action
        in terminal_node.state.used_actions
    } == {"A2", "A3", "A5", "A7"}
    assert terminal_node.state.current_sql() == EXPECTED_SQL
    assert terminal_node.state.execution_error is None
    assert terminal_node.state.execution_result == EXPECTED_RESULT
    assert [
        (step.action.value, step.action_name)
        for step in terminal_node.state.reasoning_history
    ] == [
        ("A3", "Column Value Identification"),
        ("A2", "Schema Selection"),
        ("A5", "SQL Generation"),
        ("A7", "Termination"),
    ]
