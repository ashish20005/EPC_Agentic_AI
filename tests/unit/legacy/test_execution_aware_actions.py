"""
Ported from scripts/test_execution_aware_actions.py (plan step 0.7).

Checks valid next actions depend on SQL execution: failed A5 must revise, successful A5 may terminate.

The script only printed the valid actions. The expected lists below are the
ones it printed in the baseline run.
"""

from copy import deepcopy

import pytest

from app.alpha_sql.actions import (
    ACTION_NAMES,
    ActionType,
)
from app.alpha_sql.node import MCTSNode
from app.alpha_sql.state import ReasoningState
from app.database.schema_reader import (
    format_schema_for_llm,
)

pytestmark = pytest.mark.unit


def valid_actions(node: MCTSNode) -> list[str]:
    return [action.value for action in node.get_valid_actions()]


def test_execution_aware_actions() -> None:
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

    # Test failed A5.
    failed_sql_state = deepcopy(root.state)

    failed_sql_state.generated_sql = (
        "SELECT invalid_column FROM projects;"
    )

    failed_sql_state.execution_result = None

    failed_sql_state.execution_error = (
        "no such column: invalid_column"
    )

    failed_sql_state.add_reasoning_step(
        action=ActionType.SQL_GENERATION,
        action_name=ACTION_NAMES[
            ActionType.SQL_GENERATION
        ],
        output=failed_sql_state.generated_sql,
    )

    failed_a5_node = root.add_child(
        state=failed_sql_state,
        action=ActionType.SQL_GENERATION,
    )

    assert failed_a5_node.action == ActionType.SQL_GENERATION
    assert failed_a5_node.state.execution_error == (
        "no such column: invalid_column"
    )
    assert valid_actions(failed_a5_node) == ["A6"]

    # Test successful A5.
    successful_sql_state = deepcopy(root.state)

    successful_sql_state.generated_sql = (
        "SELECT project_name "
        "FROM projects;"
    )

    successful_sql_state.execution_result = [
        {
            "project_name": "Project Alpha",
        }
    ]

    successful_sql_state.execution_error = None

    successful_sql_state.add_reasoning_step(
        action=ActionType.SQL_GENERATION,
        action_name=ACTION_NAMES[
            ActionType.SQL_GENERATION
        ],
        output=successful_sql_state.generated_sql,
    )

    successful_a5_node = root.add_child(
        state=successful_sql_state,
        action=ActionType.SQL_GENERATION,
    )

    assert successful_a5_node.state.execution_error is None
    assert valid_actions(successful_a5_node) == ["A6", "A7"]

    # Test A6.
    revised_state = deepcopy(
        failed_a5_node.state
    )

    revised_state.revised_sql = (
        "SELECT project_name "
        "FROM projects;"
    )

    revised_state.execution_result = [
        {
            "project_name": "Project Alpha",
        }
    ]

    revised_state.execution_error = None

    revised_state.add_reasoning_step(
        action=ActionType.SQL_REVISION,
        action_name=ACTION_NAMES[
            ActionType.SQL_REVISION
        ],
        output=revised_state.revised_sql,
    )

    a6_node = failed_a5_node.add_child(
        state=revised_state,
        action=ActionType.SQL_REVISION,
    )

    assert a6_node.action == ActionType.SQL_REVISION
    assert a6_node.state.execution_error is None
    assert valid_actions(a6_node) == ["A7"]
