"""
Ported from scripts/test_mcts_node.py (plan step 0.7).

Checks MCTSNode bookkeeping: depth, path, valid/unexpanded actions, terminal flag and backpropagation.

The script only printed each node. The expected values below are the ones it
printed in the baseline run (random node ids are left out).
"""

from copy import deepcopy

import pytest

from app.alpha_sql.actions import ActionType
from app.alpha_sql.node import MCTSNode
from app.alpha_sql.state import ReasoningState
from app.database.schema_reader import format_schema_for_llm

pytestmark = pytest.mark.unit


def describe(node: MCTSNode) -> dict:
    """The fields the script printed for a node (minus the random node id)."""

    return {
        "depth": node.depth,
        "is_root": node.is_root,
        "is_terminal": node.is_terminal,
        "visits": node.visits,
        "total_reward": node.total_reward,
        "average_reward": node.average_reward,
        "path": [action.value for action in node.get_path_actions()],
        "valid": [action.value for action in node.get_valid_actions()],
        "unexpanded": [
            action.value for action in node.get_unexpanded_actions()
        ],
    }


def unvisited(depth, path, valid, *, is_terminal=False) -> dict:
    return {
        "depth": depth,
        "is_root": depth == 0,
        "is_terminal": is_terminal,
        "visits": 0,
        "total_reward": 0.0,
        "average_reward": 0.0,
        "path": path,
        "valid": valid,
        "unexpanded": valid,
    }


def create_child_state(
    parent_state: ReasoningState,
    action: ActionType,
    output: str,
) -> ReasoningState:
    """
    Create a temporary child state for testing.
    """

    child_state = deepcopy(parent_state)

    child_state.add_reasoning_step(
        action=action,
        action_name=action.name,
        output=output,
    )

    return child_state


def test_mcts_node() -> None:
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

    assert describe(root) == unvisited(
        0, [], ["A1", "A2", "A3", "A4", "A5"]
    )

    a2_state = create_child_state(
        parent_state=root.state,
        action=ActionType.SCHEMA_SELECTION,
        output="TABLES: projects",
    )

    a2_node = root.add_child(
        state=a2_state,
        action=ActionType.SCHEMA_SELECTION,
    )

    assert describe(a2_node) == unvisited(1, ["A2"], ["A3", "A4", "A5"])

    a3_state = create_child_state(
        parent_state=a2_node.state,
        action=(
            ActionType.COLUMN_VALUE_IDENTIFICATION
        ),
        output=(
            "FILTERS: "
            "projects.project_status = 'Active'"
        ),
    )

    a3_node = a2_node.add_child(
        state=a3_state,
        action=(
            ActionType.COLUMN_VALUE_IDENTIFICATION
        ),
    )

    assert describe(a3_node) == unvisited(2, ["A2", "A3"], ["A4", "A5"])

    a5_state = create_child_state(
        parent_state=a3_node.state,
        action=ActionType.SQL_GENERATION,
        output="SELECT ...",
    )

    a5_state.generated_sql = """
    SELECT
        project_name,
        approved_budget
    FROM projects
    WHERE project_status = 'Active'
    ORDER BY approved_budget DESC;
    """.strip()

    a5_node = a3_node.add_child(
        state=a5_state,
        action=ActionType.SQL_GENERATION,
    )

    assert describe(a5_node) == unvisited(
        3, ["A2", "A3", "A5"], ["A6", "A7"]
    )

    terminal_state = deepcopy(a5_node.state)

    terminal_state.add_reasoning_step(
        action=ActionType.TERMINATION,
        action_name="Termination",
        output=terminal_state.current_sql() or "",
    )

    terminal_state.is_terminal = True

    terminal_node = a5_node.add_child(
        state=terminal_state,
        action=ActionType.TERMINATION,
    )

    assert describe(terminal_node) == unvisited(
        4, ["A2", "A3", "A5", "A7"], [], is_terminal=True
    )

    terminal_node.backpropagate(
        reward=0.8,
    )

    path_stats = [
        (
            node.action.value if node.action else "ROOT",
            node.visits,
            node.total_reward,
            node.average_reward,
        )
        for node in terminal_node.get_path_nodes()
    ]
    assert path_stats == [
        ("ROOT", 1, 0.8, 0.8),
        ("A2", 1, 0.8, 0.8),
        ("A3", 1, 0.8, 0.8),
        ("A5", 1, 0.8, 0.8),
        ("A7", 1, 0.8, 0.8),
    ]

    node_ids = {
        node.node_id for node in terminal_node.get_path_nodes()
    }
    assert len(node_ids) == 5
