"""
Ported from scripts/test_uct_selection.py (plan step 0.7).

Checks UCT scores, best-child selection (unvisited child wins) and the node
picked for expansion.

The script only printed results. The expected values below are what it
printed on the 2026-10-03 baseline.
"""

from __future__ import annotations

import math
from copy import deepcopy

import pytest

from app.alpha_sql.actions import ActionType
from app.alpha_sql.node import MCTSNode
from app.alpha_sql.selection import (
    calculate_uct_score,
    select_best_child,
    select_node_for_expansion,
)
from app.alpha_sql.state import ReasoningState
from app.database.schema_reader import format_schema_for_llm

pytestmark = pytest.mark.unit


def create_child(parent: MCTSNode, action: ActionType) -> MCTSNode:
    """Create a temporary child for UCT testing."""

    child_state = deepcopy(parent.state)
    child_state.add_reasoning_step(
        action=action,
        action_name=action.name,
        output=f"Test output for {action.value}",
    )
    return parent.add_child(state=child_state, action=action)


def test_uct_selection():
    root_state = ReasoningState(
        question="Show all active projects ordered by approved budget.",
        database_schema=format_schema_for_llm(),
    )
    root = MCTSNode(state=root_state)

    a1_node = create_child(root, ActionType.QUESTION_REPHRASING)
    a2_node = create_child(root, ActionType.SCHEMA_SELECTION)
    a3_node = create_child(root, ActionType.COLUMN_VALUE_IDENTIFICATION)

    # Simulated statistics from previous rollouts.
    root.visits = 10
    a1_node.visits = 5
    a1_node.total_reward = 3.0
    a2_node.visits = 3
    a2_node.total_reward = 2.4
    a3_node.visits = 2
    a3_node.total_reward = 1.0

    scores = {
        child.action.value: round(calculate_uct_score(parent=root, child=child), 3)
        for child in root.children
    }
    assert scores == {"A1": 1.560, "A2": 2.039, "A3": 2.017}
    assert [round(child.average_reward, 3) for child in root.children] == [
        0.6,
        0.8,
        0.5,
    ]

    selected_child = select_best_child(root)
    assert selected_child.action is ActionType.SCHEMA_SELECTION

    # Unvisited child test.
    a4_node = create_child(root, ActionType.COLUMN_FUNCTION_IDENTIFICATION)
    assert a4_node.visits == 0
    assert math.isinf(calculate_uct_score(parent=root, child=a4_node))
    assert select_best_child(root).action.value == "A4"

    # Node for expansion test.
    expansion_node = select_node_for_expansion(root)
    assert expansion_node.depth == 0
    assert [action.value for action in expansion_node.get_path_actions()] == []
    assert [action.value for action in expansion_node.get_unexpanded_actions()] == [
        "A5"
    ]
