"""
Ported from scripts/test_duplicate_pruning.py (plan step 0.7).

Checks expand_action keeps only one child when every sample produces identical output.

The script only printed the result. The expected values below are the ones it
printed in the baseline run.
"""

from copy import deepcopy

import pytest

from app.alpha_sql.actions import (
    ACTION_NAMES,
    ActionType,
)
from app.alpha_sql.expansion import expand_action
from app.alpha_sql.node import MCTSNode
from app.alpha_sql.state import ReasoningState
from app.database.schema_reader import format_schema_for_llm

pytestmark = pytest.mark.unit


def duplicate_action_executor(
    state: ReasoningState,
    action: ActionType,
    temperature: float,
) -> ReasoningState:
    """
    Always return the same output.

    This simulates an LLM producing duplicate samples.
    """

    child_state = deepcopy(state)

    child_state.add_reasoning_step(
        action=action,
        action_name=ACTION_NAMES[action],
        output="Identical simulated output",
    )

    if action == ActionType.SQL_GENERATION:
        child_state.generated_sql = (
            "SELECT project_name FROM projects;"
        )

    return child_state


def test_duplicate_pruning() -> None:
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

    created_children = expand_action(
        node=root,
        action=ActionType.SCHEMA_SELECTION,
        samples=3,
        temperature=0.8,
        action_executor=duplicate_action_executor,
    )

    assert len(created_children) == 1
    assert root.count_children_for_action(
        ActionType.SCHEMA_SELECTION
    ) == 1

    child_details = [
        (
            [a.value for a in child.get_path_actions()],
            child.state.reasoning_history[-1].output,
        )
        for child in root.children
    ]
    assert child_details == [(["A2"], "Identical simulated output")]
