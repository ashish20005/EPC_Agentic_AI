"""
Ported from scripts/test_mcts_expansion.py (plan step 0.7).

Checks expand_node creates one child per action and three A5 samples from a fake executor.

The script only printed the expansion. The expected values below are the ones
it printed in the baseline run. The script's module-level sample counter is
now created fresh per test so the result does not depend on test order.
"""

from copy import deepcopy

import pytest

from app.alpha_sql.actions import (
    ACTION_NAMES,
    ActionType,
)
from app.alpha_sql.expansion import expand_node
from app.alpha_sql.node import MCTSNode
from app.alpha_sql.state import ReasoningState
from app.database.schema_reader import (
    format_schema_for_llm,
)

pytestmark = pytest.mark.unit


def make_fake_action_executor():
    """
    Simulate different LLM outputs without calling
    the real model.
    """

    sample_counters: dict[ActionType, int] = {}

    def fake_action_executor(
        state: ReasoningState,
        action: ActionType,
        temperature: float,
    ) -> ReasoningState:
        child_state = deepcopy(state)

        sample_number = (
            sample_counters.get(action, 0) + 1
        )

        sample_counters[action] = sample_number

        output = (
            f"Simulated output for {action.value}, "
            f"sample {sample_number}, "
            f"temperature {temperature}"
        )

        child_state.add_reasoning_step(
            action=action,
            action_name=ACTION_NAMES[action],
            output=output,
        )

        if action == ActionType.SQL_GENERATION:
            child_state.generated_sql = (
                "SELECT project_name "
                "FROM projects;"
            )

        return child_state

    return fake_action_executor


def test_expansion() -> None:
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

    created_children = expand_node(
        node=root,
        samples_per_action=3,
        temperature=0.8,
        action_executor=make_fake_action_executor(),
    )

    assert len(created_children) == 7
    assert len(root.children) == 7

    counts = {
        action.value: root.count_children_for_action(action)
        for action in root.get_valid_actions()
    }
    assert counts == {"A1": 1, "A2": 1, "A3": 1, "A4": 1, "A5": 3}

    assert [
        action.value
        for action
        in root.get_actions_needing_samples(3)
    ] == ["A1", "A2", "A3", "A4"]

    assert root.is_expanded_for_sample_target(3) is False

    child_details = [
        (
            [a.value for a in child.get_path_actions()],
            child.state.reasoning_history[-1].output,
        )
        for child in root.children
    ]
    assert child_details == [
        (["A1"], "Simulated output for A1, sample 1, temperature 0.8"),
        (["A2"], "Simulated output for A2, sample 1, temperature 0.8"),
        (["A3"], "Simulated output for A3, sample 1, temperature 0.8"),
        (["A4"], "Simulated output for A4, sample 1, temperature 0.8"),
        (["A5"], "Simulated output for A5, sample 1, temperature 0.8"),
        (["A5"], "Simulated output for A5, sample 2, temperature 0.8"),
        (["A5"], "Simulated output for A5, sample 3, temperature 0.8"),
    ]
