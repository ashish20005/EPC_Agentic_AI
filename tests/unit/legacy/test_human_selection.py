"""
Ported from scripts/test_human_selection.py (plan step 0.7).

Checks perform_human_selection approves the candidate the reviewer types ("1").

The script only printed the selection result. The expected values below are
the ones it printed in the baseline run. Display output is captured instead of
printed.
"""

from copy import deepcopy

import pytest

from app.alpha_sql.actions import (
    ACTION_NAMES,
    ActionType,
)
from app.alpha_sql.controller import RankedCandidate
from app.alpha_sql.human_selection import (
    perform_human_selection,
)
from app.alpha_sql.node import MCTSNode
from app.alpha_sql.state import ReasoningState
from app.database.schema_reader import (
    format_schema_for_llm,
)

pytestmark = pytest.mark.unit


RANK_1_SQL = (
    "SELECT project_name, approved_budget "
    "FROM projects "
    "WHERE project_status = 'Active' "
    "ORDER BY approved_budget DESC;"
)


def create_terminal_candidate(
    root: MCTSNode,
    rank: int,
    sql: str,
    reward: float,
    occurrence_count: int,
    execution_result,
    execution_error: str | None = None,
) -> RankedCandidate:
    """
    Create one simulated ranked candidate.
    """

    sql_state = deepcopy(root.state)

    sql_state.generated_sql = sql
    sql_state.execution_result = execution_result
    sql_state.execution_error = execution_error

    sql_state.add_reasoning_step(
        action=ActionType.SQL_GENERATION,
        action_name=ACTION_NAMES[
            ActionType.SQL_GENERATION
        ],
        output=sql,
    )

    sql_node = root.add_child(
        state=sql_state,
        action=ActionType.SQL_GENERATION,
    )

    terminal_state = deepcopy(sql_node.state)

    terminal_state.is_terminal = True

    terminal_state.add_reasoning_step(
        action=ActionType.TERMINATION,
        action_name=ACTION_NAMES[
            ActionType.TERMINATION
        ],
        output=sql,
    )

    terminal_node = sql_node.add_child(
        state=terminal_state,
        action=ActionType.TERMINATION,
    )

    return RankedCandidate(
        rank=rank,
        sql=sql,
        reward=reward,
        terminal_node=terminal_node,
        occurrence_count=occurrence_count,
    )


def test_human_selection() -> None:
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

    correct_result = [
        {
            "project_name": "Project Alpha",
            "approved_budget": 5000000,
        },
        {
            "project_name": "Project Beta",
            "approved_budget": 3500000,
        },
    ]

    partial_result = [
        {
            "project_name": "Project Alpha",
        },
        {
            "project_name": "Project Beta",
        },
    ]

    candidates = [
        create_terminal_candidate(
            root=root,
            rank=1,
            sql=RANK_1_SQL,
            reward=0.92,
            occurrence_count=4,
            execution_result=correct_result,
        ),
        create_terminal_candidate(
            root=root,
            rank=2,
            sql=(
                "SELECT project_name, approved_budget "
                "FROM projects "
                "WHERE project_status = \"Active\" "
                "ORDER BY approved_budget DESC;"
            ),
            reward=0.92,
            occurrence_count=4,
            execution_result=correct_result,
        ),
        create_terminal_candidate(
            root=root,
            rank=3,
            sql=(
                "SELECT project_name "
                "FROM projects "
                "WHERE project_status = 'Active';"
            ),
            reward=0.68,
            occurrence_count=2,
            execution_result=partial_result,
        ),
    ]

    simulated_answers = iter(
        [
            "1",
        ]
    )
    prompts: list[str] = []
    displayed: list[str] = []

    def fake_input(
        prompt: str,
    ) -> str:
        prompts.append(prompt)
        return next(simulated_answers)

    selection_result = perform_human_selection(
        ranked_candidates=candidates,
        maximum_candidates=3,
        input_function=fake_input,
        output_function=lambda *parts: displayed.append(
            " ".join(str(part) for part in parts)
        ),
    )

    assert len(prompts) == 1
    assert selection_result.approved is True
    assert selection_result.selected_rank == 1
    assert selection_result.final_sql == RANK_1_SQL
    assert selection_result.execution_result == correct_result
    assert selection_result.execution_error is None
