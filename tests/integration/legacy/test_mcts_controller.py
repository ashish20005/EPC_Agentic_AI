"""
Ported from scripts/test_mcts_controller.py (plan step 0.7).

Checks a complete 12-rollout MCTS search with a fake executor that cycles through four SQL candidates.

The script only printed the search result. The checks below pin the values it
printed in the baseline run that do not depend on worker count (the baseline
ran 3 parallel workers; the harness runs 1). The script's module-level SQL
counter is now created fresh per test so the result does not depend on order.
"""

from copy import deepcopy

import pytest

from app.alpha_sql.actions import (
    ACTION_NAMES,
    ActionType,
)
from app.alpha_sql.controller import (
    run_mcts_search,
)
from app.alpha_sql.state import ReasoningState
from app.database.schema_reader import (
    format_schema_for_llm,
)

pytestmark = pytest.mark.integration


SQL_CANDIDATES = [
    """
    SELECT
        project_name,
        approved_budget
    FROM projects
    WHERE project_status = 'Active'
    ORDER BY approved_budget DESC;
    """.strip(),

    """
    SELECT
        project_name,
        approved_budget
    FROM projects
    WHERE project_status = "Active"
    ORDER BY approved_budget DESC;
    """.strip(),

    """
    SELECT
        project_name
    FROM projects
    WHERE project_status = 'Active';
    """.strip(),

    """
    SELECT
        invalid_column
    FROM projects;
    """.strip(),
]


CORRECT_RESULT = [
    {
        "project_name": "Project Alpha",
        "approved_budget": 5000000,
    },
    {
        "project_name": "Project Beta",
        "approved_budget": 3500000,
    },
]


PARTIAL_RESULT = [
    {
        "project_name": "Project Alpha",
    },
    {
        "project_name": "Project Beta",
    },
]


def make_fake_controller_executor():
    """
    Simulate the action model for testing the
    complete 12-rollout controller.
    """

    sql_generation_counter = 0

    def fake_controller_executor(
        state: ReasoningState,
        action: ActionType,
        temperature: float,
    ) -> ReasoningState:
        nonlocal sql_generation_counter

        child_state = deepcopy(state)

        output = (
            f"Simulated {ACTION_NAMES[action]} "
            f"at temperature {temperature}"
        )

        if action == ActionType.QUESTION_REPHRASING:
            child_state.rephrased_question = (
                "List all active projects ordered by "
                "approved budget descending."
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
                "ORDER BY "
                "projects.approved_budget DESC"
            )

        elif action == ActionType.SQL_GENERATION:
            candidate_index = (
                sql_generation_counter
                % len(SQL_CANDIDATES)
            )

            sql_generation_counter += 1

            sql = SQL_CANDIDATES[
                candidate_index
            ]

            child_state.generated_sql = sql
            output = sql

            if candidate_index in (0, 1):
                child_state.execution_result = (
                    CORRECT_RESULT
                )
                child_state.execution_error = None

            elif candidate_index == 2:
                child_state.execution_result = (
                    PARTIAL_RESULT
                )
                child_state.execution_error = None

            else:
                child_state.execution_result = None
                child_state.execution_error = (
                    "no such column: invalid_column"
                )

        elif action == ActionType.SQL_REVISION:
            current_sql = child_state.current_sql()

            if not current_sql:
                raise ValueError(
                    "No SQL query is available "
                    "for revision."
                )

            child_state.revised_sql = current_sql
            output = current_sql

        elif action == ActionType.TERMINATION:
            current_sql = child_state.current_sql()

            if not current_sql:
                raise ValueError(
                    "No SQL query is available "
                    "for termination."
                )

            child_state.is_terminal = True
            output = current_sql

        child_state.add_reasoning_step(
            action=action,
            action_name=ACTION_NAMES[action],
            output=output,
        )

        return child_state

    return fake_controller_executor


def test_mcts_controller() -> None:
    initial_state = ReasoningState(
        question=(
            "Show all active projects ordered "
            "by approved budget."
        ),
        database_schema=format_schema_for_llm(),
    )

    result = run_mcts_search(
        initial_state=initial_state,
        action_executor=make_fake_controller_executor(),
        number_of_rollouts=12,
        expansion_samples=3,
        expansion_temperature=0.8,
        simulation_temperature=0.8,
        max_simulation_steps=10,
        random_seed=7,
    )

    assert len(result.rollout_results) == 12
    assert len(result.terminal_nodes) == 12
    assert result.root.visits == 12

    # Round 1 starts from the same empty tree whatever the worker count, so
    # its rollouts match the baseline exactly.
    first_round = [
        (rollout.path, rollout.provisional_reward, rollout.sql)
        for rollout in result.rollout_results[:3]
    ]
    assert first_round == [
        (["A5", "A7"], 1.0, SQL_CANDIDATES[0]),
        (["A5", "A7"], 1.0, SQL_CANDIDATES[1]),
        (["A5", "A7"], 0.0, SQL_CANDIDATES[2]),
    ]

    # Every rollout ends in A7; the invalid SQL always carries its error and
    # gets zero provisional reward (as in every baseline rollout).
    for rollout in result.rollout_results:
        assert rollout.path[-1] == "A7"
        if rollout.sql == SQL_CANDIDATES[3]:
            assert rollout.execution_error == "no such column: invalid_column"
            assert rollout.provisional_reward == 0.0
        else:
            assert rollout.execution_error is None

    # Top 3: the two correct formulations tie, the partial one is third, the
    # failing SQL is never offered.
    top_candidates = result.ranked_candidates[:3]
    assert [candidate.rank for candidate in top_candidates] == [1, 2, 3]
    assert [candidate.sql for candidate in top_candidates] == SQL_CANDIDATES[:3]
    assert top_candidates[0].reward == top_candidates[1].reward
    assert top_candidates[1].reward > top_candidates[2].reward
    assert all(
        candidate.execution_error is None for candidate in top_candidates
    )
    assert SQL_CANDIDATES[3] not in [
        candidate.sql for candidate in result.ranked_candidates
    ]
