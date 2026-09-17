from copy import deepcopy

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


sql_generation_counter = 0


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


def fake_controller_executor(
    state: ReasoningState,
    action: ActionType,
    temperature: float,
) -> ReasoningState:
    """
    Simulate the action model for testing the
    complete 12-rollout controller.
    """

    global sql_generation_counter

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
        action_executor=fake_controller_executor,
        number_of_rollouts=12,
        expansion_samples=3,
        expansion_temperature=0.8,
        simulation_temperature=0.8,
        max_simulation_steps=10,
        random_seed=7,
    )

    print("=" * 70)
    print("12-ROLLOUT MCTS CONTROLLER")
    print("=" * 70)

    print(
        "Rollouts completed:",
        len(result.rollout_results),
    )

    print(
        "Terminal nodes collected:",
        len(result.terminal_nodes),
    )

    print(
        "Root visits:",
        result.root.visits,
    )

    print(
        "Root total reward:",
        round(
            result.root.total_reward,
            3,
        ),
    )

    print(
        "Root average reward:",
        round(
            result.root.average_reward,
            3,
        ),
    )

    print("\n" + "=" * 70)
    print("ROLLOUT DETAILS")
    print("=" * 70)

    for rollout in result.rollout_results:
        print(
            f"\nRollout {rollout.rollout_number}"
        )

        print(
            "Path:",
            rollout.path,
        )

        print(
            "Provisional reward:",
            rollout.provisional_reward,
        )

        print(
            "Execution error:",
            rollout.execution_error,
        )

        print("SQL:")
        print(rollout.sql)

    print("\n" + "=" * 70)
    print("DISTINCT RANKED CANDIDATES")
    print("=" * 70)

    for candidate in result.ranked_candidates:
        print(
            f"\nRank {candidate.rank}"
        )

        print(
            "Final reward:",
            candidate.reward,
        )

        print(
            "Occurrences:",
            candidate.occurrence_count,
        )

        print(
            "Path:",
            candidate.path,
        )

        print(
            "Execution error:",
            candidate.execution_error,
        )

        print("SQL:")
        print(candidate.sql)

    print("\n" + "=" * 70)
    print("TOP 3 CANDIDATES")
    print("=" * 70)

    top_candidates = (
        result.ranked_candidates[:3]
    )

    for candidate in top_candidates:
        print(
            f"\nCandidate {candidate.rank}"
        )

        print(
            f"Reward: {candidate.reward}"
        )

        print(
            f"Occurrences: "
            f"{candidate.occurrence_count}"
        )

        print(candidate.sql)


if __name__ == "__main__":
    test_mcts_controller()