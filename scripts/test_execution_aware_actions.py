from copy import deepcopy

from app.alpha_sql.actions import (
    ACTION_NAMES,
    ActionType,
)
from app.alpha_sql.node import MCTSNode
from app.alpha_sql.state import ReasoningState
from app.database.schema_reader import (
    format_schema_for_llm,
)


def print_valid_actions(
    title: str,
    node: MCTSNode,
) -> None:
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)

    print(
        "Previous action:",
        (
            node.action.value
            if node.action is not None
            else "START"
        ),
    )

    print(
        "Execution error:",
        node.state.execution_error,
    )

    print(
        "Valid actions:",
        [
            action.value
            for action in node.get_valid_actions()
        ],
    )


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

    print_valid_actions(
        "FAILED A5",
        failed_a5_node,
    )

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

    print_valid_actions(
        "SUCCESSFUL A5",
        successful_a5_node,
    )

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

    print_valid_actions(
        "AFTER A6",
        a6_node,
    )


if __name__ == "__main__":
    test_execution_aware_actions()