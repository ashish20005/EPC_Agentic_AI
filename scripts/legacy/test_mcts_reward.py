from copy import deepcopy

from app.alpha_sql.actions import (
    ACTION_NAMES,
    ActionType,
)
from app.alpha_sql.node import MCTSNode
from app.alpha_sql.reward import (
    calculate_consistency_score,
    calculate_terminal_reward,
    get_result_fingerprint,
    score_terminal_nodes,
)
from app.alpha_sql.state import ReasoningState
from app.database.schema_reader import (
    format_schema_for_llm,
)


def create_terminal_node(
    root: MCTSNode,
    sql: str,
    execution_result: list[dict] | None,
    execution_error: str | None,
) -> MCTSNode:
    """
    Create a simulated terminal candidate.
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

    return sql_node.add_child(
        state=terminal_state,
        action=ActionType.TERMINATION,
    )


def test_reward() -> None:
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

    candidate_1 = create_terminal_node(
        root=root,
        sql=(
            "SELECT project_name, approved_budget "
            "FROM projects "
            "WHERE project_status = 'Active' "
            "ORDER BY approved_budget DESC;"
        ),
        execution_result=correct_result,
        execution_error=None,
    )

    candidate_2 = create_terminal_node(
        root=root,
        sql=(
            "SELECT project_name, approved_budget "
            "FROM projects "
            "WHERE project_status = \"Active\" "
            "ORDER BY approved_budget DESC;"
        ),
        execution_result=correct_result,
        execution_error=None,
    )

    candidate_3 = create_terminal_node(
        root=root,
        sql=(
            "SELECT project_name "
            "FROM projects "
            "WHERE project_status = 'Active';"
        ),
        execution_result=[
            {
                "project_name": "Project Alpha",
            },
            {
                "project_name": "Project Beta",
            },
        ],
        execution_error=None,
    )

    candidate_4 = create_terminal_node(
        root=root,
        sql=(
            "SELECT invalid_column "
            "FROM projects;"
        ),
        execution_result=None,
        execution_error=(
            "no such column: invalid_column"
        ),
    )

    terminal_nodes = [
        candidate_1,
        candidate_2,
        candidate_3,
        candidate_4,
    ]

    print("=" * 70)
    print("REWARD CALCULATION")
    print("=" * 70)

    for index, node in enumerate(
        terminal_nodes,
        start=1,
    ):
        consistency = calculate_consistency_score(
            node=node,
            terminal_nodes=terminal_nodes,
        )

        reward = calculate_terminal_reward(
            node=node,
            terminal_nodes=terminal_nodes,
        )

        print(f"\nCandidate {index}")
        print("-" * 30)
        print("SQL:")
        print(node.state.current_sql())

        print(
            "Execution error:",
            node.state.execution_error,
        )

        print(
            "Result fingerprint:",
            get_result_fingerprint(node),
        )

        print(
            f"Consistency score: "
            f"{consistency:.3f}"
        )

        print(
            f"Final reward: {reward:.3f}"
        )

    print("\n" + "=" * 70)
    print("RANKED CANDIDATES")
    print("=" * 70)

    ranked_nodes = score_terminal_nodes(
        terminal_nodes
    )

    for rank, (node, reward) in enumerate(
        ranked_nodes,
        start=1,
    ):
        original_index = (
            terminal_nodes.index(node) + 1
        )

        print(
            f"Rank {rank}: "
            f"Candidate {original_index}, "
            f"reward={reward:.3f}"
        )


if __name__ == "__main__":
    test_reward()