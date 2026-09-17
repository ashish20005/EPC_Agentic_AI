from copy import deepcopy

from app.alpha_sql.actions import ActionType
from app.alpha_sql.node import MCTSNode
from app.alpha_sql.state import ReasoningState
from app.database.schema_reader import format_schema_for_llm


def print_node(
    title: str,
    node: MCTSNode,
) -> None:
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)

    print(f"Node ID: {node.node_id}")
    print(f"Depth: {node.depth}")
    print(f"Is root: {node.is_root}")
    print(f"Is terminal: {node.is_terminal}")
    print(f"Visits: {node.visits}")
    print(f"Total reward: {node.total_reward}")
    print(f"Average reward: {node.average_reward}")

    print(
        "Path:",
        [
            action.value
            for action in node.get_path_actions()
        ],
    )

    print(
        "Valid actions:",
        [
            action.value
            for action in node.get_valid_actions()
        ],
    )

    print(
        "Unexpanded actions:",
        [
            action.value
            for action in node.get_unexpanded_actions()
        ],
    )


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

    print_node(
        "ROOT NODE",
        root,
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

    print_node(
        "AFTER ADDING A2 CHILD",
        a2_node,
    )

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

    print_node(
        "AFTER ADDING A3 CHILD",
        a3_node,
    )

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

    print_node(
        "AFTER ADDING A5 CHILD",
        a5_node,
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

    print_node(
        "TERMINAL NODE BEFORE REWARD",
        terminal_node,
    )

    terminal_node.backpropagate(
        reward=0.8,
    )

    print("\n" + "=" * 70)
    print("AFTER BACKPROPAGATION")
    print("=" * 70)

    for node in terminal_node.get_path_nodes():
        action_name = (
            node.action.value
            if node.action
            else "ROOT"
        )

        print(
            f"{action_name}: "
            f"visits={node.visits}, "
            f"total_reward={node.total_reward}, "
            f"average_reward={node.average_reward}"
        )


if __name__ == "__main__":
    test_mcts_node()