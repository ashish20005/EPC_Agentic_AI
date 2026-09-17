from copy import deepcopy

from app.alpha_sql.actions import ActionType
from app.alpha_sql.node import MCTSNode
from app.alpha_sql.selection import (
    calculate_uct_score,
    select_best_child,
    select_node_for_expansion,
)
from app.alpha_sql.state import ReasoningState
from app.database.schema_reader import format_schema_for_llm


def create_child(
    parent: MCTSNode,
    action: ActionType,
) -> MCTSNode:
    """
    Create a temporary child for UCT testing.
    """

    child_state = deepcopy(parent.state)

    child_state.add_reasoning_step(
        action=action,
        action_name=action.name,
        output=f"Test output for {action.value}",
    )

    return parent.add_child(
        state=child_state,
        action=action,
    )


def test_uct_selection() -> None:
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

    a1_node = create_child(
        parent=root,
        action=ActionType.QUESTION_REPHRASING,
    )

    a2_node = create_child(
        parent=root,
        action=ActionType.SCHEMA_SELECTION,
    )

    a3_node = create_child(
        parent=root,
        action=(
            ActionType.COLUMN_VALUE_IDENTIFICATION
        ),
    )

    # Simulated statistics from previous rollouts.
    root.visits = 10

    a1_node.visits = 5
    a1_node.total_reward = 3.0

    a2_node.visits = 3
    a2_node.total_reward = 2.4

    a3_node.visits = 2
    a3_node.total_reward = 1.0

    print("=" * 70)
    print("UCT SCORES")
    print("=" * 70)

    for child in root.children:
        score = calculate_uct_score(
            parent=root,
            child=child,
        )

        print(
            f"{child.action.value}: "
            f"visits={child.visits}, "
            f"average_reward={child.average_reward:.3f}, "
            f"UCT={score:.3f}"
        )

    selected_child = select_best_child(root)

    print("\nSelected child:")
    print(
        selected_child.action.value,
        selected_child.action.name,
    )

    print("\n" + "=" * 70)
    print("UNVISITED CHILD TEST")
    print("=" * 70)

    a4_node = create_child(
        parent=root,
        action=(
            ActionType.COLUMN_FUNCTION_IDENTIFICATION
        ),
    )

    unvisited_score = calculate_uct_score(
        parent=root,
        child=a4_node,
    )

    print(
        f"A4 visits: {a4_node.visits}"
    )

    print(
        f"A4 UCT score: {unvisited_score}"
    )

    selected_with_unvisited = select_best_child(root)

    print(
        "Selected when an unvisited child exists:",
        selected_with_unvisited.action.value,
    )

    print("\n" + "=" * 70)
    print("NODE FOR EXPANSION TEST")
    print("=" * 70)

    expansion_node = select_node_for_expansion(root)

    print(
        "Selected node depth:",
        expansion_node.depth,
    )

    print(
        "Selected path:",
        [
            action.value
            for action in expansion_node.get_path_actions()
        ],
    )

    print(
        "Unexpanded actions:",
        [
            action.value
            for action
            in expansion_node.get_unexpanded_actions()
        ],
    )


if __name__ == "__main__":
    test_uct_selection()