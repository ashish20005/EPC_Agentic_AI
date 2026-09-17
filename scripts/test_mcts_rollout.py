from copy import deepcopy
import random

from app.alpha_sql.actions import (
    ACTION_NAMES,
    ActionType,
)
from app.alpha_sql.node import MCTSNode
from app.alpha_sql.rollout import run_single_rollout
from app.alpha_sql.state import ReasoningState
from app.database.schema_reader import (
    format_schema_for_llm,
)


sample_counter = 0


def fake_rollout_executor(
    state: ReasoningState,
    action: ActionType,
    temperature: float,
) -> ReasoningState:
    """
    Simulate the complete Alpha-SQL action pipeline
    without calling the real language model.
    """

    global sample_counter

    sample_counter += 1

    child_state = deepcopy(state)

    output = (
        f"Simulated output {sample_counter} "
        f"for {action.value} "
        f"at temperature {temperature}"
    )

    if action == ActionType.QUESTION_REPHRASING:
        child_state.rephrased_question = (
            "List active projects ordered by "
            "approved budget in descending order."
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
            "ORDER BY projects.approved_budget DESC"
        )

    elif action == ActionType.SQL_GENERATION:
        sql = """
        SELECT
            project_name,
            approved_budget
        FROM projects
        WHERE project_status = 'Active'
        ORDER BY approved_budget DESC;
        """.strip()

        child_state.generated_sql = sql

        child_state.execution_result = [
            {
                "project_name": "Project Alpha",
                "approved_budget": 5000000,
            },
            {
                "project_name": "Project Beta",
                "approved_budget": 3500000,
            },
        ]

        child_state.execution_error = None
        output = sql

    elif action == ActionType.SQL_REVISION:
        current_sql = child_state.current_sql()

        if not current_sql:
            raise ValueError(
                "Cannot revise SQL because "
                "no SQL query exists."
            )

        child_state.revised_sql = current_sql
        child_state.execution_error = None
        output = current_sql

    elif action == ActionType.TERMINATION:
        current_sql = child_state.current_sql()

        if not current_sql:
            raise ValueError(
                "Cannot terminate because "
                "no SQL query exists."
            )

        child_state.is_terminal = True
        output = current_sql

    child_state.add_reasoning_step(
        action=action,
        action_name=ACTION_NAMES[action],
        output=output,
    )

    return child_state


def test_single_rollout() -> None:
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

    terminal_nodes: list[MCTSNode] = []

    random_generator = random.Random(7)

    terminal_node, reward = run_single_rollout(
        root=root,
        terminal_nodes=terminal_nodes,
        action_executor=fake_rollout_executor,
        expansion_samples=3,
        expansion_temperature=0.8,
        simulation_temperature=0.8,
        max_simulation_steps=10,
        random_generator=random_generator,
    )

    print("=" * 70)
    print("SINGLE MCTS ROLLOUT")
    print("=" * 70)

    print(
        "Terminal reached:",
        terminal_node.is_terminal,
    )

    print(
        "Terminal depth:",
        terminal_node.depth,
    )

    print(
        "Path:",
        [
            action.value
            for action
            in terminal_node.get_path_actions()
        ],
    )

    print(
        "Reward:",
        reward,
    )

    print(
        "Terminal candidates:",
        len(terminal_nodes),
    )

    print("\nFinal SQL:")

    print(
        terminal_node.state.current_sql()
    )

    print(
        "\nExecution error:",
        terminal_node.state.execution_error,
    )

    print(
        "\nExecution result:",
        terminal_node.state.execution_result,
    )

    print("\nBackpropagation statistics:")

    for node in terminal_node.get_path_nodes():
        action_name = (
            node.action.value
            if node.action is not None
            else "ROOT"
        )

        print(
            f"{action_name}: "
            f"visits={node.visits}, "
            f"total_reward={node.total_reward:.3f}, "
            f"average_reward={node.average_reward:.3f}"
        )

    print("\nRoot expansion details:")

    print(
        "Total root children:",
        len(root.children),
    )

    for action in root.get_valid_actions():
        print(
            f"{action.value}: "
            f"{root.count_children_for_action(action)} "
            "children"
        )


if __name__ == "__main__":
    test_single_rollout()