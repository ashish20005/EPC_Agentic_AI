from copy import deepcopy

from app.alpha_sql.actions import (
    ACTION_NAMES,
    ActionType,
)
from app.alpha_sql.expansion import expand_action
from app.alpha_sql.node import MCTSNode
from app.alpha_sql.state import ReasoningState
from app.database.schema_reader import format_schema_for_llm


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

    print("=" * 70)
    print("DUPLICATE PRUNING TEST")
    print("=" * 70)

    print(
        "Requested samples:",
        3,
    )

    print(
        "Unique children created:",
        len(created_children),
    )

    print(
        "Total A2 children:",
        root.count_children_for_action(
            ActionType.SCHEMA_SELECTION
        ),
    )

    print("\nChild outputs:")

    for child in root.children:
        latest_step = child.state.reasoning_history[-1]

        print(
            f"Path="
            f"{[a.value for a in child.get_path_actions()]}, "
            f"output={latest_step.output}"
        )


if __name__ == "__main__":
    test_duplicate_pruning()