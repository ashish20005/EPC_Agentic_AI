from copy import deepcopy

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


sample_counters: dict[ActionType, int] = {}


def fake_action_executor(
    state: ReasoningState,
    action: ActionType,
    temperature: float,
) -> ReasoningState:
    """
    Simulate different LLM outputs without calling
    the real model.
    """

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
        action_executor=fake_action_executor,
    )

    print("=" * 70)
    print("EXPANSION RESULT")
    print("=" * 70)

    print(
        "Children created:",
        len(created_children),
    )

    print(
        "Total root children:",
        len(root.children),
    )

    for action in root.get_valid_actions():
        count = root.count_children_for_action(
            action
        )

        print(
            f"{action.value}: {count} children"
        )

    print(
        "\nActions still needing samples:",
        [
            action.value
            for action
            in root.get_actions_needing_samples(3)
        ],
    )

    print(
        "Fully expanded for target:",
        root.is_expanded_for_sample_target(3),
    )

    print("\nChild details:")

    for child in root.children:
        latest_step = (
            child.state.reasoning_history[-1]
        )

        print(
            f"Path={[a.value for a in child.get_path_actions()]}, "
            f"output={latest_step.output}"
        )


if __name__ == "__main__":
    test_expansion()