from app.alpha_sql.actions import (
    ACTION_NAMES,
    START_STATE,
    ActionType,
    get_valid_next_actions,
)


def print_actions(
    previous_action: ActionType | str,
    used_actions: set[ActionType],
) -> None:
    actions = get_valid_next_actions(
        previous_action=previous_action,
        used_actions=used_actions,
    )

    print(f"Previous action: {previous_action}")
    print(
        "Used actions:",
        [action.value for action in used_actions],
    )

    print("Valid next actions:")

    for action in actions:
        print(
            f"- {action.value}: "
            f"{ACTION_NAMES[action]}"
        )

    print("-" * 60)


def test_action_transitions() -> None:
    print_actions(
        previous_action=START_STATE,
        used_actions=set(),
    )

    print_actions(
        previous_action=ActionType.SCHEMA_SELECTION,
        used_actions={
            ActionType.SCHEMA_SELECTION,
        },
    )

    print_actions(
        previous_action=(
            ActionType.COLUMN_VALUE_IDENTIFICATION
        ),
        used_actions={
            ActionType.SCHEMA_SELECTION,
            ActionType.COLUMN_VALUE_IDENTIFICATION,
        },
    )

    print_actions(
        previous_action=ActionType.SQL_GENERATION,
        used_actions={
            ActionType.SCHEMA_SELECTION,
            ActionType.SQL_GENERATION,
        },
    )

    print_actions(
        previous_action=ActionType.SQL_REVISION,
        used_actions={
            ActionType.SCHEMA_SELECTION,
            ActionType.SQL_GENERATION,
            ActionType.SQL_REVISION,
        },
    )


if __name__ == "__main__":
    test_action_transitions()