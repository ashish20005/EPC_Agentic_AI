from enum import Enum


class ActionType(str, Enum):
    """
    SQL reasoning actions defined by Alpha-SQL.
    """

    QUESTION_REPHRASING = "A1"
    SCHEMA_SELECTION = "A2"
    COLUMN_VALUE_IDENTIFICATION = "A3"
    COLUMN_FUNCTION_IDENTIFICATION = "A4"
    SQL_GENERATION = "A5"
    SQL_REVISION = "A6"
    TERMINATION = "A7"


START_STATE = "START"


ACTION_NAMES = {
    ActionType.QUESTION_REPHRASING: "Question Rephrasing",
    ActionType.SCHEMA_SELECTION: "Schema Selection",
    ActionType.COLUMN_VALUE_IDENTIFICATION: (
        "Column Value Identification"
    ),
    ActionType.COLUMN_FUNCTION_IDENTIFICATION: (
        "Column Function Identification"
    ),
    ActionType.SQL_GENERATION: "SQL Generation",
    ActionType.SQL_REVISION: "SQL Revision",
    ActionType.TERMINATION: "Termination",
}


# Support actions keep a fixed order, A1 -> A2 -> A3 -> A4, and each one is
# optional: a path may skip any of them but never goes back to an earlier one
# (A3 -> A2 is not allowed). This deliberately narrows the paper's Table 1,
# where A2-A4 may appear in any order, so the 12-rollout search spreads over
# 16 support paths instead of 32 and reuses more cached path-conditioned
# support outputs. Every path still ends in A5 -> (A6) -> A7.
VALID_TRANSITIONS = {
    START_STATE: [
        ActionType.QUESTION_REPHRASING,
        ActionType.SCHEMA_SELECTION,
        ActionType.COLUMN_VALUE_IDENTIFICATION,
        ActionType.COLUMN_FUNCTION_IDENTIFICATION,
        ActionType.SQL_GENERATION,
    ],
    ActionType.QUESTION_REPHRASING: [
        ActionType.SCHEMA_SELECTION,
        ActionType.COLUMN_VALUE_IDENTIFICATION,
        ActionType.COLUMN_FUNCTION_IDENTIFICATION,
        ActionType.SQL_GENERATION,
    ],
    ActionType.SCHEMA_SELECTION: [
        ActionType.COLUMN_VALUE_IDENTIFICATION,
        ActionType.COLUMN_FUNCTION_IDENTIFICATION,
        ActionType.SQL_GENERATION,
    ],
    ActionType.COLUMN_VALUE_IDENTIFICATION: [
        ActionType.COLUMN_FUNCTION_IDENTIFICATION,
        ActionType.SQL_GENERATION,
    ],
    ActionType.COLUMN_FUNCTION_IDENTIFICATION: [
        ActionType.SQL_GENERATION,
    ],
    ActionType.SQL_GENERATION: [
        ActionType.SQL_REVISION,
        ActionType.TERMINATION,
    ],
    ActionType.SQL_REVISION: [
        ActionType.TERMINATION,
    ],
    ActionType.TERMINATION: [],
}


def get_valid_next_actions(
    previous_action: ActionType | str,
    used_actions: set[ActionType],
) -> list[ActionType]:
    """
    Return valid next actions while ensuring that
    each action appears only once in a trajectory.
    """

    possible_actions = VALID_TRANSITIONS.get(
        previous_action,
        [],
    )

    return [
        action
        for action in possible_actions
        if action not in used_actions
    ]