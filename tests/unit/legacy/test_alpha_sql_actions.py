"""
Ported from scripts/test_alpha_sql_actions.py (plan step 0.7).

Checks the A1-A7 action transition table (which actions may follow which).

The script only printed the transitions. The expected lists below are the
values it printed in the 2026-10-03 baseline run.
"""

import pytest

from app.alpha_sql.actions import (
    ACTION_NAMES,
    START_STATE,
    ActionType,
    get_valid_next_actions,
)

pytestmark = pytest.mark.unit


def valid_next(previous_action, used_actions) -> list[str]:
    actions = get_valid_next_actions(
        previous_action=previous_action,
        used_actions=used_actions,
    )
    # The script printed ACTION_NAMES[action] for each one, so every
    # returned action must have a display name.
    for action in actions:
        assert action in ACTION_NAMES
    return [action.value for action in actions]


def test_action_transitions() -> None:
    assert valid_next(
        previous_action=START_STATE,
        used_actions=set(),
    ) == ["A1", "A2", "A3", "A4", "A5"]

    assert valid_next(
        previous_action=ActionType.SCHEMA_SELECTION,
        used_actions={
            ActionType.SCHEMA_SELECTION,
        },
    ) == ["A3", "A4", "A5"]

    assert valid_next(
        previous_action=(
            ActionType.COLUMN_VALUE_IDENTIFICATION
        ),
        used_actions={
            ActionType.SCHEMA_SELECTION,
            ActionType.COLUMN_VALUE_IDENTIFICATION,
        },
    ) == ["A4", "A5"]

    assert valid_next(
        previous_action=ActionType.SQL_GENERATION,
        used_actions={
            ActionType.SCHEMA_SELECTION,
            ActionType.SQL_GENERATION,
        },
    ) == ["A6", "A7"]

    assert valid_next(
        previous_action=ActionType.SQL_REVISION,
        used_actions={
            ActionType.SCHEMA_SELECTION,
            ActionType.SQL_GENERATION,
            ActionType.SQL_REVISION,
        },
    ) == ["A7"]
