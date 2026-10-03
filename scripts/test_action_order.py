from __future__ import annotations

from app.alpha_sql.actions import START_STATE, ActionType, get_valid_next_actions


A1, A2, A3, A4, A5, A6, A7 = (
    ActionType.QUESTION_REPHRASING,
    ActionType.SCHEMA_SELECTION,
    ActionType.COLUMN_VALUE_IDENTIFICATION,
    ActionType.COLUMN_FUNCTION_IDENTIFICATION,
    ActionType.SQL_GENERATION,
    ActionType.SQL_REVISION,
    ActionType.TERMINATION,
)
SUPPORT_ORDER = [A1, A2, A3, A4]


def all_complete_paths() -> list[list[ActionType]]:
    """Enumerate every path the transition table allows, start to A7."""

    complete: list[list[ActionType]] = []

    def walk(previous, path):
        next_actions = get_valid_next_actions(previous, set(path))
        if not next_actions:
            complete.append(path)
            return
        for action in next_actions:
            walk(action, path + [action])

    walk(START_STATE, [])
    return complete


def test_every_path_generates_sql_and_terminates():
    for path in all_complete_paths():
        assert path[-1] == A7, path
        assert A5 in path, path
        assert path.index(A5) < path.index(A7), path


def test_support_actions_are_always_in_order():
    for path in all_complete_paths():
        support = [action for action in path if action in SUPPORT_ORDER]
        assert support == sorted(support, key=SUPPORT_ORDER.index), path


def test_each_support_action_is_optional():
    support_prefixes = {
        tuple(action for action in path if action in SUPPORT_ORDER)
        for path in all_complete_paths()
    }

    # Every ordered subset of A1-A4 (2^4 = 16), including skipping all.
    assert len(support_prefixes) == 16
    assert () in support_prefixes
    assert (A1, A2, A3, A4) in support_prefixes


def test_backwards_steps_are_not_allowed():
    assert A2 not in get_valid_next_actions(A3, {A3})
    assert A3 not in get_valid_next_actions(A4, {A4})
    assert get_valid_next_actions(A4, {A4}) == [A5]
