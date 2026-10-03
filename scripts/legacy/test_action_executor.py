from app.alpha_sql.action_executor import execute_action
from app.alpha_sql.actions import ActionType
from app.alpha_sql.state import ReasoningState
from app.database.schema_reader import format_schema_for_llm


QUESTION = (
    "Show all active projects ordered by approved budget."
)


def print_state(
    title: str,
    state: ReasoningState,
) -> None:
    """
    Print the latest Alpha-SQL reasoning state.
    """

    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)

    latest_step = (
        state.reasoning_history[-1]
        if state.reasoning_history
        else None
    )

    if latest_step:
        print(
            f"Action: {latest_step.action.value} - "
            f"{latest_step.action_name}"
        )

        print("\nOutput:")
        print(latest_step.output)

    print("\nCurrent SQL:")
    print(state.current_sql())

    print("\nExecution:")
    print(state.execution_result)

    print("\nExecution or semantic error:")
    print(state.execution_error)


def test_action_executor() -> None:
    """
    Execute one complete Alpha-SQL reasoning path.

    If A5 produces SQL that fails either database
    execution or semantic validation, A6 is forced
    before termination.
    """

    schema = format_schema_for_llm()

    state = ReasoningState(
        question=QUESTION,
        database_schema=schema,
    )

    state = execute_action(
        state=state,
        action=ActionType.QUESTION_REPHRASING,
        temperature=0.0,
    )

    print_state(
        "AFTER A1",
        state,
    )

    state = execute_action(
        state=state,
        action=ActionType.SCHEMA_SELECTION,
        temperature=0.0,
    )

    print_state(
        "AFTER A2",
        state,
    )

    state = execute_action(
        state=state,
        action=ActionType.COLUMN_VALUE_IDENTIFICATION,
        temperature=0.0,
    )

    print_state(
        "AFTER A3",
        state,
    )

    state = execute_action(
        state=state,
        action=ActionType.COLUMN_FUNCTION_IDENTIFICATION,
        temperature=0.0,
    )

    print_state(
        "AFTER A4",
        state,
    )

    state = execute_action(
        state=state,
        action=ActionType.SQL_GENERATION,
        temperature=0.0,
    )

    print_state(
        "AFTER A5",
        state,
    )

    # Force A6 when SQL fails either:
    # - database execution
    # - semantic validation
    if state.execution_error:
        print(
            "\nA5 failed validation. "
            "Forcing A6 SQL Revision."
        )

        state = execute_action(
            state=state,
            action=ActionType.SQL_REVISION,
            temperature=0.0,
        )

        print_state(
            "AFTER A6",
            state,
        )

    else:
        print(
            "\nA5 passed database and semantic "
            "validation. A6 is not required."
        )

    state = execute_action(
        state=state,
        action=ActionType.TERMINATION,
        temperature=0.0,
    )

    print_state(
        "AFTER A7",
        state,
    )

    print(
        "\nTerminal state:",
        state.is_terminal,
    )


if __name__ == "__main__":
    test_action_executor()