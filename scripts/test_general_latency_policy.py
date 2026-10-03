from __future__ import annotations

from app.alpha_sql import action_executor as executor
from app.alpha_sql.actions import ActionType
from app.alpha_sql.controller import (
    get_rollout_generation_temperatures,
)
from app.alpha_sql.state import ReasoningState


QUESTION = "Which projects have spent more than 80% of their approved budget?"

SUPPORT_ACTIONS = (
    ActionType.QUESTION_REPHRASING,
    ActionType.SCHEMA_SELECTION,
    ActionType.COLUMN_VALUE_IDENTIFICATION,
    ActionType.COLUMN_FUNCTION_IDENTIFICATION,
)


def make_state() -> ReasoningState:
    return ReasoningState(
        question=QUESTION,
        database_schema=(
            "projects(project_id, project_name, approved_budget)\n"
            "project_expenses(expense_id, project_id, amount)"
        ),
    )


def main() -> None:
    original_generate = executor.generate_chat_completion
    original_values = executor.get_value_retrieval_context

    try:
        executor.get_value_retrieval_context = (
            lambda state: "No relevant categorical values retrieved."
        )

        calls: list[dict] = []

        def fake_generate_chat_completion(**kwargs):
            calls.append(kwargs)
            label = kwargs.get("request_label")
            return {
                "A1": "REPHRASED_QUESTION:\nsample\n\nCONDITIONS:\n- None",
                "A2": "TABLES:\n- projects\n- project_expenses",
                "A3": "FILTERS:\n- None",
                "A4": "FUNCTIONS:\n- SUM(project_expenses.amount)",
            }.get(label, "SELECT 1")

        executor.generate_chat_completion = fake_generate_chat_completion

        # 1. A1-A4 are genuine LLM actions: every execution is a fresh call
        #    at the rollout temperature, never served from a shared plan.
        for temperature in (0.25, 0.55):
            for action in SUPPORT_ACTIONS:
                before = len(calls)
                for _ in range(2):
                    executor.execute_action(make_state(), action, temperature)
                action_calls = [
                    item for item in calls[before:]
                    if item.get("request_label") == action.value
                ]
                assert len(action_calls) == 2, (action, calls[before:])
                assert all(
                    item["temperature"] == temperature
                    for item in action_calls
                ), action_calls
        assert not any(
            item.get("request_label") == "PLAN" for item in calls
        )

        # 2. A2-A4 see the earlier reasoning steps on their own path.
        state = executor.execute_action(
            make_state(),
            ActionType.QUESTION_REPHRASING,
            0.25,
        )
        before = len(calls)
        executor.execute_action(state, ActionType.SCHEMA_SELECTION, 0.25)
        a2_prompt = calls[before]["messages"][1]["content"]
        assert "PREVIOUS REASONING STEPS ON THIS PATH:" in a2_prompt
        assert "A1 - Question Rephrasing:" in a2_prompt

        # 3. Temperatures stay inside the fixed schedule's 0.55 cap.
        for action in SUPPORT_ACTIONS:
            temperature, _ = executor.get_action_generation_settings(
                action, 0.9
            )
            assert temperature == 0.55
        assert executor.get_action_generation_settings(
            ActionType.SQL_REVISION, 0.55
        )[0] == 0.0

        # 4. R1-R6 use 0.25, R7-R12 use 0.55.
        for rollout in range(1, 13):
            exp_t, sim_t = get_rollout_generation_temperatures(
                rollout_number=rollout,
                requested_rollouts=12,
                expansion_temperature=0.55,
                simulation_temperature=0.55,
            )
            expected = 0.25 if rollout <= 6 else 0.55
            assert exp_t == sim_t == expected, (rollout, exp_t)

        print("General latency policy tests: 4/4 passed")

    finally:
        executor.generate_chat_completion = original_generate
        executor.get_value_retrieval_context = original_values


if __name__ == "__main__":
    main()
