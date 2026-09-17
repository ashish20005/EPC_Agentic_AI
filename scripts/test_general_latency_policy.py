from __future__ import annotations

from app.alpha_sql import action_executor as executor
from app.alpha_sql.actions import ActionType
from app.alpha_sql.controller import (
    get_rollout_generation_temperatures,
)
from app.alpha_sql.state import ReasoningState


QUESTION = "Which projects have spent more than 80% of their approved budget?"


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
        executor.clear_intermediate_action_cache()
        executor.get_value_retrieval_context = (
            lambda state: "No relevant categorical values retrieved."
        )

        calls: list[dict] = []

        shared_response = """<A1>
REPHRASED_QUESTION:
Which projects have total expenses above 80 percent of approved budget?

CONDITIONS:
- None
</A1>
<A2>
TABLES:
- projects
- project_expenses

COLUMNS:
- projects.project_id
- projects.project_name
- projects.approved_budget
- project_expenses.project_id
- project_expenses.amount

RELATIONSHIPS:
- project_expenses.project_id = projects.project_id
</A2>
<A3>
FILTERS:
- None
</A3>
<A4>
FUNCTIONS:
- SUM(project_expenses.amount)
- GROUP BY projects.project_id, projects.project_name
- HAVING SUM(project_expenses.amount) > projects.approved_budget * 0.8
</A4>"""

        def fake_generate_chat_completion(**kwargs):
            calls.append(kwargs)
            if kwargs.get("request_label") == "PLAN":
                return shared_response
            return "SELECT 1"

        executor.generate_chat_completion = fake_generate_chat_completion

        state = make_state()

        # 1. One shared planner call must serve all A1-A4 actions.
        assert executor.prepare_shared_support_plan(state) is True

        outputs = {}
        for action in (
            ActionType.QUESTION_REPHRASING,
            ActionType.SCHEMA_SELECTION,
            ActionType.COLUMN_VALUE_IDENTIFICATION,
            ActionType.COLUMN_FUNCTION_IDENTIFICATION,
        ):
            outputs[action] = executor._generate_or_reuse_action_response(
                state=state,
                action=action,
                system_prompt="unused fallback system",
                user_prompt="unused fallback user",
                temperature=0.0,
                max_tokens=100,
            )

        plan_calls = [
            item for item in calls
            if item.get("request_label") == "PLAN"
        ]
        assert len(plan_calls) == 1, calls
        assert "REPHRASED_QUESTION:" in outputs[
            ActionType.QUESTION_REPHRASING
        ]
        assert "projects" in outputs[
            ActionType.SCHEMA_SELECTION
        ]
        assert "FILTERS:" in outputs[
            ActionType.COLUMN_VALUE_IDENTIFICATION
        ]
        assert "FUNCTIONS:" in outputs[
            ActionType.COLUMN_FUNCTION_IDENTIFICATION
        ]

        # 2. A5 must remain genuine and uncached.
        before = len(calls)
        for _ in range(2):
            executor._generate_or_reuse_action_response(
                state=state,
                action=ActionType.SQL_GENERATION,
                system_prompt="sql system",
                user_prompt="sql user",
                temperature=0.55,
                max_tokens=100,
            )
        assert len(calls) == before + 2

        # 3. Complex rollout 1-5 use convergence temperature.
        for rollout in range(1, 6):
            exp_t, sim_t = get_rollout_generation_temperatures(
                rollout_number=rollout,
                requested_rollouts=12,
                expansion_temperature=0.55,
                simulation_temperature=0.55,
            )
            assert exp_t == 0.25
            assert sim_t == 0.25

        # 4. Rollout 6+ restores normal diversity.
        exp_t, sim_t = get_rollout_generation_temperatures(
            rollout_number=6,
            requested_rollouts=12,
            expansion_temperature=0.55,
            simulation_temperature=0.55,
        )
        assert exp_t == 0.55
        assert sim_t == 0.55

        # 5. Simple 6-rollout searches are not forced into this phase.
        exp_t, sim_t = get_rollout_generation_temperatures(
            rollout_number=1,
            requested_rollouts=6,
            expansion_temperature=0.55,
            simulation_temperature=0.55,
        )
        assert exp_t == 0.55
        assert sim_t == 0.55

        print("General latency policy tests: 5/5 passed")

    finally:
        executor.generate_chat_completion = original_generate
        executor.get_value_retrieval_context = original_values
        executor.clear_intermediate_action_cache()


if __name__ == "__main__":
    main()
