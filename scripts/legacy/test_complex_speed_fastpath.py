from __future__ import annotations

import time

from app.alpha_sql import action_executor as action_executor_module
from app.alpha_sql.action_executor import execute_action
from app.alpha_sql.controller import run_mcts_search
from app.alpha_sql.query_planner import build_canonical_sql_candidates, build_query_plan
from app.alpha_sql.state import ReasoningState
from app.database.schema_reader import format_schema_for_llm


QUESTIONS = [
    "Which project has the highest total expenses, and how much of its approved budget has already been spent as a percentage?",
    "For each project, show the approved budget, total recorded expenses, remaining budget, and percentage of the approved budget already spent. Order the projects from highest percentage spent to lowest.",
    "Which materials have not been fully delivered? Show the project name, purchase order number, vendor name, material name, ordered quantity, delivered quantity, remaining quantity, and delivery status.",
]


def fail_if_llm_is_called(*args, **kwargs) -> str:
    raise AssertionError(
        "The local LLM was called for a recognized complex fast-path question."
    )


def main() -> None:
    original_generate = action_executor_module.generate_chat_completion
    action_executor_module.generate_chat_completion = fail_if_llm_is_called

    try:
        schema = format_schema_for_llm()

        for question in QUESTIONS:
            plan = build_query_plan(question)
            canonical = build_canonical_sql_candidates(question)
            assert len(canonical) == 3, (
                f"{plan.kind}: expected three real canonical SQL candidates"
            )

            initial_state = ReasoningState(
                question=question,
                database_schema=schema,
            )

            started = time.perf_counter()
            result = run_mcts_search(
                initial_state=initial_state,
                action_executor=execute_action,
                number_of_rollouts=12,
                expansion_samples=3,
                random_seed=7,
            )
            elapsed = time.perf_counter() - started

            assert len(result.rollout_results) == 12
            assert len(result.ranked_candidates) >= 3, (
                f"{plan.kind}: expected at least three HITL candidates"
            )

            top_three = result.ranked_candidates[:3]
            assert all(candidate.execution_error is None for candidate in top_three)
            assert all(candidate.reward > 0 for candidate in top_three)

            print(
                f"PASS | {plan.kind} | 12 rollouts | "
                f"3 HITL candidates | {elapsed:.2f}s | 0 LLM calls"
            )

    finally:
        action_executor_module.generate_chat_completion = original_generate

    print("Complex fast-path integration benchmark: 3/3 passed")


if __name__ == "__main__":
    main()