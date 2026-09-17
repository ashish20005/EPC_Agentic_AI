from __future__ import annotations

import inspect
from types import SimpleNamespace

from app.alpha_sql import action_executor, controller
from app.alpha_sql.actions import ActionType
from app.llm.client import generate_chat_completion


def _fake_state(sql: str, rows: list[list[object]], quality: float = 1.0):
    class FakeState:
        execution_error = None
        execution_result = {
            "success": True,
            "semantic_success": True,
            "semantic_errors": [],
            "value_grounding_success": True,
            "value_grounding_errors": [],
            "semantic_quality_score": quality,
            "columns": ["answer"],
            "rows": rows,
        }

        def current_sql(self) -> str:
            return sql

    return FakeState()


def main() -> None:
    # Adaptive 6/12-rollout runtime must not burst three A5 siblings at once.
    assert controller.get_runtime_expansion_samples(
        "What are the names of all vendors?",
        configured_samples=3,
        number_of_rollouts=6,
    ) == 1
    assert controller.get_runtime_expansion_samples(
        "Which project has spent the highest percentage of its approved budget?",
        configured_samples=3,
        number_of_rollouts=12,
    ) == 1
    print("PASS | adaptive MCTS A5 fan-out capped at 1")

    # Token ceilings are output limits, not timeouts.
    assert action_executor.get_action_generation_settings(
        ActionType.QUESTION_REPHRASING, 0.8
    ) == (0.0, 64)
    a5_temp, a5_tokens = action_executor.get_action_generation_settings(
        ActionType.SQL_GENERATION, 0.8
    )
    assert a5_temp <= 0.55
    assert a5_tokens == 200
    print("PASS | compact action token ceilings enabled")

    # LLM client profiling label must be optional/backward compatible.
    signature = inspect.signature(generate_chat_completion)
    assert "request_label" in signature.parameters
    assert signature.parameters["request_label"].default is None
    print("PASS | per-action LLM timing labels enabled")

    # Early stop: 3/5 high-quality validated results agree, using at least
    # two distinct SQL formulations that return the same exact DB answer.
    original_validator = controller.is_valid_terminal_node
    controller.is_valid_terminal_node = lambda node: True
    try:
        matching_rows = [["Project Delta", 74.4286]]
        nodes = [
            SimpleNamespace(state=_fake_state(
                "SELECT project_name, 74.4286 AS percentage_spent FROM projects WHERE project_id=4",
                matching_rows,
            )),
            SimpleNamespace(state=_fake_state(
                "WITH x AS (SELECT 'Project Delta' AS project_name, 74.4286 AS percentage_spent) SELECT * FROM x",
                matching_rows,
            )),
            SimpleNamespace(state=_fake_state(
                "SELECT project_name, 74.4286 AS percentage_spent FROM projects WHERE project_id=4",
                matching_rows,
            )),
            SimpleNamespace(state=_fake_state("SELECT 1", [["Other", 1.0]])),
            SimpleNamespace(state=_fake_state("SELECT 2", [["Different", 2.0]])),
        ]
        should_stop, reason = controller.should_stop_complex_search_early(
            nodes,
            completed_rollouts=5,
            requested_rollouts=12,
        )
        assert should_stop, reason
        print(f"PASS | grounded consensus early-stop works | {reason}")

        disagreement = [
            SimpleNamespace(state=_fake_state(f"SELECT {i}", [[i]]))
            for i in range(5)
        ]
        should_stop, _ = controller.should_stop_complex_search_early(
            disagreement,
            completed_rollouts=5,
            requested_rollouts=12,
        )
        assert not should_stop
        print("PASS | disagreement keeps full MCTS search running")
    finally:
        controller.is_valid_terminal_node = original_validator

    print("\nAll latency-v7 policy checks passed.")


if __name__ == "__main__":
    main()