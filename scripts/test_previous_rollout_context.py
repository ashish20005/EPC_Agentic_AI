from __future__ import annotations

import threading

from app.alpha_sql import action_executor as executor
from app.alpha_sql import wrench_contract
from app.alpha_sql.actions import ActionType
from app.alpha_sql.controller import (
    RolloutResult,
    build_previous_rollouts_prompt,
)
from app.alpha_sql.node import MCTSNode
from app.alpha_sql.rollout_memory import (
    clear_previous_rollouts_prompt,
    get_previous_rollouts_prompt,
    set_previous_rollouts_prompt,
)
from app.alpha_sql.state import ReasoningState


VALID_SQL = "SELECT project_name FROM projects"
FAILED_SQL = "SELECT name FROM vendor"


def make_rollout(
    number: int,
    sql: str | None,
    *,
    valid: bool,
    error: str | None = None,
) -> RolloutResult:
    state = ReasoningState(question="List projects", database_schema="projects(project_name)")
    state.generated_sql = sql
    state.is_terminal = True
    if valid:
        state.execution_result = {"success": True, "row_count": 4, "rows": []}
    else:
        state.execution_error = error
        state.execution_result = {"success": False, "row_count": 0, "rows": []}
    return RolloutResult(
        rollout_number=number,
        terminal_node=MCTSNode(state=state),
        provisional_reward=1.0 if valid else 0.0,
    )


def test_summary_lists_outcomes_and_groups_equal_sql():
    prompt = build_previous_rollouts_prompt(
        [
            make_rollout(1, VALID_SQL, valid=True),
            make_rollout(2, FAILED_SQL, valid=False, error="no such table: vendor"),
            make_rollout(3, VALID_SQL + ";", valid=True),
        ]
    )

    assert prompt.startswith("PREVIOUS ROLLOUT RESULTS")
    assert "- R2 | FAILED | no such table: vendor" in prompt
    assert "- R1, R3 | VALID | rows=4" in prompt
    assert prompt.count(VALID_SQL) == 1
    assert "Do not repeat a FAILED SQL" in prompt


def test_summary_is_empty_before_the_first_round():
    assert build_previous_rollouts_prompt([]) is None


def test_summary_keeps_only_recent_distinct_entries():
    rollouts = [
        make_rollout(n, f"SELECT {n} FROM projects", valid=True)
        for n in range(1, 10)
    ]

    prompt = build_previous_rollouts_prompt(rollouts)

    assert "- R3 |" not in prompt
    assert "- R4 |" in prompt and "- R9 |" in prompt


def test_memory_is_per_thread():
    seen: list[str | None] = []
    set_previous_rollouts_prompt("main thread summary")
    thread = threading.Thread(target=lambda: seen.append(get_previous_rollouts_prompt()))
    thread.start()
    thread.join()

    assert seen == [None]
    assert get_previous_rollouts_prompt() == "main thread summary"
    clear_previous_rollouts_prompt()
    assert get_previous_rollouts_prompt() is None


def test_wrench_prompt_shows_memory_to_a5_and_guidance_to_all():
    original_values = executor.get_value_retrieval_context
    original_contract = executor.get_state_semantic_contract

    class Contract:
        def to_prompt(self):
            return "contract"

    try:
        executor.get_value_retrieval_context = lambda state: "none"
        executor.get_state_semantic_contract = lambda state: Contract()
        state = ReasoningState(question="List projects", database_schema="projects(project_name)")
        state.add_reasoning_step(
            action=ActionType.QUESTION_REPHRASING,
            action_name="Grounded recovery guidance",
            output="RECOVERY MODE. Re-check join keys.",
        )
        set_previous_rollouts_prompt("PREVIOUS ROLLOUT RESULTS (x):\n- R1 | VALID")

        a5_prompt = wrench_contract.build_prompt(state, ActionType.SQL_GENERATION)
        a6_prompt = wrench_contract.build_prompt(state, ActionType.SQL_REVISION)

        assert "PREVIOUS ROLLOUT RESULTS" in a5_prompt
        assert "PREVIOUS ROLLOUT RESULTS" not in a6_prompt
        assert "ADDITIONAL GUIDANCE:\nRECOVERY MODE." in a5_prompt
        assert "ADDITIONAL GUIDANCE:\nRECOVERY MODE." in a6_prompt
        # The recovery note is guidance, not an A1 step on the path.
        assert "ROOT (no support actions yet)" in a5_prompt
    finally:
        clear_previous_rollouts_prompt()
        executor.get_value_retrieval_context = original_values
        executor.get_state_semantic_contract = original_contract


if __name__ == "__main__":
    for test in (
        test_summary_lists_outcomes_and_groups_equal_sql,
        test_summary_is_empty_before_the_first_round,
        test_summary_keeps_only_recent_distinct_entries,
        test_memory_is_per_thread,
        test_wrench_prompt_shows_memory_to_a5_and_guidance_to_all,
    ):
        test()
    print("Previous rollout context tests: 5/5 passed")
