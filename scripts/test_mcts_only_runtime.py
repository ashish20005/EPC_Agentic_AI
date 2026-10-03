from __future__ import annotations

from pathlib import Path


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def read(relative_path: str) -> str:
    return (project_root() / relative_path).read_text(encoding="utf-8")


def main() -> None:
    controller = read("app/alpha_sql/controller.py")
    action_executor = read("app/alpha_sql/action_executor.py")
    chat = read("app/api/chat.py")

    forbidden_runtime_markers = [
        "build_canonical_sql_candidates",
        "add_structured_planner_candidates",
        "build_planner_terminal_node",
        "_next_canonical_sql",
        "_build_fastpath_intermediate_output",
        "[AlphaSQL fast-path]",
        "build_project_expense_vendor_projection_sql",
        "build_schema_wide_column_lookup_sql",
        "build_schema_wide_column_lookup_statements",
        "[AlphaSQL SQL deterministic]",
    ]

    combined_runtime = controller + "\n" + action_executor

    for marker in forbidden_runtime_markers:
        assert marker not in combined_runtime, (
            f"Instant/canonical runtime marker still present: {marker}"
        )

    assert "DEFAULT_NUMBER_OF_ROLLOUTS = 12" in controller
    assert "run_single_rollout(" in controller
    assert "run_recovery_until_confident(" in controller
    assert "generate_chat_completion(" in action_executor
    assert "ActionType.SQL_GENERATION" in action_executor
    assert "should_run_mcts=True" in chat
    assert "looks_like_epc_database_query" in chat

    print("PASS | no canonical/prewritten SQL runtime path")
    print("PASS | 12-rollout MCTS retained")
    print("PASS | genuine LLM recovery retained")
    print("PASS | Qwen action-model SQL generation retained")
    print("PASS | obvious EPC database requests route to MCTS")


if __name__ == "__main__":
    main()