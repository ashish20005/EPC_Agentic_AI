from __future__ import annotations

import time

from app.alpha_sql.controller import (
    MCTSSearchDeadlineExceeded,
    run_mcts_search,
)
from app.alpha_sql.state import ReasoningState
from app.api import alpha_sql_service as service
from app.llm import client as llm_client


def main() -> None:
    # ----------------------------------------------------------
    # 1. Expired controller deadline stops before MCTS/LLM work.
    # ----------------------------------------------------------
    state = ReasoningState(
        question="Show all projects",
        database_schema="projects(project_id, project_name)",
    )

    try:
        run_mcts_search(
            initial_state=state,
            number_of_rollouts=6,
            expansion_samples=1,
            max_simulation_steps=1,
            deadline_monotonic=time.perf_counter() - 1.0,
        )
    except MCTSSearchDeadlineExceeded:
        pass
    else:
        raise AssertionError(
            "Expired MCTS deadline must stop the search."
        )

    # ----------------------------------------------------------
    # 2. LLM request timeout is clamped by the search deadline.
    # ----------------------------------------------------------
    llm_client.clear_search_deadline()
    llm_client.set_search_deadline(
        time.perf_counter() + 2.0
    )
    effective = llm_client._effective_llm_timeout_seconds(
        120.0
    )
    assert 0.0 < effective <= 2.0
    llm_client.clear_search_deadline()

    # ----------------------------------------------------------
    # 3. Service timeout always releases the single-search lock.
    # ----------------------------------------------------------
    original_unlocked = service._run_alpha_sql_search_unlocked
    original_timeout_env = service.get_float_environment_value

    def fake_timeout(*args, **kwargs):
        raise MCTSSearchDeadlineExceeded(
            "test timeout"
        )

    def fake_env(name: str, default):
        if name == "ALPHA_SQL_BACKEND_TIMEOUT_SECONDS":
            return 1.0
        return original_timeout_env(name, default)

    service._run_alpha_sql_search_unlocked = fake_timeout
    service.get_float_environment_value = fake_env

    try:
        try:
            service.run_alpha_sql_search(
                "test question"
            )
        except service.AlphaSQLSearchTimeoutError:
            pass
        else:
            raise AssertionError(
                "Service must expose a clean timeout error."
            )

        # If the timeout path leaked the lock, this acquire would fail.
        acquired = service._ALPHA_SQL_SEARCH_LOCK.acquire(
            blocking=False
        )
        assert acquired, "Search lock was not released after timeout."
        service._ALPHA_SQL_SEARCH_LOCK.release()

    finally:
        service._run_alpha_sql_search_unlocked = original_unlocked
        service.get_float_environment_value = original_timeout_env
        llm_client.clear_search_deadline()

    print("Backend timeout policy tests: 3/3 passed")


if __name__ == "__main__":
    main()
