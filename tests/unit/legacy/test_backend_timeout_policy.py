"""
Ported from scripts/test_backend_timeout_policy.py (plan step 0.7).

Checks search deadlines: expired MCTS deadline stops, LLM timeout is clamped, service timeout releases the lock.
"""

from __future__ import annotations

import time

import pytest

from app.alpha_sql.controller import (
    MCTSSearchDeadlineExceeded,
    run_mcts_search,
)
from app.alpha_sql.state import ReasoningState
from app.api import alpha_sql_service as service
from app.llm import client as llm_client

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def _clear_llm_deadline():
    llm_client.clear_search_deadline()
    yield
    llm_client.clear_search_deadline()


def test_expired_controller_deadline_stops_before_mcts_work() -> None:
    state = ReasoningState(
        question="Show all projects",
        database_schema="projects(project_id, project_name)",
    )

    with pytest.raises(MCTSSearchDeadlineExceeded):
        run_mcts_search(
            initial_state=state,
            number_of_rollouts=6,
            expansion_samples=1,
            max_simulation_steps=1,
            deadline_monotonic=time.perf_counter() - 1.0,
        )


def test_llm_request_timeout_is_clamped_by_search_deadline() -> None:
    llm_client.set_search_deadline(
        time.perf_counter() + 2.0
    )
    effective = llm_client._effective_llm_timeout_seconds(
        120.0
    )
    assert 0.0 < effective <= 2.0


def test_service_timeout_releases_single_search_lock(monkeypatch) -> None:
    original_timeout_env = service.get_float_environment_value

    def fake_timeout(*args, **kwargs):
        raise MCTSSearchDeadlineExceeded(
            "test timeout"
        )

    def fake_env(name: str, default):
        if name == "ALPHA_SQL_BACKEND_TIMEOUT_SECONDS":
            return 1.0
        return original_timeout_env(name, default)

    monkeypatch.setattr(service, "_run_alpha_sql_search_unlocked", fake_timeout)
    monkeypatch.setattr(service, "get_float_environment_value", fake_env)

    # Service must expose a clean timeout error.
    with pytest.raises(service.AlphaSQLSearchTimeoutError):
        service.run_alpha_sql_search(
            "test question"
        )

    # If the timeout path leaked the lock, this acquire would fail.
    acquired = service._ALPHA_SQL_SEARCH_LOCK.acquire(
        blocking=False
    )
    assert acquired, "Search lock was not released after timeout."
    service._ALPHA_SQL_SEARCH_LOCK.release()
