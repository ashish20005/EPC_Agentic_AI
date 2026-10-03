"""
Ported from scripts/test_alpha_sql_api.py (plan step 0.7).

Checks the /alpha-sql/search and /alpha-sql/select endpoints end to end with a fake MCTS executor.

The script only printed the responses. The checks below pin the values it
printed in the baseline run that do not depend on worker count (the baseline
ran 3 parallel workers; the harness runs 1). The route's search function is
replaced with ``monkeypatch`` (same attribute the script patched) and the
script's module-level SQL counter is now created fresh per test.
"""

from copy import deepcopy
from uuid import uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.alpha_sql.actions import (
    ACTION_NAMES,
    ActionType,
)
from app.alpha_sql.controller import (
    run_mcts_search,
)
from app.alpha_sql.state import ReasoningState
from app.api import alpha_sql_routes
from app.api.alpha_sql_schemas import (
    AlphaSQLSearchResponse,
    CandidateResponse,
)
from app.api.alpha_sql_store import (
    clear_searches,
    save_search,
)
from app.database.schema_reader import (
    format_schema_for_llm,
)

pytestmark = pytest.mark.integration


SQL_OPTIONS = [
    (
        "SELECT project_name, approved_budget "
        "FROM projects "
        "WHERE project_status = 'Active' "
        "ORDER BY approved_budget DESC;"
    ),
    (
        "SELECT project_name, approved_budget "
        "FROM projects "
        "WHERE project_status = \"Active\" "
        "ORDER BY approved_budget DESC;"
    ),
    (
        "SELECT project_name "
        "FROM projects "
        "WHERE project_status = 'Active';"
    ),
]


CORRECT_RESULT = [
    {
        "project_name": "Project Alpha",
        "approved_budget": 5000000,
    },
    {
        "project_name": "Project Beta",
        "approved_budget": 3500000,
    },
]


PARTIAL_RESULT = [
    {
        "project_name": "Project Alpha",
    },
    {
        "project_name": "Project Beta",
    },
]


def make_fake_api_executor():
    """
    Fake executor used only for API testing.
    """

    sql_counter = 0

    def fake_api_executor(
        state: ReasoningState,
        action: ActionType,
        temperature: float,
    ) -> ReasoningState:
        nonlocal sql_counter

        child_state = deepcopy(state)

        output = (
            f"Simulated {ACTION_NAMES[action]} "
            f"at temperature {temperature}"
        )

        if action == ActionType.QUESTION_REPHRASING:
            child_state.rephrased_question = (
                "List active projects ordered by "
                "approved budget descending."
            )

        elif action == ActionType.SCHEMA_SELECTION:
            child_state.selected_schema = (
                "projects(project_name, "
                "approved_budget, project_status)"
            )

        elif (
            action
            == ActionType.COLUMN_VALUE_IDENTIFICATION
        ):
            child_state.identified_values = (
                "projects.project_status = 'Active'"
            )

        elif (
            action
            == ActionType.COLUMN_FUNCTION_IDENTIFICATION
        ):
            child_state.identified_functions = (
                "ORDER BY approved_budget DESC"
            )

        elif action == ActionType.SQL_GENERATION:
            candidate_index = (
                sql_counter % len(SQL_OPTIONS)
            )

            sql_counter += 1

            sql = SQL_OPTIONS[candidate_index]

            child_state.generated_sql = sql
            child_state.execution_error = None
            output = sql

            if candidate_index in (0, 1):
                child_state.execution_result = (
                    CORRECT_RESULT
                )

            else:
                child_state.execution_result = (
                    PARTIAL_RESULT
                )

        elif action == ActionType.SQL_REVISION:
            current_sql = child_state.current_sql()

            if current_sql is None:
                raise ValueError(
                    "No SQL is available for revision."
                )

            child_state.revised_sql = current_sql
            output = current_sql

        elif action == ActionType.TERMINATION:
            current_sql = child_state.current_sql()

            if current_sql is None:
                raise ValueError(
                    "No SQL is available for termination."
                )

            child_state.is_terminal = True
            output = current_sql

        child_state.add_reasoning_step(
            action=action,
            action_name=ACTION_NAMES[action],
            output=output,
        )

        return child_state

    return fake_api_executor


def fake_search_service(
    question: str,
) -> AlphaSQLSearchResponse:
    """
    Run the controller with the fake executor
    and store the result.
    """

    initial_state = ReasoningState(
        question=question,
        database_schema=format_schema_for_llm(),
    )

    result = run_mcts_search(
        initial_state=initial_state,
        action_executor=make_fake_api_executor(),
        number_of_rollouts=12,
        expansion_samples=3,
        random_seed=7,
    )

    search_id = str(uuid4())

    save_search(
        search_id=search_id,
        question=question,
        result=result,
    )

    candidates = [
        CandidateResponse(
            rank=candidate.rank,
            sql=candidate.sql,
            reward=candidate.reward,
            occurrence_count=(
                candidate.occurrence_count
            ),
            reasoning_path=candidate.path,
            execution_result=(
                candidate.execution_result
            ),
            execution_error=(
                candidate.execution_error
            ),
        )
        for candidate
        in result.ranked_candidates[:3]
    ]

    return AlphaSQLSearchResponse(
        search_id=search_id,
        question=question,
        rollouts_completed=12,
        candidates=candidates,
    )


@pytest.fixture
def client(monkeypatch):
    clear_searches()

    test_app = FastAPI()

    test_app.include_router(
        alpha_sql_routes.router
    )

    monkeypatch.setattr(
        alpha_sql_routes, "run_alpha_sql_search", fake_search_service
    )

    yield TestClient(test_app)

    clear_searches()


def test_alpha_sql_api(client) -> None:
    search_response = client.post(
        "/alpha-sql/search",
        json={
            "question": (
                "Show all active projects ordered "
                "by approved budget."
            )
        },
    )

    assert search_response.status_code == 200, search_response.text

    search_data = search_response.json()

    assert search_data["rollouts_completed"] == 12
    candidates = search_data["candidates"]
    assert [candidate["rank"] for candidate in candidates] == [1, 2, 3]
    # The two correct formulations tie on reward; which one is rank 1 depends
    # on occurrence counts, which depend on the worker count. The partial
    # answer is always third.
    assert {candidates[0]["sql"], candidates[1]["sql"]} == set(SQL_OPTIONS[:2])
    assert candidates[2]["sql"] == SQL_OPTIONS[2]
    assert candidates[0]["reward"] == candidates[1]["reward"]
    assert candidates[1]["reward"] > candidates[2]["reward"]

    search_id = search_data["search_id"]

    selection_response = client.post(
        "/alpha-sql/select",
        json={
            "search_id": search_id,
            "candidate_rank": 1,
        },
    )

    selection_data = (
        selection_response.json()
    )
    assert selection_response.status_code == 200, selection_response.text
    assert selection_data["approved"] is True
    assert selection_data["selected_rank"] == 1
    assert selection_data["final_sql"] == candidates[0]["sql"]
    assert selection_data["execution_result"] == CORRECT_RESULT
    assert selection_data["message"] == (
        "I found 2 matching projects. Project Alpha (approved budget: "
        "5,000,000); Project Beta (approved budget: 3,500,000)."
    )
