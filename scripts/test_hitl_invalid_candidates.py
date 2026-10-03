import pytest

import app.api.alpha_sql_service as service
from app.alpha_sql.controller import MCTSResult, RankedCandidate
from app.alpha_sql.node import MCTSNode
from app.alpha_sql.state import ReasoningState
from app.api.alpha_sql_store import save_search


QUESTION = "Show all active projects."


def _candidate(rank: int, *, valid: bool) -> RankedCandidate:
    state = ReasoningState(question=QUESTION, database_schema="")
    state.generated_sql = f"SELECT project_name FROM projects -- {rank}"
    state.is_terminal = True
    if valid:
        state.execution_result = {
            "success": True,
            "semantic_success": True,
            "semantic_errors": [],
            "columns": ["project_name"],
            "rows": [{"project_name": "Project Alpha"}],
            "row_count": 1,
        }
    else:
        state.execution_error = "Value grounding failed: 'Actve' is not a real status."
        state.execution_result = {
            "success": False,
            "semantic_success": False,
            "semantic_errors": [state.execution_error],
            "columns": [],
            "rows": [],
            "row_count": 0,
        }
    return RankedCandidate(
        rank=rank,
        sql=state.generated_sql,
        reward=0.9 if valid else 0.0,
        terminal_node=MCTSNode(state=state),
        occurrence_count=1,
    )


def _store(search_id: str) -> None:
    candidates = [
        _candidate(1, valid=True),
        _candidate(2, valid=False),
        _candidate(3, valid=False),
    ]
    save_search(
        search_id=search_id,
        question=QUESTION,
        result=MCTSResult(
            root=MCTSNode(state=ReasoningState(question=QUESTION, database_schema="")),
            rollout_results=[],
            terminal_nodes=[c.terminal_node for c in candidates],
            ranked_candidates=candidates,
        ),
    )


def test_response_flags_failed_candidates():
    flags = [
        service.convert_candidate_to_response(
            _candidate(rank, valid=valid), question=QUESTION
        ).validation_passed
        for rank, valid in ((1, True), (2, False))
    ]
    assert flags == [True, False]


def test_backend_refuses_to_approve_failed_candidate(monkeypatch):
    monkeypatch.setattr(service, "generate_final_answer", lambda **kwargs: "answer")
    _store("hitl-invalid")

    with pytest.raises(ValueError, match="failed validation and cannot be approved"):
        service.select_alpha_sql_candidate("hitl-invalid", 2)

    # The search stays open so the reviewer can still pick a valid candidate.
    approved = service.select_alpha_sql_candidate("hitl-invalid", 1)
    assert approved.approved is True
    assert approved.selected_rank == 1
