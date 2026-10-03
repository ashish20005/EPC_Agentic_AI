from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class AlphaSQLSearchRequest(BaseModel):
    """Natural-language EPC database question."""

    question: str = Field(
        min_length=1,
        description=(
            "Natural-language question that should be answered "
            "from the EPC database."
        ),
    )


class CandidateResponse(BaseModel):
    """One SQL candidate shown during HITL review."""

    rank: int
    sql: str
    reward: float
    occurrence_count: int
    reasoning_path: list[str] = Field(
        default_factory=list
    )
    execution_result: Any = None
    execution_error: str | None = None

    # False when this SQL failed execution, value grounding or semantic
    # validation. It is still shown for review but can never be approved.
    validation_passed: bool = True

    # Provisional natural-language interpretation of THIS candidate's
    # already-executed result. It is deliberately worded as "This candidate"
    # because the human has not approved the SQL yet.
    answer_preview: str | None = None


class AlphaSQLSearchResponse(BaseModel):
    """Top SQL candidates produced after the configured MCTS rollouts."""

    search_id: str
    question: str
    rollouts_completed: int
    clarification: str | None = None
    # True when the backend time limit stopped the search early; candidates
    # are then the best of the rollouts completed before the limit.
    stopped_at_time_limit: bool = False
    candidates: list[CandidateResponse] = Field(
        default_factory=list
    )


class AlphaSQLSelectionRequest(BaseModel):
    """Human approval/rejection request for an Alpha-SQL search."""

    search_id: str = Field(
        min_length=1
    )
    candidate_rank: int = Field(
        ge=0,
        le=3,
        description=(
            "1-3 approves that candidate; 0 rejects all candidates."
        ),
    )


class AlphaSQLSelectionResponse(BaseModel):
    """Result returned after the human approves or rejects candidates."""

    approved: bool
    search_id: str
    selected_rank: int | None = None
    final_sql: str | None = None
    execution_result: Any = None
    execution_error: str | None = None

    # For an approved candidate this field contains the definitive
    # natural-language database answer. For rejection it contains the
    # rejection status message. Keeping this field preserves the existing
    # frontend/API contract from the previous final-answer fix.
    message: str