from __future__ import annotations

import logging
import os
import threading
import time
from uuid import uuid4

from app.alpha_sql.action_executor import (
    clear_intermediate_action_cache,
    execute_action,
)
from app.alpha_sql.controller import (
    MCTS_MAX_ROLLOUTS,
    MCTSResult,
    MCTSSearchDeadlineExceeded,
    RankedCandidate,
    run_mcts_search,
)
from app.alpha_sql.query_complexity import (
    classify_query_complexity,
)
from app.alpha_sql.state import ReasoningState
from app.alpha_sql.final_answer import (
    generate_candidate_preview,
    generate_final_answer,
)
from app.alpha_sql.reward import clear_reward_cache
from app.api.alpha_sql_schemas import (
    AlphaSQLSearchResponse,
    AlphaSQLSelectionResponse,
    CandidateResponse,
)
from app.api.alpha_sql_store import (
    delete_search,
    get_search,
    save_search,
)
from app.database.schema_reader import (
    format_schema_for_llm,
)
from app.llm.client import (
    LLMDeadlineExceeded,
    clear_search_deadline,
    set_search_deadline,
)


logger = logging.getLogger(__name__)


_ALPHA_SQL_SEARCH_LOCK = threading.Lock()

# Keep the backend deadline slightly below the browser's existing
# 300-second Axios timeout.  This gives FastAPI enough time to return a
# clean timeout response and, most importantly, releases the search lock
# before the frontend itself gives up.
DEFAULT_ALPHA_SQL_BACKEND_TIMEOUT_SECONDS = 290.0


class AlphaSQLSearchTimeoutError(ValueError):
    """Raised after Alpha-SQL exhausts its backend time budget."""


def get_integer_environment_value(
    name: str,
    default: int,
) -> int:
    """
    Read a positive integer from an environment variable.

    The default value is used when the variable is missing.
    """

    raw_value = os.getenv(name)

    if raw_value is None:
        return default

    try:
        parsed_value = int(raw_value)

    except ValueError as error:
        raise ValueError(
            f"{name} must contain an integer."
        ) from error

    if parsed_value <= 0:
        raise ValueError(
            f"{name} must be greater than zero."
        )

    return parsed_value


def get_float_environment_value(
    name: str,
    default: float,
) -> float:
    """
    Read a floating-point value from an
    environment variable.
    """

    raw_value = os.getenv(name)

    if raw_value is None:
        return default

    try:
        return float(raw_value)

    except ValueError as error:
        raise ValueError(
            f"{name} must contain a number."
        ) from error


def convert_candidate_to_response(
    candidate: RankedCandidate,
    *,
    question: str,
) -> CandidateResponse:
    """
    Convert an internal ranked candidate into the FastAPI response.

    The candidate already contains its SQLite execution payload. Build a
    deterministic provisional answer preview from that payload so the HITL
    reviewer can understand that, for example, zero returned rows can be a
    valid answer rather than an execution failure.
    """

    try:
        answer_preview = generate_candidate_preview(
            question=question,
            sql=candidate.sql,
            execution_result=candidate.execution_result,
            execution_error=candidate.execution_error,
        )
    except Exception:
        # Preview formatting is a UX aid only. It must never make a valid
        # Alpha-SQL search fail.
        answer_preview = (
            "This candidate executed. Review its SQL and database result "
            "below before approval."
        )

    return CandidateResponse(
        rank=candidate.rank,
        sql=candidate.sql,
        reward=candidate.reward,
        occurrence_count=candidate.occurrence_count,
        reasoning_path=candidate.path,
        execution_result=candidate.execution_result,
        execution_error=candidate.execution_error,
        answer_preview=answer_preview,
    )


def _run_alpha_sql_search_unlocked(
    question: str,
    *,
    deadline_monotonic: float | None = None,
) -> AlphaSQLSearchResponse:
    """
    Run the complete Alpha-SQL MCTS search using
    the configured local Qwen model.
    """

    cleaned_question = question.strip()

    # Reward entries are search-local. Clearing here prevents stale
    # cache growth across unrelated user questions.
    clear_reward_cache()
    clear_intermediate_action_cache()

    if not cleaned_question:
        raise ValueError(
            "The database question cannot be empty."
        )

    expansion_samples = (
        get_integer_environment_value(
            name="MCTS_EXPANSION_SAMPLES",
            default=3,
        )
    )

    expansion_temperature = (
        get_float_environment_value(
            name="MCTS_EXPANSION_TEMPERATURE",
            default=0.85,
        )
    )

    simulation_temperature = (
        get_float_environment_value(
            name="MCTS_SIMULATION_TEMPERATURE",
            default=0.85,
        )
    )

    max_simulation_steps = (
        get_integer_environment_value(
            name="MCTS_MAX_SIMULATION_STEPS",
            default=10,
        )
    )

    database_schema = format_schema_for_llm()

    complexity_result = classify_query_complexity(
        question=cleaned_question,
        database_schema=database_schema,
    )

    simple_rollouts = get_integer_environment_value(
        name="MCTS_SIMPLE_ROLLOUTS",
        default=6,
    )

    complex_rollouts = get_integer_environment_value(
        name="MCTS_COMPLEX_ROLLOUTS",
        default=12,
    )

    # Classification chooses only the *initial checkpoint*.
    # SIMPLE always checkpoints at 6; COMPLEX starts with the 12-rollout target.
    # Classifier confidence no longer converts a SIMPLE query into an early
    # recovery path because every unconfident SIMPLE query can continue to 12.
    if complexity_result.complexity.value.upper() == "SIMPLE":
        initial_checkpoint_rollouts = min(
            simple_rollouts,
            MCTS_MAX_ROLLOUTS,
        )
    else:
        initial_checkpoint_rollouts = min(
            complex_rollouts,
            MCTS_MAX_ROLLOUTS,
        )

    number_of_rollouts = MCTS_MAX_ROLLOUTS

    raw_classifier_response = (
        complexity_result.raw_response
        .replace("\r", " ")
        .replace("\n", " | ")
        .strip()
    )

    logger.info(
        "[AlphaSQL complexity] "
        f"class={complexity_result.complexity.value} | "
        f"confidence={complexity_result.confidence:.2f} | "
        f"initial_checkpoint={initial_checkpoint_rollouts} | "
        f"max_rollouts={number_of_rollouts} | "
        f"reason={complexity_result.reason}"
    )

    if raw_classifier_response:
        logger.info(
            "[AlphaSQL complexity raw] "
            f"{raw_classifier_response}"
        )

    initial_state = ReasoningState(
        question=cleaned_question,
        database_schema=database_schema,
    )

    result: MCTSResult = run_mcts_search(
        initial_state=initial_state,
        action_executor=execute_action,
        number_of_rollouts=number_of_rollouts,
        expansion_samples=expansion_samples,
        expansion_temperature=(
            expansion_temperature
        ),
        simulation_temperature=(
            simulation_temperature
        ),
        max_simulation_steps=(
            max_simulation_steps
        ),
        deadline_monotonic=deadline_monotonic,
        initial_checkpoint_rollouts=(
            initial_checkpoint_rollouts
        ),
    )

    search_id = str(uuid4())

    save_search(
        search_id=search_id,
        question=cleaned_question,
        result=result,
    )

    top_candidates = (
        result.ranked_candidates[:3]
    )

    return AlphaSQLSearchResponse(
        search_id=search_id,
        question=cleaned_question,
        rollouts_completed=len(
            result.rollout_results
        ),
        candidates=[
            convert_candidate_to_response(
                candidate,
                question=cleaned_question,
            )
            for candidate in top_candidates
        ],
    )


def run_alpha_sql_search(
    question: str,
) -> AlphaSQLSearchResponse:
    """
    Run one Alpha-SQL search at a time.

    A browser-side timeout does not automatically stop synchronous
    Python work. Without this guard, submitting another question after
    a timeout starts a second MCTS search while the first one is still
    using llama.cpp, which makes every LLM call dramatically slower.
    """

    # Validate the timeout BEFORE taking the lock. A malformed value must
    # never leave the single-search lock held for the life of the process.
    timeout_seconds = get_float_environment_value(
        name="ALPHA_SQL_BACKEND_TIMEOUT_SECONDS",
        default=DEFAULT_ALPHA_SQL_BACKEND_TIMEOUT_SECONDS,
    )

    if timeout_seconds <= 0:
        raise ValueError(
            "ALPHA_SQL_BACKEND_TIMEOUT_SECONDS must be greater than zero."
        )

    acquired = _ALPHA_SQL_SEARCH_LOCK.acquire(
        blocking=False
    )

    if not acquired:
        raise ValueError(
            "Another Alpha-SQL search is still running. "
            "Wait for it to finish before starting a new one."
        )

    started_at = time.perf_counter()
    deadline_monotonic = (
        started_at
        + timeout_seconds
    )

    # This deadline is consumed by every llama.cpp request made on this
    # Alpha-SQL request thread, including complexity classification, PLAN,
    # A5 and A6.  The controller also checks it between MCTS phases.
    set_search_deadline(
        deadline_monotonic
    )

    try:
        return _run_alpha_sql_search_unlocked(
            question,
            deadline_monotonic=deadline_monotonic,
        )

    except (
        MCTSSearchDeadlineExceeded,
        LLMDeadlineExceeded,
    ) as error:
        elapsed = (
            time.perf_counter()
            - started_at
        )

        logger.info(
            "[AlphaSQL performance] "
            f"backend timeout | elapsed={elapsed:.2f}s | "
            f"limit={timeout_seconds:.2f}s | "
            "search_cancelled=True"
        )

        raise AlphaSQLSearchTimeoutError(
            "Alpha-SQL stopped because it reached the backend "
            "time limit. The previous search has been cancelled, "
            "so you can submit another question now."
        ) from error

    finally:
        # Always clear the LLM deadline and release the single-search lock.
        # This runs for success, validation errors, LLM failures and timeout.
        clear_search_deadline()
        _ALPHA_SQL_SEARCH_LOCK.release()


def select_alpha_sql_candidate(
    search_id: str,
    candidate_rank: int,
) -> AlphaSQLSelectionResponse:
    """
    Approve one candidate or reject all candidates.
    """

    cleaned_search_id = search_id.strip()

    if not cleaned_search_id:
        raise ValueError(
            "The search ID cannot be empty."
        )

    stored_search = get_search(
        cleaned_search_id
    )

    if stored_search is None:
        raise LookupError(
            "The Alpha-SQL search was not found "
            "or has already been completed."
        )

    if candidate_rank == 0:
        delete_search(
            cleaned_search_id
        )

        return AlphaSQLSelectionResponse(
            approved=False,
            search_id=cleaned_search_id,
            selected_rank=None,
            final_sql=None,
            execution_result=None,
            execution_error=None,
            message=(
                "The human reviewer rejected "
                "all SQL candidates."
            ),
        )

    top_candidates = (
        stored_search
        .result
        .ranked_candidates[:3]
    )

    matching_candidate = next(
        (
            candidate
            for candidate in top_candidates
            if candidate.rank == candidate_rank
        ),
        None,
    )

    if matching_candidate is None:
        raise ValueError(
            "The selected candidate rank is not "
            "available for this search."
        )

    # Build the user-facing answer from the ORIGINAL question and the
    # already-executed approved candidate. No SQL is executed again here.
    original_question = (
        matching_candidate
        .terminal_node
        .state
        .question
    )

    try:
        final_answer = generate_final_answer(
            question=original_question,
            approved_sql=matching_candidate.sql,
            execution_result=(
                matching_candidate.execution_result
            ),
            execution_error=(
                matching_candidate.execution_error
            ),
        )
    except Exception:
        # Final-answer formatting must never make HITL approval fail.
        final_answer = (
            f"Candidate {matching_candidate.rank} was approved. "
            "The database result is shown below."
        )

    delete_search(
        cleaned_search_id
    )

    return AlphaSQLSelectionResponse(
        approved=True,
        search_id=cleaned_search_id,
        selected_rank=matching_candidate.rank,
        final_sql=matching_candidate.sql,
        execution_result=(
            matching_candidate.execution_result
        ),
        execution_error=(
            matching_candidate.execution_error
        ),
        # Reuse the existing response-model field. This avoids changing
        # AlphaSQLSelectionResponse or the /alpha-sql/select route.
        message=final_answer,
    )
