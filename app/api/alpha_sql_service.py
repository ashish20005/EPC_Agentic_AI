from __future__ import annotations

import os
import threading
import time
from uuid import uuid4

from app.alpha_sql.action_executor import execute_action
from app.alpha_sql.controller import (
    MCTS_MAX_ROLLOUTS,
    MCTSResult,
    MCTSSearchDeadlineExceeded,
    RankedCandidate,
    is_valid_terminal_node,
    run_mcts_search,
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
from app.database.query_executor import execute_safe_query
from app.llm.client import WRENCH_CHAT_API_KEY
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
        validation_passed=is_valid_terminal_node(candidate.terminal_node),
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

    # Every question gets the same fixed 12-rollout budget; early stopping
    # from rollout 6 is decided by answer agreement, not by a classifier.
    number_of_rollouts = MCTS_MAX_ROLLOUTS

    initial_state = ReasoningState(
        question=cleaned_question,
        database_schema=database_schema,
    )

    from app.alpha_sql.retrieval_snapshot import prepare_value_retrieval
    prepare_value_retrieval(initial_state)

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
    )

    return _store_search_response(cleaned_question, result)


def _store_search_response(cleaned_question, result):
    from app.alpha_sql.performance import current_request_id
    search_id = current_request_id() or str(uuid4())

    save_search(
        search_id=search_id,
        question=cleaned_question,
        result=result,
    )

    top_candidates = (
        result.ranked_candidates[:3]
    )

    contract = getattr(result.root.state, "semantic_contract", None)
    issues = getattr(contract, "contract_errors", [])
    if issues:
        top_candidates = []
        delete_search(search_id)
    else:
        top_candidates = [c for c in top_candidates if not c.execution_error
                          and (c.execution_result or {}).get('success') is True
                          and (c.execution_result or {}).get('semantic_success') is not False
                          and (c.execution_result or {}).get('value_grounding_success') is not False]

    return AlphaSQLSearchResponse(
        clarification=" ".join(issues) if issues else None,
        search_id=search_id,
        question=cleaned_question,
        rollouts_completed=len(
            result.rollout_results
        ),
        stopped_at_time_limit=getattr(
            result,
            "stopped_at_time_limit",
            False,
        ),
        candidates=[
            convert_candidate_to_response(
                candidate,
                question=cleaned_question,
            )
            for candidate in top_candidates
        ],
    )


def _offline_simple_table_result(question: str) -> AlphaSQLSearchResponse | None:
    """Allow simple table-list queries to work even when the remote Wrench API key is blank."""

    if WRENCH_CHAT_API_KEY:
        return None

    cleaned = question.strip()
    if not cleaned:
        return None

    normalized = " ".join(cleaned.split()).lower()
    import re
    match = re.search(
        r"(?:show|list|display|get|view)\b.*?(?:all\s+)?(?:values?|rows?|records?)?(?:\s+inside|\s+from)?\s*(?:the\s+)?table\s+([a-zA-Z_][a-zA-Z0-9_]*)",
        normalized,
    )
    if not match:
        return None

    table_name = match.group(1)
    sql = f"SELECT * FROM {table_name} LIMIT 100;"
    execution = execute_safe_query(sql, row_limit=100)
    if not execution.get("success"):
        return None

    return AlphaSQLSearchResponse(
        search_id=str(uuid4()),
        question=cleaned,
        rollouts_completed=0,
        clarification="Offline table fallback used because the Wrench chat API key is not configured.",
        candidates=[
            CandidateResponse(
                rank=1,
                sql=sql,
                reward=1.0,
                occurrence_count=0,
                reasoning_path=["offline_table_fallback"],
                execution_result=execution,
                execution_error=None,
                answer_preview=f"This table query was answered from the local SQLite database while the Wrench model was unavailable.",
            )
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

    offline_fallback = _offline_simple_table_result(question)
    if offline_fallback is not None:
        return offline_fallback

    acquired = _ALPHA_SQL_SEARCH_LOCK.acquire(
        blocking=False
    )

    if not acquired:
        raise ValueError(
            "Another Alpha-SQL search is still running. "
            "Wait for it to finish before starting a new one."
        )

    timeout_seconds = get_float_environment_value(
        name="ALPHA_SQL_BACKEND_TIMEOUT_SECONDS",
        default=DEFAULT_ALPHA_SQL_BACKEND_TIMEOUT_SECONDS,
    )

    if timeout_seconds <= 0:
        _ALPHA_SQL_SEARCH_LOCK.release()
        raise ValueError(
            "ALPHA_SQL_BACKEND_TIMEOUT_SECONDS must be greater than zero."
        )

    from app.alpha_sql.performance import begin, end, event
    begin(question)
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

        print(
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
        event('search_total', (time.perf_counter() - started_at) * 1000)
        end()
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

    # Failed candidates are shown for transparency only; approval is refused
    # here as well as in the UI.
    if not is_valid_terminal_node(matching_candidate.terminal_node):
        reason = (
            matching_candidate.execution_error
            or "it did not pass semantic/value-grounding validation"
        )
        raise ValueError(
            f"Candidate {candidate_rank} failed validation and cannot be "
            f"approved: {reason}"
        )

    payload = matching_candidate.execution_result
    if isinstance(payload, dict) and (payload.get('success') is not True or payload.get('semantic_success') is False or payload.get('value_grounding_success') is False):
        raise ValueError('This candidate failed validation and cannot be approved. Please refine the question.')
    approved_execution_result = matching_candidate.execution_result

    # Only the approved query is fetched in full; search workers retain previews.
    if not matching_candidate.execution_error:
        from app.database.query_executor import execute_safe_query
        complete = execute_safe_query(matching_candidate.sql, row_limit=None)
        if not complete.get("success"):
            raise RuntimeError(complete.get("message", "Full result execution failed."))
        previous = approved_execution_result if isinstance(approved_execution_result, dict) else {}
        approved_execution_result = {**previous, **complete}
        from app.alpha_sql.result_units import units_for_sql
        approved_execution_result["column_units"] = units_for_sql(
            matching_candidate.sql, complete["columns"])

    # Build the user-facing answer from the original question and full result.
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
                approved_execution_result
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

    snapshot = getattr(matching_candidate.terminal_node.state, 'retrieval_snapshot', None)
    prefixes = [r for r in getattr(snapshot, 'resolutions', ()) if r.status == 'prefix']
    corrections = [r for r in getattr(snapshot, 'resolutions', ()) if r.status == 'spelling']
    if prefixes:
        final_answer = "\n".join(f"Used prefix matching for {r.column}: starts with {r.original!r}; all matching names are included."
                                 for r in prefixes) + "\n\n" + final_answer
    if corrections:
        final_answer = "\n".join(
            f"Interpreted {r.original!r} as stored value {r.value!r} in {r.column}."
            for r in corrections) + "\n\n" + final_answer

    delete_search(
        cleaned_search_id
    )

    return AlphaSQLSelectionResponse(
        approved=True,
        search_id=cleaned_search_id,
        selected_rank=matching_candidate.rank,
        final_sql=matching_candidate.sql,
        execution_result=(
            approved_execution_result
        ),
        execution_error=(
            matching_candidate.execution_error
        ),
        # Reuse the existing response-model field. This avoids changing
        # AlphaSQLSelectionResponse or the /alpha-sql/select route.
        message=final_answer,
    )
