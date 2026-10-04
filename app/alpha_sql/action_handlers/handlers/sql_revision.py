"""
A6 SQL Revision handler.

A6 is a hard-error repair action. Before any LLM call it may skip (ungrounded
entity, already-clean SQL), repair a wrong column owner deterministically, or
take a deterministic SQL shortcut. Otherwise it asks the LLM for one repair
and, when that repair is rejected for a fixable reason, one bounded retry.
"""

from __future__ import annotations

import logging
from copy import deepcopy

from app.alpha_sql.actions import ActionType
from app.alpha_sql.state import ReasoningState
from app.alpha_sql.validation.rules.wildcards import force_full_row_wildcard_projection
from app.alpha_sql.action_handlers.column_ownership import (
    _repair_wrong_column_owner_from_feedback,
)
from app.alpha_sql.action_handlers.execution import (
    execute_sql_and_update_state,
    record_failed_sql_generation,
)
from app.alpha_sql.action_handlers.prompt_builders import SQL_REVISION_SYSTEM_PROMPT
from app.alpha_sql.action_handlers.revision_prompts import (
    build_sql_revision_prompt,
    build_sql_revision_retry_prompt,
)
from app.alpha_sql.action_handlers.sanitizers import safely_extract_sql
from app.alpha_sql.action_handlers.sql_repair import (
    _compact_sql_for_log,
    _current_sql_is_cleanly_valid,
    _should_attempt_second_a6_repair,
    normalize_generated_aggregate_filter_shape,
    try_sql_revision_once,
)
from app.alpha_sql.action_handlers.handlers.base import (
    record_step,
    request_action_output,
    resolve_generation_budget,
)
from app.alpha_sql.action_handlers.handlers.deterministic_sql import (
    run_deterministic_sql_shortcut,
)


# Same logger name as before the handler split, so log records are unchanged.
logger = logging.getLogger("app.alpha_sql.action_handlers.executor")


# --------------------------------------------------------------------------
# Pre-LLM exits
# --------------------------------------------------------------------------


def _is_ungrounded_entity_error(state: ReasoningState) -> bool:
    """True when the current error is a value-retrieval failure A6 cannot fix."""

    return bool(
        state.execution_error
        and "explicit entity lookup could not be grounded"
        in state.execution_error.casefold()
    )


def _skip_ungrounded_entity_revision(
    state: ReasoningState,
    new_state: ReasoningState,
    action: ActionType,
) -> ReasoningState:
    """
    A6 cannot manufacture a database entity that Value Retrieval failed to resolve.

    Calling the LLM once or twice in this state only produces LIKE,
    placeholders, or the user's raw typo and burns several seconds per
    rollout. Preserve the fail-closed validation result and terminate this
    trajectory cheaply; a later rollout/recovery attempt can only become
    valid if grounding itself succeeds.
    """

    current_sql = state.current_sql() or ""
    new_state.revised_sql = current_sql
    new_state.execution_result = deepcopy(state.execution_result)
    new_state.execution_error = state.execution_error
    if new_state.execution_result:
        new_state.execution_result["message"] = new_state.execution_error

    logger.info(
        "[AlphaSQL A6] skipped: unresolved explicit entity is a "
        "value-retrieval failure, not an SQL-revision target | sql="
        + _compact_sql_for_log(current_sql)
    )

    return record_step(new_state, action, current_sql)


def _skip_clean_sql_revision(
    state: ReasoningState,
    new_state: ReasoningState,
    action: ActionType,
) -> ReasoningState:
    """
    Keep SQL that already executes and passes grounding + hard validation.

    Do not spend another LLM call merely to remove soft warnings. Ranking can
    handle those warnings.
    """

    clean_sql = state.current_sql()
    assert clean_sql is not None

    new_state.revised_sql = clean_sql
    new_state.execution_result = deepcopy(state.execution_result)
    new_state.execution_error = None

    logger.info(
        "[AlphaSQL A6] skipped: current SQL has no hard "
        "execution/grounding/semantic error | sql="
        + _compact_sql_for_log(clean_sql)
    )

    return record_step(new_state, action, clean_sql)


def _try_deterministic_column_owner_repair(
    state: ReasoningState,
) -> tuple[ReasoningState, str] | None:
    """
    Repair an unambiguous wrong qualified column owner from the live schema.

    Returns the executed trial state and the repaired SQL, or None when no
    such repair changes the SQL. The caller returns the trial state if it is
    error-free; otherwise the improved SQL and fresh feedback feed into A6
    instead of asking the model to rediscover the same ownership fact.
    """

    current_sql = state.current_sql()
    owner_repaired_sql = _repair_wrong_column_owner_from_feedback(
        current_sql,
        state.execution_error,
    )
    if not (
        owner_repaired_sql
        and current_sql
        and owner_repaired_sql.strip().lower() != current_sql.strip().lower()
    ):
        return None

    trial_state = deepcopy(state)
    trial_state.revised_sql = owner_repaired_sql
    execute_sql_and_update_state(
        state=trial_state,
        sql=owner_repaired_sql,
    )
    logger.info(
        "[AlphaSQL A6] deterministic column-owner repair | sql="
        + _compact_sql_for_log(owner_repaired_sql)
    )
    return trial_state, owner_repaired_sql


# --------------------------------------------------------------------------
# First LLM repair
# --------------------------------------------------------------------------


def _log_revision_input(state: ReasoningState) -> tuple[str | None, str]:
    """Log the SQL being revised and its feedback; return both for later checks."""

    previous_sql = state.current_sql()
    original_feedback = (
        state.execution_error or "No hard validation error was recorded."
    )

    logger.info("[AlphaSQL A6] input | sql=" + _compact_sql_for_log(previous_sql))
    logger.info("[AlphaSQL A6] feedback | " + " ".join(original_feedback.split()))

    return previous_sql, original_feedback


def _normalize_first_repair_sql(
    new_state: ReasoningState,
    repaired_sql: str,
    original_feedback: str,
) -> str:
    """Apply column-owner, aggregate-clause and full-row wildcard repairs in order."""

    owner_repaired_sql = _repair_wrong_column_owner_from_feedback(
        repaired_sql,
        original_feedback,
    )
    if owner_repaired_sql != repaired_sql:
        logger.info(
            "[AlphaSQL A6] schema column-owner normalization | "
            "before="
            + _compact_sql_for_log(repaired_sql)
            + " | after="
            + _compact_sql_for_log(owner_repaired_sql)
        )
        repaired_sql = owner_repaired_sql or repaired_sql

    normalized_repaired_sql = normalize_generated_aggregate_filter_shape(
        repaired_sql,
        question=new_state.question,
    )

    if normalized_repaired_sql != repaired_sql.strip().rstrip(";").strip():
        logger.info(
            "[AlphaSQL SQL normalize] A6 aggregate-clause repair | "
            "before="
            + _compact_sql_for_log(repaired_sql)
            + " | after="
            + _compact_sql_for_log(normalized_repaired_sql)
        )

    repaired_sql = normalized_repaired_sql
    wildcard_repaired_sql = force_full_row_wildcard_projection(
        sql=repaired_sql,
        question=new_state.question,
        identified_values=new_state.identified_values,
    )
    if wildcard_repaired_sql != repaired_sql:
        logger.info(
            "[AlphaSQL SQL normalize] A6 strict full-row wildcard | "
            "before="
            + _compact_sql_for_log(repaired_sql)
            + " | after="
            + _compact_sql_for_log(wildcard_repaired_sql)
        )
    return wildcard_repaired_sql


def _first_repair_rejection_reason(
    new_state: ReasoningState,
    repaired_sql: str,
    previous_sql: str | None,
) -> str:
    """Use the validation error, flagging a repair that merely repeated the old SQL."""

    assert new_state.execution_error is not None
    first_rejection_reason = new_state.execution_error

    if previous_sql and repaired_sql.strip().lower() == previous_sql.strip().lower():
        first_rejection_reason = (
            "A6 repeated the same invalid SQL without repairing "
            "the prior error. Validation feedback: " + first_rejection_reason
        )

    return first_rejection_reason


def _run_first_repair(
    new_state: ReasoningState,
    output: str,
    previous_sql: str | None,
    original_feedback: str,
) -> tuple[str, str | None, str | None]:
    """
    Extract, normalize and execute the first LLM repair.

    Returns (output, first_rejection_reason, first_rejected_sql); output
    becomes the repaired SQL only when the repair is accepted.
    """

    repaired_sql, extraction_error = safely_extract_sql(output)
    first_rejection_reason: str | None = None
    first_rejected_sql: str | None = repaired_sql

    if extraction_error:
        first_rejection_reason = (
            f"A6 first repair could not be parsed as SQL: {extraction_error}"
        )
        logger.info("[AlphaSQL A6] first repair rejected | " + first_rejection_reason)
        return output, first_rejection_reason, first_rejected_sql

    assert repaired_sql is not None

    repaired_sql = _normalize_first_repair_sql(
        new_state,
        repaired_sql,
        original_feedback,
    )
    first_rejected_sql = repaired_sql
    new_state.revised_sql = repaired_sql
    execute_sql_and_update_state(
        state=new_state,
        sql=repaired_sql,
    )

    logger.info(
        "[AlphaSQL A6] first repair | sql=" + _compact_sql_for_log(repaired_sql)
    )

    if new_state.execution_error:
        first_rejection_reason = _first_repair_rejection_reason(
            new_state,
            repaired_sql,
            previous_sql,
        )
        logger.info(
            "[AlphaSQL A6] first repair rejected | "
            + " ".join(first_rejection_reason.split())
        )
    else:
        logger.info("[AlphaSQL A6] first repair accepted")
        output = repaired_sql

    return output, first_rejection_reason, first_rejected_sql


# --------------------------------------------------------------------------
# Bounded second LLM repair
# --------------------------------------------------------------------------


def _normalize_retry_sql(
    new_state: ReasoningState,
    retry_sql: str,
    first_rejection_reason: str,
) -> str:
    """Apply column-owner then aggregate-clause repairs to the retry SQL."""

    owner_repaired_retry_sql = _repair_wrong_column_owner_from_feedback(
        retry_sql,
        first_rejection_reason,
    )
    if owner_repaired_retry_sql != retry_sql:
        logger.info(
            "[AlphaSQL A6-retry] schema column-owner normalization | "
            "before="
            + _compact_sql_for_log(retry_sql)
            + " | after="
            + _compact_sql_for_log(owner_repaired_retry_sql)
        )
        retry_sql = owner_repaired_retry_sql or retry_sql

    normalized_retry_sql = normalize_generated_aggregate_filter_shape(
        retry_sql,
        question=new_state.question,
    )

    if normalized_retry_sql != retry_sql.strip().rstrip(";").strip():
        logger.info(
            "[AlphaSQL SQL normalize] A6-retry aggregate-clause repair | "
            "before="
            + _compact_sql_for_log(retry_sql)
            + " | after="
            + _compact_sql_for_log(normalized_retry_sql)
        )

    return normalized_retry_sql


def _merge_retry_validation_error(
    new_state: ReasoningState,
    first_rejection_reason: str,
) -> None:
    """Make the final error mention both the first rejection and the retry failure."""

    retry_validation_error = new_state.execution_error
    new_state.execution_error = (
        "A6 retry still failed after the first repair was "
        "rejected. First rejection: "
        f"{first_rejection_reason}; "
        "Retry validation feedback: "
        f"{retry_validation_error}"
    )
    if new_state.execution_result:
        new_state.execution_result["message"] = new_state.execution_error

    logger.info(
        "[AlphaSQL A6] retry rejected | " + " ".join(new_state.execution_error.split())
    )


def _run_second_repair(
    state: ReasoningState,
    new_state: ReasoningState,
    action: ActionType,
    first_rejected_sql: str | None,
    first_rejection_reason: str,
    max_tokens: int,
) -> str:
    """
    One bounded retry when the first repair is unusable or still invalid.

    Returns the step output: the retry's raw output if it could not be
    parsed, otherwise the (normalized) retry SQL.
    """

    retry_prompt = build_sql_revision_retry_prompt(
        state,
        rejected_sql=first_rejected_sql,
        rejection_reason=first_rejection_reason,
    )

    retry_sql, retry_extraction_error, retry_raw_output = try_sql_revision_once(
        state,
        system_prompt=SQL_REVISION_SYSTEM_PROMPT,
        user_prompt=retry_prompt,
        max_tokens=max_tokens,
    )

    if retry_extraction_error:
        retry_error_message = (
            "A6 second repair could not be parsed as SQL: "
            f"{retry_extraction_error}. "
            "First repair rejection: "
            f"{first_rejection_reason}"
        )
        logger.info(
            "[AlphaSQL A6] retry rejected | " + " ".join(retry_error_message.split())
        )

        record_failed_sql_generation(
            state=new_state,
            action=action,
            raw_output=retry_raw_output,
            error_message=retry_error_message,
        )
        return retry_raw_output

    assert retry_sql is not None

    retry_sql = _normalize_retry_sql(new_state, retry_sql, first_rejection_reason)
    new_state.revised_sql = retry_sql
    execute_sql_and_update_state(
        state=new_state,
        sql=retry_sql,
    )

    logger.info("[AlphaSQL A6] retry repair | sql=" + _compact_sql_for_log(retry_sql))

    if new_state.execution_error:
        _merge_retry_validation_error(new_state, first_rejection_reason)
    else:
        logger.info("[AlphaSQL A6] retry accepted")

    return retry_sql


def _preserve_first_repair_feedback(
    new_state: ReasoningState,
    first_rejected_sql: str | None,
    first_rejection_reason: str,
    output: str,
) -> str:
    """
    Keep the first failed repair and its deterministic validation feedback.

    Do not spend a second LLM call on a planning-level contract that the same
    prompt is unlikely to resolve.
    """

    logger.info(
        "[AlphaSQL A6] retry skipped | reason=planning-level semantic "
        "contract; preserving first repair feedback"
    )
    if new_state.execution_error is None:
        new_state.execution_error = first_rejection_reason
    if new_state.execution_result:
        new_state.execution_result["message"] = new_state.execution_error
    return first_rejected_sql or output


def _revise_from_llm_output(
    state: ReasoningState,
    new_state: ReasoningState,
    action: ActionType,
    output: str,
    max_tokens: int,
) -> str:
    """Run the first repair and, if rejected, the retry or the feedback-preserving exit."""

    previous_sql, original_feedback = _log_revision_input(state)

    output, first_rejection_reason, first_rejected_sql = _run_first_repair(
        new_state,
        output,
        previous_sql,
        original_feedback,
    )

    if first_rejection_reason is not None and _should_attempt_second_a6_repair(
        first_rejection_reason
    ):
        return _run_second_repair(
            state,
            new_state,
            action,
            first_rejected_sql,
            first_rejection_reason,
            max_tokens,
        )

    if first_rejection_reason is not None:
        return _preserve_first_repair_feedback(
            new_state,
            first_rejected_sql,
            first_rejection_reason,
            output,
        )

    return output


# --------------------------------------------------------------------------
# Handler
# --------------------------------------------------------------------------


def run_sql_revision(
    state: ReasoningState,
    new_state: ReasoningState,
    action: ActionType,
    temperature: float,
) -> ReasoningState:
    """A6: repair the current SQL, cheapest exits first, the LLM last."""

    if _is_ungrounded_entity_error(state):
        return _skip_ungrounded_entity_revision(state, new_state, action)

    if _current_sql_is_cleanly_valid(state):
        return _skip_clean_sql_revision(state, new_state, action)

    owner_repair = _try_deterministic_column_owner_repair(state)
    if owner_repair is not None:
        trial_state, owner_repaired_sql = owner_repair
        if trial_state.execution_error is None:
            return record_step(trial_state, action, owner_repaired_sql)

        state = trial_state
        new_state = deepcopy(trial_state)

    shortcut_state = run_deterministic_sql_shortcut(new_state, action)
    if shortcut_state is not None:
        return shortcut_state

    generation_temperature, max_tokens = resolve_generation_budget(
        state,
        action,
        temperature,
    )

    system_prompt = SQL_REVISION_SYSTEM_PROMPT

    user_prompt = build_sql_revision_prompt(state)

    output = request_action_output(
        state,
        action,
        system_prompt,
        user_prompt,
        generation_temperature,
        max_tokens,
    )

    output = _revise_from_llm_output(state, new_state, action, output, max_tokens)

    return record_step(new_state, action, output)
