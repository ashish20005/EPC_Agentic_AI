"""
Top-level action executor: execute_action runs one MCTS action (A1-A7) on a
reasoning state. Called by the controller, expansion, simulation, rollout
and reward modules (through the action_executor facade for now).
"""

from __future__ import annotations

import logging
from copy import deepcopy

from app.alpha_sql.actions import (
    ACTION_NAMES,
    ActionType,
)
from app.alpha_sql.planning.planner import build_query_plan
from app.alpha_sql.validation.rules.projection import (
    build_project_expense_vendor_projection_sql,
)
from app.alpha_sql.validation.rules.schema_lookup import (
    build_schema_wide_column_lookup_sql,
)
from app.alpha_sql.validation.rules.wildcards import force_full_row_wildcard_projection
from app.alpha_sql.state import ReasoningState
from app.alpha_sql.action_trace import (
    trace_action_error,
    trace_action_result,
    trace_action_start,
)
from app.alpha_sql.action_handlers.grounding import (
    get_value_retrieval_context,
)
from app.alpha_sql.action_handlers.prompt_builders import (
    SQL_REVISION_SYSTEM_PROMPT,
    SYSTEM_PROMPT,
    build_standard_action_prompt,
)
from app.alpha_sql.action_handlers.column_ownership import (
    _repair_wrong_column_owner_from_feedback,
)
from app.alpha_sql.action_handlers.sanitizers import (
    remove_sorting_from_conditions,
    safely_extract_sql,
    sanitize_a3_output,
    sanitize_a4_output,
)
from app.alpha_sql.action_handlers.support_plan import (
    _generate_or_reuse_action_response,
)
from app.alpha_sql.action_handlers.revision_prompts import (
    build_sql_revision_prompt,
    build_sql_revision_retry_prompt,
)
from app.alpha_sql.action_handlers.sql_repair import (
    _compact_sql_for_log,
    _current_sql_is_cleanly_valid,
    _should_attempt_second_a6_repair,
    normalize_generated_aggregate_filter_shape,
    try_sql_revision_once,
)
from app.alpha_sql.action_handlers.execution import (
    execute_sql_and_update_state,
    record_failed_sql_generation,
)


logger = logging.getLogger(__name__)


def get_action_generation_settings(
    action: ActionType,
    requested_temperature: float,
) -> tuple[float, int]:
    """
    Return action-specific temperature and output-token
    limits.

    Intermediate reasoning actions are deterministic and concise.
    A5 follows the controller's fixed two-phase schedule and is hard-capped at
    0.55 so SQL-generation diversity cannot exceed the requested safety bound.
    """

    # These are output-token ceilings, not wall-clock timeouts. They keep
    # concise action outputs from wandering into explanations while leaving
    # enough room for multi-stage SQLite SQL.
    if action == ActionType.QUESTION_REPHRASING:
        return 0.0, 64

    if action == ActionType.SCHEMA_SELECTION:
        return 0.0, 96

    if action == ActionType.COLUMN_VALUE_IDENTIFICATION:
        return 0.0, 64

    if action == ActionType.COLUMN_FUNCTION_IDENTIFICATION:
        return 0.0, 80

    if action == ActionType.SQL_GENERATION:
        # Controller policy: R1-R6=0.25, R7-R12=0.55, recovery=0.55.
        # Clamp here as a second safety boundary so no caller can accidentally
        # reintroduce the old 0.85/1.00 SQL-generation temperatures.
        return min(max(requested_temperature, 0.0), 0.55), 200

    if action == ActionType.SQL_REVISION:
        return 0.0, 220

    return 0.0, 64


def _execute_action_impl(
    state: ReasoningState,
    action: ActionType,
    temperature: float = 0.0,
) -> ReasoningState:
    """
    Execute one Alpha-SQL action and return the
    resulting reasoning state.
    """

    if action in state.used_actions:
        raise ValueError(f"Action {action.value} has already been used.")

    new_state = deepcopy(state)

    # A6 cannot manufacture a database entity that Value Retrieval failed to
    # resolve. Calling the LLM once or twice in this state only produces LIKE,
    # placeholders, or the user's raw typo and burns several seconds per
    # rollout. Preserve the fail-closed validation result and terminate this
    # trajectory cheaply; a later rollout/recovery attempt can only become
    # valid if grounding itself succeeds.
    if (
        action == ActionType.SQL_REVISION
        and state.execution_error
        and "explicit entity lookup could not be grounded"
        in state.execution_error.casefold()
    ):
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

        new_state.add_reasoning_step(
            action=action,
            action_name=ACTION_NAMES[action],
            output=current_sql,
        )
        return new_state

    # A6 is a hard-error repair action. If A5/current SQL already executes and
    # passes grounding + hard semantic validation, do not spend another LLM
    # call merely to remove soft warnings. Ranking can handle those warnings.
    if action == ActionType.SQL_REVISION and _current_sql_is_cleanly_valid(state):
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

        new_state.add_reasoning_step(
            action=action,
            action_name=ACTION_NAMES[action],
            output=clean_sql,
        )
        return new_state

    # Before spending an A6 LLM call, repair an unambiguous wrong qualified
    # column owner directly from the live schema. If that fully fixes the SQL,
    # return immediately. If another error remains, feed the improved SQL and
    # fresh feedback into A6 instead of asking the model to rediscover the same
    # ownership fact.
    if action == ActionType.SQL_REVISION:
        current_sql = state.current_sql()
        owner_repaired_sql = _repair_wrong_column_owner_from_feedback(
            current_sql,
            state.execution_error,
        )
        if (
            owner_repaired_sql
            and current_sql
            and owner_repaired_sql.strip().lower() != current_sql.strip().lower()
        ):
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

            if trial_state.execution_error is None:
                trial_state.add_reasoning_step(
                    action=action,
                    action_name=ACTION_NAMES[action],
                    output=owner_repaired_sql,
                )
                return trial_state

            state = trial_state
            new_state = deepcopy(trial_state)

    # A7 termination must not crash the entire MCTS
    # search because one rollout produced invalid SQL.
    if action == ActionType.TERMINATION:
        latest_sql = new_state.current_sql()

        if not latest_sql:
            latest_sql = "-- No SQL candidate was generated."

            if not new_state.execution_error:
                new_state.execution_error = (
                    "The rollout reached termination "
                    "without producing a valid SQL query."
                )

            if not new_state.execution_result:
                new_state.execution_result = {
                    "success": False,
                    "message": (new_state.execution_error),
                    "sql": latest_sql,
                    "columns": [],
                    "rows": [],
                    "row_count": 0,
                    "semantic_success": False,
                    "semantic_errors": [
                        new_state.execution_error,
                    ],
                }

        new_state.is_terminal = True

        new_state.add_reasoning_step(
            action=action,
            action_name=(ACTION_NAMES[action]),
            output=latest_sql,
        )

        return new_state

    # Selective project/expense/vendor filter bundles are deterministic.
    # The user explicitly named the output fields, while project_id, amount and
    # vendor_id are WHERE/existence filters. Bypass A5/A6 LLM generation so
    # filter-only fields cannot be promoted into SELECT output and repeated
    # ownership-repair loops cannot consume the 290-second backend budget.
    if action in {
        ActionType.SQL_GENERATION,
        ActionType.SQL_REVISION,
    }:
        selective_sql = build_project_expense_vendor_projection_sql(
            question=new_state.question,
        )

        if selective_sql is not None:
            if action == ActionType.SQL_GENERATION:
                new_state.generated_sql = selective_sql
            else:
                new_state.revised_sql = selective_sql

            execute_sql_and_update_state(
                state=new_state,
                sql=selective_sql,
            )

            logger.info(
                "[AlphaSQL SQL deterministic] selective project/expense/vendor "
                "projection | " + _compact_sql_for_log(selective_sql)
            )

            new_state.add_reasoning_step(
                action=action,
                action_name=ACTION_NAMES[action],
                output=selective_sql,
            )
            return new_state

    # Schema-wide column lookup is fully deterministic from the original
    # question + live schema. Do not spend an A5/A6 LLM call guessing one table
    # or building a giant Cartesian join. Every rollout that reaches SQL
    # generation/revision receives the same complete read-only query.
    if action in {
        ActionType.SQL_GENERATION,
        ActionType.SQL_REVISION,
    }:
        schema_wide_sql = build_schema_wide_column_lookup_sql(
            question=new_state.question,
            identified_values=new_state.identified_values,
        )

        if schema_wide_sql is not None:
            if action == ActionType.SQL_GENERATION:
                new_state.generated_sql = schema_wide_sql
            else:
                new_state.revised_sql = schema_wide_sql

            execute_sql_and_update_state(
                state=new_state,
                sql=schema_wide_sql,
            )

            logger.info(
                "[AlphaSQL SQL deterministic] schema-wide column lookup | "
                + _compact_sql_for_log(schema_wide_sql)
            )

            new_state.add_reasoning_step(
                action=action,
                action_name=ACTION_NAMES[action],
                output=schema_wide_sql,
            )
            return new_state

    (
        generation_temperature,
        max_tokens,
    ) = get_action_generation_settings(
        action=action,
        requested_temperature=temperature,
    )

    if action in {
        ActionType.SQL_GENERATION,
        ActionType.SQL_REVISION,
    }:
        try:
            runtime_plan = build_query_plan(state.question)
        except Exception:
            runtime_plan = None

        if runtime_plan is not None and runtime_plan.is_complex:
            # Output ceiling only. The backend deadline is unchanged.
            # Runtime evidence showed A5 reaching 200/200 tokens and then
            # failing with "incomplete input".
            max_tokens = max(
                max_tokens,
                320,
            )

    if action == ActionType.SQL_REVISION:
        system_prompt = SQL_REVISION_SYSTEM_PROMPT

        user_prompt = build_sql_revision_prompt(state)

    else:
        system_prompt = SYSTEM_PROMPT

        user_prompt = build_standard_action_prompt(
            state=state,
            action=action,
        )

    response = _generate_or_reuse_action_response(
        state=state,
        action=action,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        temperature=generation_temperature,
        max_tokens=max_tokens,
    )
    output = response.strip()

    # Clean intermediate reasoning before storing it.
    if action == ActionType.QUESTION_REPHRASING:
        output = remove_sorting_from_conditions(output)

    elif action == ActionType.COLUMN_VALUE_IDENTIFICATION:
        retrieved_context = get_value_retrieval_context(new_state)

        output = sanitize_a3_output(
            output,
            question=new_state.question,
            retrieved_context=retrieved_context,
        )

    elif action == ActionType.COLUMN_FUNCTION_IDENTIFICATION:
        output = sanitize_a4_output(
            output,
            question=new_state.question,
        )

    if action == ActionType.QUESTION_REPHRASING:
        new_state.rephrased_question = output

    elif action == ActionType.SCHEMA_SELECTION:
        new_state.selected_schema = output

    elif action == ActionType.COLUMN_VALUE_IDENTIFICATION:
        new_state.identified_values = output

    elif action == ActionType.COLUMN_FUNCTION_IDENTIFICATION:
        new_state.identified_functions = output

    elif action == ActionType.SQL_GENERATION:
        sql, extraction_error = safely_extract_sql(output)

        if extraction_error:
            record_failed_sql_generation(
                state=new_state,
                action=action,
                raw_output=output,
                error_message=(f"A5 SQL generation failed: {extraction_error}"),
            )

        else:
            assert sql is not None

            normalized_sql = normalize_generated_aggregate_filter_shape(
                sql,
                question=new_state.question,
            )

            if normalized_sql != sql.strip().rstrip(";").strip():
                logger.info(
                    "[AlphaSQL SQL normalize] A5 aggregate-clause repair | "
                    "before="
                    + _compact_sql_for_log(sql)
                    + " | after="
                    + _compact_sql_for_log(normalized_sql)
                )

            sql = normalized_sql
            wildcard_sql = force_full_row_wildcard_projection(
                sql=sql,
                question=new_state.question,
                identified_values=new_state.identified_values,
            )
            if wildcard_sql != sql:
                logger.info(
                    "[AlphaSQL SQL normalize] A5 strict full-row wildcard | "
                    "before="
                    + _compact_sql_for_log(sql)
                    + " | after="
                    + _compact_sql_for_log(wildcard_sql)
                )
            sql = wildcard_sql
            new_state.generated_sql = sql

            execute_sql_and_update_state(
                state=new_state,
                sql=sql,
            )

    elif action == ActionType.SQL_REVISION:
        previous_sql = state.current_sql()
        original_feedback = (
            state.execution_error or "No hard validation error was recorded."
        )

        logger.info("[AlphaSQL A6] input | sql=" + _compact_sql_for_log(previous_sql))
        logger.info("[AlphaSQL A6] feedback | " + " ".join(original_feedback.split()))

        repaired_sql, extraction_error = safely_extract_sql(output)
        first_rejection_reason: str | None = None
        first_rejected_sql: str | None = repaired_sql

        if extraction_error:
            first_rejection_reason = (
                f"A6 first repair could not be parsed as SQL: {extraction_error}"
            )
            logger.info(
                "[AlphaSQL A6] first repair rejected | " + first_rejection_reason
            )
        else:
            assert repaired_sql is not None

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
            repaired_sql = wildcard_repaired_sql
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
                first_rejection_reason = new_state.execution_error

                if (
                    previous_sql
                    and repaired_sql.strip().lower() == previous_sql.strip().lower()
                ):
                    first_rejection_reason = (
                        "A6 repeated the same invalid SQL without repairing "
                        "the prior error. Validation feedback: "
                        + first_rejection_reason
                    )

                logger.info(
                    "[AlphaSQL A6] first repair rejected | "
                    + " ".join(first_rejection_reason.split())
                )
            else:
                logger.info("[AlphaSQL A6] first repair accepted")
                output = repaired_sql

        # A bounded second pass is used only when the first A6 repair is
        # unusable or still fails grounding/execution/semantic validation.
        # The helper and retry prompt already existed in this file; this wires
        # them into the actual A6 runtime path.
        if first_rejection_reason is not None and _should_attempt_second_a6_repair(
            first_rejection_reason
        ):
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
                    "[AlphaSQL A6] retry rejected | "
                    + " ".join(retry_error_message.split())
                )

                record_failed_sql_generation(
                    state=new_state,
                    action=action,
                    raw_output=retry_raw_output,
                    error_message=retry_error_message,
                )
                output = retry_raw_output
            else:
                assert retry_sql is not None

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

                retry_sql = normalized_retry_sql
                new_state.revised_sql = retry_sql
                execute_sql_and_update_state(
                    state=new_state,
                    sql=retry_sql,
                )

                logger.info(
                    "[AlphaSQL A6] retry repair | sql="
                    + _compact_sql_for_log(retry_sql)
                )

                if new_state.execution_error:
                    retry_validation_error = new_state.execution_error
                    new_state.execution_error = (
                        "A6 retry still failed after the first repair was "
                        "rejected. First rejection: "
                        f"{first_rejection_reason}; "
                        "Retry validation feedback: "
                        f"{retry_validation_error}"
                    )
                    if new_state.execution_result:
                        new_state.execution_result["message"] = (
                            new_state.execution_error
                        )

                    logger.info(
                        "[AlphaSQL A6] retry rejected | "
                        + " ".join(new_state.execution_error.split())
                    )
                else:
                    logger.info("[AlphaSQL A6] retry accepted")

                output = retry_sql

        elif first_rejection_reason is not None:
            # Keep the first failed repair and its deterministic validation
            # feedback.  Do not spend a second LLM call on a planning-level
            # contract that the same prompt is unlikely to resolve.
            logger.info(
                "[AlphaSQL A6] retry skipped | reason=planning-level semantic "
                "contract; preserving first repair feedback"
            )
            if new_state.execution_error is None:
                new_state.execution_error = first_rejection_reason
            if new_state.execution_result:
                new_state.execution_result["message"] = new_state.execution_error
            output = first_rejected_sql or output

    new_state.add_reasoning_step(
        action=action,
        action_name=(ACTION_NAMES[action]),
        output=output,
    )

    return new_state


def execute_action(
    state: ReasoningState,
    action: ActionType,
    temperature: float = 0.0,
) -> ReasoningState:
    """Execute one Alpha-SQL action with diagnostic A1-A7 console tracing.

    The actual action implementation remains in ``_execute_action_impl``.
    This wrapper is deliberately observational: it logs before/after state and
    re-raises the same exceptions without changing search behavior.
    """

    trace_action_start(
        state,
        action,
        temperature,
    )
    try:
        result = _execute_action_impl(
            state,
            action,
            temperature,
        )
    except Exception as error:
        trace_action_error(
            state,
            action,
            temperature,
            error,
        )
        raise

    trace_action_result(
        state,
        result,
        action,
        temperature,
    )
    return result
