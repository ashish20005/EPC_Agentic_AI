"""A5 SQL Generation handler."""

from __future__ import annotations

import logging

from app.alpha_sql.actions import ActionType
from app.alpha_sql.state import ReasoningState
from app.alpha_sql.validation.rules.wildcards import force_full_row_wildcard_projection
from app.alpha_sql.action_handlers.execution import (
    execute_sql_and_update_state,
    record_failed_sql_generation,
)
from app.alpha_sql.action_handlers.sanitizers import safely_extract_sql
from app.alpha_sql.action_handlers.sql_repair import (
    _compact_sql_for_log,
    normalize_generated_aggregate_filter_shape,
)
from app.alpha_sql.action_handlers.handlers.base import (
    record_step,
    request_standard_action_output,
)
from app.alpha_sql.action_handlers.handlers.deterministic_sql import (
    run_deterministic_sql_shortcut,
)


# Same logger name as before the handler split, so log records are unchanged.
logger = logging.getLogger("app.alpha_sql.action_handlers.executor")


def _normalize_generated_sql(
    new_state: ReasoningState,
    sql: str,
) -> str:
    """Repair the aggregate-clause shape, then force a full-row wildcard if asked."""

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
    return wildcard_sql


def run_sql_generation(
    state: ReasoningState,
    new_state: ReasoningState,
    action: ActionType,
    temperature: float,
) -> ReasoningState:
    """A5: generate SQL (deterministically when possible), normalize and execute it."""

    shortcut_state = run_deterministic_sql_shortcut(new_state, action)
    if shortcut_state is not None:
        return shortcut_state

    output = request_standard_action_output(state, action, temperature)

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

        sql = _normalize_generated_sql(new_state, sql)
        new_state.generated_sql = sql

        execute_sql_and_update_state(
            state=new_state,
            sql=sql,
        )

    return record_step(new_state, action, output)
