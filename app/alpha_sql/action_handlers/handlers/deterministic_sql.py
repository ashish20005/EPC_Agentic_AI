"""
Deterministic SQL shortcuts shared by A5 and A6: questions whose SQL follows
directly from the question and live schema skip the LLM entirely.
"""

from __future__ import annotations

import logging

from app.alpha_sql.actions import ActionType
from app.alpha_sql.state import ReasoningState
from app.alpha_sql.validation.rules.projection import (
    build_project_expense_vendor_projection_sql,
)
from app.alpha_sql.validation.rules.schema_lookup import (
    build_schema_wide_column_lookup_sql,
)
from app.alpha_sql.action_handlers.execution import execute_sql_and_update_state
from app.alpha_sql.action_handlers.sql_repair import _compact_sql_for_log
from app.alpha_sql.action_handlers.handlers.base import record_step


logger = logging.getLogger("app.alpha_sql.action_handlers.executor")


def _store_and_execute_sql(
    new_state: ReasoningState,
    action: ActionType,
    sql: str,
) -> None:
    """Put the SQL in the A5 or A6 slot and execute/validate it."""

    if action == ActionType.SQL_GENERATION:
        new_state.generated_sql = sql
    else:
        new_state.revised_sql = sql

    execute_sql_and_update_state(
        state=new_state,
        sql=sql,
    )


def _try_selective_projection(
    new_state: ReasoningState,
    action: ActionType,
) -> ReasoningState | None:
    """
    Selective project/expense/vendor filter bundles are deterministic.

    The user explicitly named the output fields, while project_id, amount and
    vendor_id are WHERE/existence filters. Bypass A5/A6 LLM generation so
    filter-only fields cannot be promoted into SELECT output and repeated
    ownership-repair loops cannot consume the 290-second backend budget.
    """

    selective_sql = build_project_expense_vendor_projection_sql(
        question=new_state.question,
    )

    if selective_sql is None:
        return None

    _store_and_execute_sql(new_state, action, selective_sql)

    logger.info(
        "[AlphaSQL SQL deterministic] selective project/expense/vendor "
        "projection | " + _compact_sql_for_log(selective_sql)
    )

    return record_step(new_state, action, selective_sql)


def _try_schema_wide_lookup(
    new_state: ReasoningState,
    action: ActionType,
) -> ReasoningState | None:
    """
    Schema-wide column lookup is fully deterministic from the question + schema.

    Do not spend an A5/A6 LLM call guessing one table or building a giant
    Cartesian join. Every rollout that reaches SQL generation/revision
    receives the same complete read-only query.
    """

    schema_wide_sql = build_schema_wide_column_lookup_sql(
        question=new_state.question,
        identified_values=new_state.identified_values,
    )

    if schema_wide_sql is None:
        return None

    _store_and_execute_sql(new_state, action, schema_wide_sql)

    logger.info(
        "[AlphaSQL SQL deterministic] schema-wide column lookup | "
        + _compact_sql_for_log(schema_wide_sql)
    )

    return record_step(new_state, action, schema_wide_sql)


# ORDER IS LOAD-BEARING: the first shortcut that produces SQL wins.
_DETERMINISTIC_SHORTCUTS = (
    _try_selective_projection,
    _try_schema_wide_lookup,
)


def run_deterministic_sql_shortcut(
    new_state: ReasoningState,
    action: ActionType,
) -> ReasoningState | None:
    """Return the finished state if a deterministic shortcut applies, else None."""

    for shortcut in _DETERMINISTIC_SHORTCUTS:
        finished_state = shortcut(new_state, action)
        if finished_state is not None:
            return finished_state

    return None
