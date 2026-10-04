"""Registry: which handler runs each Alpha-SQL action (A1-A7)."""

from __future__ import annotations

from app.alpha_sql.actions import ActionType
from app.alpha_sql.action_handlers.handlers.base import ActionHandler
from app.alpha_sql.action_handlers.handlers.column_functions import (
    run_column_function_identification,
)
from app.alpha_sql.action_handlers.handlers.column_values import (
    run_column_value_identification,
)
from app.alpha_sql.action_handlers.handlers.rephrase import run_question_rephrasing
from app.alpha_sql.action_handlers.handlers.schema_selection import (
    run_schema_selection,
)
from app.alpha_sql.action_handlers.handlers.sql_generation import run_sql_generation
from app.alpha_sql.action_handlers.handlers.sql_revision import run_sql_revision
from app.alpha_sql.action_handlers.handlers.termination import run_termination


ACTION_HANDLERS: dict[ActionType, ActionHandler] = {
    ActionType.QUESTION_REPHRASING: run_question_rephrasing,
    ActionType.SCHEMA_SELECTION: run_schema_selection,
    ActionType.COLUMN_VALUE_IDENTIFICATION: run_column_value_identification,
    ActionType.COLUMN_FUNCTION_IDENTIFICATION: run_column_function_identification,
    ActionType.SQL_GENERATION: run_sql_generation,
    ActionType.SQL_REVISION: run_sql_revision,
    ActionType.TERMINATION: run_termination,
}
