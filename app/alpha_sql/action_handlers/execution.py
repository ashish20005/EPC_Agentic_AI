"""
Executes generated SQL, runs grounding / ownership / semantic validation and
records the result (or a failed generation) on the reasoning state.
Called by the executor.
"""

from __future__ import annotations

import logging
import re

from app.alpha_sql.actions import ActionType
from app.alpha_sql.intent.pipeline import build_question_intent
from app.alpha_sql.validation.rules.schema_lookup import (
    build_schema_wide_column_lookup_sql,
    build_schema_wide_column_lookup_statements,
)
from app.alpha_sql.validation.validator import validate_sql_semantics
from app.alpha_sql.state import ReasoningState
from app.database.query_executor import execute_safe_query
from app.alpha_sql.action_handlers.grounding import (
    validate_required_retrieved_entity_filter,
    validate_sql_value_grounding,
)
from app.alpha_sql.action_handlers.column_ownership import (
    _qualified_column_ownership_errors,
)


logger = logging.getLogger(__name__)


def record_failed_sql_generation(
    state: ReasoningState,
    *,
    action: ActionType,
    raw_output: str,
    error_message: str,
) -> None:
    """
    Record an unsuccessful A5 or A6 response without
    crashing the complete MCTS search.

    If A6 fails but A5 already produced a valid SQL query,
    preserve the successful A5 execution instead of
    incorrectly turning the candidate into a failed one.
    """

    previous_sql = state.current_sql()
    previous_execution = state.execution_result

    if action == ActionType.SQL_REVISION and previous_sql:
        previous_was_valid = bool(
            previous_execution
            and previous_execution.get("success")
            and previous_execution.get(
                "semantic_success",
                True,
            )
            and not state.execution_error
        )

        if previous_was_valid:
            # A6 failed to produce a replacement, but A5
            # had already produced a valid SQL query.
            state.revised_sql = None
            state.execution_result = previous_execution
            state.execution_error = None
            return

        # A5 was invalid and A6 also failed.
        state.revised_sql = previous_sql

        state.execution_result = {
            "success": False,
            "message": error_message,
            "sql": previous_sql,
            "columns": [],
            "rows": [],
            "row_count": 0,
            "semantic_success": False,
            "semantic_errors": [
                error_message,
            ],
        }

        state.execution_error = error_message
        return

    # A5 produced no usable SQL.
    state.generated_sql = None

    state.execution_result = {
        "success": False,
        "message": error_message,
        "sql": raw_output,
        "columns": [],
        "rows": [],
        "row_count": 0,
        "semantic_success": False,
        "semantic_errors": [
            error_message,
        ],
    }

    state.execution_error = error_message


def execute_sql_and_update_state(
    state: ReasoningState,
    sql: str,
) -> None:
    """
    Validate retrieved database values, execute SQL and
    perform semantic validation.
    """

    intent = build_question_intent(state.question)

    # --------------------------------------------------------------
    # Schema-wide lookup special execution.
    # --------------------------------------------------------------
    # The displayed candidate is a deterministic batch of SELECT * statements,
    # one per live table that owns the requested column. We never pass that
    # multi-statement text to SQLite as a script. Instead, each safe SELECT is
    # executed independently with execute_safe_query(). This preserves every
    # table's native columns and avoids Cartesian joins.
    if intent.require_schema_wide_column_lookup:
        expected_sql = build_schema_wide_column_lookup_sql(
            question=state.question,
            identified_values=state.identified_values,
        )

        normalized_actual = re.sub(
            r"\s+",
            " ",
            (sql or "").strip(),
        ).lower()
        normalized_expected = re.sub(
            r"\s+",
            " ",
            (expected_sql or "").strip(),
        ).lower()

        if not expected_sql or normalized_actual != normalized_expected:
            message = (
                "Schema-wide lookup SQL did not match the deterministic live-"
                "schema SELECT * batch."
            )
            state.execution_result = {
                "success": False,
                "message": message,
                "sql": sql,
                "columns": [],
                "rows": [],
                "row_count": 0,
                "result_sets": [],
                "semantic_success": False,
                "semantic_errors": [message],
            }
            state.execution_error = message
            return

        statements = build_schema_wide_column_lookup_statements(
            question=state.question,
            identified_values=state.identified_values,
        )

        result_sets: list[dict[str, object]] = []
        flattened_rows: list[dict[str, object]] = []
        total_rows = 0

        for table_name, statement in statements:
            table_result = execute_safe_query(
                sql=statement,
                row_limit=100,
            )

            if not table_result.get("success"):
                message = (
                    f"Schema-wide lookup failed for table {table_name}: "
                    f"{table_result.get('message', 'Unknown execution error.')}"
                )
                state.execution_result = {
                    "success": False,
                    "message": message,
                    "sql": sql,
                    "columns": [],
                    "rows": flattened_rows,
                    "row_count": total_rows,
                    "result_sets": result_sets,
                    "semantic_success": False,
                    "semantic_errors": [message],
                }
                state.execution_error = message
                return

            table_rows = table_result.get("rows", [])
            if not isinstance(table_rows, list):
                table_rows = []

            table_columns = table_result.get("columns", [])
            if not isinstance(table_columns, list):
                table_columns = []

            table_row_count = int(table_result.get("row_count", len(table_rows)) or 0)

            result_sets.append(
                {
                    "table_name": table_name,
                    "columns": table_columns,
                    "rows": table_rows,
                    "row_count": table_row_count,
                }
            )

            for row in table_rows:
                if isinstance(row, dict):
                    flattened_rows.append(
                        {
                            "source_table": table_name,
                            **row,
                        }
                    )

            total_rows += table_row_count

        semantic_result = validate_sql_semantics(
            sql=sql,
            question=state.question,
            identified_values=state.identified_values,
            identified_functions=state.identified_functions,
        )

        state.execution_result = {
            "success": semantic_result.is_valid,
            "message": (
                "Schema-wide lookup executed successfully."
                if semantic_result.is_valid
                else "Schema-wide lookup failed semantic validation."
            ),
            "sql": sql,
            "columns": [],
            "rows": flattened_rows,
            "row_count": total_rows,
            "result_sets": result_sets,
            "semantic_success": semantic_result.is_valid,
            "semantic_errors": semantic_result.errors,
            "semantic_warnings": semantic_result.warnings,
            "semantic_quality_score": semantic_result.quality_score,
            "value_grounding_success": True,
            "value_grounding_errors": [],
        }

        if semantic_result.is_valid:
            state.execution_error = None
        else:
            state.execution_error = (
                "Schema-wide lookup failed semantic validation: "
                + "; ".join(semantic_result.errors)
            )

        return

    ownership_errors = _qualified_column_ownership_errors(sql)

    if ownership_errors:
        message = "; ".join(ownership_errors)

        state.execution_result = {
            "success": False,
            "message": message,
            "sql": sql,
            "columns": [],
            "rows": [],
            "row_count": 0,
            "semantic_success": False,
            "semantic_errors": list(ownership_errors),
            "schema_ownership_success": False,
            "schema_ownership_errors": list(ownership_errors),
        }
        state.execution_error = message

        logger.info(
            "[AlphaSQL schema preflight] rejected before SQLite | "
            + " ".join(message.split())
        )
        return

    grounding_errors: list[str] = []

    grounding_errors.extend(
        validate_sql_value_grounding(
            state=state,
            sql=sql,
        )
    )

    grounding_errors.extend(
        validate_required_retrieved_entity_filter(
            state=state,
            sql=sql,
        )
    )

    if grounding_errors:
        message = "; ".join(grounding_errors)

        state.execution_result = {
            "success": False,
            "message": message,
            "sql": sql,
            "columns": [],
            "rows": [],
            "row_count": 0,
            "semantic_success": False,
            "semantic_errors": list(grounding_errors),
            "value_grounding_success": False,
            "value_grounding_errors": list(grounding_errors),
        }

        state.execution_error = message
        return

    execution = execute_safe_query(
        sql=sql,
        row_limit=100,
    )

    state.execution_result = execution

    if not execution["success"]:
        state.execution_error = execution["message"]
        return

    execution["value_grounding_success"] = True

    execution["value_grounding_errors"] = []

    semantic_result = validate_sql_semantics(
        sql=sql,
        question=state.question,
        identified_values=(state.identified_values),
        identified_functions=(state.identified_functions),
    )

    execution["semantic_success"] = semantic_result.is_valid

    execution["semantic_errors"] = semantic_result.errors
    execution["semantic_warnings"] = semantic_result.warnings
    execution["semantic_quality_score"] = semantic_result.quality_score

    if semantic_result.is_valid:
        state.execution_error = None
        return

    formatted_errors = "; ".join(semantic_result.errors)

    state.execution_error = (
        f"SQL executed successfully but failed semantic validation: {formatted_errors}"
    )
