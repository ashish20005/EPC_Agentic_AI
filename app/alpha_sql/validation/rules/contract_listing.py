"""Intent-contract rules for listings, explicit years and projection grain.

Database table listing, explicit-year temporal contract, project expense row
listing and contractor completion projection grain. Used by
rules/intent_contract.py.
"""

from __future__ import annotations

import re

from app.alpha_sql.intent.detectors.projection import detect_direct_projection_columns
from app.alpha_sql.intent.model import QuestionIntent
from app.alpha_sql.validation.sql_structure import (
    extract_group_by_clause,
    extract_referenced_tables,
    extract_select_clause,
    extract_simple_selected_columns,
    extract_where_clause,
    normalize_sql_fragment,
)


def _validate_database_table_listing(
    sql: str,
    intent: QuestionIntent,
) -> list[str]:
    """
    Validate SQLite metadata queries that list user-created table names.

    A successful SQL statement is not enough here: selecting project_name from
    projects, or returning sqlite_sequence, does not answer "show the database
    table names".  These checks turn that intent mismatch into a hard semantic
    failure so reward.py assigns the candidate zero semantic quality.
    """

    if not intent.require_database_table_listing:
        return []

    normalized = normalize_sql_fragment(sql)
    referenced = extract_referenced_tables(sql)
    selected_columns = set(extract_simple_selected_columns(sql))
    errors: list[str] = []

    if not ({"sqlite_master", "sqlite_schema"} & referenced):
        errors.append(
            "The question asks for database table names, so the SQL must read SQLite metadata from sqlite_master or sqlite_schema instead of an EPC business table."
        )

    if "name" not in selected_columns:
        errors.append(
            "The database-table listing must SELECT the metadata name column."
        )

    has_table_type_filter = bool(
        re.search(
            r"\b(?:[a-z_][a-z0-9_]*\.)?type\s*=\s*['\"]table['\"]",
            normalized,
            flags=re.IGNORECASE,
        )
    )
    if not has_table_type_filter:
        errors.append(
            "The SQLite metadata query must restrict type = 'table' so indexes and other schema objects are not returned."
        )

    excludes_sqlite_internal = bool(
        re.search(
            r"\b(?:[a-z_][a-z0-9_]*\.)?name\s+not\s+like\s+['\"]sqlite_%['\"]",
            normalized,
            flags=re.IGNORECASE,
        )
        or re.search(
            r"\b(?:[a-z_][a-z0-9_]*\.)?name\s+not\s+glob\s+['\"]sqlite_\*['\"]",
            normalized,
            flags=re.IGNORECASE,
        )
    )
    if not excludes_sqlite_internal:
        errors.append(
            "The database-table listing must exclude SQLite internal objects whose names start with sqlite_ (for example sqlite_sequence)."
        )

    return errors


def _validate_explicit_year_temporal_contract(
    sql: str,
    intent: QuestionIntent,
) -> list[str]:
    """Validate a deterministic calendar-year/date-column contract."""

    if intent.required_temporal_column is None or intent.required_temporal_year is None:
        return []

    required_bare_column = intent.required_temporal_column.lower().split(".")[-1]
    year = int(intent.required_temporal_year)
    next_year = year + 1

    where_clause = normalize_sql_fragment(extract_where_clause(sql))
    errors: list[str] = []

    if not where_clause:
        return [
            "The SQL is missing the required temporal WHERE filter on "
            f"{intent.required_temporal_column} for calendar year {year}."
        ]

    column_pattern = (
        rf"(?:[a-z_][a-z0-9_]*\.)?"
        rf"{re.escape(required_bare_column)}"
    )

    if not re.search(
        rf"\b{column_pattern}\b",
        where_clause,
    ):
        errors.append(
            "The SQL must apply the requested year to "
            f"{intent.required_temporal_column}, not another date column."
        )

    if intent.forbid_other_temporal_columns:
        referenced_date_columns = {
            match.group(1).lower()
            for match in re.finditer(
                r"\b(?:[a-z_][a-z0-9_]*\.)?([a-z_][a-z0-9_]*_date)\b",
                where_clause,
            )
        }
        extras = sorted(
            column
            for column in referenced_date_columns
            if column != required_bare_column
        )
        if extras:
            errors.append(
                "The SQL adds an unrequested temporal filter on: "
                + ", ".join(extras)
                + f". Use only {intent.required_temporal_column} for this request."
            )

    year_text = str(year)

    like_year = bool(
        re.search(
            rf"\b{column_pattern}\b\s+like\s+['\"]{year_text}-%['\"]",
            where_clause,
        )
    )

    strftime_year = bool(
        re.search(
            rf"strftime\s*\(\s*['\"]%y['\"]\s*,\s*"
            rf"{column_pattern}\s*\)\s*=\s*['\"]{year_text}['\"]",
            where_clause,
        )
    )

    substr_year = bool(
        re.search(
            rf"substr\s*\(\s*{column_pattern}\s*,\s*1\s*,\s*4\s*\)"
            rf"\s*=\s*['\"]{year_text}['\"]",
            where_clause,
        )
    )

    lower_bound = bool(
        re.search(
            rf"\b{column_pattern}\b\s*>=\s*['\"]{year}-01-01['\"]",
            where_clause,
        )
    )
    upper_exclusive = bool(
        re.search(
            rf"\b{column_pattern}\b\s*<\s*['\"]{next_year}-01-01['\"]",
            where_clause,
        )
    )
    upper_inclusive = bool(
        re.search(
            rf"\b{column_pattern}\b\s*<=\s*['\"]{year}-12-31['\"]",
            where_clause,
        )
    )
    range_year = lower_bound and (upper_exclusive or upper_inclusive)

    between_year = bool(
        re.search(
            rf"\b{column_pattern}\b\s+between\s+"
            rf"['\"]{year}-01-01['\"]\s+and\s+"
            rf"['\"]{year}-12-31['\"]",
            where_clause,
        )
    )

    if not (like_year or strftime_year or substr_year or range_year or between_year):
        errors.append(
            "The SQL does not correctly restrict "
            f"{intent.required_temporal_column} to calendar year {year}. "
            "Use LIKE 'YYYY-%', STRFTIME('%Y', column) = 'YYYY', "
            "or an equivalent year-boundary range."
        )

    # A %Y expression returns a 4-digit year.  Comparing it with a full date
    # or a different year is always wrong for this contract.
    for match in re.finditer(
        rf"strftime\s*\(\s*['\"]%y['\"]\s*,\s*"
        rf"{column_pattern}\s*\)\s*=\s*['\"]([^'\"]+)['\"]",
        where_clause,
    ):
        compared_value = match.group(1)
        if compared_value != year_text:
            errors.append(
                "STRFTIME('%Y', "
                f"{required_bare_column}) must be compared with "
                f"'{year_text}', not {compared_value!r}."
            )

    # A whole-year request must not be narrowed to one arbitrary retrieved date.
    exact_date_equality = re.search(
        r"\b(?:[a-z_][a-z0-9_]*\.)?"
        r"[a-z_][a-z0-9_]*_date\b\s*=\s*"
        r"['\"]\d{4}-\d{2}-\d{2}['\"]",
        where_clause,
    )
    if exact_date_equality:
        errors.append(
            "The user requested a whole calendar year, so an exact YYYY-MM-DD "
            "database value must not be added as an extra date filter."
        )

    return errors


def _validate_project_expense_row_listing(
    sql: str,
    intent: QuestionIntent,
) -> list[str]:
    """Preserve row-level project_expenses semantics for direct list-all requests."""

    if not intent.require_project_expense_rows:
        return []

    normalized = normalize_sql_fragment(sql)
    errors: list[str] = []

    if re.search(
        r"\b(?:sum|count|avg|min|max|group_concat|total)\s*\(",
        normalized,
    ):
        errors.append(
            "The user asked for the project expense rows themselves, not an aggregate."
        )

    if re.search(r"\bgroup\s+by\b", normalized):
        errors.append(
            "The user asked for all project expense rows, so GROUP BY must not collapse them."
        )

    if re.search(r"\blimit\s+\d+\b", normalized):
        errors.append(
            "The user asked for all project expense rows, so the SQL must not add LIMIT."
        )

    return errors


def _validate_contractor_completion_projection_grain(
    sql: str,
    question: str,
) -> list[str]:
    """Keep completion-percentage predicates at contractor answer grain.

    A question such as::

        "give me contractor name and specialisation for completion percent is 100"

    asks for contractor fields while using completion_percentage only as a
    construction-activity filter.  The filter column must not be forced into
    SELECT, and joining one contractor to several matching activities must not
    duplicate the contractor-level answer.

    If the user explicitly asks to display an activity-level field (including
    completion_percentage), activity-grain rows are allowed and this guard does
    not force DISTINCT.
    """

    normalized_question = normalize_sql_fragment(question.replace("_", " "))
    completion_filter = bool(
        re.search(
            r"\bcompletion\s+percent(?:age)?\b\s*"
            r"(?:is|equals?|equal\s+to|=|!=|<>|>=|<=|>|<)\s*"
            r"[-+]?\d+(?:\.\d+)?(?:\s*%)?\b",
            normalized_question,
            flags=re.IGNORECASE,
        )
    )
    if not completion_filter:
        return []

    requested = set(detect_direct_projection_columns(question))
    if "contractor_name" not in requested:
        return []

    errors: list[str] = []
    select_clause = normalize_sql_fragment(extract_select_clause(sql))

    # completion_percentage is a WHERE/HAVING predicate here, not an answer
    # field, unless the user explicitly placed it in the display projection.
    if "completion_percentage" not in requested and re.search(
        r"\b(?:[a-z_][a-z0-9_]*\.)?completion_percentage\b",
        select_clause,
        flags=re.IGNORECASE,
    ):
        errors.append(
            "completion_percentage is a filter condition in this question, not a requested output. "
            "Keep it in the filter and return only the requested contractor fields."
        )

    activity_detail_outputs = {
        "activity_id",
        "activity_name",
        "activity_status",
        "completion_percentage",
    }
    if requested & activity_detail_outputs:
        return errors

    referenced_tables = extract_referenced_tables(sql)
    if "construction_activities" not in referenced_tables:
        return errors

    normalized_sql = normalize_sql_fragment(sql)

    # A correlated EXISTS naturally preserves one row per contractor without
    # DISTINCT, so do not reject that equivalent formulation.
    if re.search(r"\bexists\s*\(", normalized_sql, flags=re.IGNORECASE):
        return errors

    has_distinct = bool(
        re.search(r"\bselect\s+distinct\b", normalized_sql, flags=re.IGNORECASE)
    )

    group_clause = normalize_sql_fragment(extract_group_by_clause(sql))
    groups_contractor = bool(
        re.search(
            r"\b(?:[a-z_][a-z0-9_]*\.)?contractor_name\b",
            group_clause,
            flags=re.IGNORECASE,
        )
    )
    if "specialisation" in requested:
        groups_contractor = groups_contractor and bool(
            re.search(
                r"\b(?:[a-z_][a-z0-9_]*\.)?specialisation\b",
                group_clause,
                flags=re.IGNORECASE,
            )
        )

    if not has_distinct and not groups_contractor:
        errors.append(
            "The question asks for contractor-level results while filtering through construction_activities. "
            "A contractor can have multiple matching activities, so return each contractor once using "
            "SELECT DISTINCT, contractor-level GROUP BY, or an equivalent EXISTS formulation."
        )

    return errors
