"""
Deterministic answer builders: empty, single-row, scoped multi-row and multi-row answers.
Used by ``preview.generate_candidate_preview`` and ``generate.generate_final_answer``.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from typing import Any

from app.alpha_sql.answer.formatting import (
    DEFAULT_MAX_SUMMARY_ROWS,
    _entity_word,
    _find_identity_column,
    _format_value,
    _humanize_column,
    _normalize_question,
    _plural_entity_from_column,
    _preferred_columns_for_row,
    _question_identity_priority,
    _singular_entity_from_column,
)
from app.domain.vocabulary import (  # (schema knowledge, plan step 3.5)
    ANSWER_IDENTITY_COLUMNS as IDENTITY_COLUMNS,
)


def _build_empty_answer(
    question: str,
) -> str:
    q = _normalize_question(question)

    # Safe high-confidence rewrite for the benchmark/use-case that motivated
    # this feature. The threshold is copied from the user's own question;
    # the only database-derived claim is that the approved query returned no
    # matching project rows.
    budget_match = re.search(
        (
            r"\bprojects?\b.*?\bspent\b.*?"
            r"(more than|greater than|over|above|at least|"
            r"less than|below|under|at most)\s+"
            r"(\d+(?:\.\d+)?)\s*%.*?"
            r"\bapproved\s+budget\b"
        ),
        q,
    )

    if budget_match:
        comparison = budget_match.group(1)
        percentage = budget_match.group(2)
        return (
            "No projects have spent "
            f"{comparison} {percentage}% of their approved budget."
        )

    entity = _entity_word(question)

    if entity == "records":
        return "No database records matched the requested condition."

    return f"No {entity} matched the requested condition."


def _build_single_row_answer(
    row: Mapping[str, Any],
    question: str,
) -> str:
    if not row:
        return "The approved query returned one empty record."

    if row.get("result_scope") is not None:
        scope = str(row.get("result_scope"))
        return (
            f"{_scope_display_label(scope)}: "
            + _scoped_row_summary(
                row,
                scope=scope,
                question=question,
                maximum_details=6,
            )
            + "."
        )

    if len(row) == 1:
        column = next(iter(row))
        value = _format_value(
            column,
            row[column],
        )
        entity = _singular_entity_from_column(column)

        if entity != "result":
            return f"The matching {entity} is {value}."

        return f"The result is {value}."

    identity_column = _find_identity_column(
        row,
        question,
    )

    if identity_column is not None:
        identity_value = _format_value(
            identity_column,
            row[identity_column],
        )
        entity = _singular_entity_from_column(identity_column)
        intro = f"The matching {entity} is {identity_value}."
    else:
        intro = "The approved query returned one matching record."

    detail_columns = _preferred_columns_for_row(
        row,
        identity_column=identity_column,
        maximum=6,
    )

    if not detail_columns:
        return intro

    details = "; ".join(
        (
            f"{_humanize_column(column).capitalize()}: "
            f"{_format_value(column, row[column])}"
        )
        for column in detail_columns
    )

    return f"{intro} {details}."


def _row_summary(
    row: Mapping[str, Any],
    *,
    question: str,
    maximum_details: int,
) -> str:
    identity_column = _find_identity_column(
        row,
        question,
    )

    if identity_column is not None:
        prefix = _format_value(
            identity_column,
            row[identity_column],
        )
    else:
        prefix = "Record"

    detail_columns = _preferred_columns_for_row(
        row,
        identity_column=identity_column,
        maximum=maximum_details,
    )

    if not detail_columns:
        return prefix

    details = ", ".join(
        (f"{_humanize_column(column)}: {_format_value(column, row[column])}")
        for column in detail_columns
    )

    return f"{prefix} ({details})"


def _distinct_non_null_values(
    rows: list[dict[str, Any]],
    column: str,
) -> list[Any]:
    """Return distinct non-null values while preserving result order."""

    values: list[Any] = []
    seen: set[str] = set()

    for row in rows:
        if column not in row:
            continue

        value = row[column]
        if value is None:
            continue

        marker = json.dumps(
            value,
            sort_keys=True,
            ensure_ascii=False,
            default=str,
        )

        if marker in seen:
            continue

        seen.add(marker)
        values.append(value)

    return values


def _find_row_entity_column(
    rows: list[dict[str, Any]],
    question: str,
    *,
    primary_identity_column: str | None,
) -> str | None:
    """
    Find the identity column that best describes individual result rows.

    Example:
        One contractor may own three activity rows. In that case
        ``contractor_name`` is the primary matched entity, while
        ``activity_name`` is the row entity. This prevents previews such as
        "3 matching contractors" when the query actually returned three
        activities for one contractor.
    """

    if not rows:
        return None

    row_count = len(rows)
    candidates: list[tuple[int, int, str]] = []
    priority = _question_identity_priority(question)

    for priority_index, column in enumerate(priority):
        if column == primary_identity_column:
            continue

        if not all(column in row for row in rows):
            continue

        distinct_count = len(
            _distinct_non_null_values(
                rows,
                column,
            )
        )

        if distinct_count <= 1:
            continue

        # Prefer an identity that uniquely identifies every returned row.
        # When several do (for example activity_name and project_name), keep
        # the one mentioned first in the user's question.
        unique_row_penalty = 0 if distinct_count == row_count else 1
        candidates.append(
            (
                unique_row_penalty,
                priority_index,
                column,
            )
        )

    if not candidates:
        return None

    candidates.sort()
    return candidates[0][2]


def _scope_display_label(
    scope: Any,
    rows: list[Mapping[str, Any]] | None = None,
) -> str:
    raw = str(scope or "result").strip().lower()
    scope_rows = rows or []

    # Stable user-facing labels for mixed-scope answers.  The SQL generator is
    # allowed to use equivalent internal scope names, so user-facing wording is
    # derived from both the scope token and the actual populated columns.
    has_activity = any(row.get("activity_name") is not None for row in scope_rows)
    has_project_procurement = any(
        row.get("project_material_name") is not None
        or row.get("project_po_number") is not None
        for row in scope_rows
    )

    if raw == "target_entity_details":
        return "Target activity details" if has_activity else "Target entity details"

    if raw == "peer_comparison":
        return (
            "Progress comparison with other activities"
            if has_activity
            else "Peer comparison"
        )

    if has_project_procurement and "project" in raw:
        return "Project-level materials and purchase orders"

    if raw in {
        "project_scope_material_po",
        "project_scope_materials_pos",
        "project_broader_scope_materials_pos",
    }:
        return "Project-level materials and purchase orders"

    value = raw.replace("_", " ")
    words = value.split()
    rendered: list[str] = []
    for word in words:
        lower = word.lower()
        if lower == "po":
            rendered.append("PO")
        elif lower == "id":
            rendered.append("ID")
        else:
            rendered.append(word)
    if not rendered:
        return "Result"
    rendered[0] = rendered[0].capitalize()
    return " ".join(rendered).strip()


def _non_null_scope_row(row: Mapping[str, Any]) -> dict[str, Any]:
    return {
        str(column): value
        for column, value in row.items()
        if column != "result_scope" and value is not None
    }


def _scoped_identity_column(
    row: Mapping[str, Any],
    *,
    scope: str,
    question: str,
) -> str | None:
    """Choose an identity that matches the semantic branch, not NULL padding."""

    scope_lower = scope.lower()

    # For a dedicated target branch, prefer the identity value explicitly named
    # in the user's question. This prevents a related output (for example the
    # contractor name) from becoming the headline for an activity-target row.
    if "target" in scope_lower:
        normalized_question = _normalize_question(question)
        for candidate in IDENTITY_COLUMNS:
            value = row.get(candidate)
            if value is None or not isinstance(value, str):
                continue
            normalized_value = _normalize_question(value)
            if normalized_value and normalized_value in normalized_question:
                return candidate

    if "activity" in scope_lower:
        for candidate in ("activity_name",):
            if row.get(candidate) is not None:
                return candidate

    if "material" in scope_lower:
        for candidate in row:
            if row.get(candidate) is not None and (
                candidate == "material_name" or candidate.endswith("_material_name")
            ):
                return candidate

    if "purchase" in scope_lower or re.search(r"\bpo\b", scope_lower):
        for candidate in row:
            if row.get(candidate) is not None and (
                candidate == "po_number" or candidate.endswith("_po_number")
            ):
                return candidate

    return _find_identity_column(row, question)


def _scoped_row_summary(
    row: Mapping[str, Any],
    *,
    scope: str,
    question: str,
    maximum_details: int = 5,
) -> str:
    clean_row = _non_null_scope_row(row)
    if not clean_row:
        return "No branch-specific values"

    identity_column = _scoped_identity_column(
        clean_row,
        scope=scope,
        question=question,
    )

    if identity_column is not None:
        prefix = _format_value(identity_column, clean_row[identity_column])
    else:
        prefix = "Record"

    detail_columns = _preferred_columns_for_row(
        clean_row,
        identity_column=identity_column,
        maximum=maximum_details,
    )

    # _preferred_columns_for_row may choose a scoped identity alias as a detail
    # if it is not part of the legacy preferred list. Avoid repeating it.
    detail_columns = [column for column in detail_columns if column != identity_column][
        :maximum_details
    ]

    if not detail_columns:
        return prefix

    details = ", ".join(
        f"{_humanize_column(column)}: {_format_value(column, clean_row[column])}"
        for column in detail_columns
    )
    return f"{prefix} ({details})"


def _build_scoped_multi_row_answer(
    rows: list[dict[str, Any]],
    question: str,
) -> str:
    """Summarize mixed-scope UNION results without calling NULLs 'not recorded'."""

    grouped: dict[str, list[dict[str, Any]]] = {}
    ordered_scopes: list[str] = []

    for row in rows:
        raw_scope = row.get("result_scope")
        scope = str(raw_scope).strip() if raw_scope is not None else "result"
        if scope not in grouped:
            grouped[scope] = []
            ordered_scopes.append(scope)
        grouped[scope].append(row)

    sections: list[str] = []
    remaining_total = 0

    for scope in ordered_scopes:
        scope_rows = grouped[scope]
        shown = scope_rows[:DEFAULT_MAX_SUMMARY_ROWS]
        scope_lower = scope.lower()

        if "target" in scope_lower and "detail" in scope_lower:
            maximum_details = 12
        elif "peer" in scope_lower:
            maximum_details = 4
        else:
            maximum_details = 6

        summaries = [
            _scoped_row_summary(
                row,
                scope=scope,
                question=question,
                maximum_details=maximum_details,
            )
            for row in shown
        ]
        remaining = len(scope_rows) - len(shown)
        remaining_total += max(remaining, 0)

        section = (
            f"{_scope_display_label(scope, scope_rows)} ({len(scope_rows)} row(s)): "
            + "; ".join(summaries)
        )
        if remaining > 0:
            section += f"; +{remaining} more row(s)"
        sections.append(section + ".")

    answer = (
        f"I found {len(rows)} database rows across {len(ordered_scopes)} "
        "result scope(s). " + " ".join(sections)
    )

    # Broader parent-scope fallback is useful context, but it must be explicit
    # that the schema does not prove entity-specific ownership/use.
    broader_scopes = [
        scope.lower()
        for scope in ordered_scopes
        if "scope" in scope.lower()
        and not ("target" in scope.lower() or "peer" in scope.lower())
    ]
    if broader_scopes:
        has_activity_target = any(
            row.get("activity_name") is not None
            for row in rows
            if str(row.get("result_scope", "")).lower().startswith("target")
        )
        if any("project" in scope for scope in broader_scopes) and has_activity_target:
            answer += (
                " Project-level materials and purchase orders are shown as context "
                "for the target activity's project; the current schema does not "
                "prove that those materials or POs were used specifically by the "
                "target activity."
            )
        else:
            answer += (
                " Broader-scope rows are contextual only; the current schema does "
                "not prove that they belong specifically to the target entity."
            )

    if remaining_total > 0:
        answer += " The complete result table contains the remaining rows."

    return answer


def _build_multi_row_answer(
    rows: list[dict[str, Any]],
    question: str,
) -> str:
    if any(row.get("result_scope") is not None for row in rows):
        return _build_scoped_multi_row_answer(rows, question)

    first_row = rows[0]
    identity_column = _find_identity_column(
        first_row,
        question,
    )

    # A one-column result is naturally expressed as a list of entities.
    if (
        identity_column is not None
        and len(first_row) == 1
        and all(identity_column in row for row in rows)
    ):
        values = [
            _format_value(
                identity_column,
                row[identity_column],
            )
            for row in rows
        ]

        plural = _plural_entity_from_column(identity_column)

        if len(values) == 2:
            joined_values = f"{values[0]} and {values[1]}"
        else:
            joined_values = ", ".join(values[:-1]) + f", and {values[-1]}"

        return f"I found {len(rows)} matching {plural}: {joined_values}."

    # Multi-row joins can repeat the primary matched entity. For example, one
    # contractor can own several construction activities. The old formatter
    # used len(rows) as the contractor count and produced "3 matching
    # contractors". Count distinct primary identities and, when possible,
    # describe the rows using a secondary identity such as activity_name.
    primary_values = (
        _distinct_non_null_values(
            rows,
            identity_column,
        )
        if identity_column is not None
        else []
    )

    row_entity_column = _find_row_entity_column(
        rows,
        question,
        primary_identity_column=identity_column,
    )

    # A secondary identity is safe to use as the row label only when it
    # uniquely identifies EVERY returned row.  A purchase order can contain
    # several materials, for example, so 7 rows must never be described as
    # "7 purchase orders" when only 4 distinct PO numbers exist.
    row_entity_is_unique = bool(
        row_entity_column is not None
        and len(
            _distinct_non_null_values(
                rows,
                row_entity_column,
            )
        )
        == len(rows)
    )

    shown_rows = rows[:DEFAULT_MAX_SUMMARY_ROWS]
    maximum_details = 3 if len(first_row) >= 4 else 2

    # Use a child identity only when it really is one-to-one with rows.
    # Otherwise retain the primary identity in each row summary and call the
    # result set "database rows" in the headline.
    summary_identity_column = (
        row_entity_column
        if identity_column is not None
        and primary_values
        and len(primary_values) < len(rows)
        and row_entity_is_unique
        else identity_column
    )

    summaries: list[str] = []
    for row in shown_rows:
        if summary_identity_column is None:
            summaries.append(
                _row_summary(
                    row,
                    question=question,
                    maximum_details=maximum_details,
                )
            )
            continue

        prefix = _format_value(
            summary_identity_column,
            row[summary_identity_column],
        )
        detail_columns = _preferred_columns_for_row(
            row,
            identity_column=summary_identity_column,
            maximum=maximum_details,
        )
        details = ", ".join(
            f"{_humanize_column(column)}: {_format_value(column, row[column])}"
            for column in detail_columns
        )
        summaries.append(f"{prefix} ({details})" if details else prefix)

    if (
        identity_column is not None
        and primary_values
        and len(primary_values) < len(rows)
    ):
        primary_count = len(primary_values)
        primary_singular = _singular_entity_from_column(identity_column)
        primary_label = (
            primary_singular
            if primary_count == 1
            else _plural_entity_from_column(identity_column)
        )

        if row_entity_column is not None and row_entity_is_unique:
            row_label = _plural_entity_from_column(row_entity_column)
            answer = (
                f"I found {len(rows)} {row_label} across "
                f"{primary_count} matching {primary_label}. "
                + "; ".join(summaries)
                + "."
            )
        else:
            answer = (
                f"I found {len(rows)} database rows across "
                f"{primary_count} matching {primary_label}. "
                + "; ".join(summaries)
                + "."
            )
    else:
        identity_label = (
            _plural_entity_from_column(identity_column)
            if identity_column is not None
            else "records"
        )

        answer = (
            f"I found {len(rows)} matching {identity_label}. "
            + "; ".join(summaries)
            + "."
        )

    remaining = len(rows) - len(shown_rows)

    if remaining > 0:
        answer += f" The complete result table contains {remaining} additional row(s)."

    return answer
