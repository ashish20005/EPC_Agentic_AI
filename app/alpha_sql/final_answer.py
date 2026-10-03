from __future__ import annotations
from app.alpha_sql.performance import timed
from app.alpha_sql.result_units import with_result_units, format_percentage

print("[AlphaSQL patch] final-answer-row-count-v4 loaded")
print("[AlphaSQL patch] mixed-scope-preview-v3 loaded")
print("[AlphaSQL patch] explicit-null-display-support-v1 loaded")

import json
import os
import re
from collections.abc import Mapping
from typing import Any

from app.llm.client import generate_chat_completion


# ------------------------------------------------------------------
# Final-answer configuration
# ------------------------------------------------------------------
#
# The normal path is deterministic and therefore adds no extra LLM
# latency after HITL approval.  For wide/complex result sets, an optional
# local-LLM summarizer can be enabled with:
#
#     FINAL_ANSWER_USE_LLM=true
#
# The deterministic formatter remains the fallback if that call fails.
# ------------------------------------------------------------------
FINAL_ANSWER_USE_LLM_ENV = "FINAL_ANSWER_USE_LLM"
DEFAULT_LLM_MAX_TOKENS = 220
DEFAULT_MAX_SUMMARY_ROWS = 8


COLUMN_LABELS: dict[str, str] = {
    "project_id": "project ID",
    "project_name": "project",
    "client_name": "client",
    "location": "location",
    "start_date": "start date",
    "planned_start_date": "planned start date",
    "actual_start_date": "actual start date",
    "planned_end_date": "planned end date",
    "actual_end_date": "actual end date",
    "approved_budget": "approved budget",
    "project_status": "project status",
    "vendor_id": "vendor ID",
    "vendor_name": "vendor",
    "vendor_category": "vendor category",
    "performance_rating": "performance rating",
    "material_id": "material ID",
    "material_name": "material",
    "material_category": "material category",
    "unit": "unit",
    "standard_cost": "standard cost",
    "po_id": "purchase order ID",
    "po_number": "purchase order",
    "order_date": "order date",
    "expected_delivery_date": "expected delivery date",
    "total_amount": "total amount",
    "po_status": "purchase order status",
    "ordered_quantity": "ordered quantity",
    "unit_price": "unit price",
    "delivery_status": "delivery status",
    "inspection_status": "inspection status",
    "actual_delivery_date": "actual delivery date",
    "delivered_quantity": "delivered quantity",
    "contractor_id": "contractor ID",
    "contractor_name": "contractor",
    "activity_id": "activity ID",
    "activity_name": "activity",
    "activity_status": "activity status",
    "completion_percentage": "completion percentage",
    "delay_reason": "delay reason",
    "expense_category": "expense category",
    "expense_date": "expense date",
    "amount": "amount",
    "total_expense": "total expense",
    "total_expenses": "total expenses",
    "total_po_amount": "total purchase order amount",
    "difference": "difference",
    "percentage_spent": "percentage spent",
    "category_expense": "category expense",
    "milestone_name": "milestone",
    "milestone_status": "milestone status",
    "result_scope": "result scope",
    "project_material_name": "project-level material",
    "project_po_number": "project-level purchase order",
}


# Current workbook labels also work for packed (non-snake-case) headers.
from app.database.project_profile import COLUMN_ALIASES, column_label
for _column, _aliases in COLUMN_ALIASES.items():
    COLUMN_LABELS[_column] = _aliases[0]


IDENTITY_COLUMNS: tuple[str, ...] = (
    "projectdescription", "projectid", "number", "name", "username", "loginname",
    "project_name",
    "vendor_name",
    "po_number",
    "material_name",
    "contractor_name",
    "activity_name",
    "milestone_name",
    "expense_category",
)


PREFERRED_DETAIL_COLUMNS: tuple[str, ...] = (
    "projectdescription", "actualcost", "number", "status", "name", "actualpercentage", "username", "designation",
    "project_name",
    "vendor_name",
    "po_number",
    "material_name",
    "contractor_name",
    "activity_name",
    "activity_status",
    "completion_percentage",
    "planned_start_date",
    "planned_end_date",
    "actual_start_date",
    "actual_end_date",
    "delay_reason",
    "expense_category",
    "total_expenses",
    "total_expense",
    "approved_budget",
    "percentage_spent",
    "total_po_amount",
    "difference",
    "performance_rating",
    "ordered_quantity",
    "po_status",
    "project_status",
)


def _environment_flag(
    name: str,
    default: bool = False,
) -> bool:
    raw_value = os.getenv(name)

    if raw_value is None:
        return default

    return raw_value.strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


def _normalize_question(question: str) -> str:
    return " ".join(
        question.strip().lower().split()
    )


def _extract_rows(
    execution_result: Any,
) -> list[dict[str, Any]]:
    """
    Convert the query executor payload into a predictable list of dicts.

    Production execution results are dictionaries containing ``rows``.
    List/tuple support is retained for tests and older compatibility paths.
    """

    if execution_result is None:
        return []

    raw_rows: Any

    if isinstance(execution_result, Mapping):
        raw_rows = execution_result.get(
            "rows",
            [],
        )
    elif isinstance(execution_result, (list, tuple)):
        raw_rows = execution_result
    else:
        return []

    if not isinstance(raw_rows, (list, tuple)):
        return []

    rows: list[dict[str, Any]] = []

    for raw_row in raw_rows:
        if isinstance(raw_row, Mapping):
            rows.append(dict(raw_row))
            continue

        # Older tests occasionally use scalar values. Preserve them in a
        # single-column row instead of failing final-answer generation.
        rows.append({"value": raw_row})

    return rows


def _humanize_column(column: str) -> str:
    normalized = column.strip().lower()

    if normalized in COLUMN_LABELS:
        return COLUMN_LABELS[normalized]

    return normalized.replace("_", " ")


def _is_percentage_column(column: str) -> bool:
    normalized = column.lower()

    return (
        "percentage" in normalized
        or normalized.endswith("_percent")
        or normalized.endswith("_pct")
    )


def _format_number(
    value: int | float,
    *,
    percentage: bool,
) -> str:
    if isinstance(value, bool):
        return str(value)

    numeric_value = float(value)

    if percentage:
        rendered = f"{numeric_value:,.2f}".rstrip("0").rstrip(".")
        return f"{rendered}%"

    if numeric_value.is_integer():
        return f"{int(numeric_value):,}"

    return f"{numeric_value:,.2f}".rstrip("0").rstrip(".")


def _format_value(
    column: str,
    value: Any,
) -> str:
    if value is None:
        return "not recorded"

    if isinstance(value, (int, float)) and not isinstance(value, bool):
        percentage_text = format_percentage(column, value)
        if percentage_text is not None:
            return percentage_text
        return _format_number(
            value,
            percentage=_is_percentage_column(column),
        )

    if isinstance(value, bool):
        return "yes" if value else "no"

    if isinstance(value, (dict, list, tuple)):
        return json.dumps(
            value,
            ensure_ascii=False,
            default=str,
        )

    return str(value)


def _entity_word(question: str) -> str:
    q = _normalize_question(question)

    entity_patterns: tuple[tuple[str, str], ...] = (
        (r"\bpurchase\s+orders?\b", "purchase orders"),
        (r"\bprojects?\b", "projects"),
        (r"\bvendors?\b", "vendors"),
        (r"\bmaterials?\b", "materials"),
        (r"\bcontractors?\b", "contractors"),
        (r"\bactivit(?:y|ies)\b", "activities"),
        (r"\bmilestones?\b", "milestones"),
        (r"\bdeliver(?:y|ies)\b", "deliveries"),
    )

    for pattern, label in entity_patterns:
        if re.search(pattern, q):
            return label

    return "records"


def _singular_entity_from_column(column: str) -> str:
    mapping = {
        "project_name": "project",
        "vendor_name": "vendor",
        "po_number": "purchase order",
        "material_name": "material",
        "contractor_id": "contractor ID",
    "contractor_name": "contractor",
    "activity_id": "activity ID",
        "activity_name": "activity",
        "milestone_name": "milestone",
        "expense_category": "expense category",
    }

    return mapping.get(
        column,
        "result",
    )


def _plural_entity_from_column(column: str) -> str:
    singular = _singular_entity_from_column(
        column
    )

    irregular = {
        "expense category": "expense categories",
        "activity": "activities",
        "result": "results",
    }

    if singular in irregular:
        return irregular[singular]

    return singular + "s"


def _question_identity_priority(
    question: str,
) -> list[str]:
    """
    Order identity columns by where their entity is first mentioned in the
    original question. This keeps a PO question centered on ``po_number`` and
    a vendor question centered on ``vendor_name`` even when project_name is
    also present in every returned row.
    """

    q = _normalize_question(question)

    patterns: tuple[tuple[str, str], ...] = (
        ("po_number", r"\bpurchase\s+orders?\b"),
        ("vendor_name", r"\bvendors?\b"),
        ("project_name", r"\bprojects?\b"),
        ("material_name", r"\bmaterials?\b"),
        ("contractor_name", r"\bcontractors?\b"),
        ("activity_name", r"\bactivit(?:y|ies)\b"),
        ("milestone_name", r"\bmilestones?\b"),
        ("expense_category", r"\bexpense\s+categor(?:y|ies)\b"),
    )

    positioned: list[tuple[int, str]] = []

    for column, pattern in patterns:
        match = re.search(pattern, q)
        if match:
            positioned.append((match.start(), column))

    positioned.sort(key=lambda item: item[0])

    ordered = [
        column
        for _, column in positioned
    ]

    for column in IDENTITY_COLUMNS:
        if column not in ordered:
            ordered.append(column)

    return ordered


def _find_identity_column(
    row: Mapping[str, Any],
    question: str = "",
) -> str | None:
    priority = _question_identity_priority(question)

    # Never choose a NULL placeholder as an identity. Mixed-scope UNION rows
    # intentionally contain NULLs for columns owned by another result branch.
    for column in priority:
        if column in row and row[column] is not None:
            return column

    # Scope-qualified output aliases such as project_material_name and
    # project_po_number should still behave like their base identity columns.
    for base_column in priority:
        suffix = "_" + base_column
        for column, value in row.items():
            if value is None:
                continue
            if column.lower().endswith(suffix):
                return column

    return None


def _preferred_columns_for_row(
    row: Mapping[str, Any],
    *,
    identity_column: str | None,
    maximum: int,
) -> list[str]:
    selected: list[str] = []

    for column in PREFERRED_DETAIL_COLUMNS:
        if (
            column in row
            and column != identity_column
            and column not in selected
        ):
            selected.append(column)

        if len(selected) >= maximum:
            return selected

    for column in row.keys():
        if (
            column != identity_column
            and column not in selected
        ):
            selected.append(column)

        if len(selected) >= maximum:
            break

    return selected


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
        return (
            "No database records matched the requested condition."
        )

    return (
        f"No {entity} matched the requested condition."
    )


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
        entity = _singular_entity_from_column(
            column
        )

        if entity != "result":
            return f"The matching {entity} is {value}."

        return (
            f"The result is {value}."
        )

    identity_column = _find_identity_column(
        row,
        question,
    )

    if identity_column is not None:
        identity_value = _format_value(
            identity_column,
            row[identity_column],
        )
        entity = _singular_entity_from_column(
            identity_column
        )
        intro = (
            f"The matching {entity} is {identity_value}."
        )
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
        (
            f"{_humanize_column(column)}: "
            f"{_format_value(column, row[column])}"
        )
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
            if (
                row.get(candidate) is not None
                and (
                    candidate == "material_name"
                    or candidate.endswith("_material_name")
                )
            ):
                return candidate

    if "purchase" in scope_lower or re.search(r"\bpo\b", scope_lower):
        for candidate in row:
            if (
                row.get(candidate) is not None
                and (
                    candidate == "po_number"
                    or candidate.endswith("_po_number")
                )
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
    detail_columns = [
        column
        for column in detail_columns
        if column != identity_column
    ][:maximum_details]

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
        "result scope(s). "
        + " ".join(sections)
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

        plural = _plural_entity_from_column(
            identity_column
        )

        if len(values) == 2:
            joined_values = (
                f"{values[0]} and {values[1]}"
            )
        else:
            joined_values = (
                ", ".join(values[:-1])
                + f", and {values[-1]}"
            )

        return (
            f"I found {len(rows)} matching {plural}: "
            f"{joined_values}."
        )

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
        ) == len(rows)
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
        summaries.append(
            f"{prefix} ({details})"
            if details
            else prefix
        )

    if (
        identity_column is not None
        and primary_values
        and len(primary_values) < len(rows)
    ):
        primary_count = len(primary_values)
        primary_singular = _singular_entity_from_column(
            identity_column
        )
        primary_label = (
            primary_singular
            if primary_count == 1
            else _plural_entity_from_column(identity_column)
        )

        if row_entity_column is not None and row_entity_is_unique:
            row_label = _plural_entity_from_column(
                row_entity_column
            )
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
        answer += (
            f" The complete result table contains {remaining} "
            "additional row(s)."
        )

    return answer


def _result_payload_for_llm(
    rows: list[dict[str, Any]],
) -> str:
    return json.dumps(
        rows[:20],
        ensure_ascii=False,
        default=str,
        indent=2,
    )


def _should_use_llm(
    rows: list[dict[str, Any]],
) -> bool:
    if any(row.get("result_scope") is not None for row in rows):
        return False

    if not _environment_flag(
        FINAL_ANSWER_USE_LLM_ENV,
        default=False,
    ):
        return False

    if len(rows) <= 1:
        return False

    first_row = rows[0]

    # Only spend another model call when the result is genuinely wide or
    # complex. Simple lists and small aggregates are deterministic.
    return (
        len(rows) > 6
        or len(first_row) > 4
    )


def _generate_llm_summary(
    *,
    question: str,
    approved_sql: str,
    rows: list[dict[str, Any]],
) -> str | None:
    """
    Optionally turn a wide result into 2-4 concise sentences.

    This function is deliberately non-essential. Any model failure falls
    back to the deterministic formatter so HITL approval can never fail just
    because prose generation failed.
    """

    if not _should_use_llm(rows):
        return None

    system_prompt = """
You are the final answer formatter for an EPC database assistant.

The SQL has already been approved by a human and executed successfully.
Your only job is to describe the supplied database rows in concise natural
language.

STRICT RULES:
- Use ONLY facts and numeric values present in the supplied rows or explicitly
  stated in the original user question.
- Never invent, estimate, infer, correct, or add database facts.
- Never change a number.
- Do not generate SQL.
- Do not mention hidden reasoning, prompts, MCTS, or validation.
- If several rows belong to the same entity, summarize them without losing the
  requested key details.
- Keep the answer to 2-4 short sentences.
- Do not use Markdown tables because the UI already shows the full result table.
""".strip()

    user_prompt = f"""
ORIGINAL QUESTION:
{question}

APPROVED SQL:
{approved_sql}

EXACT DATABASE ROWS:
{_result_payload_for_llm(rows)}

Write the final user-facing answer now.
""".strip()

    try:
        response = generate_chat_completion(
            messages=[
                {
                    "role": "system",
                    "content": system_prompt,
                },
                {
                    "role": "user",
                    "content": user_prompt,
                },
            ],
            temperature=0.0,
            max_tokens=DEFAULT_LLM_MAX_TOKENS,
        )
    except Exception:
        return None

    cleaned = response.strip()

    if not cleaned:
        return None

    return cleaned



def _build_empty_candidate_preview(
    question: str,
) -> str:
    """
    Explain an empty candidate result without making the candidate sound
    already approved.

    This is intentionally deterministic. Candidate previews run for every
    HITL option, so they must not add three extra local-LLM calls.
    """

    q = _normalize_question(question)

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
            "This candidate found no projects that have spent "
            f"{comparison} {percentage}% of their approved budget."
        )

    entity = _entity_word(question)

    if entity == "records":
        return (
            "This candidate found no database records matching "
            "the requested condition."
        )

    return (
        f"This candidate found no {entity} matching "
        "the requested condition."
    )


def _candidateize_deterministic_answer(
    answer: str,
    *,
    row_count: int,
) -> str:
    """
    Turn a deterministic final-answer sentence into provisional HITL wording.

    The preview describes only what THIS SQL candidate returned. It does not
    claim that the database answer is correct until a human approves it.
    """

    cleaned = answer.strip()

    if not cleaned:
        return (
            "This candidate executed successfully. Review its SQL and "
            "database result below before approval."
        )

    if cleaned.startswith("I found "):
        return (
            "This candidate returned "
            + cleaned[len("I found "):]
        )

    if row_count == 1:
        return (
            "This candidate returned one database row. "
            + cleaned
        )

    return (
        f"This candidate returned {row_count} database rows. "
        + cleaned
    )


@timed("preview_formatting")
@with_result_units
def generate_candidate_preview(
    *,
    question: str,
    sql: str,
    execution_result: Any,
    execution_error: str | None = None,
) -> str:
    """
    Produce a provisional natural-language preview for one HITL candidate.

    Important design rules:
    - Never execute SQL here; use the candidate's existing execution payload.
    - Never call the LLM here; three candidate previews must add effectively
      no inference latency.
    - Use provisional wording such as "This candidate..." because the human
      has not approved the SQL yet.
    - The ``sql`` parameter is kept for interface symmetry and future audit
      logging, but it is not interpreted or modified by this formatter.
    """

    _ = sql

    if execution_error:
        return (
            "This candidate could not produce a usable database result "
            f"because execution reported an error: {execution_error}"
        )

    if isinstance(execution_result, Mapping):
        success = execution_result.get("success")

        if success is False:
            message = execution_result.get("message")

            if isinstance(message, str) and message.strip():
                return (
                    "This candidate could not produce a database answer: "
                    f"{message.strip()}"
                )

            return (
                "This candidate could not produce a database answer."
            )

    rows = _extract_rows(execution_result)

    if not rows:
        return _build_empty_candidate_preview(question)

    if isinstance(execution_result, Mapping) and execution_result.get('has_more'):
        return f"This candidate has more than {len(rows)} matching rows. This is a preview; approval displays the full result."

    if len(rows) == 1:
        deterministic_answer = _build_single_row_answer(
            rows[0],
            question,
        )
    else:
        deterministic_answer = _build_multi_row_answer(
            rows,
            question,
        )

    return _candidateize_deterministic_answer(
        deterministic_answer,
        row_count=len(rows),
    )

@timed("answer_formatting")
@with_result_units
def generate_final_answer(
    *,
    question: str,
    approved_sql: str,
    execution_result: Any,
    execution_error: str | None = None,
) -> str:
    """
    Produce the final natural-language answer after HITL approval.

    The function never executes SQL. It consumes only the already-approved
    candidate and its existing execution payload.
    """

    if execution_error:
        return (
            "The SQL candidate was approved, but its database execution "
            f"reported an error: {execution_error}"
        )

    if isinstance(execution_result, Mapping):
        success = execution_result.get(
            "success"
        )

        if success is False:
            message = execution_result.get(
                "message"
            )

            if isinstance(message, str) and message.strip():
                return (
                    "The approved SQL could not return a database answer: "
                    f"{message.strip()}"
                )

            return (
                "The approved SQL could not return a database answer."
            )

    rows = _extract_rows(
        execution_result
    )

    if re.search(r"\b(explain|meaning|definition|define)\b|\bwhat\b.*\bmeans?\b", question, re.I):
        return _explain_result(question, approved_sql, rows)

    if not rows:
        return _build_empty_answer(
            question
        )

    if len(rows) == 1:
        return _build_single_row_answer(
            rows[0],
            question,
        )

    if len(rows) > DEFAULT_MAX_SUMMARY_ROWS:
        return f"Returned all {len(rows):,} matching rows. Every returned row and column is shown in the result table below."

    llm_answer = _generate_llm_summary(
        question=question,
        approved_sql=approved_sql,
        rows=rows,
    )

    if llm_answer is not None:
        return llm_answer

    return _build_multi_row_answer(
        rows,
        question,
    )


def _explain_result(question, sql, rows):
    """Explain schema concepts after MCTS and approval, without guessing units/formulas."""
    from app.alpha_sql.structural_validator import SQLStructure
    descriptions = {
        'forecastpercentage': 'Forecast percentage represents progress according to the forecast schedule. It differs from actual percentage, which records achieved progress, and planned percentage, which follows the planned schedule.',
        'planpercentage': 'Planned percentage represents progress according to the planned schedule, rather than progress actually achieved.',
        'actualpercentage': 'Actual percentage represents recorded progress achieved, rather than planned or forecast progress.',
    }
    try:
        structure = SQLStructure(sql)
        root = structure.scopes[-1]
        fields = {c for projection in root.expression.selects for _, c in structure.origins(projection, root)}
    except Exception:
        fields = set()
    descriptions_used = [text for field, text in descriptions.items() if field in fields]
    if descriptions_used:
        text = ' '.join(descriptions_used)
        text += ' The imported data does not document the exact calculation or reporting date for this metric.'
        if rows:
            text += ' Returned values: ' + '; '.join(', '.join(f'{_humanize_column(k)}: {_format_value(k, v)}' for k, v in row.items()) for row in rows[:3]) + '.'
        else:
            text += ' No matching database row was found.'
        return text
    try:
        return generate_chat_completion(messages=[
            {'role': 'system', 'content': 'Explain the requested database field in plain language. Use the supplied schema field names and raw result only. Distinguish a general definition from undocumented project-specific formulas. Do not assume percentage units, invent facts or merely repeat a number.'},
            {'role': 'user', 'content': json.dumps({'question': question, 'sql': sql, 'raw_rows': rows[:3]}, default=str)}
        ], temperature=0, max_tokens=260, retries=0, timeout_seconds=25)
    except Exception:
        return 'The returned values are shown in the table. A definition for this field is not documented in the imported schema; I cannot establish its exact business meaning.'
