"""
A6 repair helpers: one LLM revision attempt, the deterministic aggregate /
filter shape normalizer, and the second-repair decision helpers.
Called by the executor.
"""

from __future__ import annotations

import re

from app.alpha_sql.intent.pipeline import build_question_intent
from app.alpha_sql.state import ReasoningState
from app.alpha_sql.action_handlers.sanitizers import (
    safely_extract_sql,
    sanitize_a4_output,
)
from app.alpha_sql.action_handlers.support_plan import (
    _generate_chat_completion_text,
)


def try_sql_revision_once(
    state: ReasoningState,
    *,
    system_prompt: str,
    user_prompt: str,
    max_tokens: int,
) -> tuple[str | None, str | None, str]:
    """
    Run one deterministic A6 model call and parse one SQL query.

    Returns:
        sql,
        extraction_error,
        raw_output
    """

    response = _generate_chat_completion_text(
        messages=[
            {
                "role": "system",
                "content": system_prompt.strip(),
            },
            {
                "role": "user",
                "content": user_prompt.strip(),
            },
        ],
        temperature=0.0,
        max_tokens=max_tokens,
        request_label="A6-retry",
    )

    raw_output = response.strip()

    sql, extraction_error = safely_extract_sql(raw_output)

    return (
        sql,
        extraction_error,
        raw_output,
    )


def _find_top_level_sql_keyword(
    sql: str,
    keyword: str,
    *,
    start: int = 0,
) -> int:
    """
    Find a SQL keyword only at parenthesis depth zero.

    This avoids confusing GROUP BY/HAVING/WHERE inside a CTE or derived
    subquery with the clauses of the outer SELECT.
    """

    lower = sql.lower()
    target = keyword.lower()
    depth = 0
    quote: str | None = None
    index = max(0, start)

    while index <= len(sql) - len(target):
        char = sql[index]

        if quote is not None:
            if char == quote:
                # SQL escapes a quote by doubling it.
                if index + 1 < len(sql) and sql[index + 1] == quote:
                    index += 2
                    continue
                quote = None
            index += 1
            continue

        if char in {"'", '"'}:
            quote = char
            index += 1
            continue

        if char == "(":
            depth += 1
            index += 1
            continue

        if char == ")":
            depth = max(0, depth - 1)
            index += 1
            continue

        if depth == 0 and lower.startswith(target, index):
            before = lower[index - 1] if index > 0 else " "
            after_index = index + len(target)
            after = lower[after_index] if after_index < len(lower) else " "

            before_ok = not (before.isalnum() or before == "_")
            after_ok = not (after.isalnum() or after == "_")

            if before_ok and after_ok:
                return index

        index += 1

    return -1


def _next_top_level_clause_position(
    sql: str,
    *,
    after: int,
    keywords: tuple[str, ...],
) -> int:
    """Return the earliest requested outer-clause position after `after`."""

    positions = [
        position
        for keyword in keywords
        if (
            position := _find_top_level_sql_keyword(
                sql,
                keyword,
                start=after,
            )
        )
        >= 0
    ]

    return min(positions) if positions else len(sql)


def _deterministic_required_aggregate_clauses(
    question: str,
) -> tuple[str | None, str | None]:
    """
    Reuse the existing deterministic A4 sanitizer to obtain required
    GROUP BY / HAVING clauses.

    This is not a prewritten SQL answer. It is the same generic semantic
    contract already used by A4, exposed here only for SQL grammar repair.
    """

    operations = sanitize_a4_output(
        "FUNCTIONS:\n- None",
        question=question,
    )

    group_by: str | None = None
    having: str | None = None

    for raw_line in operations.splitlines():
        line = raw_line.strip()
        if line.startswith("- "):
            line = line[2:].strip()

        upper = line.upper()

        if upper.startswith("GROUP BY "):
            group_by = line

        elif upper.startswith("HAVING "):
            having = line

    return group_by, having


def normalize_generated_aggregate_filter_shape(
    sql: str,
    *,
    question: str,
) -> str:
    """
    Repair generic SQLite aggregate-clause placement mistakes before A6.

    Two recurring grammar mistakes from small local models are:

    1. HAVING SUM(...) without an outer GROUP BY.
       -> insert the deterministic A4 GROUP BY.

    2. A derived/CTE relation already contains the aggregation, but the
       outer non-aggregate query uses HAVING aggregate_alias ...
       -> use outer WHERE instead.

    A third safe repair handles a WHERE whose entire outer predicate is an
    aggregate expression when A4 deterministically requires GROUP BY/HAVING.

    The routine never invents tables, joins, literal values or a full SQL
    answer. It only normalizes clause placement using the existing A4
    semantic contract.
    """

    intent = build_question_intent(question)

    if not intent.require_group_by_project:
        return sql

    required_group, required_having = _deterministic_required_aggregate_clauses(
        question
    )

    if required_group is None:
        return sql

    working = sql.strip().rstrip(";").strip()

    top_group = _find_top_level_sql_keyword(
        working,
        "group by",
    )
    top_having = _find_top_level_sql_keyword(
        working,
        "having",
    )
    top_where = _find_top_level_sql_keyword(
        working,
        "where",
    )

    aggregate_pattern = re.compile(
        r"\b(?:sum|count|avg|min|max)\s*\(",
        flags=re.IGNORECASE,
    )

    # --------------------------------------------------------
    # Case A: outer HAVING exists but no outer GROUP BY.
    # --------------------------------------------------------
    if top_having >= 0 and top_group < 0:
        having_end = _next_top_level_clause_position(
            working,
            after=top_having + len("having"),
            keywords=("order by", "limit", "union"),
        )
        having_condition = working[top_having + len("having") : having_end].strip()

        # If HAVING itself still contains an aggregate, it belongs to an
        # aggregate outer query. Supply the GROUP BY required by A4.
        if aggregate_pattern.search(having_condition):
            # Remove an invalid aggregate-only outer WHERE when present.
            if 0 <= top_where < top_having:
                where_condition = working[top_where + len("where") : top_having].strip()

                if aggregate_pattern.search(where_condition) and not re.search(
                    r"\b(?:and|or)\b",
                    where_condition,
                    flags=re.IGNORECASE,
                ):
                    working = (
                        working[:top_where].rstrip()
                        + " "
                        + working[top_having:].lstrip()
                    )
                    top_having = _find_top_level_sql_keyword(
                        working,
                        "having",
                    )

            working = (
                working[:top_having].rstrip()
                + "\n"
                + required_group
                + "\n"
                + working[top_having:].lstrip()
            )

            return working.strip()

        # No aggregate remains in the outer HAVING condition. This normally
        # means aggregation happened inside a CTE/derived table. HAVING is
        # illegal in that non-aggregate outer query; filter the aggregate
        # result with WHERE.
        if top_where < 0:
            working = (
                working[:top_having] + "WHERE" + working[top_having + len("having") :]
            )
            return working.strip()

    # --------------------------------------------------------
    # Case B: aggregate incorrectly placed in outer WHERE, with
    # no HAVING. If the whole WHERE is the aggregate predicate,
    # replace it with deterministic GROUP BY + HAVING.
    # --------------------------------------------------------
    if top_where >= 0 and top_having < 0 and required_having is not None:
        where_end = _next_top_level_clause_position(
            working,
            after=top_where + len("where"),
            keywords=("group by", "order by", "limit", "union"),
        )
        where_condition = working[top_where + len("where") : where_end].strip()

        if aggregate_pattern.search(where_condition) and not re.search(
            r"\b(?:and|or)\b",
            where_condition,
            flags=re.IGNORECASE,
        ):
            suffix = working[where_end:].lstrip()

            # If a GROUP BY was already present after WHERE, don't duplicate.
            existing_group = _find_top_level_sql_keyword(
                suffix,
                "group by",
            )

            if existing_group >= 0:
                # HAVING must follow the existing GROUP BY clause, not
                # precede it. Insert it where that clause ends.
                group_end = _next_top_level_clause_position(
                    suffix,
                    after=existing_group + len("group by"),
                    keywords=("order by", "limit", "union"),
                )
                rest = suffix[group_end:].lstrip()

                working = (
                    working[:top_where].rstrip()
                    + "\n"
                    + suffix[:group_end].rstrip()
                    + "\n"
                    + required_having
                    + ("\n" + rest if rest else "")
                )

                return working.strip()

            replacement_group = required_group + "\n"

            working = (
                working[:top_where].rstrip()
                + "\n"
                + replacement_group
                + required_having
                + ("\n" + suffix if suffix else "")
            )

            return working.strip()

    return working.strip()


def _current_sql_is_cleanly_valid(
    state: ReasoningState,
) -> bool:
    """Return True when the current SQL has no HARD error requiring A6.

    Soft semantic warnings affect reward/ranking, but they are not worth a
    separate LLM repair call.  A6 is reserved for execution, grounding, or
    hard semantic failures.
    """

    sql = state.current_sql()
    execution = state.execution_result

    if not sql or not execution:
        return False

    if state.execution_error:
        return False

    if not execution.get("success"):
        return False

    if not execution.get("semantic_success", True):
        return False

    if not execution.get("value_grounding_success", True):
        return False

    return True


def _compact_sql_for_log(
    sql: str | None,
    *,
    max_length: int = 500,
) -> str:
    """Compact SQL for one-line A6 diagnostic logging."""

    if not sql:
        return "<none>"

    compact = " ".join(sql.strip().split())
    if len(compact) <= max_length:
        return compact
    return compact[: max_length - 3] + "..."


def _should_attempt_second_a6_repair(
    rejection_reason: str | None,
) -> bool:
    """Return True only when a second A6 call has a realistic repair target.

    Deterministic semantic-contract failures such as unresolved relationship
    scope or missing peer coverage are planning problems, not syntax accidents.
    Repeating the same general A6 call for those failures consumed ~10 seconds
    per rollout in the failing run.  Keep the second pass for concrete SQL /
    ownership / join / grounding failures where a local structural correction is
    plausible.
    """

    if not rejection_reason:
        return False

    reason = rejection_reason.lower()

    concrete_repair_markers = (
        "no such column",
        "no such table",
        "syntax",
        "incomplete input",
        "join coverage error",
        "invalid join relationship",
        "column ownership",
        "schema ownership",
        "value grounding",
        "grounding failed",
        "ambiguous column",
        "misuse of aggregate",
        "having",
        "group by",
        "order by term",
        "could not be parsed",
    )

    if any(marker in reason for marker in concrete_repair_markers):
        return True

    planning_only_markers = (
        "relationship-scope error",
        "relationship-scope separation error",
        "peer-comparison coverage error",
        "question-intent contract requires table",
        "missing a required output",
        "does not match the current question topic",
        "explicit entity lookup could not be grounded",
    )

    if any(marker in reason for marker in planning_only_markers):
        return False

    # Preserve historical behavior for other/unclassified failures.
    return True
