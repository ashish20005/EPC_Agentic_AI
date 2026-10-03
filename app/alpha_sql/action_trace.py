from __future__ import annotations

"""Clean per-rollout Alpha-SQL A1-A7 tracing.

V30 is diagnostic-only. It does NOT change prompts, MCTS selection, rewards,
SQL generation, validation, or execution.

The log is intentionally organized the way a human reads one rollout:

    ROLLOUT R1
    EXACT PATH: A1 -> A4 -> A5 -> A7

    A1 ...
      Purpose: ...
      What happened: <actual A1 output from this selected path>

    A4 ...
      Purpose: ...
      What happened: <actual A4 output from this selected path>

    A5 ...
      Purpose: ...
      What happened: <actual SQL generated on this selected path>

    A7 ...
      Purpose: ...
      What happened: <terminal SQL / validation>

    FINAL SQL FOR R1: ...
    REWARD SCORE: ...

Only actions that belong to the FINAL selected path are printed in
``latest_query.log``. MCTS exploration/expansion events are buffered internally
and are not dumped into the human-readable log.

All seven Alpha-SQL action states are supported generically: A1, A2, A3, A4,
A5, A6, and A7. A rollout may contain any valid subset/order chosen by the
real MCTS controller, and the logger prints only those selected actions.
"""

import hashlib
import os
import re
import threading
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable


# ---------------------------------------------------------------------------
# Human-readable action definitions
# ---------------------------------------------------------------------------

ACTION_INFO: dict[str, tuple[str, str]] = {
    "A1": (
        "Question Rephrasing",
        "Clarify/rephrase the user question and preserve the requested conditions so later actions can reason from a cleaner database-oriented question.",
    ),
    "A2": (
        "Schema Selection",
        "Select the tables, columns, and relationships that are relevant to the question.",
    ),
    "A3": (
        "Column Value Identification",
        "Ground names, statuses, dates, categories, and other filters to actual database values.",
    ),
    "A4": (
        "Column Function Identification",
        "Identify SQL operations such as ORDER BY, GROUP BY, COUNT, SUM, AVG, MIN, MAX, ranking, or other required functions.",
    ),
    "A5": (
        "SQL Generation",
        "Generate the candidate SQL query using the question plus the available schema, grounded values, operations, and planning context.",
    ),
    "A6": (
        "SQL Revision",
        "Repair/revise the current SQL after execution, grounding, or semantic-validation feedback indicates a problem.",
    ),
    "A7": (
        "Termination",
        "Terminate this rollout and keep the current SQL as the rollout's terminal candidate for reward/ranking.",
    ),
}

ACTION_OUTPUT_LABELS: dict[str, str] = {
    "A1": "REPHRASED QUESTION / CONDITIONS",
    "A2": "SELECTED SCHEMA / TABLES / COLUMNS / RELATIONSHIPS",
    "A3": "IDENTIFIED / GROUNDED COLUMN VALUES",
    "A4": "COLUMN FUNCTIONS / GROUPING / ORDERING / OPERATIONS",
    "A5": "GENERATED SQL",
    "A6": "REVISED SQL",
    "A7": "TERMINAL SQL",
}

SUPPORTED_ACTIONS: tuple[str, ...] = ("A1", "A2", "A3", "A4", "A5", "A6", "A7")


# ---------------------------------------------------------------------------
# Runtime state used only by the tracer
# ---------------------------------------------------------------------------

_TRACE_LOCAL = threading.local()
_FILE_LOCK = threading.RLock()
_BUFFER_LOCK = threading.RLock()


def _env_flag(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() not in {"0", "false", "no", "off", "disabled"}


TRACE_ENABLED = _env_flag("ALPHASQL_ACTION_TRACE", True)
TRACE_MAX_CHARS = max(
    1000,
    int(os.getenv("ALPHASQL_ACTION_TRACE_MAX_CHARS", "8000")),
)

# app/alpha_sql/action_trace.py -> project root is parents[2].
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_TRACE_DIR = _PROJECT_ROOT / "logs" / "alpha_sql"
TRACE_DIR = Path(
    os.getenv("ALPHASQL_ACTION_TRACE_DIR", str(_DEFAULT_TRACE_DIR))
).resolve()
TRACE_DIR.mkdir(parents=True, exist_ok=True)

LATEST_TRACE_FILE = TRACE_DIR / "latest_query.log"
SESSION_TRACE_FILE = TRACE_DIR / "all_queries.log"

if _env_flag("ALPHASQL_ACTION_TRACE_SESSION_RESET", False):
    SESSION_TRACE_FILE.write_text("", encoding="utf-8")

if not LATEST_TRACE_FILE.exists():
    LATEST_TRACE_FILE.write_text("", encoding="utf-8")
if not SESSION_TRACE_FILE.exists():
    SESSION_TRACE_FILE.write_text("", encoding="utf-8")

print("[AlphaSQL patch] selected-node-rollout-trace-v30 loaded")


@dataclass
class _ActionRecord:
    question_id: str
    phase: str
    label: str
    round_number: int | None
    parent_path: tuple[str, ...]
    action: str
    temperature: float
    output: str
    sql_before: str | None
    execution_summary: str | None
    error: str | None = None


# Key:
# (question_id, phase, rollout_label, parent_path, action)
_ACTION_RECORDS: dict[
    tuple[str, str, str, tuple[str, ...], str],
    _ActionRecord,
] = {}

# V30 intentionally does not substitute shared-plan outputs for missing rollout records.

# Map (phase, rollout label) -> question id so trace_rollout_summary() can find
# the action records even though its public signature does not include question.
_ROLLOUT_QUESTION_IDS: dict[tuple[str, str], str] = {}

# latest_query.log is rewritten after each completed rollout so the file stays
# ordered R1, R2, R3... even when worker threads finish out of order.
_ACTIVE_QUESTION_ID: str | None = None
_ACTIVE_QUESTION: str = ""
_ACTIVE_RETRIEVAL: str = ""
_COMPLETED_LATEST_BLOCKS: dict[tuple[str, str], str] = {}


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _action_title(action_value: str) -> str:
    return ACTION_INFO.get(
        action_value,
        (action_value, "Unknown action."),
    )[0]


def _action_purpose(action_value: str) -> str:
    return ACTION_INFO.get(
        action_value,
        (action_value, "Unknown action."),
    )[1]


def _question_id(question: str | None) -> str:
    value = (question or "").strip().encode("utf-8", errors="replace")
    return hashlib.sha1(value).hexdigest()[:8]


def _clip(value: Any, max_chars: int = TRACE_MAX_CHARS) -> str:
    if value is None:
        return "NOT_AVAILABLE"
    text = str(value).strip()
    if not text:
        return "NOT_AVAILABLE"
    if len(text) <= max_chars:
        return text
    omitted = len(text) - max_chars
    return text[:max_chars] + f"\n... <{omitted} chars omitted>"


def _safe_bool(value: Any) -> str:
    if value is None:
        return "n/a"
    return str(bool(value))


def _action_value(value: Any) -> str:
    return str(getattr(value, "value", value))


def _reasoning_path(state: Any) -> tuple[str, ...]:
    """Return the action path in true reasoning-history order.

    ``used_actions`` is a set in ReasoningState, so it must NOT be used to
    reconstruct path order. ``reasoning_history`` is ordered and is therefore
    the preferred source.
    """

    history = getattr(state, "reasoning_history", None)
    if history:
        values: list[str] = []
        for step in history:
            action = getattr(step, "action", None)
            if action is None:
                continue
            values.append(_action_value(action))
        return tuple(values)

    return ()


def _current_sql(state: Any) -> str | None:
    current_sql = getattr(state, "current_sql", None)
    if callable(current_sql):
        value = current_sql()
        if value is not None and str(value).strip():
            return str(value).strip()
    return None


def _execution_summary_from_values(
    execution_result: Any,
    execution_error: Any,
) -> str:
    if not isinstance(execution_result, dict):
        error_text = _clip(execution_error, 1800)
        return (
            "success=n/a\n"
            "semantic_success=n/a\n"
            "semantic_quality_score=n/a\n"
            "value_grounding_success=n/a\n"
            "row_count=n/a\n"
            "columns=n/a\n"
            f"execution_error={error_text}"
        )

    columns = execution_result.get("columns")
    row_count = execution_result.get("row_count")
    semantic_errors = execution_result.get("semantic_errors") or []
    semantic_warnings = execution_result.get("semantic_warnings") or []
    grounding_errors = execution_result.get("value_grounding_errors") or []

    parts = [
        f"success={_safe_bool(execution_result.get('success'))}",
        f"semantic_success={_safe_bool(execution_result.get('semantic_success'))}",
        "semantic_quality_score="
        f"{execution_result.get('semantic_quality_score', 'n/a')}",
        "value_grounding_success="
        f"{_safe_bool(execution_result.get('value_grounding_success'))}",
        f"value_grounding_status={execution_result.get('value_grounding_status', 'unknown')}",
        f"row_count={row_count if row_count is not None else 'n/a'}",
        f"is_complete={execution_result.get('is_complete', 'unknown')}",
        f"has_more={execution_result.get('has_more', 'unknown')}",
        f"total_row_count={execution_result.get('total_row_count', 'unknown')}",
        f"columns={columns if columns is not None else 'n/a'}",
    ]

    if execution_result.get('has_more'):
        parts.append('result_scope=internal evaluation preview; row_count is not the total result count')

    if semantic_errors:
        parts.append("semantic_errors=" + _clip(semantic_errors, 2200))
    if semantic_warnings:
        parts.append("semantic_warnings=" + _clip(semantic_warnings, 2200))
    if grounding_errors:
        parts.append("value_grounding_errors=" + _clip(grounding_errors, 2200))
    if execution_error:
        parts.append("execution_error=" + _clip(execution_error, 2200))

    return "\n".join(parts)


def _execution_summary(state: Any) -> str:
    return _execution_summary_from_values(
        getattr(state, "execution_result", None),
        getattr(state, "execution_error", None),
    )


def _action_state_output(state: Any, action_value: str) -> str:
    if action_value == "A1":
        return _clip(getattr(state, "rephrased_question", None))
    if action_value == "A2":
        return _clip(getattr(state, "selected_schema", None))
    if action_value == "A3":
        return _clip(getattr(state, "identified_values", None))
    if action_value == "A4":
        return _clip(getattr(state, "identified_functions", None))
    if action_value == "A5":
        return _clip(getattr(state, "generated_sql", None))
    if action_value == "A6":
        revised = getattr(state, "revised_sql", None)
        if revised is not None and str(revised).strip():
            return _clip(revised)
        return _clip(_current_sql(state))
    if action_value == "A7":
        return _clip(_current_sql(state))
    return "UNKNOWN_ACTION_OUTPUT"


def _format_action_record(
    index: int,
    action_value: str,
    record: _ActionRecord | None,
) -> str:
    title = _action_title(action_value)
    purpose = _action_purpose(action_value)

    lines = [
        "-" * 88,
        f"ACTION {index}: {action_value} — {title}",
        f"PURPOSE: {purpose}",
    ]

    if record is not None:
        lines.append(f"CAPTURED IN: {record.phase}/{record.label} (selected tree node snapshot)")
        lines.append(f"TEMPERATURE: {record.temperature:.2f}")
        lines.append(
            "PARENT PATH: "
            + (" -> ".join(record.parent_path) if record.parent_path else "ROOT")
        )

        if action_value == "A6" and record.sql_before:
            lines.append("SQL BEFORE REVISION:\n" + record.sql_before)

        label = ACTION_OUTPUT_LABELS.get(action_value, "ACTION OUTPUT")
        lines.append(
            "WHAT HAPPENED INSIDE THIS ACTION:\n"
            + label
            + ":\n"
            + record.output
        )

        if record.execution_summary and action_value in {"A5", "A6", "A7"}:
            lines.append(
                "EXECUTION / VALIDATION AFTER THIS ACTION:\n"
                + record.execution_summary
            )

        if record.error:
            lines.append("ACTION ERROR:\n" + record.error)

        return "\n".join(lines)

    lines.append(
        "WHAT HAPPENED INSIDE THIS ACTION:\n"
        "NOT CAPTURED FROM THIS EXACT MCTS PATH. Nothing was substituted or "
        "inferred. The action appears here only because the MCTS controller "
        "reported it in the authoritative final path."
    )
    return "\n".join(lines)


def _natural_rollout_key(item: tuple[str, str]) -> tuple[int, int, str]:
    phase, label = item
    match = re.search(r"(\d+)", label)
    number = int(match.group(1)) if match else 10**9
    phase_rank = 0 if phase.upper() == "MCTS" else 1
    return (phase_rank, number, label)


def _append_text(path: Path, text: str) -> None:
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(text)
        if not text.endswith("\n"):
            handle.write("\n")
        handle.flush()


def retrieval_trace_summary(snapshot) -> str:
    if snapshot is None:
        return ""
    lines = ["PRE-MCTS VALUE RETRIEVAL (prepared once):"]
    lines.append(f"Grounding status: {getattr(snapshot, 'grounding_status', 'unknown')}")
    if snapshot.error:
        lines.append(f"Error: {snapshot.error}")
    lines.extend(getattr(snapshot, 'diagnostics', ()) or ('LSH / EDIT DISTANCE / EMBEDDING: no stage diagnostics captured for this request.',))
    lines.append('FINAL FILTER DECISION (authoritative; similarity candidates alone are not corrections):')
    for note in getattr(snapshot, 'schema_notes', ()):
        lines.append(f'  {note}')
    if not snapshot.resolutions:
        lines.append('No text equality filters required literal correction.')
    for resolution in snapshot.resolutions:
        lines.append(f"{resolution.column}: {resolution.original!r} -> {resolution.operator} {resolution.value!r} [{resolution.status}]")
        if resolution.alternatives:
            lines.append(f"Matching alternatives: {resolution.alternatives!r}")
    lines.append(f"Retrieved candidate count: {len(snapshot.candidates)}")
    return "\n".join(lines) + "\n\n"


def _query_header(question: str, qid: str) -> str:
    from app.alpha_sql.performance import current_request_id
    request_id = current_request_id() or "standalone"
    timestamp = datetime.now().astimezone().isoformat(timespec="milliseconds")
    separator = "=" * 96
    return (
        f"{separator}\n"
        f"ALPHASQL QUERY TRACE | timestamp={timestamp} | question_id={qid} | request_id={request_id}\n"
        "QUESTION:\n"
        f"{_clip(question, 4000)}\n"
        f"{separator}\n\n"
        f"{_ACTIVE_RETRIEVAL}"
        "HOW TO READ THIS FILE:\n"
        "- Each completed rollout is shown as ONE clean block.\n"
        "- The first line inside each rollout block is the EXACT selected path.\n"
        "- Only actions that belong to that exact path are explained.\n"
        "- All action states A1, A2, A3, A4, A5, A6, A7 are supported.\n"
        "- After the action details you will see that rollout's FINAL SQL and REWARD SCORE.\n"
        "- Exploratory MCTS branches that were not selected are intentionally hidden from this file.\n- Reused tree nodes retain their original capture label; unrelated samples and shared planning are never substituted.\n- FINAL SQL and REWARD are printed exactly from the values supplied by the search runner.\n"
        "- The PRE-MCTS VALUE RETRIEVAL block shows the LSH candidates, the edit / cosine / schema rankings, the RRF scores and the selected #1 value.\n"
        f"{separator}\n"
    )


def _rewrite_latest_query_file() -> None:
    if not TRACE_ENABLED:
        return

    with _FILE_LOCK:
        qid = _ACTIVE_QUESTION_ID or "unknown"
        header = _query_header(_ACTIVE_QUESTION, qid)
        blocks = [
            _COMPLETED_LATEST_BLOCKS[key]
            for key in sorted(_COMPLETED_LATEST_BLOCKS, key=_natural_rollout_key)
        ]
        body = header
        if blocks:
            body += "\n\n".join(blocks) + "\n"
        else:
            body += "\nNo rollout has completed yet.\n"
        LATEST_TRACE_FILE.write_text(body, encoding="utf-8")


def begin_query_trace(question: str, retrieval_snapshot=None) -> None:
    global _ACTIVE_QUESTION_ID, _ACTIVE_QUESTION, _ACTIVE_RETRIEVAL

    if not TRACE_ENABLED:
        return

    qid = _question_id(question)

    with _BUFFER_LOCK:
        _ACTIVE_QUESTION_ID = qid
        _ACTIVE_QUESTION = question
        _ACTIVE_RETRIEVAL = retrieval_trace_summary(retrieval_snapshot)
        _COMPLETED_LATEST_BLOCKS.clear()
        _ACTION_RECORDS.clear()
        _ROLLOUT_QUESTION_IDS.clear()

    try:
        from app.llm.client import clear_rollout_token_usage
        clear_rollout_token_usage()
    except Exception:
        pass

    _rewrite_latest_query_file()

    # all_queries.log remains append-only and receives a simple query header.
    with _FILE_LOCK:
        _append_text(SESSION_TRACE_FILE, "\n" + _query_header(question, qid))
        print(_query_header(question, qid), flush=True)


# ---------------------------------------------------------------------------
# Public API used by the existing Alpha-SQL code
# ---------------------------------------------------------------------------


def set_action_trace_context(
    *,
    label: str,
    phase: str,
    round_number: int | None = None,
) -> None:
    """Attach rollout/recovery identity to the current worker thread."""

    _TRACE_LOCAL.label = str(label)
    _TRACE_LOCAL.phase = str(phase)
    _TRACE_LOCAL.round_number = round_number


def clear_action_trace_context() -> None:
    """Clear worker-local diagnostic context."""

    for name in ("label", "phase", "round_number"):
        if hasattr(_TRACE_LOCAL, name):
            delattr(_TRACE_LOCAL, name)


def get_active_trace_context() -> dict[str, str] | None:
    """Return the current rollout context for the active thread, if any."""

    phase = getattr(_TRACE_LOCAL, "phase", None)
    label = getattr(_TRACE_LOCAL, "label", None)
    if phase is None and label is None:
        return None
    return {"phase": str(phase or ""), "label": str(label or "")}


def trace_action_start(state: Any, action: Any, temperature: float) -> None:
    """Register rollout/question identity without writing exploration noise.

    V30 deliberately does not print START blocks. The useful information is
    buffered and emitted only after the controller supplies the exact final
    rollout path.
    """

    if not TRACE_ENABLED:
        return

    question = getattr(state, "question", "")
    qid = _question_id(question)
    phase = str(getattr(_TRACE_LOCAL, "phase", None) or "DIRECT")
    label = str(
        getattr(_TRACE_LOCAL, "label", None)
        or threading.current_thread().name
    )

    with _BUFFER_LOCK:
        _ROLLOUT_QUESTION_IDS[(phase, label)] = qid


def trace_action_result(
    before_state: Any,
    after_state: Any,
    action: Any,
    temperature: float,
) -> None:
    """Buffer the result of one explored action.

    The snapshot is attached to the exact result state and survives tree copies.
    The controller supplies its terminal node so identical action sequences from
    different samples cannot overwrite the selected output.
    """

    if not TRACE_ENABLED:
        return

    action_value = _action_value(action)
    question = getattr(
        after_state,
        "question",
        getattr(before_state, "question", ""),
    )
    qid = _question_id(question)
    phase = str(getattr(_TRACE_LOCAL, "phase", None) or "DIRECT")
    label = str(
        getattr(_TRACE_LOCAL, "label", None)
        or threading.current_thread().name
    )
    round_number = getattr(_TRACE_LOCAL, "round_number", None)

    parent_path = _reasoning_path(before_state)

    # Defensive fallback: some state implementations may not expose the parent
    # history on before_state but do expose the new history on after_state.
    if not parent_path:
        after_path = _reasoning_path(after_state)
        if after_path and after_path[-1] == action_value:
            parent_path = after_path[:-1]

    # Preserve the recorded payload verbatim, including long SQL and A7 output.
    steps = getattr(after_state, "reasoning_history", ())
    output = next((str(step.output) for step in reversed(steps)
                   if _action_value(step.action) == action_value),
                  _action_state_output(after_state, action_value))
    sql_before = _current_sql(before_state)
    execution_summary = None
    if action_value in {"A5", "A6", "A7"}:
        execution_summary = _execution_summary(after_state)

    record = _ActionRecord(
        question_id=qid,
        phase=phase,
        label=label,
        round_number=round_number,
        parent_path=parent_path,
        action=action_value,
        temperature=float(temperature),
        output=output,
        sql_before=sql_before,
        execution_summary=execution_summary,
    )

    # Travels with this exact state through deepcopy/tree reuse. A path alone
    # cannot distinguish independently sampled siblings with identical actions.
    after_state._action_trace_record = record
    key = (qid, phase, label, parent_path, action_value)

    with _BUFFER_LOCK:
        _ROLLOUT_QUESTION_IDS[(phase, label)] = qid
        _ACTION_RECORDS[key] = record


def trace_action_error(
    state: Any,
    action: Any,
    temperature: float,
    error: BaseException,
) -> None:
    """Buffer an action error instead of printing an exploration block."""

    if not TRACE_ENABLED:
        return

    action_value = _action_value(action)
    question = getattr(state, "question", "")
    qid = _question_id(question)
    phase = str(getattr(_TRACE_LOCAL, "phase", None) or "DIRECT")
    label = str(
        getattr(_TRACE_LOCAL, "label", None)
        or threading.current_thread().name
    )
    round_number = getattr(_TRACE_LOCAL, "round_number", None)
    parent_path = _reasoning_path(state)

    record = _ActionRecord(
        question_id=qid,
        phase=phase,
        label=label,
        round_number=round_number,
        parent_path=parent_path,
        action=action_value,
        temperature=float(temperature),
        output="ACTION DID NOT COMPLETE",
        sql_before=_current_sql(state),
        execution_summary=_execution_summary(state)
        if action_value in {"A5", "A6", "A7"}
        else None,
        error=f"{type(error).__name__}: {_clip(error, 3000)}",
    )

    key = (qid, phase, label, parent_path, action_value)
    with _BUFFER_LOCK:
        _ROLLOUT_QUESTION_IDS[(phase, label)] = qid
        _ACTION_RECORDS[key] = record
    block = (
        f"ROLLOUT {label} | PHASE={phase} | question_id={qid}\n"
        f"ACTION FAILED: {action_value} | COMPLETED PARENT PATH: "
        + (" -> ".join(parent_path) or "ROOT") + "\n"
        + _format_action_record(len(parent_path) + 1, action_value, record)
        + "\nNo terminal SQL or reward is reported for this failed action."
    )
    with _FILE_LOCK:
        _append_text(SESSION_TRACE_FILE, "\n" + block + "\n")
        print(block, flush=True)


def trace_shared_support_plan(
    *,
    question: str,
    source: str,
    intent_constraints: str,
    structured_plan: str,
    retrieved_values: str,
    action_outputs: dict[Any, str],
) -> None:
    """Shared preparation is not an executed rollout action.

    The controller starts the trace once per search, even without a shared plan.
    Actual selected actions capture their own outputs when executed.
    """

    # Shared planning is context preparation, not a selected rollout action.
    return


def _find_selected_action_record(
    *,
    qid: str,
    phase: str,
    label: str,
    parent_path: tuple[str, ...],
    action_value: str,
) -> _ActionRecord | None:
    # Legacy callers without a terminal node: never borrow across rollouts.
    # If the exact record is missing, return None and print NOT CAPTURED.
    exact_key = (qid, phase, label, parent_path, action_value)
    return _ACTION_RECORDS.get(exact_key)


def _build_rollout_block(
    *,
    qid: str,
    label: str,
    phase: str,
    path_values: list[str],
    sql: str | None,
    execution_result: Any,
    execution_error: Any,
    reward: float | None,
    selected_records: list[_ActionRecord | None] | None = None,
) -> str:
    separator = "=" * 96
    path_text = " -> ".join(path_values) if path_values else "NO PATH RECORDED"

    lines: list[str] = [
        separator,
        f"ROLLOUT {label} | PHASE={phase} | question_id={qid}",
        f"EXACT SELECTED PATH: {path_text}",
        "SUPPORTED ACTION STATES: A1, A2, A3, A4, A5, A6, A7",
        separator,
        "",
    ]

    parent_prefix: list[str] = []
    for index, action_value in enumerate(path_values, start=1):
        record = selected_records[index - 1] if selected_records is not None else _find_selected_action_record(
            qid=qid,
            phase=phase,
            label=label,
            parent_path=tuple(parent_prefix),
            action_value=action_value,
        )
        lines.append(
            _format_action_record(
                index,
                action_value,
                record,
            )
        )
        lines.append("")
        parent_prefix.append(action_value)

    final_sql = (
        str(sql)
        if sql is not None and str(sql).strip()
        else "NO USABLE FINAL SQL WAS PRODUCED BY THIS ROLLOUT"
    )
    reward_text = repr(reward) if reward is not None else "N/A (controller did not supply a rollout reward)"

    try:
        from app.llm.client import get_rollout_token_usage
        input_tokens, output_tokens = get_rollout_token_usage(phase=phase, label=label)
    except Exception:
        input_tokens, output_tokens = None, None

    if input_tokens is None and output_tokens is None:
        token_usage_text = (
            f"LLM TOKEN USAGE FOR {label}: "
            "input_tokens=n/a | "
            "output_tokens=n/a"
        )
    else:
        token_usage_text = (
            f"LLM TOKEN USAGE FOR {label}: "
            f"input_tokens={input_tokens if input_tokens is not None else 'n/a'} | "
            f"output_tokens={output_tokens if output_tokens is not None else 'n/a'}"
        )

    lines.extend(
        [
            "-" * 88,
            f"FINAL SQL FOR {label}:",
            final_sql,
            "",
            token_usage_text,
            "",
            f"REWARD SCORE FOR {label}: {reward_text}",
            "REWARD TYPE: provisional MCTS rollout reward; final HITL ranking may differ.",
            "",
            "FINAL EXECUTION / VALIDATION:",
            _execution_summary_from_values(execution_result, execution_error),
            "",
            separator,
        ]
    )

    return "\n".join(lines)


def trace_rollout_summary(
    *,
    label: str,
    phase: str,
    path: Iterable[str],
    sql: str | None,
    execution_result: Any,
    execution_error: Any,
    reward: float | None = None,
    terminal_node: Any = None,
) -> None:
    """Emit one clean authoritative block for a completed rollout.

    The MCTS controller supplies ``path`` here, so this is the authoritative
    selected path. With terminal_node, snapshots come from its actual ancestors,
    including reused nodes. It prints each action separately, then final SQL +
    reward for the rollout.
    """

    if not TRACE_ENABLED:
        return

    phase_text = str(phase)
    label_text = str(label)
    path_values = [_action_value(value) for value in path]
    selected_records = None
    if terminal_node is not None:
        nodes = []
        node = terminal_node
        while node.parent is not None:
            nodes.append(node)
            node = node.parent
        nodes.reverse()
        path_values = [_action_value(node.action) for node in nodes]
        selected_records = []
        for node in nodes:
            record = getattr(node.state, "_action_trace_record", None)
            # Never report an inherited parent's record as this node's action.
            if record is not None and record.action != _action_value(node.action):
                record = None
            selected_records.append(record)

    with _BUFFER_LOCK:
        qid = _ROLLOUT_QUESTION_IDS.get(
            (phase_text, label_text),
            _ACTIVE_QUESTION_ID or "unknown",
        )

        block = _build_rollout_block(
            qid=qid,
            label=label_text,
            phase=phase_text,
            path_values=path_values,
            sql=sql,
            execution_result=execution_result,
            execution_error=execution_error,
            reward=reward,
            selected_records=selected_records,
        )

        _COMPLETED_LATEST_BLOCKS[(phase_text, label_text)] = block

    # Keep latest_query.log sorted by rollout number for easy reading.
    _rewrite_latest_query_file()

    # Keep historical session log append-only.
    with _FILE_LOCK:
        _append_text(SESSION_TRACE_FILE, "\n" + block + "\n")
        print(block, flush=True)


def get_action_trace_file_paths() -> dict[str, str]:
    """Return the on-disk trace files used by the diagnostic tracer."""

    return {
        "latest_query": str(LATEST_TRACE_FILE),
        "all_queries": str(SESSION_TRACE_FILE),
    }
