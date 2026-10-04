from __future__ import annotations

"""Human-readable Alpha-SQL A1-A7 file tracing.

This module is intentionally diagnostic-only. It does not mutate reasoning
state, change prompts, alter rewards, modify MCTS decisions, or participate in
validation. Its only job is to make the existing reasoning pipeline visible as
plain text log files inside the EPC_Agentic_AI project so they can be opened from
VS Code Explorer.

V25 intentionally does NOT print A1-A7 trace blocks to the terminal. Existing
Uvicorn, LLM timing, MCTS performance and other legacy backend prints are not
owned by this module and are therefore unchanged.
"""

import hashlib
import threading
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

from app.settings import settings


_TRACE_LOCAL = threading.local()
_FILE_LOCK = threading.RLock()


TRACE_ENABLED = settings.action_trace_enabled
TRACE_MAX_CHARS = max(1000, settings.action_trace_max_chars)

# app/alpha_sql/action_trace.py -> project root is parents[2].
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_TRACE_DIR = _PROJECT_ROOT / "logs" / "alpha_sql"
_TRACE_DIR_SETTING = settings.action_trace_dir
TRACE_DIR = Path(
    _TRACE_DIR_SETTING if _TRACE_DIR_SETTING is not None else str(_DEFAULT_TRACE_DIR)
).resolve()

LATEST_TRACE_FILE = TRACE_DIR / "latest_query.log"
SESSION_TRACE_FILE = TRACE_DIR / "all_queries.log"

# ``latest_query.log`` is reset when a new Alpha-SQL question begins.
# ``all_queries.log`` remains append-only for the current development history.
# Set ALPHASQL_ACTION_TRACE_SESSION_RESET=true if you prefer it cleared each
# time the backend process starts.
TRACE_SESSION_RESET = settings.action_trace_session_reset

_trace_files_ready = False


def _ensure_trace_files() -> None:
    """Create the trace folder and files on the first write, never on import.

    Callers must hold ``_FILE_LOCK``.
    """

    global _trace_files_ready

    if _trace_files_ready:
        return

    TRACE_DIR.mkdir(parents=True, exist_ok=True)

    if TRACE_SESSION_RESET:
        SESSION_TRACE_FILE.write_text("", encoding="utf-8")

    if not LATEST_TRACE_FILE.exists():
        LATEST_TRACE_FILE.write_text("", encoding="utf-8")
    if not SESSION_TRACE_FILE.exists():
        SESSION_TRACE_FILE.write_text("", encoding="utf-8")

    _trace_files_ready = True


def set_action_trace_context(
    *,
    label: str,
    phase: str,
    round_number: int | None = None,
) -> None:
    """Attach a rollout/recovery label to the current worker thread."""

    _TRACE_LOCAL.label = str(label)
    _TRACE_LOCAL.phase = str(phase)
    _TRACE_LOCAL.round_number = round_number


def clear_action_trace_context() -> None:
    """Clear worker-local diagnostic context."""

    for name in ("label", "phase", "round_number"):
        if hasattr(_TRACE_LOCAL, name):
            delattr(_TRACE_LOCAL, name)


def _context_prefix() -> str:
    label = getattr(_TRACE_LOCAL, "label", None) or threading.current_thread().name
    phase = getattr(_TRACE_LOCAL, "phase", None) or "DIRECT"
    round_number = getattr(_TRACE_LOCAL, "round_number", None)
    if round_number is None:
        return f"[{phase}:{label}]"
    return f"[{phase}:{label}:round={round_number}]"


def _question_id(question: str | None) -> str:
    value = (question or "").strip().encode("utf-8", errors="replace")
    return hashlib.sha1(value).hexdigest()[:8]


def _clip(value: Any, max_chars: int = TRACE_MAX_CHARS) -> str:
    if value is None:
        return "<none>"
    text = str(value).strip()
    if not text:
        return "<empty>"
    if len(text) <= max_chars:
        return text
    omitted = len(text) - max_chars
    return text[:max_chars] + f"\n... <{omitted} chars omitted>"


def _safe_bool(value: Any) -> str:
    if value is None:
        return "n/a"
    return str(bool(value))


def _execution_summary(state: Any) -> str:
    execution = getattr(state, "execution_result", None)
    error = getattr(state, "execution_error", None)
    if not isinstance(execution, dict):
        return (
            f"execution_result=<none-or-non-dict>\nexecution_error={_clip(error, 1800)}"
        )

    columns = execution.get("columns")
    row_count = execution.get("row_count")
    semantic_errors = execution.get("semantic_errors") or []
    semantic_warnings = execution.get("semantic_warnings") or []
    grounding_errors = execution.get("value_grounding_errors") or []

    parts = [
        f"success={_safe_bool(execution.get('success'))}",
        f"semantic_success={_safe_bool(execution.get('semantic_success'))}",
        f"semantic_quality_score={execution.get('semantic_quality_score', 'n/a')}",
        f"value_grounding_success={_safe_bool(execution.get('value_grounding_success'))}",
        f"row_count={row_count if row_count is not None else 'n/a'}",
        f"columns={columns if columns is not None else 'n/a'}",
    ]
    if semantic_errors:
        parts.append("semantic_errors=" + _clip(semantic_errors, 2200))
    if semantic_warnings:
        parts.append("semantic_warnings=" + _clip(semantic_warnings, 2200))
    if grounding_errors:
        parts.append("value_grounding_errors=" + _clip(grounding_errors, 2200))
    if error:
        parts.append("execution_error=" + _clip(error, 2200))
    return "\n".join(parts)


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
        if revised:
            return _clip(revised)
        current_sql = getattr(state, "current_sql", None)
        return _clip(current_sql() if callable(current_sql) else None)
    if action_value == "A7":
        current_sql = getattr(state, "current_sql", None)
        return _clip(current_sql() if callable(current_sql) else None)
    return "<unknown action>"


def _append_text(path: Path, text: str) -> None:
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(text)
        if not text.endswith("\n"):
            handle.write("\n")
        handle.flush()


def _write_block(title: str, lines: Iterable[str]) -> None:
    """Write one trace block to project log files, never to stdout/stderr."""

    if not TRACE_ENABLED:
        return
    separator = "=" * 96
    body = "\n".join(str(line) for line in lines)
    timestamp = datetime.now().astimezone().isoformat(timespec="milliseconds")
    block = f"\n{separator}\ntimestamp={timestamp}\n{title}\n{body}\n{separator}\n"
    with _FILE_LOCK:
        _ensure_trace_files()
        _append_text(LATEST_TRACE_FILE, block)
        _append_text(SESSION_TRACE_FILE, block)


def _begin_query_trace(question: str) -> None:
    """Start a clean latest-query file and append a session-level query header."""

    if not TRACE_ENABLED:
        return
    qid = _question_id(question)
    timestamp = datetime.now().astimezone().isoformat(timespec="milliseconds")
    header = (
        "=" * 96
        + "\n"
        + f"ALPHASQL QUERY TRACE START | timestamp={timestamp} | question_id={qid}\n"
        + "QUESTION:\n"
        + _clip(question, 4000)
        + "\n"
        + "=" * 96
        + "\n"
    )
    with _FILE_LOCK:
        _ensure_trace_files()
        LATEST_TRACE_FILE.write_text(header, encoding="utf-8")
        _append_text(SESSION_TRACE_FILE, "\n" + header)


def trace_action_start(state: Any, action: Any, temperature: float) -> None:
    """Log the action selected by the MCTS path before it executes."""

    if not TRACE_ENABLED:
        return
    action_value = getattr(action, "value", str(action))
    action_name = getattr(action, "name", action_value)
    question = getattr(state, "question", "")
    used_actions = [
        getattr(item, "value", str(item))
        for item in getattr(state, "used_actions", set())
    ]
    current_sql = getattr(state, "current_sql", None)
    current_sql_value = current_sql() if callable(current_sql) else None
    _write_block(
        f"[AlphaSQL TRACE]{_context_prefix()}[{action_value} {action_name}][START]",
        [
            f"question_id={_question_id(question)}",
            "QUESTION:\n" + _clip(question, 3000),
            f"temperature={temperature:.2f}",
            "used_actions_before="
            + (" -> ".join(sorted(used_actions)) if used_actions else "START"),
            "current_sql_before:\n" + _clip(current_sql_value, 5000),
        ],
    )


def trace_action_result(
    before_state: Any,
    after_state: Any,
    action: Any,
    temperature: float,
) -> None:
    """Log the stored A1-A7 output and validation/execution state."""

    if not TRACE_ENABLED:
        return
    action_value = getattr(action, "value", str(action))
    action_name = getattr(action, "name", action_value)
    question = getattr(after_state, "question", getattr(before_state, "question", ""))

    details: list[str] = [
        f"question_id={_question_id(question)}",
        f"temperature={temperature:.2f}",
    ]

    labels = {
        "A1": "REPHRASED QUESTION / CONDITIONS",
        "A2": "SELECTED SCHEMA / TABLES / COLUMNS / RELATIONSHIPS",
        "A3": "IDENTIFIED / GROUNDED COLUMN VALUES",
        "A4": "COLUMN FUNCTIONS / GROUPING / ORDERING / OPERATIONS",
        "A5": "GENERATED SQL",
        "A6": "REVISED SQL",
        "A7": "TERMINAL SQL",
    }
    details.append(
        labels.get(action_value, "ACTION OUTPUT")
        + ":\n"
        + _action_state_output(after_state, action_value)
    )

    if action_value == "A6":
        before_sql = getattr(before_state, "current_sql", None)
        before_sql_value = before_sql() if callable(before_sql) else None
        details.insert(2, "SQL BEFORE REVISION:\n" + _clip(before_sql_value, 5000))

    if action_value in {"A5", "A6", "A7"}:
        details.append("EXECUTION / VALIDATION:\n" + _execution_summary(after_state))

    _write_block(
        f"[AlphaSQL TRACE]{_context_prefix()}[{action_value} {action_name}][DONE]",
        details,
    )


def trace_action_error(
    state: Any, action: Any, temperature: float, error: BaseException
) -> None:
    if not TRACE_ENABLED:
        return
    action_value = getattr(action, "value", str(action))
    action_name = getattr(action, "name", action_value)
    question = getattr(state, "question", "")
    _write_block(
        f"[AlphaSQL TRACE]{_context_prefix()}[{action_value} {action_name}][ERROR]",
        [
            f"question_id={_question_id(question)}",
            f"temperature={temperature:.2f}",
            f"exception={type(error).__name__}: {_clip(error, 3000)}",
        ],
    )


def trace_shared_support_plan(
    *,
    question: str,
    source: str,
    intent_constraints: str,
    structured_plan: str,
    retrieved_values: str,
    action_outputs: dict[Any, str],
) -> None:
    """Print the shared A1-A4 plan once before parallel workers begin."""

    if not TRACE_ENABLED:
        return

    _begin_query_trace(question)

    _write_block(
        "[AlphaSQL TRACE][SHARED-PLAN][CONTEXT]",
        [
            f"question_id={_question_id(question)}",
            f"source={source}",
            "ORIGINAL QUESTION:\n" + _clip(question, 3500),
            "DETERMINISTIC INTENT CONSTRAINTS:\n" + _clip(intent_constraints, 7000),
            "STRUCTURED QUERY PLAN / JOIN PATH:\n" + _clip(structured_plan, 7000),
            "VALUE-RETRIEVAL CONTEXT:\n" + _clip(retrieved_values, 7000),
        ],
    )

    friendly_names = {
        "A1": "Question Rephrasing",
        "A2": "Schema Selection",
        "A3": "Column Value Identification",
        "A4": "Column Function Identification",
    }
    for action, output in action_outputs.items():
        value = getattr(action, "value", str(action))
        if value not in friendly_names:
            continue
        _write_block(
            f"[AlphaSQL TRACE][SHARED-PLAN][{value} {friendly_names[value]}]",
            ["OUTPUT:\n" + _clip(output, 8000)],
        )


def trace_rollout_summary(
    *,
    label: str,
    phase: str,
    path: Iterable[str],
    sql: str | None,
    execution_result: Any,
    execution_error: Any,
    reward: float | None = None,
) -> None:
    """Write one compact end-of-rollout/recovery path summary."""

    if not TRACE_ENABLED:
        return
    path_values = list(path)
    temp_state = type("TraceState", (), {})()
    temp_state.execution_result = execution_result
    temp_state.execution_error = execution_error
    _write_block(
        f"[AlphaSQL TRACE][{phase}:{label}][PATH SUMMARY]",
        [
            "PATH=" + (" -> ".join(path_values) if path_values else "<none>"),
            (
                f"provisional_reward={reward:.3f}"
                if reward is not None
                else "reward=n/a"
            ),
            "FINAL SQL:\n" + _clip(sql, 6000),
            "FINAL EXECUTION / VALIDATION:\n" + _execution_summary(temp_state),
        ],
    )


def get_action_trace_file_paths() -> dict[str, str]:
    """Return the on-disk trace files used by V25 file observability."""

    return {
        "latest_query": str(LATEST_TRACE_FILE),
        "all_queries": str(SESSION_TRACE_FILE),
    }
