"""Thread-local Alpha-SQL search deadline and the LLM timeout clamp derived from it.

The Alpha-SQL controller and service set/clear the deadline; transport.py uses the
remaining budget to clamp each HTTP request to the chat API.
"""

from __future__ import annotations

import threading
import time

from app.config import LLM_TIMEOUT_SECONDS
from app.llm.errors import LLMDeadlineExceeded


# Alpha-SQL runs one search at a time, but general chat may use the same
# process concurrently. Keep the deadline thread-local so a database-search
# deadline never leaks into an unrelated request.
_search_deadline_local = threading.local()


def set_search_deadline(
    deadline_monotonic: float,
) -> None:
    """Set the absolute monotonic deadline for the current request thread."""

    _search_deadline_local.deadline_monotonic = float(deadline_monotonic)


def clear_search_deadline() -> None:
    """Remove the current request thread's Alpha-SQL deadline."""

    if hasattr(
        _search_deadline_local,
        "deadline_monotonic",
    ):
        delattr(
            _search_deadline_local,
            "deadline_monotonic",
        )


def get_search_deadline_remaining_seconds() -> float | None:
    """Return seconds remaining for the active Alpha-SQL search."""

    deadline = getattr(
        _search_deadline_local,
        "deadline_monotonic",
        None,
    )

    if deadline is None:
        return None

    return deadline - time.perf_counter()


def _effective_llm_timeout_seconds(
    timeout_seconds: float | None,
) -> float:
    """
    Clamp one remote-API request to the remaining Alpha-SQL search budget.

    This preserves the existing backend deadline behavior when the model
    provider changes from local Qwen to the Wrench chat API.
    """

    configured = (
        float(timeout_seconds)
        if timeout_seconds is not None
        else float(LLM_TIMEOUT_SECONDS)
    )

    remaining = get_search_deadline_remaining_seconds()

    if remaining is None:
        return configured

    if remaining <= 0:
        raise LLMDeadlineExceeded("Alpha-SQL backend time limit reached.")

    return min(
        configured,
        remaining,
    )
