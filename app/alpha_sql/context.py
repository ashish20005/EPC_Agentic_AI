"""
Per-search state (plan step 2.4, Context Object pattern).

Everything that belongs to ONE Alpha-SQL search lives in a ``SearchContext``:
the reward cache, the A1-A4 support caches and the search deadline. A new
search calls ``begin_search()`` and gets empty caches, so nothing can leak
from one search into the next by construction. (Before, module-level dicts
had to be cleared by hand at the start of each search.)

Only one search runs at a time (``alpha_sql_service`` holds a global lock),
so a single process-wide "current" context is exact. Code running outside a
search, such as unit tests calling a scorer directly, uses a default context.

The LLM, embedder and database are not stored here: they come from
``app.container``. The deadline is stored for reference only: the HTTP client
keeps its own thread-local copy, because general chat may run concurrently
and must never inherit a search deadline.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field


@dataclass
class SearchContext:
    deadline_monotonic: float | None = None

    # scoring/reward_cache.py: terminal reward per node key
    reward_cache: dict[str, float] = field(default_factory=dict)
    reward_sample_details: dict = field(default_factory=dict)

    # action_executor.py: A1-A4 responses and the shared support plan
    action_response_cache: dict[tuple[str, ...], str] = field(default_factory=dict)
    shared_support_plan_cache: dict = field(default_factory=dict)
    shared_support_plan_failed_keys: set = field(default_factory=set)


_current = SearchContext()
_lock = threading.Lock()


def current_search_context() -> SearchContext:
    return _current


def begin_search(deadline_monotonic: float | None = None) -> SearchContext:
    """Start a new search with empty caches and make it the current one."""

    global _current

    with _lock:
        _current = SearchContext(deadline_monotonic=deadline_monotonic)
        return _current
