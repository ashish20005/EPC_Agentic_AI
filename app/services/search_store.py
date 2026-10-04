from __future__ import annotations

from dataclasses import dataclass
from threading import Lock

from app.alpha_sql.search.candidates import MCTSResult


@dataclass
class StoredAlphaSQLSearch:
    """
    Stores one completed MCTS search while waiting
    for human approval.
    """

    question: str
    result: MCTSResult


_search_store: dict[str, StoredAlphaSQLSearch] = {}
_store_lock = Lock()


def save_search(
    search_id: str,
    question: str,
    result: MCTSResult,
) -> None:
    """
    Save one completed Alpha-SQL search.
    """

    with _store_lock:
        _search_store[search_id] = StoredAlphaSQLSearch(
            question=question,
            result=result,
        )


def get_search(
    search_id: str,
) -> StoredAlphaSQLSearch | None:
    """
    Retrieve a stored Alpha-SQL search.
    """

    with _store_lock:
        return _search_store.get(search_id)


def delete_search(
    search_id: str,
) -> bool:
    """
    Remove a stored search after approval or rejection.
    """

    with _store_lock:
        return (
            _search_store.pop(
                search_id,
                None,
            )
            is not None
        )


def clear_searches() -> None:
    """
    Remove all stored searches.

    Mainly useful during testing.
    """

    with _store_lock:
        _search_store.clear()
