"""
Composition root (plan steps 2.1-2.5).

The one place where the real adapters for the outside world are created and
handed to the rest of the app. Nothing is built on import: the default
container is created on first use. Tests replace parts of it with
``override(llm=FakeLLMClient(...))`` instead of monkeypatching modules.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, replace
from typing import Callable

from app.ports.database import Database
from app.ports.embeddings import Embedder
from app.ports.llm import LLMClient


@dataclass(frozen=True)
class Container:
    llm: LLMClient
    embedder: Embedder
    db: Database


def _build_default() -> Container:
    from app.adapters.database.sqlite import SqliteDatabase
    from app.adapters.embeddings.sentence_transformer import (
        SentenceTransformerEmbedder,
    )
    from app.adapters.llm.wrench_chat import WrenchChatClient

    return Container(
        llm=WrenchChatClient(),
        embedder=SentenceTransformerEmbedder(),
        db=SqliteDatabase(_default_database_path()),
    )


_container: Container | None = None
_lock = threading.Lock()


def get_container() -> Container:
    global _container

    with _lock:
        if _container is None:
            _container = _build_default()
        return _container


def override(**parts) -> Callable[[], None]:
    """Replace some adapters (tests). Returns a function that restores them."""

    global _container

    previous = get_container()
    with _lock:
        _container = replace(previous, **parts)

    def restore() -> None:
        global _container
        with _lock:
            _container = previous

    return restore


def get_llm() -> LLMClient:
    return get_container().llm


def get_embedder() -> Embedder:
    return get_container().embedder


def get_database() -> Database:
    return get_container().db


def get_alpha_sql_service():
    """FastAPI dependency: the Alpha-SQL facade."""

    from app.services.alpha_sql_service import AlphaSqlService

    return AlphaSqlService()


def get_chat_service():
    """FastAPI dependency: the chat facade."""

    from app.services.chat_service import ChatService

    return ChatService()


def _default_database_path():
    from app.config import DATABASE_PATH

    return DATABASE_PATH
