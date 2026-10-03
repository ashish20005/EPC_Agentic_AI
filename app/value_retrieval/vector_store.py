"""Persistent ChromaDB store for database-value embedding vectors.

Every indexed database value is embedded ONCE and stored in ChromaDB under a
stable id (table + column + value). At query time value retrieval only looks
up the stored vectors of the LSH candidates; the embedding model is needed
only for the user's question phrases.
"""
from __future__ import annotations

import hashlib
import threading
from collections.abc import Callable, Iterable

import chromadb
import numpy as np
from chromadb.config import Settings

from app.config import CHROMA_PATH
from app.value_retrieval.models import DatabaseValue


COLLECTION_NAME = "epc_value_embeddings"

# Turns value texts into L2-normalised vectors (the retriever passes the
# SentenceTransformer encoder).
Encoder = Callable[[list[str]], np.ndarray]

_client: chromadb.api.ClientAPI | None = None
_collection = None
_lock = threading.RLock()


def value_vector_id(value: DatabaseValue) -> str:
    """Stable id, so a value keeps its stored vector across restarts."""

    key = "\x1f".join(
        (value.table_name, value.column_name, str(value.value))
    )
    return hashlib.sha1(key.encode("utf-8")).hexdigest()


def _get_collection(model_name: str):
    """Open the collection; recreate it if it was built with another model."""

    global _client, _collection

    if _collection is not None:
        return _collection

    CHROMA_PATH.mkdir(parents=True, exist_ok=True)
    _client = chromadb.PersistentClient(
        path=str(CHROMA_PATH),
        # Keep everything local: no usage telemetry is sent to ChromaDB.
        settings=Settings(anonymized_telemetry=False),
    )

    collection = _client.get_or_create_collection(
        COLLECTION_NAME,
        metadata={"hnsw:space": "cosine", "embedding_model": model_name},
        embedding_function=None,
    )
    if (collection.metadata or {}).get("embedding_model") != model_name:
        # Vectors from a different model are not comparable; start over.
        _client.delete_collection(COLLECTION_NAME)
        collection = _client.create_collection(
            COLLECTION_NAME,
            metadata={"hnsw:space": "cosine", "embedding_model": model_name},
            embedding_function=None,
        )

    _collection = collection
    return _collection


def _store(collection, values: list[DatabaseValue], encode: Encoder) -> None:
    if not values:
        return
    vectors = encode([str(value.value) for value in values])
    collection.upsert(
        ids=[value_vector_id(value) for value in values],
        embeddings=[vector.tolist() for vector in vectors],
        metadatas=[
            {
                "table": value.table_name,
                "column": value.column_name,
                "value": str(value.value),
            }
            for value in values
        ],
    )


def sync_value_vectors(
    values: Iterable[DatabaseValue],
    *,
    model_name: str,
    encode: Encoder,
) -> tuple[int, int, int]:
    """Make the store match the current database values.

    Only values without a stored vector are embedded; vectors of values that
    no longer exist are deleted. Returns (stored, added, removed).
    """

    with _lock:
        collection = _get_collection(model_name)
        wanted = {value_vector_id(value): value for value in values}
        existing = set(collection.get(include=[])["ids"])

        missing = [value for key, value in wanted.items() if key not in existing]
        stale = [key for key in existing if key not in wanted]

        _store(collection, missing, encode)
        if stale:
            collection.delete(ids=stale)

        return len(wanted), len(missing), len(stale)


def get_value_vectors(
    values: list[DatabaseValue],
    *,
    model_name: str,
    encode: Encoder,
) -> np.ndarray:
    """Stored vectors for ``values``, one row per value in the same order.

    A value missing from the store (the database changed after the last sync)
    is embedded once and stored, so later lookups are pure reads.
    """

    if not values:
        return np.zeros((0, 0), dtype=np.float32)

    ids = [value_vector_id(value) for value in values]

    with _lock:
        collection = _get_collection(model_name)
        found = collection.get(ids=ids, include=["embeddings"])
        # ChromaDB returns rows in its own order, so map them back by id.
        by_id = dict(zip(found["ids"], found["embeddings"]))

        missing = [
            value
            for key, value in zip(ids, values)
            if key not in by_id
        ]
        if missing:
            _store(collection, missing, encode)
            found = collection.get(
                ids=[value_vector_id(value) for value in missing],
                include=["embeddings"],
            )
            by_id.update(zip(found["ids"], found["embeddings"]))

    return np.asarray([by_id[key] for key in ids], dtype=np.float32)
