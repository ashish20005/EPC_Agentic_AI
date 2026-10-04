"""
SQLite adapter for the database port (plan step 2.3).

The schema is read once per database object over a single connection and
cached (before, every schema read opened 1 + 2N connections, many times per
validation). Each call returns a deep copy, so no caller can change what the
next caller sees. The database is read-only for this app, so the schema cannot
change while the process runs.
"""

from __future__ import annotations

import copy
import sqlite3
import threading
from pathlib import Path
from typing import Any


class SqliteDatabase:
    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self._schema: dict[str, Any] | None = None
        self._lock = threading.Lock()

    def connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path)

        # Return rows that can be accessed using column names.
        connection.row_factory = sqlite3.Row

        # Enable foreign-key checking in SQLite.
        connection.execute("PRAGMA foreign_keys = ON")

        return connection

    def schema(self) -> dict[str, Any]:
        from app.database.schema_reader import read_database_schema_uncached

        with self._lock:
            if self._schema is None:
                connection = self.connect()
                try:
                    self._schema = read_database_schema_uncached(connection)
                finally:
                    connection.close()
            return copy.deepcopy(self._schema)

    def foreign_keys(self) -> list[dict[str, str]]:
        from app.database.schema_reader import get_foreign_key_relationships

        return get_foreign_key_relationships(self.schema())

    def execute_read_only(self, sql: str, row_limit: int = 100) -> dict[str, Any]:
        from app.database.query_executor import execute_safe_query

        return execute_safe_query(sql, row_limit=row_limit)
