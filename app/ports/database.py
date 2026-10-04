"""
The database port (plan step 2.3).

The app reads the EPC database through this interface. ``app.container``
chooses the database: the configured SQLite file in the backend, a private
seeded copy in tests. A different engine for the real organisation only needs
a new adapter.
"""

import sqlite3
from typing import Any, Protocol


class Database(Protocol):
    def connect(self) -> sqlite3.Connection:
        """New connection with name-addressable rows and FK checks on."""
        ...

    def schema(self) -> dict[str, Any]:
        """``{"tables": {name: {"columns": [...], "foreign_keys": [...]}}}``."""
        ...

    def foreign_keys(self) -> list[dict[str, str]]:
        """Every FK relationship as child/parent table and column."""
        ...

    def execute_read_only(self, sql: str, row_limit: int = 100) -> dict[str, Any]:
        """Validate and run one read-only statement (see query_executor)."""
        ...
