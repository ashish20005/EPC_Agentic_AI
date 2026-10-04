"""The SQLite adapter's schema cache must not change any result (plan step 2.3)."""

import pytest

from app.container import get_database
from app.database.schema_reader import (
    get_foreign_key_relationships,
    read_database_schema,
    read_database_schema_uncached,
)

pytestmark = pytest.mark.unit


def test_cached_schema_equals_a_fresh_read():
    assert read_database_schema() == read_database_schema_uncached()


def test_each_call_returns_an_independent_copy():
    first = read_database_schema()
    first["tables"].clear()

    assert read_database_schema()["tables"], "a caller's change leaked into the cache"


def test_foreign_keys_match_the_schema_helper():
    assert get_database().foreign_keys() == get_foreign_key_relationships(
        read_database_schema_uncached()
    )


def test_execute_read_only_rejects_writes():
    result = get_database().execute_read_only("DELETE FROM projects")

    assert result["success"] is False
