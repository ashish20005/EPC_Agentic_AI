"""
Domain contract test (plan step 3.4).

Everything in ``app/domain/`` must match ``app/database/schema.sql``. When
porting to a new schema, run this test first: every failure names one entry
in ``app/domain`` that still describes the old schema.
"""

import re
import sqlite3
from pathlib import Path

import pytest

from app.domain import business_rules as R
from app.domain import catalog as C
from app.domain import vocabulary as V

pytestmark = pytest.mark.unit

SCHEMA_SQL = (Path(__file__).resolve().parents[2] / "app" / "database" / "schema.sql").read_text(
    encoding="utf-8"
)


@pytest.fixture(scope="module")
def live():
    db = sqlite3.connect(":memory:")
    db.executescript(SCHEMA_SQL)
    tables = [
        r[0]
        for r in db.execute(
            "SELECT name FROM sqlite_master WHERE type='table' "
            "AND name NOT LIKE 'sqlite_%' ORDER BY rowid"
        )
    ]
    columns = {t: tuple(r[1] for r in db.execute(f"PRAGMA table_info({t})")) for t in tables}
    fks = {
        frozenset({(t, r[3]), (r[2], r[4])})
        for t in tables
        for r in db.execute(f"PRAGMA foreign_key_list({t})")
    }
    create_sql = dict(db.execute("SELECT name, sql FROM sqlite_master WHERE type='table'"))
    return {
        "tables": tables,
        "columns": columns,
        "all_columns": {c for cols in columns.values() for c in cols},
        "fks": fks,
        "create_sql": create_sql,
    }


def _unknown(names, live, *, allow_derived=False):
    allowed = live["all_columns"] | (R.DERIVED_OUTPUT_NAMES if allow_derived else set())
    return sorted({n for n in names if n not in allowed})


def test_tables_and_columns_match_the_schema(live):
    assert C.TABLES == tuple(live["tables"])
    assert C.TABLE_COLUMNS == live["columns"]


def test_join_edges_are_exactly_the_foreign_keys(live):
    edges = {
        frozenset({(e.left_table, e.left_column), (e.right_table, e.right_column)})
        for e in C.JOIN_EDGES
    }
    assert edges == live["fks"]


def test_column_owner_tables_are_real(live):
    wrong = {c: t for c, t in C.COLUMN_OWNER_TABLES.items() if c not in live["columns"].get(t, ())}
    assert wrong == {}


def test_entity_columns_exist(live):
    assert _unknown(C.ENTITY_NAME_COLUMNS, live) == []
    assert _unknown((col for _, col in C.ENTITY_IDENTIFIER_COLUMNS), live) == []
    assert _unknown((col for _, col in C.ENTITY_LOOKUP_COLUMN_PATTERNS), live) == []


def test_vocabulary_targets_exist(live):
    assert _unknown(V.COLUMN_ALIASES.values(), live) == []
    assert _unknown(V.ANSWER_IDENTITY_COLUMNS, live) == []
    assert _unknown(V.PREFERRED_DETAIL_COLUMNS, live, allow_derived=True) == []
    assert _unknown(V.COLUMN_LABELS, live, allow_derived=True) == []
    assert _unknown((col for _, col in V.PROJECTION_ALIASES), live, allow_derived=True) == []
    assert sorted(set(V.TABLE_PHRASE_ALIASES) - set(live["tables"])) == []


def test_clause_output_patterns_point_at_real_tables(live):
    for column, _pattern, tables in V.CLAUSE_OUTPUT_PATTERNS:
        assert set(tables) <= set(live["tables"]), column
        if column not in R.DERIVED_OUTPUT_NAMES:
            assert any(column in live["columns"][t] for t in tables), column


def test_derived_names_are_not_real_columns(live):
    assert sorted(R.DERIVED_OUTPUT_NAMES & live["all_columns"]) == []


def test_status_values_match_the_check_constraints(live):
    for (table, column), values in R.STATUS_VALUES.items():
        match = re.search(
            rf"{column}\s+TEXT[^\n]*CHECK\s*\(\s*{column}\s+IN\s*\((.*?)\)\s*\)",
            live["create_sql"][table],
            flags=re.S,
        )
        assert match, (table, column)
        assert tuple(re.findall(r"'([^']*)'", match.group(1))) == values, (table, column)

    status_columns = {
        (t, c) for t, cols in live["columns"].items() for c in cols if c.endswith("_status")
    }
    assert set(R.STATUS_VALUES) == status_columns
