"""
Ported from scripts/test_schema_reader.py (plan step 0.7).

Reads table names and the schema from the seeded test DB and formats it for
the LLM.

The script only printed results. The assertions below pin what it printed on
the 2026-10-03 baseline (10 tables).
"""

from __future__ import annotations

import pytest

from app.database.schema_reader import (
    format_schema_for_llm,
    get_table_names,
    read_database_schema,
)

pytestmark = pytest.mark.unit

EXPECTED_TABLES = [
    "construction_activities",
    "contractors",
    "material_deliveries",
    "materials",
    "project_expenses",
    "project_milestones",
    "projects",
    "purchase_order_items",
    "purchase_orders",
    "vendors",
]


def test_schema_reader():
    assert list(get_table_names()) == EXPECTED_TABLES

    schema = read_database_schema()
    assert len(schema["tables"]) == 10

    formatted_schema = format_schema_for_llm()
    assert isinstance(formatted_schema, str)
    for table_name in EXPECTED_TABLES:
        assert table_name in formatted_schema
