"""
Ported from scripts/test_metadata_grounding.py (plan step 0.7).

Checks the "list database table names" intent contract and that the semantic
validator accepts only the correct sqlite_master query for it.
"""

from __future__ import annotations

import pytest

from app.alpha_sql.intent.pipeline import build_question_intent
from app.alpha_sql.validation.validator import validate_sql_semantics

pytestmark = pytest.mark.unit

QUESTION = "show me entire database table names"


def assert_valid(question: str, sql: str) -> None:
    result = validate_sql_semantics(sql=sql, question=question)
    assert result.is_valid, (sql, result.errors)
    assert result.quality_score > 0.0, (sql, result.quality_score)


def assert_invalid(question: str, sql: str) -> None:
    result = validate_sql_semantics(sql=sql, question=question)
    assert not result.is_valid, sql
    assert result.quality_score == 0.0, (sql, result.quality_score)


def test_table_listing_intent_contract_is_detected():
    intent = build_question_intent(QUESTION)
    assert intent.require_database_table_listing
    assert intent.has_contract
    assert "name" in intent.required_output_columns


def test_correct_metadata_query_is_valid():
    assert_valid(
        QUESTION,
        "SELECT name FROM sqlite_master "
        "WHERE type = 'table' AND name NOT LIKE 'sqlite_%'",
    )


def test_hitl_failure_shapes_are_invalid():
    # The three failure shapes observed in the HITL candidates.
    assert_invalid(QUESTION, "SELECT name FROM sqlite_master WHERE type = 'table'")
    assert_invalid(QUESTION, "SELECT name FROM sqlite_master")
    assert_invalid(QUESTION, "SELECT project_name FROM projects")


def test_ordinary_project_intent_is_unaffected():
    normal_intent = build_question_intent("show all active projects")
    assert not normal_intent.require_database_table_listing
    assert "projects" in normal_intent.required_tables
