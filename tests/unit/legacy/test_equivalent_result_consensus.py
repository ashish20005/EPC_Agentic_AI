"""
Ported from scripts/test_equivalent_result_consensus.py (plan step 0.7).

Checks the controller's result fingerprint treats equivalent answers as equal and different ones as different.
"""

from types import SimpleNamespace

import pytest

from app.alpha_sql.controller import _high_quality_result_fingerprint
from app.alpha_sql.state import ReasoningState

pytestmark = pytest.mark.unit


def make_node(
    *,
    question: str,
    sql: str,
    columns: list[str],
    rows: list[dict],
    quality: float = 1.0,
):
    state = ReasoningState(
        question=question,
        database_schema="",
        generated_sql=sql,
        execution_result={
            "success": True,
            "message": "Query executed successfully.",
            "sql": sql,
            "columns": columns,
            "rows": rows,
            "row_count": len(rows),
            "semantic_success": True,
            "semantic_errors": [],
            "semantic_warnings": [],
            "semantic_quality_score": quality,
            "value_grounding_success": True,
            "value_grounding_errors": [],
        },
        execution_error=None,
    )

    # _high_quality_result_fingerprint only requires node.state.
    return SimpleNamespace(state=state)


def fingerprint(node):
    result = _high_quality_result_fingerprint(node)
    assert result is not None
    return result[0]


def test_unordered_same_answer_different_row_order_agrees():
    question = "What are the names of all vendors?"

    node_a = make_node(
        question=question,
        sql="SELECT vendor_name FROM vendors",
        columns=["vendor_name"],
        rows=[
            {"vendor_name": "AquaPure Systems"},
            {"vendor_name": "BuildSteel Industries"},
        ],
    )

    node_b = make_node(
        question=question,
        sql="SELECT v.vendor_name FROM vendors AS v",
        columns=["vendor_name"],
        rows=[
            {"vendor_name": "BuildSteel Industries"},
            {"vendor_name": "AquaPure Systems"},
        ],
    )

    assert fingerprint(node_a) == fingerprint(node_b)


def test_equivalent_output_aliases_agree():
    question = "Which material had the highest total ordered quantity?"

    node_a = make_node(
        question=question,
        sql=(
            "SELECT material_name FROM materials "
            "ORDER BY material_id LIMIT 1"
        ),
        columns=["material_name"],
        rows=[{"material_name": "Portland Cement"}],
    )

    node_b = make_node(
        question=question,
        sql=(
            "SELECT material_name AS name FROM materials "
            "ORDER BY material_id LIMIT 1"
        ),
        columns=["name"],
        rows=[{"name": "Portland Cement"}],
    )

    assert fingerprint(node_a) == fingerprint(node_b)


def test_explicit_order_remains_order_sensitive():
    question = "List vendor names ordered alphabetically."

    node_a = make_node(
        question=question,
        sql="SELECT vendor_name FROM vendors ORDER BY vendor_name ASC",
        columns=["vendor_name"],
        rows=[
            {"vendor_name": "AquaPure Systems"},
            {"vendor_name": "BuildSteel Industries"},
        ],
    )

    node_b = make_node(
        question=question,
        sql="SELECT vendor_name FROM vendors ORDER BY vendor_name DESC",
        columns=["vendor_name"],
        rows=[
            {"vendor_name": "BuildSteel Industries"},
            {"vendor_name": "AquaPure Systems"},
        ],
    )

    assert fingerprint(node_a) != fingerprint(node_b)


def test_different_unordered_answers_do_not_agree():
    question = "What are the names of all vendors?"

    node_a = make_node(
        question=question,
        sql="SELECT vendor_name FROM vendors",
        columns=["vendor_name"],
        rows=[
            {"vendor_name": "AquaPure Systems"},
            {"vendor_name": "BuildSteel Industries"},
        ],
    )

    node_b = make_node(
        question=question,
        sql="SELECT vendor_name FROM vendors WHERE vendor_id = 1",
        columns=["vendor_name"],
        rows=[
            {"vendor_name": "AquaPure Systems"},
        ],
    )

    assert fingerprint(node_a) != fingerprint(node_b)
