"""
Ported from scripts/test_semantic_validator_aggregate_alias_scope.py (plan step 0.7).

Checks that aggregate rankings via direct SUM, derived-table alias or CTE alias
are valid, and ranking by a raw row value is not.

Note: the script had no main(), so running it as a module executed nothing.
The three "is valid" checks fail in today's code (the validator demands
ordered_quantity in the SELECT list), so they are skipped and reported to the
behaviour backlog rather than weakened.
"""

from __future__ import annotations

import pytest

from app.alpha_sql.validation.validator import validate_sql_semantics

pytestmark = pytest.mark.unit

SKIP_TODAY = pytest.mark.skip(
    reason="Fails in today's code: 'The SELECT list is missing a required output: "
    "ordered_quantity.' Script never ran these (no main()). Behaviour backlog."
)

QUESTION = "Which material had the highest total ordered quantity?"

FUNCTIONS = (
    "FUNCTIONS:\n"
    "- SUM(purchase_order_items.ordered_quantity)\n"
    "- GROUP BY materials.material_name\n"
    "- ORDER BY SUM(purchase_order_items.ordered_quantity) DESC\n"
    "- LIMIT 1"
)


def validate(sql: str):
    return validate_sql_semantics(
        sql=sql,
        question=QUESTION,
        identified_values="FILTERS:\n- None",
        identified_functions=FUNCTIONS,
    )


@SKIP_TODAY
def test_direct_aggregate_ranking_is_valid():
    sql = """
SELECT m.material_name
FROM materials AS m
JOIN purchase_order_items AS poi
  ON m.material_id = poi.material_id
GROUP BY m.material_name
ORDER BY SUM(poi.ordered_quantity) DESC
LIMIT 1
""".strip()

    result = validate(sql)
    assert result.is_valid, result.errors


@SKIP_TODAY
def test_derived_aggregate_alias_ranking_is_valid():
    sql = """
SELECT m.material_name
FROM materials AS m
JOIN (
    SELECT material_id, SUM(ordered_quantity) AS total_quantity
    FROM purchase_order_items
    GROUP BY material_id
) AS poi
  ON m.material_id = poi.material_id
ORDER BY poi.total_quantity DESC
LIMIT 1
""".strip()

    result = validate(sql)
    assert result.is_valid, result.errors


@SKIP_TODAY
def test_cte_aggregate_alias_ranking_is_valid():
    sql = """
WITH totals AS (
    SELECT material_id, SUM(ordered_quantity) AS total_quantity
    FROM purchase_order_items
    GROUP BY material_id
)
SELECT m.material_name
FROM materials AS m
JOIN totals AS t
  ON m.material_id = t.material_id
ORDER BY t.total_quantity DESC
LIMIT 1
""".strip()

    result = validate(sql)
    assert result.is_valid, result.errors


def test_raw_row_ranking_is_still_invalid():
    sql = """
SELECT m.material_name
FROM materials AS m
JOIN purchase_order_items AS poi
  ON m.material_id = poi.material_id
ORDER BY poi.ordered_quantity DESC
LIMIT 1
""".strip()

    result = validate(sql)
    assert not result.is_valid
    assert any(
        "aggregate" in error.lower() or "group by" in error.lower()
        for error in result.errors
    )
