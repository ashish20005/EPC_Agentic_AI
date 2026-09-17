from app.alpha_sql.semantic_validator import validate_sql_semantics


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
        "aggregate" in error.lower()
        or "group by" in error.lower()
        for error in result.errors
    )
