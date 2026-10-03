from __future__ import annotations

from app.alpha_sql.question_intent import build_question_intent
from app.alpha_sql.semantic_validator import (
    build_relationship_scope_contract,
    validate_join_on_clause_coverage,
    validate_join_relationships,
    validate_sql_semantics,
)


QUESTION = (
    "can you tell me what all detials related to "
    "Site preparation and excavation like the materials used , "
    "its contractor and the purchace order and compare with the rest "
    "and its progress"
)

IDENTIFIED_VALUES = (
    "FILTERS:\n"
    "- activity_name = 'Site preparation and excavation'"
)


BAD_OLD_SQL = """
SELECT DISTINCT
    ca.activity_name,
    ca.completion_percentage,
    c.contractor_name,
    m.material_name,
    po.po_number
FROM construction_activities AS ca
JOIN contractors AS c
    ON ca.contractor_id = c.contractor_id
JOIN projects AS p
    ON ca.project_id = p.project_id
JOIN purchase_orders AS po
    ON po.project_id = p.project_id
JOIN purchase_order_items AS poi
    ON poi.po_id = po.po_id
JOIN materials AS m
    ON m.material_id = poi.material_id
WHERE ca.activity_name = 'Site preparation and excavation';
""".strip()


GOOD_SCOPE_SEPARATED_SQL = """
WITH target_project AS (
    SELECT project_id
    FROM construction_activities
    WHERE activity_name = 'Site preparation and excavation'
)
SELECT
    'activity_or_peer' AS result_scope,
    ca.activity_name AS activity_name,
    ca.completion_percentage AS completion_percentage,
    c.contractor_name AS contractor_name,
    NULL AS project_material_name,
    NULL AS project_po_number
FROM construction_activities AS ca
JOIN contractors AS c
    ON ca.contractor_id = c.contractor_id
WHERE ca.project_id IN (
    SELECT project_id
    FROM target_project
)

UNION ALL

SELECT
    'project_procurement' AS result_scope,
    NULL AS activity_name,
    NULL AS completion_percentage,
    NULL AS contractor_name,
    m.material_name AS project_material_name,
    po.po_number AS project_po_number
FROM purchase_orders AS po
JOIN purchase_order_items AS poi
    ON poi.po_id = po.po_id
JOIN materials AS m
    ON m.material_id = poi.material_id
WHERE po.project_id IN (
    SELECT project_id
    FROM target_project
);
""".strip()


CTE_LINEAGE_SQL = """
WITH target_activity AS (
    SELECT
        ca.activity_id,
        ca.project_id,
        ca.contractor_id,
        ca.activity_name,
        ca.completion_percentage
    FROM construction_activities AS ca
    WHERE ca.activity_name = 'Site preparation and excavation'
),
peer_activities AS (
    SELECT
        ca.activity_id,
        ca.project_id,
        ca.contractor_id,
        ca.activity_name,
        ca.completion_percentage
    FROM construction_activities AS ca
    JOIN target_activity AS ta
        ON ca.project_id = ta.project_id
)
SELECT
    pa.activity_name,
    pa.completion_percentage,
    c.contractor_name
FROM peer_activities AS pa
JOIN contractors AS c
    ON pa.contractor_id = c.contractor_id;
""".strip()


INVALID_DIRECT_JOIN_SQL = """
SELECT
    ca.activity_name,
    po.po_number
FROM construction_activities AS ca
JOIN purchase_orders AS po
    ON ca.project_id = po.project_id;
""".strip()


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)
    print("PASS:", message)


def main() -> None:
    intent = build_question_intent(QUESTION)

    required_outputs = {
        "activity_name",
        "completion_percentage",
        "contractor_name",
        "material_name",
        "po_number",
    }

    require(
        required_outputs.issubset(intent.required_output_columns),
        "natural compound wording preserves all requested output semantics",
    )

    require(
        intent.require_scoped_relationship_integrity,
        "possessive/relationship wording activates relationship-scope validation",
    )

    require(
        intent.require_peer_comparison,
        '"compare with the rest" activates peer-comparison coverage',
    )

    contract = build_relationship_scope_contract(
        question=QUESTION,
        identified_values=IDENTIFIED_VALUES,
    )

    require(
        "project_material_name" in contract
        and "project_po_number" in contract,
        "runtime contract downgrades unsupported activity procurement to project scope",
    )

    bad_result = validate_sql_semantics(
        sql=BAD_OLD_SQL,
        question=QUESTION,
        identified_values=IDENTIFIED_VALUES,
        identified_functions="None",
    )

    require(
        not bad_result.is_valid,
        "old activity × project-procurement candidate is rejected",
    )

    require(
        any(
            "relationship-scope" in error.lower()
            for error in bad_result.errors
        ),
        "old candidate fails specifically on relationship scope",
    )

    good_result = validate_sql_semantics(
        sql=GOOD_SCOPE_SEPARATED_SQL,
        question=QUESTION,
        identified_values=IDENTIFIED_VALUES,
        identified_functions="None",
    )

    if not good_result.is_valid:
        print("\nGOOD SQL ERRORS:")
        for error in good_result.errors:
            print("-", error)

    require(
        good_result.is_valid,
        "scope-separated peer + project-procurement answer is accepted",
    )

    require(
        validate_join_on_clause_coverage(CTE_LINEAGE_SQL) == [],
        "CTE-to-live-table join coverage follows source-table lineage",
    )

    require(
        validate_join_relationships(CTE_LINEAGE_SQL) == [],
        "CTE/self-correlation relationships are not falsely rejected",
    )

    invalid_coverage = validate_join_on_clause_coverage(
        INVALID_DIRECT_JOIN_SQL
    )
    invalid_relationship = validate_join_relationships(
        INVALID_DIRECT_JOIN_SQL
    )

    require(
        bool(invalid_coverage or invalid_relationship),
        "invalid construction_activities.project_id -> purchase_orders.project_id direct join is still rejected",
    )

    print("\nRELATIONSHIP-SCOPE V2 TESTS PASSED")


if __name__ == "__main__":
    main()
