from __future__ import annotations

import sqlite3

from app.alpha_sql.query_planner import build_canonical_sql_candidates, build_query_plan
from app.alpha_sql.semantic_validator import validate_sql_semantics


QUESTIONS = [
    "Which project has the highest total expenses, and how much of its approved budget has already been spent as a percentage?",
    "For each project, show the approved budget, total recorded expenses, remaining budget, and percentage of the approved budget already spent. Order the projects from highest percentage spent to lowest.",
    "Which materials have not been fully delivered? Show the project name, purchase order number, vendor name, material name, ordered quantity, delivered quantity, remaining quantity, and delivery status.",
]


def create_test_database() -> sqlite3.Connection:
    connection = sqlite3.connect(":memory:")
    connection.row_factory = sqlite3.Row
    connection.executescript(
        """
        CREATE TABLE projects (
            project_id INTEGER PRIMARY KEY,
            project_name TEXT NOT NULL,
            approved_budget REAL NOT NULL,
            project_status TEXT NOT NULL
        );
        CREATE TABLE project_expenses (
            expense_id INTEGER PRIMARY KEY,
            project_id INTEGER NOT NULL,
            expense_category TEXT,
            amount REAL NOT NULL
        );
        CREATE TABLE vendors (
            vendor_id INTEGER PRIMARY KEY,
            vendor_name TEXT NOT NULL,
            performance_rating REAL
        );
        CREATE TABLE materials (
            material_id INTEGER PRIMARY KEY,
            material_name TEXT NOT NULL
        );
        CREATE TABLE purchase_orders (
            po_id INTEGER PRIMARY KEY,
            po_number TEXT NOT NULL,
            project_id INTEGER NOT NULL,
            vendor_id INTEGER NOT NULL
        );
        CREATE TABLE purchase_order_items (
            po_item_id INTEGER PRIMARY KEY,
            po_id INTEGER NOT NULL,
            material_id INTEGER NOT NULL,
            ordered_quantity REAL NOT NULL
        );
        CREATE TABLE material_deliveries (
            delivery_id INTEGER PRIMARY KEY,
            po_item_id INTEGER NOT NULL,
            actual_delivery_date TEXT,
            delivered_quantity REAL NOT NULL,
            delivery_status TEXT NOT NULL
        );

        INSERT INTO projects VALUES
            (1, 'Alpha', 850000000, 'Active'),
            (2, 'Beta', 420000000, 'Active'),
            (3, 'Gamma', 310000000, 'Active'),
            (4, 'Delta', 175000000, 'Completed'),
            (5, 'Epsilon', 980000000, 'Planning');

        INSERT INTO project_expenses VALUES
            (1, 1, 'Engineering', 18500000),
            (2, 1, 'Procurement', 31200000),
            (3, 1, 'Construction', 42500000),
            (4, 1, 'Labour', 12800000),
            (5, 2, 'Engineering', 8700000),
            (6, 2, 'Procurement', 39500000),
            (7, 2, 'Construction', 21750000),
            (8, 3, 'Engineering', 7250000),
            (9, 3, 'Procurement', 18900000),
            (10, 3, 'Construction', 35400000),
            (11, 4, 'Construction', 82500000),
            (12, 4, 'Procurement', 47750000);

        INSERT INTO vendors VALUES
            (1, 'Vendor A', 4.5),
            (2, 'Vendor B', 4.0);
        INSERT INTO materials VALUES
            (1, 'Steel'),
            (2, 'Cable'),
            (3, 'Pump');
        INSERT INTO purchase_orders VALUES
            (1, 'PO-1', 1, 1),
            (2, 'PO-2', 2, 2);
        INSERT INTO purchase_order_items VALUES
            (1, 1, 1, 100),
            (2, 1, 2, 50),
            (3, 2, 3, 20);
        INSERT INTO material_deliveries VALUES
            (1, 1, '2026-01-01', 40, 'Partially Delivered'),
            (2, 1, '2026-01-05', 30, 'Partially Delivered'),
            (3, 2, '2026-01-03', 50, 'On Time');
        """
    )
    return connection


def normalized_rows(cursor: sqlite3.Cursor) -> list[tuple]:
    return [tuple(row) for row in cursor.fetchall()]


def main() -> None:
    connection = create_test_database()

    expected_plan_kinds = [
        "highest_total_expenses_with_budget_percentage",
        "project_budget_utilisation_report",
        "material_delivery_balance",
    ]

    for question, expected_kind in zip(QUESTIONS, expected_plan_kinds, strict=True):
        plan = build_query_plan(question)
        assert plan.kind == expected_kind, (plan.kind, expected_kind)

        candidates = build_canonical_sql_candidates(question)
        assert len(candidates) == 3, f"{plan.kind}: expected 3 canonical candidates"

        result_sets: list[list[tuple]] = []
        for index, sql in enumerate(candidates, start=1):
            validation = validate_sql_semantics(sql=sql, question=question)
            assert validation.is_valid, (
                f"{plan.kind} candidate {index} failed semantic validation: "
                f"{validation.errors}"
            )
            result_sets.append(normalized_rows(connection.execute(sql)))

        assert result_sets[0] == result_sets[1] == result_sets[2], (
            f"{plan.kind}: canonical candidates returned different rows"
        )
        print(f"PASS | {plan.kind} | 3/3 valid and execution-equivalent")

    # Seed-specific sanity checks for the two project questions.
    q1_rows = normalized_rows(connection.execute(build_canonical_sql_candidates(QUESTIONS[0])[0]))
    assert q1_rows[0][0] == "Delta"
    assert round(float(q1_rows[0][1]), 2) == 130250000.00
    assert round(float(q1_rows[0][3]), 2) == 74.43

    q2_rows = normalized_rows(connection.execute(build_canonical_sql_candidates(QUESTIONS[1])[0]))
    assert [row[0] for row in q2_rows] == ["Delta", "Gamma", "Beta", "Alpha", "Epsilon"]
    assert q2_rows[-1][2] == 0
    assert q2_rows[-1][4] == 0

    q3_rows = normalized_rows(connection.execute(build_canonical_sql_candidates(QUESTIONS[2])[0]))
    # PO item 1 has 70/100 delivered; PO item 3 has no delivery rows at all.
    assert len(q3_rows) == 2
    remaining = {row[3]: row[6] for row in q3_rows}
    assert remaining["Steel"] == 30
    assert remaining["Pump"] == 20

    reversed_remaining_budget = """
    SELECT
        p.project_name,
        p.approved_budget,
        COALESCE(SUM(pe.amount), 0) AS total_expenses,
        COALESCE(SUM(pe.amount), 0) - p.approved_budget AS remaining_budget,
        ROUND(COALESCE(SUM(pe.amount), 0) * 100.0 / NULLIF(p.approved_budget, 0), 2) AS percentage_spent
    FROM projects p
    LEFT JOIN project_expenses pe ON p.project_id = pe.project_id
    GROUP BY p.project_id, p.project_name, p.approved_budget
    ORDER BY percentage_spent DESC;
    """
    assert not validate_sql_semantics(
        sql=reversed_remaining_budget,
        question=QUESTIONS[1],
    ).is_valid

    row_level_delivery = """
    SELECT
        p.project_name,
        po.po_number,
        v.vendor_name,
        m.material_name,
        poi.ordered_quantity,
        md.delivered_quantity,
        poi.ordered_quantity - md.delivered_quantity AS remaining_quantity,
        md.delivery_status
    FROM purchase_order_items poi
    JOIN purchase_orders po ON poi.po_id = po.po_id
    JOIN projects p ON po.project_id = p.project_id
    JOIN vendors v ON po.vendor_id = v.vendor_id
    JOIN materials m ON poi.material_id = m.material_id
    JOIN material_deliveries md ON poi.po_item_id = md.po_item_id
    WHERE md.delivered_quantity < poi.ordered_quantity;
    """
    assert not validate_sql_semantics(
        sql=row_level_delivery,
        question=QUESTIONS[2],
    ).is_valid

    print("Complex canonical benchmark: 3/3 question families passed")


if __name__ == "__main__":
    main()