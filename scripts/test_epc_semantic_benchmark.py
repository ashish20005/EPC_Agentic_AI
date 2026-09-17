from __future__ import annotations

from dataclasses import dataclass

from app.alpha_sql.semantic_validator import validate_sql_semantics


@dataclass(frozen=True)
class Case:
    name: str
    question: str
    sql: str
    expected_valid: bool


CASES = [
    Case(
        "budget_desc_correct",
        "Show project names and approved budgets ordered from highest to lowest budget.",
        """
        SELECT project_name, approved_budget
        FROM projects
        ORDER BY approved_budget DESC;
        """,
        True,
    ),
    Case(
        "budget_asc_wrong",
        "Show project names and approved budgets ordered from highest to lowest budget.",
        """
        SELECT project_name, approved_budget
        FROM projects
        ORDER BY approved_budget ASC;
        """,
        False,
    ),
    Case(
        "active_projects_correct",
        "Show all active projects.",
        """
        SELECT project_name
        FROM projects
        WHERE project_status = 'Active';
        """,
        True,
    ),
    Case(
        "behind_schedule_correct",
        "Which projects are currently behind schedule?",
        """
        SELECT DISTINCT p.project_name
        FROM projects p
        JOIN construction_activities ca
          ON p.project_id = ca.project_id
        WHERE ca.activity_status = 'Delayed';
        """,
        True,
    ),
    Case(
        "behind_schedule_invented_value",
        "Which projects are currently behind schedule?",
        """
        SELECT ca.activity_name, p.project_name
        FROM construction_activities ca
        JOIN projects p
          ON ca.project_id = p.project_id
        WHERE ca.activity_status = 'Behind Schedule';
        """,
        False,
    ),
    Case(
        "expense_each_project_correct",
        "What is the total expense for each project?",
        """
        SELECT
            p.project_name,
            COALESCE(SUM(pe.amount), 0) AS total_expenses
        FROM projects p
        LEFT JOIN project_expenses pe
          ON p.project_id = pe.project_id
        GROUP BY p.project_id, p.project_name;
        """,
        True,
    ),
    Case(
        "expense_each_project_inner_join_wrong",
        "What is the total expense for each project?",
        """
        SELECT p.project_name, SUM(pe.amount) AS total_expenses
        FROM projects p
        JOIN project_expenses pe
          ON p.project_id = pe.project_id
        GROUP BY p.project_name;
        """,
        False,
    ),
    Case(
        "budget_and_expense_correct",
        "Show the approved budget and total expenses for every project.",
        """
        SELECT
            p.project_name,
            p.approved_budget,
            COALESCE(SUM(pe.amount), 0) AS total_expenses
        FROM projects p
        LEFT JOIN project_expenses pe
          ON p.project_id = pe.project_id
        GROUP BY p.project_id, p.project_name, p.approved_budget;
        """,
        True,
    ),
    Case(
        "fanout_join_wrong",
        "Show the approved budget and total expenses for every project.",
        """
        SELECT p.project_name, SUM(pe.amount) AS total_expenses
        FROM projects p
        JOIN project_expenses pe
          ON p.project_id = pe.project_id
        JOIN project_milestones pm
          ON p.project_id = pm.project_id
        GROUP BY p.project_name;
        """,
        False,
    ),
    Case(
        "over_80_percent_correct",
        "Which projects have spent more than 80% of their approved budget?",
        """
        SELECT p.project_name
        FROM projects p
        JOIN project_expenses pe
          ON p.project_id = pe.project_id
        GROUP BY p.project_id, p.project_name, p.approved_budget
        HAVING SUM(pe.amount) > p.approved_budget * 0.8;
        """,
        True,
    ),
    Case(
        "over_80_percent_row_level_wrong",
        "Which projects have spent more than 80% of their approved budget?",
        """
        SELECT p.project_name
        FROM projects p
        JOIN project_expenses pe
          ON p.project_id = pe.project_id
        WHERE pe.amount > p.approved_budget * 0.8;
        """,
        False,
    ),
    Case(
        "purchase_order_vendor_project_correct",
        "Show purchase orders along with their vendor and project details.",
        """
        SELECT
            po.po_number,
            po.order_date,
            po.total_amount,
            v.vendor_name,
            p.project_name
        FROM purchase_orders po
        JOIN vendors v
          ON po.vendor_id = v.vendor_id
        JOIN projects p
          ON po.project_id = p.project_id;
        """,
        True,
    ),
    Case(
        "purchase_order_placeholder_filter_wrong",
        "Show purchase orders along with their vendor and project details.",
        """
        SELECT po.po_number, v.vendor_name, p.project_name
        FROM purchase_orders po
        JOIN vendors v
          ON po.vendor_id = v.vendor_id
        JOIN projects p
          ON po.project_id = p.project_id
        WHERE v.vendor_name = 'Vendor_name';
        """,
        False,
    ),
    Case(
        "highest_expense_percentage_correct",
        "Which project has the highest total expenses, and how much of its approved budget has already been spent as a percentage?",
        """
        SELECT
            p.project_name,
            SUM(pe.amount) AS total_expenses,
            p.approved_budget,
            ROUND(SUM(pe.amount) * 100.0 / p.approved_budget, 2)
                AS percentage_spent
        FROM projects p
        JOIN project_expenses pe
          ON p.project_id = pe.project_id
        GROUP BY p.project_id, p.project_name, p.approved_budget
        ORDER BY total_expenses DESC
        LIMIT 1;
        """,
        True,
    ),
    Case(
        "reversed_budget_percentage_wrong",
        "Which project has the highest total expenses, and how much of its approved budget has already been spent as a percentage?",
        """
        SELECT
            p.project_name,
            p.approved_budget * 100.0 / SUM(pe.amount) AS percentage_spent
        FROM projects p
        JOIN project_expenses pe
          ON p.project_id = pe.project_id
        GROUP BY p.project_id, p.project_name, p.approved_budget
        ORDER BY SUM(pe.amount) DESC
        LIMIT 1;
        """,
        False,
    ),
    Case(
        "po_contractor_vendor_maps_to_vendor_correct",
        "Show purchase orders along with their contractor/vendor and project details.",
        """
        SELECT
            po.po_number,
            v.vendor_name,
            p.project_name
        FROM purchase_orders po
        JOIN vendors v ON po.vendor_id = v.vendor_id
        JOIN projects p ON po.project_id = p.project_id;
        """,
        True,
    ),
    Case(
        "po_contractor_vendor_wrong_contractors_join",
        "Show purchase orders along with their contractor/vendor and project details.",
        """
        SELECT po.po_number, c.contractor_name, p.project_name
        FROM purchase_orders po
        JOIN projects p ON po.project_id = p.project_id
        JOIN construction_activities ca ON p.project_id = ca.project_id
        JOIN contractors c ON ca.contractor_id = c.contractor_id;
        """,
        False,
    ),
    Case(
        "po_vs_expense_difference_correct",
        "For each project, compare the total purchase order amount with the total recorded project expenses. Which project has the largest difference?",
        """
        WITH po_totals AS (
            SELECT project_id, SUM(total_amount) AS total_po_amount
            FROM purchase_orders
            GROUP BY project_id
        ),
        expense_totals AS (
            SELECT project_id, SUM(amount) AS total_expenses
            FROM project_expenses
            GROUP BY project_id
        )
        SELECT
            p.project_name,
            COALESCE(po.total_po_amount, 0) AS total_po_amount,
            COALESCE(ex.total_expenses, 0) AS total_expenses,
            ABS(COALESCE(po.total_po_amount, 0) - COALESCE(ex.total_expenses, 0)) AS difference
        FROM projects p
        LEFT JOIN po_totals po ON p.project_id = po.project_id
        LEFT JOIN expense_totals ex ON p.project_id = ex.project_id
        ORDER BY difference DESC
        LIMIT 1;
        """,
        True,
    ),
    Case(
        "po_vs_expense_raw_fanout_wrong",
        "For each project, compare the total purchase order amount with the total recorded project expenses. Which project has the largest difference?",
        """
        SELECT
            p.project_name,
            SUM(po.total_amount) AS total_po_amount,
            SUM(pe.amount) AS total_expenses,
            ABS(SUM(po.total_amount) - SUM(pe.amount)) AS difference
        FROM projects p
        JOIN purchase_orders po ON p.project_id = po.project_id
        JOIN project_expenses pe ON p.project_id = pe.project_id
        GROUP BY p.project_id, p.project_name
        ORDER BY difference DESC
        LIMIT 1;
        """,
        False,
    ),
    Case(
        "highest_budget_percentage_top_categories_correct",
        "Which project has spent the highest percentage of its approved budget, and what are its three largest expense categories?",
        """
        WITH top_project AS (
            SELECT
                p.project_id,
                p.project_name,
                p.approved_budget,
                SUM(pe.amount) AS total_expenses,
                SUM(pe.amount) * 100.0 / p.approved_budget AS percentage_spent
            FROM projects p
            JOIN project_expenses pe ON p.project_id = pe.project_id
            GROUP BY p.project_id, p.project_name, p.approved_budget
            ORDER BY percentage_spent DESC
            LIMIT 1
        )
        SELECT
            tp.project_name,
            tp.approved_budget,
            tp.total_expenses,
            tp.percentage_spent,
            pe.expense_category,
            SUM(pe.amount) AS category_expense
        FROM top_project tp
        JOIN project_expenses pe ON pe.project_id = tp.project_id
        GROUP BY tp.project_id, tp.project_name, tp.approved_budget, tp.total_expenses, tp.percentage_spent, pe.expense_category
        ORDER BY category_expense DESC
        LIMIT 3;
        """,
        True,
    ),
    Case(
        "highest_budget_percentage_wrong_absolute_ranking",
        "Which project has spent the highest percentage of its approved budget, and what are its three largest expense categories?",
        """
        SELECT p.project_name, SUM(pe.amount) AS total_expenses
        FROM projects p
        JOIN project_expenses pe ON p.project_id = pe.project_id
        GROUP BY p.project_id, p.project_name
        ORDER BY total_expenses DESC
        LIMIT 1;
        """,
        False,
    ),
    Case(
        "lowest_vendor_active_materials_correct",
        "Which vendor has the lowest performance rating among vendors supplying active projects, and what purchase orders and materials are associated with that vendor?",
        """
        WITH lowest_vendor AS (
            SELECT v.vendor_id, v.vendor_name, v.performance_rating
            FROM vendors v
            JOIN purchase_orders po ON v.vendor_id = po.vendor_id
            JOIN projects p ON po.project_id = p.project_id
            WHERE p.project_status = 'Active'
            GROUP BY v.vendor_id, v.vendor_name, v.performance_rating
            ORDER BY v.performance_rating ASC
            LIMIT 1
        )
        SELECT
            lv.vendor_name,
            lv.performance_rating,
            p.project_name,
            po.po_number,
            m.material_name,
            poi.ordered_quantity
        FROM lowest_vendor lv
        JOIN purchase_orders po ON lv.vendor_id = po.vendor_id
        JOIN projects p ON po.project_id = p.project_id
        JOIN purchase_order_items poi ON po.po_id = poi.po_id
        JOIN materials m ON poi.material_id = m.material_id;
        """,
        True,
    ),
    Case(
        "lowest_vendor_active_missing_materials_wrong",
        "Which vendor has the lowest performance rating among vendors supplying active projects, and what purchase orders and materials are associated with that vendor?",
        """
        SELECT v.vendor_name, v.performance_rating
        FROM vendors v
        JOIN purchase_orders po ON v.vendor_id = po.vendor_id
        JOIN projects p ON po.project_id = p.project_id
        WHERE p.project_status = 'Active'
        GROUP BY v.vendor_id, v.vendor_name, v.performance_rating
        ORDER BY v.performance_rating ASC
        LIMIT 1;
        """,
        False,
    ),
    Case(
        "database_table_names_correct",
        "Show me the entire database table names.",
        """
        SELECT name
        FROM sqlite_master
        WHERE type = 'table'
          AND name NOT LIKE 'sqlite_%';
        """,
        True,
    ),
    Case(
        "database_table_names_business_table_wrong",
        "Show me the entire database table names.",
        """
        SELECT project_name
        FROM projects;
        """,
        False,
    ),
    Case(
        "database_table_names_internal_objects_wrong",
        "Show me the entire database table names.",
        """
        SELECT name
        FROM sqlite_master
        WHERE type = 'table';
        """,
        False,
    ),

]


def main() -> None:
    passed = 0

    for index, case in enumerate(CASES, start=1):
        result = validate_sql_semantics(
            sql=case.sql,
            question=case.question,
        )

        ok = result.is_valid == case.expected_valid
        status = "PASS" if ok else "FAIL"

        print(
            f"[{index:02d}] {status} {case.name}: "
            f"expected_valid={case.expected_valid}, "
            f"actual_valid={result.is_valid}"
        )

        if not ok:
            print("     errors:")
            for error in result.errors:
                print(f"       - {error}")

        if ok:
            passed += 1

    print()
    print(f"Semantic benchmark: {passed}/{len(CASES)} passed")

    if passed != len(CASES):
        raise SystemExit(1)


if __name__ == "__main__":
    main()