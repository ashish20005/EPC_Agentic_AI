"""
Hand-written canonical SQL candidates for recognised question shapes.
Not used by the backend; kept for research and comparison.

Moved from ``app.alpha_sql.query_planner`` in plan step 1.7. Only research scripts and tests
import it; ``app/`` never does.
"""

from __future__ import annotations

import re
from app.alpha_sql.intent.pipeline import build_question_intent
from app.alpha_sql.planning.planner import build_query_plan
from app.alpha_sql.planning.recognizers import _has, _normalize_question_text


def _sql_candidates_all_projects(q: str) -> list[str]:
    active = _has(q, r"\b(active|currently\s+active|ongoing)\b")
    where = "\nWHERE project_status = 'Active'" if active else ""
    return [
        f"""SELECT project_name\nFROM projects{where};""",
        f"""SELECT project_id, project_name, project_status\nFROM projects{where};""",
        f"""SELECT project_name, client_name, location, approved_budget, project_status\nFROM projects{where};""",
    ]


def build_canonical_sql_candidates(question: str) -> list[str]:
    """
    Return up to three deterministic, semantically meaningful SQL candidates
    for high-confidence EPC plan shapes.

    These are used only as a bounded fallback when the 12 MCTS rollouts do not
    produce three valid distinct candidates.  They are generated from query
    structure, never from seeded result values.
    """

    q = _normalize_question_text(question)
    plan = build_query_plan(question)

    if plan.kind == "project_budget_utilisation_report":
        intent = build_question_intent(question)

        include_remaining = (
            intent.require_remaining_budget
            or "remaining_budget" in intent.required_output_columns
        )
        include_percentage = (
            intent.require_budget_percentage_output
            or "percentage_spent" in intent.required_output_columns
        )

        order_clause = ""
        if intent.order_by:
            direction = (intent.order_direction or "ASC").upper()
            order_target = intent.order_by
            order_clause = f"\nORDER BY {order_target} {direction}"

        limit_clause = ""
        if intent.limit is not None:
            limit_clause = f"\nLIMIT {intent.limit}"

        cte_select = [
            "    p.project_name",
            "    p.approved_budget",
            "    COALESCE(et.total_expenses, 0) AS total_expenses",
        ]
        if include_remaining:
            cte_select.append(
                "    p.approved_budget - COALESCE(et.total_expenses, 0) "
                "AS remaining_budget"
            )
        if include_percentage:
            cte_select.append(
                "    ROUND(COALESCE(et.total_expenses, 0) * 100.0 / "
                "NULLIF(p.approved_budget, 0), 2) AS percentage_spent"
            )

        grouped_select = [
            "    p.project_name",
            "    p.approved_budget",
            "    COALESCE(SUM(pe.amount), 0) AS total_expenses",
        ]
        if include_remaining:
            grouped_select.append(
                "    p.approved_budget - COALESCE(SUM(pe.amount), 0) "
                "AS remaining_budget"
            )
        if include_percentage:
            grouped_select.append(
                "    ROUND(COALESCE(SUM(pe.amount), 0) * 100.0 / "
                "NULLIF(p.approved_budget, 0), 2) AS percentage_spent"
            )

        outer_select = [
            "    project_name",
            "    approved_budget",
            "    total_expenses",
        ]
        if include_remaining:
            outer_select.append(
                "    approved_budget - total_expenses AS remaining_budget"
            )
        if include_percentage:
            outer_select.append(
                "    ROUND(total_expenses * 100.0 / "
                "NULLIF(approved_budget, 0), 2) AS percentage_spent"
            )

        candidate_1 = (
            "WITH expense_totals AS (\n"
            "    SELECT\n"
            "        project_id,\n"
            "        SUM(amount) AS total_expenses\n"
            "    FROM project_expenses\n"
            "    GROUP BY project_id\n"
            ")\n"
            "SELECT\n" + ",\n".join(cte_select) + "\nFROM projects p\n"
            "LEFT JOIN expense_totals et ON p.project_id = et.project_id"
            + order_clause
            + limit_clause
            + ";"
        )

        candidate_2 = (
            "SELECT\n" + ",\n".join(grouped_select) + "\nFROM projects p\n"
            "LEFT JOIN project_expenses pe ON p.project_id = pe.project_id\n"
            "GROUP BY p.project_id, p.project_name, p.approved_budget"
            + order_clause
            + limit_clause
            + ";"
        )

        candidate_3 = (
            "WITH project_spending AS (\n"
            "    SELECT\n"
            "        p.project_id,\n"
            "        p.project_name,\n"
            "        p.approved_budget,\n"
            "        COALESCE(SUM(pe.amount), 0) AS total_expenses\n"
            "    FROM projects p\n"
            "    LEFT JOIN project_expenses pe ON p.project_id = pe.project_id\n"
            "    GROUP BY p.project_id, p.project_name, p.approved_budget\n"
            ")\n"
            "SELECT\n"
            + ",\n".join(outer_select)
            + "\nFROM project_spending"
            + order_clause
            + limit_clause
            + ";"
        )

        return [candidate_1, candidate_2, candidate_3]

    if plan.kind == "material_delivery_balance":
        delivery_status_requested = bool(
            _has(
                _normalize_question_text(plan.question),
                r"\bdelivery\s+status\b|\bstatus\s+of\s+(?:the\s+)?delivery\b",
            )
        )

        if not delivery_status_requested:
            return [
                """WITH delivery_totals AS (
    SELECT
        po_item_id,
        SUM(delivered_quantity) AS delivered_quantity
    FROM material_deliveries
    GROUP BY po_item_id
)
SELECT
    p.project_name,
    po.po_number,
    v.vendor_name,
    m.material_name,
    poi.ordered_quantity,
    COALESCE(dt.delivered_quantity, 0) AS delivered_quantity,
    poi.ordered_quantity - COALESCE(dt.delivered_quantity, 0) AS remaining_quantity
FROM purchase_order_items poi
JOIN purchase_orders po ON poi.po_id = po.po_id
JOIN projects p ON po.project_id = p.project_id
JOIN vendors v ON po.vendor_id = v.vendor_id
JOIN materials m ON poi.material_id = m.material_id
LEFT JOIN delivery_totals dt ON poi.po_item_id = dt.po_item_id
WHERE COALESCE(dt.delivered_quantity, 0) < poi.ordered_quantity;""",
                """SELECT
    p.project_name,
    po.po_number,
    v.vendor_name,
    m.material_name,
    poi.ordered_quantity,
    COALESCE(SUM(md.delivered_quantity), 0) AS delivered_quantity,
    poi.ordered_quantity - COALESCE(SUM(md.delivered_quantity), 0) AS remaining_quantity
FROM purchase_order_items poi
JOIN purchase_orders po ON poi.po_id = po.po_id
JOIN projects p ON po.project_id = p.project_id
JOIN vendors v ON po.vendor_id = v.vendor_id
JOIN materials m ON poi.material_id = m.material_id
LEFT JOIN material_deliveries md ON poi.po_item_id = md.po_item_id
GROUP BY
    poi.po_item_id,
    p.project_name,
    po.po_number,
    v.vendor_name,
    m.material_name,
    poi.ordered_quantity
HAVING COALESCE(SUM(md.delivered_quantity), 0) < poi.ordered_quantity;""",
                """WITH delivery_summary AS (
    SELECT
        poi.po_item_id,
        poi.po_id,
        poi.material_id,
        poi.ordered_quantity,
        COALESCE(SUM(md.delivered_quantity), 0) AS delivered_quantity
    FROM purchase_order_items poi
    LEFT JOIN material_deliveries md ON poi.po_item_id = md.po_item_id
    GROUP BY poi.po_item_id, poi.po_id, poi.material_id, poi.ordered_quantity
)
SELECT
    p.project_name,
    po.po_number,
    v.vendor_name,
    m.material_name,
    ds.ordered_quantity,
    ds.delivered_quantity,
    ds.ordered_quantity - ds.delivered_quantity AS remaining_quantity
FROM delivery_summary ds
JOIN purchase_orders po ON ds.po_id = po.po_id
JOIN projects p ON po.project_id = p.project_id
JOIN vendors v ON po.vendor_id = v.vendor_id
JOIN materials m ON ds.material_id = m.material_id
WHERE ds.delivered_quantity < ds.ordered_quantity;""",
            ]

        return [
            """WITH delivery_totals AS (
    SELECT
        po_item_id,
        SUM(delivered_quantity) AS delivered_quantity
    FROM material_deliveries
    GROUP BY po_item_id
),
latest_delivery AS (
    SELECT
        po_item_id,
        delivery_status,
        ROW_NUMBER() OVER (
            PARTITION BY po_item_id
            ORDER BY COALESCE(actual_delivery_date, '') DESC, delivery_id DESC
        ) AS rn
    FROM material_deliveries
)
SELECT
    p.project_name,
    po.po_number,
    v.vendor_name,
    m.material_name,
    poi.ordered_quantity,
    COALESCE(dt.delivered_quantity, 0) AS delivered_quantity,
    poi.ordered_quantity - COALESCE(dt.delivered_quantity, 0) AS remaining_quantity,
    COALESCE(ld.delivery_status, 'Pending') AS delivery_status
FROM purchase_order_items poi
JOIN purchase_orders po ON poi.po_id = po.po_id
JOIN projects p ON po.project_id = p.project_id
JOIN vendors v ON po.vendor_id = v.vendor_id
JOIN materials m ON poi.material_id = m.material_id
LEFT JOIN delivery_totals dt ON poi.po_item_id = dt.po_item_id
LEFT JOIN latest_delivery ld ON poi.po_item_id = ld.po_item_id AND ld.rn = 1
WHERE COALESCE(dt.delivered_quantity, 0) < poi.ordered_quantity;""",
            """SELECT
    p.project_name,
    po.po_number,
    v.vendor_name,
    m.material_name,
    poi.ordered_quantity,
    COALESCE(SUM(md.delivered_quantity), 0) AS delivered_quantity,
    poi.ordered_quantity - COALESCE(SUM(md.delivered_quantity), 0) AS remaining_quantity,
    COALESCE((
        SELECT md2.delivery_status
        FROM material_deliveries md2
        WHERE md2.po_item_id = poi.po_item_id
        ORDER BY COALESCE(md2.actual_delivery_date, '') DESC, md2.delivery_id DESC
        LIMIT 1
    ), 'Pending') AS delivery_status
FROM purchase_order_items poi
JOIN purchase_orders po ON poi.po_id = po.po_id
JOIN projects p ON po.project_id = p.project_id
JOIN vendors v ON po.vendor_id = v.vendor_id
JOIN materials m ON poi.material_id = m.material_id
LEFT JOIN material_deliveries md ON poi.po_item_id = md.po_item_id
GROUP BY
    poi.po_item_id,
    p.project_name,
    po.po_number,
    v.vendor_name,
    m.material_name,
    poi.ordered_quantity
HAVING COALESCE(SUM(md.delivered_quantity), 0) < poi.ordered_quantity;""",
            """WITH delivery_summary AS (
    SELECT
        poi.po_item_id,
        poi.po_id,
        poi.material_id,
        poi.ordered_quantity,
        COALESCE(SUM(md.delivered_quantity), 0) AS delivered_quantity
    FROM purchase_order_items poi
    LEFT JOIN material_deliveries md ON poi.po_item_id = md.po_item_id
    GROUP BY poi.po_item_id, poi.po_id, poi.material_id, poi.ordered_quantity
)
SELECT
    p.project_name,
    po.po_number,
    v.vendor_name,
    m.material_name,
    ds.ordered_quantity,
    ds.delivered_quantity,
    ds.ordered_quantity - ds.delivered_quantity AS remaining_quantity,
    COALESCE((
        SELECT md2.delivery_status
        FROM material_deliveries md2
        WHERE md2.po_item_id = ds.po_item_id
        ORDER BY COALESCE(md2.actual_delivery_date, '') DESC, md2.delivery_id DESC
        LIMIT 1
    ), 'Pending') AS delivery_status
FROM delivery_summary ds
JOIN purchase_orders po ON ds.po_id = po.po_id
JOIN projects p ON po.project_id = p.project_id
JOIN vendors v ON po.vendor_id = v.vendor_id
JOIN materials m ON ds.material_id = m.material_id
WHERE ds.delivered_quantity < ds.ordered_quantity;""",
        ]

    if plan.kind == "purchase_orders_vendor_project_details":
        return [
            """SELECT
    po.po_number,
    po.order_date,
    po.expected_delivery_date,
    po.total_amount,
    po.po_status,
    v.vendor_name,
    v.vendor_category,
    v.performance_rating,
    p.project_name,
    p.location,
    p.project_status
FROM purchase_orders po
JOIN vendors v ON po.vendor_id = v.vendor_id
JOIN projects p ON po.project_id = p.project_id;""",
            """SELECT
    po.po_id,
    po.po_number,
    po.total_amount,
    v.vendor_name,
    v.performance_rating,
    p.project_id,
    p.project_name,
    p.project_status
FROM purchase_orders po
JOIN vendors v ON v.vendor_id = po.vendor_id
JOIN projects p ON p.project_id = po.project_id
ORDER BY po.po_number;""",
            """WITH po_details AS (
    SELECT
        po.po_number,
        po.order_date,
        po.expected_delivery_date,
        po.po_status,
        po.total_amount,
        v.vendor_name,
        v.vendor_category,
        p.project_name,
        p.location,
        p.project_status
    FROM purchase_orders po
    JOIN vendors v ON po.vendor_id = v.vendor_id
    JOIN projects p ON po.project_id = p.project_id
)
SELECT *
FROM po_details
ORDER BY po_number;""",
        ]

    if plan.kind == "project_po_vs_expense_difference":
        return [
            """WITH po_totals AS (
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
LIMIT 1;""",
            """SELECT
    p.project_name,
    COALESCE((
        SELECT SUM(po.total_amount)
        FROM purchase_orders po
        WHERE po.project_id = p.project_id
    ), 0) AS total_po_amount,
    COALESCE((
        SELECT SUM(pe.amount)
        FROM project_expenses pe
        WHERE pe.project_id = p.project_id
    ), 0) AS total_expenses,
    ABS(
        COALESCE((SELECT SUM(po2.total_amount) FROM purchase_orders po2 WHERE po2.project_id = p.project_id), 0)
        -
        COALESCE((SELECT SUM(pe2.amount) FROM project_expenses pe2 WHERE pe2.project_id = p.project_id), 0)
    ) AS difference
FROM projects p
ORDER BY difference DESC
LIMIT 1;""",
            """WITH po_agg AS (
    SELECT project_id, SUM(total_amount) AS total_po_amount
    FROM purchase_orders
    GROUP BY project_id
),
expense_agg AS (
    SELECT project_id, SUM(amount) AS total_expenses
    FROM project_expenses
    GROUP BY project_id
),
totals AS (
    SELECT
        p.project_id,
        p.project_name,
        COALESCE(po_agg.total_po_amount, 0) AS total_po_amount,
        COALESCE(expense_agg.total_expenses, 0) AS total_expenses
    FROM projects p
    LEFT JOIN po_agg ON p.project_id = po_agg.project_id
    LEFT JOIN expense_agg ON p.project_id = expense_agg.project_id
)
SELECT
    project_name,
    total_po_amount,
    total_expenses,
    ABS(total_po_amount - total_expenses) AS difference
FROM totals
ORDER BY difference DESC
LIMIT 1;""",
        ]

    if plan.kind == "highest_budget_percentage_with_top_categories":
        top_n = plan.require_category_top_n or 3
        return [
            f"""WITH project_spending AS (
    SELECT
        p.project_id,
        p.project_name,
        p.approved_budget,
        COALESCE(SUM(pe.amount), 0) AS total_expenses,
        COALESCE(SUM(pe.amount), 0) * 100.0 / NULLIF(p.approved_budget, 0) AS percentage_spent
    FROM projects p
    LEFT JOIN project_expenses pe ON p.project_id = pe.project_id
    GROUP BY p.project_id, p.project_name, p.approved_budget
),
top_project AS (
    SELECT *
    FROM project_spending
    ORDER BY percentage_spent DESC
    LIMIT 1
),
category_spending AS (
    SELECT project_id, expense_category, SUM(amount) AS category_expense
    FROM project_expenses
    GROUP BY project_id, expense_category
),
ranked_categories AS (
    SELECT
        project_id,
        expense_category,
        category_expense,
        ROW_NUMBER() OVER (
            PARTITION BY project_id
            ORDER BY category_expense DESC
        ) AS category_rank
    FROM category_spending
)
SELECT
    tp.project_name,
    tp.approved_budget,
    tp.total_expenses,
    ROUND(tp.percentage_spent, 2) AS percentage_spent,
    rc.expense_category,
    rc.category_expense
FROM top_project tp
LEFT JOIN ranked_categories rc
    ON tp.project_id = rc.project_id
   AND rc.category_rank <= {top_n}
ORDER BY rc.category_rank;""",
            f"""WITH top_project AS (
    SELECT
        p.project_id,
        p.project_name,
        p.approved_budget,
        SUM(pe.amount) AS total_expenses,
        SUM(pe.amount) * 100.0 / NULLIF(p.approved_budget, 0) AS percentage_spent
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
    ROUND(tp.percentage_spent, 2) AS percentage_spent,
    pe.expense_category,
    SUM(pe.amount) AS category_expense
FROM top_project tp
JOIN project_expenses pe ON pe.project_id = tp.project_id
GROUP BY
    tp.project_id,
    tp.project_name,
    tp.approved_budget,
    tp.total_expenses,
    tp.percentage_spent,
    pe.expense_category
ORDER BY category_expense DESC
LIMIT {top_n};""",
            f"""WITH project_percentages AS (
    SELECT
        p.project_id,
        p.project_name,
        p.approved_budget,
        SUM(pe.amount) AS total_expenses,
        SUM(pe.amount) * 100.0 / NULLIF(p.approved_budget, 0) AS percentage_spent,
        ROW_NUMBER() OVER (
            ORDER BY SUM(pe.amount) * 100.0 / NULLIF(p.approved_budget, 0) DESC
        ) AS project_rank
    FROM projects p
    JOIN project_expenses pe ON p.project_id = pe.project_id
    GROUP BY p.project_id, p.project_name, p.approved_budget
),
category_totals AS (
    SELECT
        pe.project_id,
        pe.expense_category,
        SUM(pe.amount) AS category_expense,
        ROW_NUMBER() OVER (
            PARTITION BY pe.project_id
            ORDER BY SUM(pe.amount) DESC
        ) AS category_rank
    FROM project_expenses pe
    GROUP BY pe.project_id, pe.expense_category
)
SELECT
    pp.project_name,
    pp.approved_budget,
    pp.total_expenses,
    ROUND(pp.percentage_spent, 2) AS percentage_spent,
    ct.expense_category,
    ct.category_expense
FROM project_percentages pp
LEFT JOIN category_totals ct
    ON pp.project_id = ct.project_id
   AND ct.category_rank <= {top_n}
WHERE pp.project_rank = 1
ORDER BY ct.category_rank;""",
        ]

    if plan.kind == "lowest_vendor_active_projects_with_po_materials":
        return [
            """WITH lowest_vendor AS (
    SELECT
        v.vendor_id,
        v.vendor_name,
        v.performance_rating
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
    po.po_status,
    m.material_name,
    poi.ordered_quantity,
    poi.unit_price
FROM lowest_vendor lv
JOIN purchase_orders po ON lv.vendor_id = po.vendor_id
JOIN projects p ON po.project_id = p.project_id
JOIN purchase_order_items poi ON po.po_id = poi.po_id
JOIN materials m ON poi.material_id = m.material_id
ORDER BY po.po_number, m.material_name;""",
            """SELECT
    v.vendor_name,
    v.performance_rating,
    p.project_name,
    po.po_number,
    m.material_name,
    poi.ordered_quantity
FROM vendors v
JOIN purchase_orders po ON v.vendor_id = po.vendor_id
JOIN projects p ON po.project_id = p.project_id
JOIN purchase_order_items poi ON po.po_id = poi.po_id
JOIN materials m ON poi.material_id = m.material_id
WHERE v.vendor_id = (
    SELECT v2.vendor_id
    FROM vendors v2
    JOIN purchase_orders po2 ON v2.vendor_id = po2.vendor_id
    JOIN projects p2 ON po2.project_id = p2.project_id
    WHERE p2.project_status = 'Active'
    GROUP BY v2.vendor_id, v2.performance_rating
    ORDER BY v2.performance_rating ASC
    LIMIT 1
)
ORDER BY po.po_number, m.material_name;""",
            """WITH eligible_vendors AS (
    SELECT DISTINCT
        v.vendor_id,
        v.vendor_name,
        v.performance_rating
    FROM vendors v
    JOIN purchase_orders po ON v.vendor_id = po.vendor_id
    JOIN projects p ON po.project_id = p.project_id
    WHERE p.project_status = 'Active'
),
ranked_vendors AS (
    SELECT
        vendor_id,
        vendor_name,
        performance_rating,
        ROW_NUMBER() OVER (ORDER BY performance_rating ASC) AS vendor_rank
    FROM eligible_vendors
)
SELECT
    rv.vendor_name,
    rv.performance_rating,
    p.project_name,
    po.po_number,
    po.expected_delivery_date,
    m.material_name,
    poi.ordered_quantity,
    poi.unit_price
FROM ranked_vendors rv
JOIN purchase_orders po ON rv.vendor_id = po.vendor_id
JOIN projects p ON po.project_id = p.project_id
JOIN purchase_order_items poi ON po.po_id = poi.po_id
JOIN materials m ON poi.material_id = m.material_id
WHERE rv.vendor_rank = 1
ORDER BY po.po_number, m.material_name;""",
        ]

    if plan.kind == "highest_total_expenses_with_budget_percentage":
        return [
            """SELECT
    p.project_name,
    SUM(pe.amount) AS total_expenses,
    p.approved_budget,
    ROUND(SUM(pe.amount) * 100.0 / NULLIF(p.approved_budget, 0), 2) AS percentage_spent
FROM projects p
JOIN project_expenses pe ON p.project_id = pe.project_id
GROUP BY p.project_id, p.project_name, p.approved_budget
ORDER BY total_expenses DESC
LIMIT 1;""",
            """WITH project_totals AS (
    SELECT
        p.project_id,
        p.project_name,
        p.approved_budget,
        SUM(pe.amount) AS total_expenses
    FROM projects p
    JOIN project_expenses pe ON p.project_id = pe.project_id
    GROUP BY p.project_id, p.project_name, p.approved_budget
)
SELECT
    project_name,
    total_expenses,
    approved_budget,
    ROUND(total_expenses * 100.0 / NULLIF(approved_budget, 0), 2) AS percentage_spent
FROM project_totals
ORDER BY total_expenses DESC
LIMIT 1;""",
            """WITH ranked_projects AS (
    SELECT
        p.project_name,
        p.approved_budget,
        SUM(pe.amount) AS total_expenses,
        ROW_NUMBER() OVER (ORDER BY SUM(pe.amount) DESC) AS expense_rank
    FROM projects p
    JOIN project_expenses pe ON p.project_id = pe.project_id
    GROUP BY p.project_id, p.project_name, p.approved_budget
)
SELECT
    project_name,
    total_expenses,
    approved_budget,
    ROUND(total_expenses * 100.0 / NULLIF(approved_budget, 0), 2) AS percentage_spent
FROM ranked_projects
WHERE expense_rank = 1;""",
        ]

    if plan.kind == "budget_utilisation_threshold":
        percentage_match = re.search(r"(\d+(?:\.\d+)?)\s*%", q)
        threshold = (
            float(percentage_match.group(1)) / 100.0 if percentage_match else 0.8
        )
        comparator = ">"
        if _has(q, r"\b(at\s+least)\b"):
            comparator = ">="
        elif _has(q, r"\b(less\s+than|below|under)\b"):
            comparator = "<"
        elif _has(q, r"\b(at\s+most)\b"):
            comparator = "<="
        t = f"{threshold:g}"
        return [
            f"""SELECT
    p.project_name,
    p.approved_budget,
    SUM(pe.amount) AS total_expenses,
    ROUND(SUM(pe.amount) * 100.0 / NULLIF(p.approved_budget, 0), 2) AS percentage_spent
FROM projects p
JOIN project_expenses pe ON p.project_id = pe.project_id
GROUP BY p.project_id, p.project_name, p.approved_budget
HAVING SUM(pe.amount) {comparator} p.approved_budget * {t};""",
            f"""WITH project_spending AS (
    SELECT
        p.project_id,
        p.project_name,
        p.approved_budget,
        COALESCE(SUM(pe.amount), 0) AS total_expenses
    FROM projects p
    LEFT JOIN project_expenses pe ON p.project_id = pe.project_id
    GROUP BY p.project_id, p.project_name, p.approved_budget
    HAVING COALESCE(SUM(pe.amount), 0) {comparator} p.approved_budget * {t}
)
SELECT
    project_name,
    approved_budget,
    total_expenses,
    ROUND(total_expenses * 100.0 / NULLIF(approved_budget, 0), 2) AS percentage_spent
FROM project_spending;""",
            f"""SELECT
    p.project_id,
    p.project_name,
    p.approved_budget,
    SUM(pe.amount) AS total_expenses
FROM projects p
JOIN project_expenses pe ON p.project_id = pe.project_id
GROUP BY p.project_id, p.project_name, p.approved_budget
HAVING (SUM(pe.amount) / NULLIF(p.approved_budget, 0)) {comparator} {t};""",
        ]

    # Simple high-confidence fallback so the fixed HITL requirement can still
    # show three meaningful candidates when all 12 rollouts converge.
    if _has(q, r"\b(show|list|display|give)\b.*\bprojects?\b") and not _has(
        q, r"\b(expense|purchase\s+order|milestone|activity|vendor|material)\b"
    ):
        return _sql_candidates_all_projects(q)

    return []
