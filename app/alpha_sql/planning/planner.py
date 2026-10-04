"""
build_query_plan and the plan prompt builders used by action_executor, controller and
semantic_validator. The recogniser checks inside build_query_plan run in a fixed order
(ORDER IS LOAD-BEARING: the first matching shape wins).
"""

from __future__ import annotations

import re

from app.alpha_sql.intent.pipeline import build_question_intent
from app.alpha_sql.planning.model import ColumnBinding, QueryStage
from app.alpha_sql.planning.query_plan import QueryPlan
from app.alpha_sql.planning.recognizers import (
    _asks_budget_threshold,
    _asks_each_project_expenses,
    _asks_highest_budget_percentage_with_categories,
    _asks_highest_total_expense_percentage,
    _asks_lowest_vendor_active_with_materials,
    _asks_material_delivery_balance,
    _asks_po_vendor_project_details,
    _asks_po_vs_expense_difference,
    _asks_project_budget_utilisation_report,
    _has,
    _normalize_question_text,
)
from app.domain.catalog import (  # (schema knowledge, plan step 3.5)
    ITEM_DELIVERY,
    ITEM_MATERIAL,
    PO_ITEM,
    PO_VENDOR,
    PROJECT_EXPENSE,
    PROJECT_PO,
)


def build_query_plan(question: str) -> QueryPlan:
    """Return the strongest high-confidence plan for the current EPC question."""

    q = _normalize_question_text(question)
    intent = build_question_intent(question)

    # ------------------------------------------------------------------
    # Compound: highest percentage of budget + top-N expense categories.
    # ------------------------------------------------------------------
    if _asks_highest_budget_percentage_with_categories(q):
        top_n_match = re.search(
            r"\b(\d+)\s+(?:largest|highest|top)\s+expense\s+categor", q
        )
        top_n = int(top_n_match.group(1)) if top_n_match else 3
        return QueryPlan(
            question=question,
            kind="highest_budget_percentage_with_top_categories",
            complexity="compound",
            allowed_tables={"projects", "project_expenses"},
            required_join_edges=[PROJECT_EXPENSE],
            require_cte_or_subquery=True,
            require_correct_budget_percentage_direction=True,
            require_category_top_n=top_n,
            stages=[
                QueryStage(
                    name="project_spending",
                    objective="Aggregate total recorded expenses for every project and compute budget utilisation percentage.",
                    tables=("projects", "project_expenses"),
                    operations=(
                        "LEFT JOIN project_expenses",
                        "SUM(project_expenses.amount) by project",
                        "COALESCE missing totals to 0",
                        "percentage_spent = total_expenses * 100.0 / approved_budget",
                    ),
                    outputs=(
                        "project_id",
                        "project_name",
                        "approved_budget",
                        "total_expenses",
                        "percentage_spent",
                    ),
                ),
                QueryStage(
                    name="top_project",
                    objective="Select the project with the greatest percentage_spent.",
                    operations=("ORDER BY percentage_spent DESC", "LIMIT 1"),
                ),
                QueryStage(
                    name="category_spending",
                    objective="For the selected project only, aggregate spending by expense_category.",
                    tables=("project_expenses",),
                    operations=(
                        "GROUP BY expense_category",
                        "SUM(amount) AS category_expense",
                    ),
                    outputs=("expense_category", "category_expense"),
                ),
                QueryStage(
                    name="top_categories",
                    objective=f"Return up to the {top_n} largest expense categories for the selected project.",
                    operations=("ORDER BY category_expense DESC", f"top {top_n}"),
                ),
            ],
            notes=[
                "Do not rank projects by absolute total_expenses for this question; rank by percentage_spent.",
                "If the selected project has fewer than the requested number of categories, return only the categories that exist; never invent rows.",
            ],
        )

    # ------------------------------------------------------------------
    # Compound: lowest-rated vendor among vendors serving active projects,
    # then retrieve that vendor's POs and materials.
    # ------------------------------------------------------------------
    if _asks_lowest_vendor_active_with_materials(q):
        return QueryPlan(
            question=question,
            kind="lowest_vendor_active_projects_with_po_materials",
            complexity="compound",
            allowed_tables={
                "projects",
                "purchase_orders",
                "vendors",
                "purchase_order_items",
                "materials",
            },
            required_join_edges=[PROJECT_PO, PO_VENDOR, PO_ITEM, ITEM_MATERIAL],
            require_cte_or_subquery=True,
            require_vendor_active_project_rank=True,
            stages=[
                QueryStage(
                    name="eligible_vendors",
                    objective="Find vendors that have at least one purchase order for an Active project.",
                    tables=("projects", "purchase_orders", "vendors"),
                    filters=("projects.project_status = 'Active'",),
                    operations=("deduplicate vendors",),
                    outputs=("vendor_id", "vendor_name", "performance_rating"),
                ),
                QueryStage(
                    name="lowest_vendor",
                    objective="Select the eligible vendor with the lowest performance rating.",
                    operations=("ORDER BY performance_rating ASC", "LIMIT 1"),
                ),
                QueryStage(
                    name="associated_records",
                    objective="Fetch that selected vendor's purchase orders, their project information, PO items, and materials.",
                    tables=(
                        "purchase_orders",
                        "projects",
                        "purchase_order_items",
                        "materials",
                    ),
                    outputs=(
                        "vendor_name",
                        "performance_rating",
                        "project_name",
                        "po_number",
                        "material_name",
                        "ordered_quantity",
                    ),
                ),
            ],
            notes=[
                "The Active-project filter defines vendor eligibility. Do not incorrectly filter the associated output down to a different vendor.",
            ],
        )

    # ------------------------------------------------------------------
    # Complex: compare totals from two sibling one-to-many tables.
    # ------------------------------------------------------------------
    if _asks_po_vs_expense_difference(q):
        return QueryPlan(
            question=question,
            kind="project_po_vs_expense_difference",
            complexity="complex",
            allowed_tables={"projects", "purchase_orders", "project_expenses"},
            required_join_edges=[PROJECT_PO, PROJECT_EXPENSE],
            require_cte_or_subquery=True,
            require_separate_preaggregation=True,
            require_absolute_difference=True,
            result_grain=(
                "one project after purchase-order totals and expense totals "
                "have each been aggregated independently by project_id; "
                "the final ranking returns the single largest difference"
            ),
            column_bindings=[
                ColumnBinding(
                    "project_name",
                    "projects.project_name",
                ),
                ColumnBinding(
                    "total_po_amount",
                    "SUM(purchase_orders.total_amount) GROUP BY purchase_orders.project_id",
                    "aggregate independently before joining project_expenses totals",
                ),
                ColumnBinding(
                    "total_expenses",
                    "SUM(project_expenses.amount) GROUP BY project_expenses.project_id",
                    "aggregate independently before joining purchase_orders totals",
                ),
                ColumnBinding(
                    "difference",
                    "ABS(COALESCE(total_po_amount, 0) - COALESCE(total_expenses, 0))",
                    "derived after both child-table totals are at project grain",
                ),
            ],
            stages=[
                QueryStage(
                    name="po_totals",
                    objective="Aggregate purchase order total_amount separately for each project.",
                    tables=("purchase_orders",),
                    operations=("SUM(total_amount) GROUP BY project_id",),
                    outputs=("project_id", "total_po_amount"),
                ),
                QueryStage(
                    name="expense_totals",
                    objective="Aggregate recorded project expenses separately for each project.",
                    tables=("project_expenses",),
                    operations=("SUM(amount) GROUP BY project_id",),
                    outputs=("project_id", "total_expenses"),
                ),
                QueryStage(
                    name="compare",
                    objective="Join the already-aggregated totals to projects and calculate their absolute difference.",
                    tables=("projects",),
                    operations=(
                        "LEFT JOIN both totals to projects",
                        "COALESCE missing totals to 0",
                        "ABS(total_po_amount - total_expenses) AS difference",
                        "ORDER BY difference DESC",
                        "LIMIT 1",
                    ),
                    outputs=(
                        "project_name",
                        "total_po_amount",
                        "total_expenses",
                        "difference",
                    ),
                ),
            ],
            notes=[
                "Never raw-join purchase_orders and project_expenses before SUM; that creates a many-to-many fan-out per project.",
            ],
        )

    # ------------------------------------------------------------------
    # Medium: per-project approved budget / spending / remaining budget /
    # percentage report.  Independent expense aggregation keeps projects
    # with no expense rows and makes the derived formulas unambiguous.
    # ------------------------------------------------------------------
    if _asks_project_budget_utilisation_report(q):
        report_operations: list[str] = [
            "LEFT JOIN expense totals to projects",
            "COALESCE missing total_expenses to 0",
        ]
        report_outputs: list[str] = [
            column
            for column in (
                "project_name",
                "approved_budget",
                "total_expenses",
                "remaining_budget",
                "percentage_spent",
            )
            if column in intent.required_output_columns
        ]

        if intent.require_remaining_budget or "remaining_budget" in report_outputs:
            report_operations.append(
                "remaining_budget = approved_budget - total_expenses"
            )

        if (
            intent.require_budget_percentage_output
            or "percentage_spent" in report_outputs
        ):
            report_operations.append(
                "percentage_spent = total_expenses * 100.0 / approved_budget"
            )

        if intent.order_by:
            report_operations.append(
                f"ORDER BY {intent.order_by} "
                f"{(intent.order_direction or 'ASC').upper()}"
            )

        if intent.limit is not None:
            report_operations.append(f"LIMIT {intent.limit}")

        objective_parts = [
            "Join aggregated expense totals to every project",
        ]
        if intent.require_remaining_budget or "remaining_budget" in report_outputs:
            objective_parts.append("calculate remaining budget")
        if (
            intent.require_budget_percentage_output
            or "percentage_spent" in report_outputs
        ):
            objective_parts.append("calculate percentage spent")

        return QueryPlan(
            question=question,
            kind="project_budget_utilisation_report",
            complexity="medium",
            allowed_tables={"projects", "project_expenses"},
            required_join_edges=[PROJECT_EXPENSE],
            require_cte_or_subquery=True,
            require_correct_budget_percentage_direction=(
                intent.require_correct_budget_percentage_direction
            ),
            stages=[
                QueryStage(
                    name="expense_totals",
                    objective="Aggregate recorded expenses once for each project.",
                    tables=("project_expenses",),
                    operations=("SUM(amount) GROUP BY project_id",),
                    outputs=("project_id", "total_expenses"),
                ),
                QueryStage(
                    name="budget_report",
                    objective=" and ".join(objective_parts) + ".",
                    tables=("projects",),
                    operations=tuple(report_operations),
                    outputs=tuple(report_outputs),
                ),
            ],
            notes=[
                "Return every project, including projects with no recorded expenses.",
                "Do not add percentage_spent, ORDER BY, or LIMIT unless the deterministic intent contract requires them.",
            ],
        )

    # ------------------------------------------------------------------
    # Complex: purchase-order item delivery balance.  Delivery events are
    # one-to-many under a PO item, so quantities must be aggregated first.
    # ------------------------------------------------------------------
    if _asks_material_delivery_balance(q):
        delivery_status_requested = bool(
            _has(
                q,
                r"\bdelivery\s+status\b|\bstatus\s+of\s+(?:the\s+)?delivery\b",
            )
        )
        return QueryPlan(
            question=question,
            kind="material_delivery_balance",
            complexity="complex",
            allowed_tables={
                "projects",
                "purchase_orders",
                "vendors",
                "purchase_order_items",
                "materials",
                "material_deliveries",
            },
            required_join_edges=[
                PROJECT_PO,
                PO_VENDOR,
                PO_ITEM,
                ITEM_MATERIAL,
                ITEM_DELIVERY,
            ],
            require_cte_or_subquery=True,
            result_grain=(
                "one row per purchase_order_items.po_item_id after all "
                "material_deliveries rows for that po_item_id are aggregated"
            ),
            column_bindings=[
                ColumnBinding(
                    "project_name",
                    "projects.project_name",
                ),
                ColumnBinding(
                    "po_number",
                    "purchase_orders.po_number",
                ),
                ColumnBinding(
                    "vendor_name",
                    "vendors.vendor_name",
                ),
                ColumnBinding(
                    "material_name",
                    "materials.material_name",
                ),
                ColumnBinding(
                    "ordered_quantity",
                    "purchase_order_items.ordered_quantity",
                    "direct PO-item value; NEVER purchase_orders.ordered_quantity",
                ),
                ColumnBinding(
                    "delivered_quantity",
                    "SUM(material_deliveries.delivered_quantity) GROUP BY material_deliveries.po_item_id",
                    "aggregate all delivery events for the PO item; COALESCE to 0 after LEFT JOIN",
                ),
                ColumnBinding(
                    "remaining_quantity",
                    "purchase_order_items.ordered_quantity - COALESCE(aggregated delivered_quantity, 0)",
                    "derived only after delivered quantity is aggregated to po_item_id grain",
                ),
                ColumnBinding(
                    "delivery_join_key",
                    "purchase_order_items.po_item_id = material_deliveries.po_item_id",
                    "schema-declared relationship; never join delivery po_item_id to purchase_orders.po_id",
                ),
            ],
            stages=[
                QueryStage(
                    name="delivery_totals",
                    objective="Aggregate delivered quantity by purchase-order item while preserving zero-delivery items.",
                    tables=("material_deliveries",),
                    operations=("SUM(delivered_quantity) GROUP BY po_item_id",),
                    outputs=("po_item_id", "delivered_quantity"),
                ),
                *(
                    [
                        QueryStage(
                            name="latest_status",
                            objective="Obtain one latest delivery_status for each purchase-order item when a delivery event exists.",
                            tables=("material_deliveries",),
                            operations=(
                                "rank delivery events by actual_delivery_date and delivery_id DESC",
                            ),
                            outputs=("po_item_id", "delivery_status"),
                        )
                    ]
                    if delivery_status_requested
                    else []
                ),
                QueryStage(
                    name="outstanding_items",
                    objective="Join PO/project/vendor/material context and keep items whose delivered total is below ordered quantity.",
                    tables=(
                        "purchase_order_items",
                        "purchase_orders",
                        "projects",
                        "vendors",
                        "materials",
                    ),
                    operations=(
                        "LEFT JOIN delivery totals",
                        "delivered_quantity = COALESCE(total delivered, 0)",
                        "remaining_quantity = ordered_quantity - delivered_quantity",
                        "filter delivered_quantity < ordered_quantity",
                    ),
                    outputs=(
                        "project_name",
                        "po_number",
                        "vendor_name",
                        "material_name",
                        "ordered_quantity",
                        "delivered_quantity",
                        "remaining_quantity",
                    )
                    + (("delivery_status",) if delivery_status_requested else ()),
                ),
            ],
            notes=[
                "Do not decide completeness from delivery_status alone; quantities are authoritative.",
                "Use LEFT JOIN for material_deliveries so an item with no delivery event is still outstanding.",
            ],
        )

    # ------------------------------------------------------------------
    # Medium/complex: PO + vendor + project details.  In PO context,
    # 'contractor/vendor' is resolved to vendor because the schema has no
    # purchase_orders.contractor_id relationship.
    # ------------------------------------------------------------------
    if _asks_po_vendor_project_details(q):
        return QueryPlan(
            question=question,
            kind="purchase_orders_vendor_project_details",
            complexity="medium",
            allowed_tables={"purchase_orders", "vendors", "projects"},
            required_join_edges=[PO_VENDOR, PROJECT_PO],
            stages=[
                QueryStage(
                    name="po_details",
                    objective="Return purchase orders with their linked vendor and project information.",
                    tables=("purchase_orders", "vendors", "projects"),
                    operations=("JOIN on the two schema foreign keys",),
                    outputs=("po_number", "vendor_name", "project_name"),
                    notes=(
                        "Do not join contractors: purchase_orders links to vendors, not contractors.",
                    ),
                )
            ],
        )

    # ------------------------------------------------------------------
    # Ranked total expenses + percentage of approved budget.
    # ------------------------------------------------------------------
    if _asks_highest_total_expense_percentage(q):
        return QueryPlan(
            question=question,
            kind="highest_total_expenses_with_budget_percentage",
            complexity="medium",
            allowed_tables={"projects", "project_expenses"},
            required_join_edges=[PROJECT_EXPENSE],
            require_correct_budget_percentage_direction=True,
            stages=[
                QueryStage(
                    name="project_totals",
                    objective="Aggregate total recorded expenses by project.",
                    tables=("projects", "project_expenses"),
                    operations=("SUM(amount) GROUP BY project",),
                    outputs=("project_name", "approved_budget", "total_expenses"),
                ),
                QueryStage(
                    name="rank_and_percentage",
                    objective="Rank by total_expenses DESC, select one project, and calculate percentage_spent.",
                    operations=(
                        "percentage_spent = total_expenses * 100.0 / approved_budget",
                        "ORDER BY total_expenses DESC",
                        "LIMIT 1",
                    ),
                    outputs=("percentage_spent",),
                ),
            ],
        )

    # ------------------------------------------------------------------
    # Percentage threshold such as >80% of approved budget.
    # ------------------------------------------------------------------
    if _asks_budget_threshold(q):
        return QueryPlan(
            question=question,
            kind="budget_utilisation_threshold",
            complexity="medium",
            allowed_tables={"projects", "project_expenses"},
            required_join_edges=[PROJECT_EXPENSE],
            stages=[
                QueryStage(
                    name="project_spending",
                    objective="Aggregate total expenses by project.",
                    tables=("projects", "project_expenses"),
                    operations=("SUM(amount) GROUP BY project",),
                ),
                QueryStage(
                    name="threshold",
                    objective="Apply the percentage-of-budget threshold to the aggregated project total.",
                    operations=(
                        "HAVING SUM(amount) compared with approved_budget * requested ratio",
                    ),
                ),
            ],
            notes=[
                "A correct query that returns zero rows is still a valid candidate.",
            ],
        )

    if _asks_each_project_expenses(q):
        return QueryPlan(
            question=question,
            kind="expenses_for_each_project",
            complexity="medium",
            allowed_tables={"projects", "project_expenses"},
            required_join_edges=[PROJECT_EXPENSE],
            stages=[
                QueryStage(
                    name="project_totals",
                    objective="Return one row for every project with its total recorded expenses.",
                    tables=("projects", "project_expenses"),
                    operations=(
                        "LEFT JOIN project_expenses",
                        "COALESCE(SUM(amount), 0)",
                        "GROUP BY project",
                    ),
                )
            ],
        )

    # ------------------------------------------------------------------
    # Generic plan derived from the deterministic question intent.
    # ------------------------------------------------------------------
    plan = QueryPlan(
        question=question,
        kind="intent_contract",
        complexity="simple",
        allowed_tables=set(intent.allowed_tables or intent.required_tables),
    )

    if intent.required_tables or intent.required_filters or intent.order_by:
        operations: list[str] = []
        filters = tuple(item.to_sql_hint() for item in intent.required_filters)
        if intent.require_sum_expenses:
            operations.append("SUM(project_expenses.amount)")
        if intent.require_group_by_project:
            operations.append("GROUP BY project")
        if intent.order_by:
            operations.append(
                f"ORDER BY {intent.order_by} {(intent.order_direction or 'ASC').upper()}"
            )
        if intent.limit is not None:
            operations.append(f"LIMIT {intent.limit}")
        plan.stages.append(
            QueryStage(
                name="answer",
                objective="Answer the original question using the deterministic intent contract.",
                tables=tuple(sorted(intent.required_tables)),
                operations=tuple(operations),
                outputs=tuple(sorted(intent.required_output_columns)),
                filters=filters,
            )
        )

    return plan


def build_query_plan_prompt(question: str) -> str:
    return build_query_plan(question).to_prompt()


def build_query_plan_hard_constraints_prompt(
    question: str,
) -> str:
    """
    Return only the correctness-critical planner constraints that should be
    copied into A2/A4 support state and A5 SQL generation context.
    """

    plan = build_query_plan(question)
    lines: list[str] = []

    if plan.result_grain:
        lines.append("RESULT GRAIN: " + plan.result_grain)

    if plan.column_bindings:
        lines.append("COLUMN OWNERSHIP / DERIVATIONS:")
        for binding in plan.column_bindings:
            lines.append("- " + binding.to_prompt())

    if plan.require_separate_preaggregation:
        lines.append(
            "AGGREGATION RULE: pre-aggregate independent child tables "
            "separately before joining their totals."
        )

    if plan.require_cte_or_subquery:
        lines.append(
            "STAGING RULE: use a real CTE/subquery when required to preserve "
            "aggregation grain; never use a dummy/marker CTE."
        )

    if not lines:
        return "No additional hard planner constraints."

    return "\n".join(lines)
