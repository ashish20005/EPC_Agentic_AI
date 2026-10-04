"""
Plan builders for the two compound (multi-stage ranking) plan kinds.

Each builder returns a ``QueryPlan`` when its recogniser matches, else ``None``.
"""

from __future__ import annotations

import re

from app.alpha_sql.intent.model import QuestionIntent
from app.alpha_sql.planning.model import QueryStage
from app.alpha_sql.planning.query_plan import QueryPlan
from app.alpha_sql.planning.recognizers import (
    _asks_highest_budget_percentage_with_categories,
    _asks_lowest_vendor_active_with_materials,
)
from app.domain.catalog import (
    ITEM_MATERIAL,
    PO_ITEM,
    PO_VENDOR,
    PROJECT_EXPENSE,
    PROJECT_PO,
)


def _requested_category_top_n(q: str) -> int:
    """Read the requested N of 'top N expense categories' (default 3) so the plan matches the ask."""
    top_n_match = re.search(
        r"\b(\d+)\s+(?:largest|highest|top)\s+expense\s+categor", q
    )
    return int(top_n_match.group(1)) if top_n_match else 3


def _budget_percentage_category_stages(top_n: int) -> list[QueryStage]:
    """Stages for: rank projects by budget %, then the top-N categories of the winner."""
    return [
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
    ]


def build_highest_budget_percentage_with_categories(
    question: str, q: str, intent: QuestionIntent
) -> QueryPlan | None:
    """Compound: highest percentage of budget + top-N expense categories."""
    if not _asks_highest_budget_percentage_with_categories(q):
        return None
    top_n = _requested_category_top_n(q)
    return QueryPlan(
        question=question,
        kind="highest_budget_percentage_with_top_categories",
        complexity="compound",
        allowed_tables={"projects", "project_expenses"},
        required_join_edges=[PROJECT_EXPENSE],
        require_cte_or_subquery=True,
        require_correct_budget_percentage_direction=True,
        require_category_top_n=top_n,
        stages=_budget_percentage_category_stages(top_n),
        notes=[
            "Do not rank projects by absolute total_expenses for this question; rank by percentage_spent.",
            "If the selected project has fewer than the requested number of categories, return only the categories that exist; never invent rows.",
        ],
    )


def _lowest_vendor_stages() -> list[QueryStage]:
    """Stages for: eligible vendors on Active projects -> lowest rated -> its records."""
    return [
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
    ]


def build_lowest_vendor_active_with_materials(
    question: str, q: str, intent: QuestionIntent
) -> QueryPlan | None:
    """Compound: lowest-rated vendor serving active projects, then its POs and materials."""
    if not _asks_lowest_vendor_active_with_materials(q):
        return None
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
        stages=_lowest_vendor_stages(),
        notes=[
            "The Active-project filter defines vendor eligibility. Do not incorrectly filter the associated output down to a different vendor.",
        ],
    )
