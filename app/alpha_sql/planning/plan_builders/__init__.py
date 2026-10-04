"""
Plan builders (Strategy + Registry) used by ``planning.planner.build_query_plan``.

Each builder takes ``(question, normalized_question, intent)`` and returns a
``QueryPlan`` when its recogniser matches the question shape, else ``None``.
``PLAN_BUILDERS`` is tried in order and the first match wins; when none matches,
``build_intent_contract_plan`` produces the generic fallback plan.
"""

from __future__ import annotations

from collections.abc import Callable

from app.alpha_sql.intent.model import QuestionIntent
from app.alpha_sql.planning.plan_builders.budget import (
    build_budget_threshold,
    build_each_project_expenses,
    build_highest_total_expense_percentage,
    build_project_budget_utilisation_report,
)
from app.alpha_sql.planning.plan_builders.compound import (
    build_highest_budget_percentage_with_categories,
    build_lowest_vendor_active_with_materials,
)
from app.alpha_sql.planning.plan_builders.intent_contract import (
    build_intent_contract_plan,
)
from app.alpha_sql.planning.plan_builders.procurement import (
    build_material_delivery_balance,
    build_po_vendor_project_details,
    build_po_vs_expense_difference,
)
from app.alpha_sql.planning.query_plan import QueryPlan

PlanBuilder = Callable[[str, str, QuestionIntent], "QueryPlan | None"]

PLAN_BUILDERS: list[PlanBuilder] = [  # ORDER IS LOAD-BEARING — first match wins; do not reorder
    build_highest_budget_percentage_with_categories,
    build_lowest_vendor_active_with_materials,
    build_po_vs_expense_difference,
    build_project_budget_utilisation_report,
    build_material_delivery_balance,
    build_po_vendor_project_details,
    build_highest_total_expense_percentage,
    build_budget_threshold,
    build_each_project_expenses,
]

__all__ = ["PLAN_BUILDERS", "PlanBuilder", "build_intent_contract_plan"]
