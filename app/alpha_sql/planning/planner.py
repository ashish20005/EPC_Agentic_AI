"""
build_query_plan and the plan prompt builders used by action_executor, controller and
semantic_validator. build_query_plan tries the plan builders in
``plan_builders.PLAN_BUILDERS`` in a fixed order (ORDER IS LOAD-BEARING: the first
matching shape wins) and falls back to the generic intent-contract plan.
"""

from __future__ import annotations

from app.alpha_sql.intent.pipeline import build_question_intent
from app.alpha_sql.planning.plan_builders import (
    PLAN_BUILDERS,
    build_intent_contract_plan,
)
from app.alpha_sql.planning.query_plan import QueryPlan
from app.alpha_sql.planning.recognizers import _normalize_question_text


def build_query_plan(question: str) -> QueryPlan:
    """Return the strongest high-confidence plan for the current EPC question."""

    q = _normalize_question_text(question)
    intent = build_question_intent(question)

    for builder in PLAN_BUILDERS:
        plan = builder(question, q, intent)
        if plan is not None:
            return plan

    # Generic plan derived from the deterministic question intent.
    return build_intent_contract_plan(question, intent)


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
