"""
Fallback plan builder: the generic ``intent_contract`` plan derived from the
deterministic question intent, used when no specialised recogniser matches.
"""

from __future__ import annotations

from app.alpha_sql.intent.model import QuestionIntent
from app.alpha_sql.planning.model import QueryStage
from app.alpha_sql.planning.query_plan import QueryPlan


def _intent_answer_stage(intent: QuestionIntent) -> QueryStage:
    """Turn the intent contract into a single 'answer' stage so the LLM sees it as a plan."""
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
    return QueryStage(
        name="answer",
        objective="Answer the original question using the deterministic intent contract.",
        tables=tuple(sorted(intent.required_tables)),
        operations=tuple(operations),
        outputs=tuple(sorted(intent.required_output_columns)),
        filters=filters,
    )


def build_intent_contract_plan(question: str, intent: QuestionIntent) -> QueryPlan:
    """Generic plan derived from the deterministic question intent (always succeeds)."""
    plan = QueryPlan(
        question=question,
        kind="intent_contract",
        complexity="simple",
        allowed_tables=set(intent.allowed_tables or intent.required_tables),
    )

    if intent.required_tables or intent.required_filters or intent.order_by:
        plan.stages.append(_intent_answer_stage(intent))

    return plan
