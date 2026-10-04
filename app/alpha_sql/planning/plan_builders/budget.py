"""
Plan builders for the project budget / expense plan kinds: budget utilisation report,
highest total expenses with budget percentage, budget threshold, expenses per project.

Each builder returns a ``QueryPlan`` when its recogniser matches, else ``None``.
"""

from __future__ import annotations

from app.alpha_sql.intent.model import QuestionIntent
from app.alpha_sql.planning.model import QueryStage
from app.alpha_sql.planning.query_plan import QueryPlan
from app.alpha_sql.planning.recognizers import (
    _asks_budget_threshold,
    _asks_each_project_expenses,
    _asks_highest_total_expense_percentage,
    _asks_project_budget_utilisation_report,
)
from app.domain.catalog import PROJECT_EXPENSE

# ----------------------------------------------------------------------
# Medium: per-project approved budget / spending / remaining budget /
# percentage report.  Independent expense aggregation keeps projects
# with no expense rows and makes the derived formulas unambiguous.
# ----------------------------------------------------------------------


def _budget_report_outputs(intent: QuestionIntent) -> list[str]:
    """Keep only the report columns the intent contract requires, in canonical order."""
    return [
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


def _budget_report_operations(
    intent: QuestionIntent,
    wants_remaining: bool,
    wants_percentage: bool,
) -> list[str]:
    """List the report operations, adding derived columns / ORDER BY / LIMIT only when asked."""
    report_operations: list[str] = [
        "LEFT JOIN expense totals to projects",
        "COALESCE missing total_expenses to 0",
    ]

    if wants_remaining:
        report_operations.append(
            "remaining_budget = approved_budget - total_expenses"
        )

    if wants_percentage:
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

    return report_operations


def _budget_report_objective(wants_remaining: bool, wants_percentage: bool) -> str:
    """Phrase the report stage objective from the derived columns actually requested."""
    objective_parts = [
        "Join aggregated expense totals to every project",
    ]
    if wants_remaining:
        objective_parts.append("calculate remaining budget")
    if wants_percentage:
        objective_parts.append("calculate percentage spent")
    return " and ".join(objective_parts) + "."


def build_project_budget_utilisation_report(
    question: str, q: str, intent: QuestionIntent
) -> QueryPlan | None:
    """Medium: per-project budget / spending / remaining / percentage report."""
    if not _asks_project_budget_utilisation_report(q):
        return None
    report_outputs = _budget_report_outputs(intent)
    wants_remaining = bool(
        intent.require_remaining_budget or "remaining_budget" in report_outputs
    )
    wants_percentage = bool(
        intent.require_budget_percentage_output
        or "percentage_spent" in report_outputs
    )
    report_operations = _budget_report_operations(
        intent, wants_remaining, wants_percentage
    )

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
                objective=_budget_report_objective(wants_remaining, wants_percentage),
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


def build_highest_total_expense_percentage(
    question: str, q: str, intent: QuestionIntent
) -> QueryPlan | None:
    """Ranked total expenses + percentage of approved budget."""
    if not _asks_highest_total_expense_percentage(q):
        return None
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


def build_budget_threshold(
    question: str, q: str, intent: QuestionIntent
) -> QueryPlan | None:
    """Percentage threshold such as >80% of approved budget."""
    if not _asks_budget_threshold(q):
        return None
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


def build_each_project_expenses(
    question: str, q: str, intent: QuestionIntent
) -> QueryPlan | None:
    """One row per project with its total recorded expenses (zero-expense projects kept)."""
    if not _asks_each_project_expenses(q):
        return None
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
