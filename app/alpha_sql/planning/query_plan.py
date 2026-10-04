"""
QueryPlan: the deterministic plan handed to A5 SQL generation, and its prompt renderer.

Kept apart from ``model`` because ``QueryPlan.to_prompt`` calls
``decomposition.build_question_decomposition_prompt``, which itself builds QueryClause objects.
Built by ``planner.build_query_plan``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from app.alpha_sql.planning.decomposition import build_question_decomposition_prompt
from app.alpha_sql.planning.model import ColumnBinding, QueryStage
from app.domain.catalog import JoinEdge


@dataclass
class QueryPlan:
    """
    Deterministic high-confidence plan that sits between the user question
    and A5 SQL generation.

    It does not execute SQL and it does not replace MCTS.  Its job is to tell
    the small local model which logical stages must exist, especially for
    compound questions where a direct one-shot SQL jump is unreliable.
    """

    question: str
    kind: str = "generic"
    complexity: str = "simple"
    stages: list[QueryStage] = field(default_factory=list)
    required_join_edges: list[JoinEdge] = field(default_factory=list)
    allowed_tables: set[str] = field(default_factory=set)
    require_cte_or_subquery: bool = False
    require_separate_preaggregation: bool = False
    require_correct_budget_percentage_direction: bool = False
    require_category_top_n: int | None = None
    require_vendor_active_project_rank: bool = False
    require_absolute_difference: bool = False

    # Hard planner contract used mainly for complex queries.  `result_grain`
    # tells A5 what one output row represents.  `column_bindings` pins each
    # important logical value to its real schema owner or derived expression.
    result_grain: str | None = None
    column_bindings: list[ColumnBinding] = field(default_factory=list)

    notes: list[str] = field(default_factory=list)

    @property
    def is_complex(self) -> bool:
        return self.complexity in {"complex", "compound"}

    def to_prompt(self) -> str:
        lines: list[str] = [
            f"Plan kind: {self.kind}.",
            f"Complexity: {self.complexity}.",
            "QUESTION DECOMPOSITION:",
            build_question_decomposition_prompt(self.question),
        ]

        if self.allowed_tables:
            lines.append(
                "Allowed/needed tables: " + ", ".join(sorted(self.allowed_tables)) + "."
            )

        if self.result_grain:
            lines.append("AUTHORITATIVE RESULT GRAIN: " + self.result_grain + ".")

        if self.column_bindings:
            lines.append("AUTHORITATIVE COLUMN OWNERSHIP / DERIVATIONS:")
            for binding in self.column_bindings:
                lines.append("  - " + binding.to_prompt())
            lines.append(
                "Do not move a bound column to another table/alias. "
                "Do not replace a required aggregate/derived expression "
                "with a raw row value."
            )

        if self.required_join_edges:
            lines.append("Required relationship path(s):")
            for edge in self.required_join_edges:
                lines.append(f"  - {edge.to_prompt()}")

        if self.require_cte_or_subquery:
            lines.append(
                "Use CTEs or a real subquery when needed to preserve the staged "
                "logic. Do not use dummy/marker CTEs."
            )

        if self.require_separate_preaggregation:
            lines.append(
                "Pre-aggregate independent one-to-many child tables separately "
                "before joining their totals; never SUM both after a raw sibling join."
            )

        if self.require_correct_budget_percentage_direction:
            lines.append(
                "Budget percentage direction is mandatory: "
                "SUM(project_expenses.amount) / approved_budget * 100. "
                "Never invert the fraction."
            )

        if self.require_category_top_n is not None:
            lines.append(
                f"Return up to the top {self.require_category_top_n} expense categories "
                "for the already-selected project, ranked by SUM(amount) DESC."
            )

        if self.require_vendor_active_project_rank:
            lines.append(
                "First identify the eligible vendor set through Active projects, rank "
                "vendors by performance_rating ASC, select exactly one vendor, and only "
                "then fetch that vendor's purchase orders/materials."
            )

        if self.require_absolute_difference:
            lines.append(
                "Largest difference means ABS(total_purchase_orders - total_expenses), "
                "ordered DESC with LIMIT 1."
            )

        if self.stages:
            lines.append("Required reasoning stages, in order:")
            for index, stage in enumerate(self.stages, start=1):
                lines.append(f"  {index}. {stage.name}: {stage.objective}")
                if stage.tables:
                    lines.append("     tables: " + ", ".join(stage.tables))
                if stage.filters:
                    lines.append("     filters: " + "; ".join(stage.filters))
                if stage.operations:
                    lines.append("     operations: " + "; ".join(stage.operations))
                if stage.outputs:
                    lines.append("     outputs: " + ", ".join(stage.outputs))
                for note in stage.notes:
                    lines.append(f"     note: {note}")

        for note in self.notes:
            lines.append(f"Planner note: {note}")

        return "\n".join(
            f"- {line}" if not line.startswith("  ") else line for line in lines
        )
