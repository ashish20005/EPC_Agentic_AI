from __future__ import annotations

import re
from dataclasses import dataclass, field

from app.alpha_sql.question_intent import build_question_intent


@dataclass(frozen=True)
class JoinEdge:
    """One known EPC foreign-key relationship used by the planner."""

    left_table: str
    left_column: str
    right_table: str
    right_column: str

    def to_prompt(self) -> str:
        return (
            f"{self.left_table}.{self.left_column} = "
            f"{self.right_table}.{self.right_column}"
        )


@dataclass(frozen=True)
class ColumnBinding:
    """
    Authoritative schema/derivation binding used by the complex-query planner.

    A small local LLM can understand the user's intent but still attach a
    correct column name to the wrong table alias.  These bindings remove that
    ambiguity before A5 SQL generation.
    """

    logical_name: str
    source: str
    rule: str = "direct"

    def to_prompt(self) -> str:
        if self.rule == "direct":
            return f"{self.logical_name} -> {self.source}"
        return f"{self.logical_name} -> {self.source} [{self.rule}]"


@dataclass(frozen=True)
class QueryClause:
    """
    One semantic instruction extracted from the user's question before
    table/join planning.

    A clause is not a separate SQL query. All clauses must be merged into one
    final answer. The decomposition exists so a small local model does not
    lose a condition from sentence 1 while trying to satisfy outputs listed
    in sentence 2.
    """

    index: int
    text: str
    roles: tuple[str, ...] = ()
    requested_outputs: tuple[str, ...] = ()
    required_tables: tuple[str, ...] = ()
    sql_operations: tuple[str, ...] = ()

    def to_prompt(self) -> str:
        parts = [
            f"Clause {self.index}: {self.text}",
        ]

        if self.roles:
            parts.append(
                "roles=" + ", ".join(self.roles)
            )

        if self.requested_outputs:
            parts.append(
                "outputs="
                + ", ".join(self.requested_outputs)
            )

        if self.required_tables:
            parts.append(
                "tables="
                + ", ".join(self.required_tables)
            )

        if self.sql_operations:
            parts.append(
                "SQL="
                + "; ".join(self.sql_operations)
            )

        return " | ".join(parts)


@dataclass(frozen=True)
class QueryStage:
    """One ordered reasoning stage for a multi-step SQL query."""

    name: str
    objective: str
    tables: tuple[str, ...] = ()
    operations: tuple[str, ...] = ()
    outputs: tuple[str, ...] = ()
    filters: tuple[str, ...] = ()
    notes: tuple[str, ...] = ()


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
            build_question_decomposition_prompt(
                self.question
            ),
        ]

        if self.allowed_tables:
            lines.append(
                "Allowed/needed tables: "
                + ", ".join(sorted(self.allowed_tables))
                + "."
            )

        if self.result_grain:
            lines.append(
                "AUTHORITATIVE RESULT GRAIN: "
                + self.result_grain
                + "."
            )

        if self.column_bindings:
            lines.append(
                "AUTHORITATIVE COLUMN OWNERSHIP / DERIVATIONS:"
            )
            for binding in self.column_bindings:
                lines.append(
                    "  - " + binding.to_prompt()
                )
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
                    lines.append(
                        "     tables: " + ", ".join(stage.tables)
                    )
                if stage.filters:
                    lines.append(
                        "     filters: " + "; ".join(stage.filters)
                    )
                if stage.operations:
                    lines.append(
                        "     operations: " + "; ".join(stage.operations)
                    )
                if stage.outputs:
                    lines.append(
                        "     outputs: " + ", ".join(stage.outputs)
                    )
                for note in stage.notes:
                    lines.append(f"     note: {note}")

        for note in self.notes:
            lines.append(f"Planner note: {note}")

        return "\n".join(f"- {line}" if not line.startswith("  ") else line for line in lines)


# Canonical EPC relationship graph.  These are schema facts, not model guesses.
PROJECT_PO = JoinEdge("projects", "project_id", "purchase_orders", "project_id")
PO_VENDOR = JoinEdge("purchase_orders", "vendor_id", "vendors", "vendor_id")
PO_ITEM = JoinEdge("purchase_orders", "po_id", "purchase_order_items", "po_id")
ITEM_MATERIAL = JoinEdge("purchase_order_items", "material_id", "materials", "material_id")
PROJECT_EXPENSE = JoinEdge("projects", "project_id", "project_expenses", "project_id")
PROJECT_ACTIVITY = JoinEdge("projects", "project_id", "construction_activities", "project_id")
ACTIVITY_CONTRACTOR = JoinEdge("construction_activities", "contractor_id", "contractors", "contractor_id")
PROJECT_MILESTONE = JoinEdge("projects", "project_id", "project_milestones", "project_id")
ITEM_DELIVERY = JoinEdge("purchase_order_items", "po_item_id", "material_deliveries", "po_item_id")


def _normalize_question_text(question: str) -> str:
    return " ".join(question.lower().strip().split())


def _has(q: str, pattern: str) -> bool:
    return re.search(pattern, q, flags=re.IGNORECASE) is not None


def _asks_po_vendor_project_details(q: str) -> bool:
    return bool(
        _has(q, r"\bpurchase\s+orders?\b")
        and _has(q, r"\bprojects?\b")
        and _has(q, r"\b(vendor|vendors|supplier|suppliers|contractor\s*/\s*vendor|contractor/vendor)\b")
        and _has(q, r"\b(show|list|display|give|along\s+with|details?)\b")
    )


def _asks_po_vs_expense_difference(q: str) -> bool:
    return bool(
        _has(q, r"\b(each|every|per)\s+projects?\b")
        and _has(q, r"\bpurchase\s+order\b|\bpo\b")
        and _has(q, r"\b(expense|expenses|spent|spending)\b")
        and _has(q, r"\b(difference|gap|variance)\b")
        and _has(q, r"\b(largest|highest|greatest|biggest)\b")
    )


def _asks_highest_budget_percentage_with_categories(q: str) -> bool:
    return bool(
        _has(q, r"\bprojects?\b")
        and _has(q, r"\b(highest|largest|greatest|most)\b")
        and _has(q, r"\b(percent|percentage|%)\b")
        and _has(q, r"\bapproved\s+budget\b")
        and _has(q, r"\bexpense\s+categor(?:y|ies)\b")
    )


def _asks_lowest_vendor_active_with_materials(q: str) -> bool:
    return bool(
        _has(q, r"\bvendors?\b")
        and _has(q, r"\b(lowest|least|smallest|worst)\b")
        and _has(q, r"\bperformance\s+rating\b")
        and _has(q, r"\bactive\s+projects?\b")
        and _has(q, r"\bpurchase\s+orders?\b")
        and _has(q, r"\bmaterials?\b")
    )


def _asks_highest_total_expense_percentage(q: str) -> bool:
    return bool(
        _has(q, r"\bprojects?\b")
        and _has(q, r"\b(highest|largest|greatest|most)\b")
        and _has(q, r"\btotal\s+(expense|expenses|spending|costs?)\b")
        and _has(q, r"\bapproved\s+budget\b")
        and _has(q, r"\b(percent|percentage|%)\b")
        and not _has(q, r"\bexpense\s+categor(?:y|ies)\b")
    )


def _asks_budget_threshold(q: str) -> bool:
    return bool(
        _has(q, r"\bprojects?\b")
        and _has(q, r"\b(spent|spending|expenses?)\b")
        and _has(q, r"\bapproved\s+budget\b")
        and _has(q, r"\d+(?:\.\d+)?\s*%")
    )


def _asks_project_budget_utilisation_report(q: str) -> bool:
    """Detect per-project budget/expense utilisation reports."""

    return bool(
        _has(q, r"\b(each|every|per)\s+projects?\b")
        and _has(q, r"\bapproved\s+budget\b")
        and _has(q, r"\b(expense|expenses|spent|spending)\b")
        and (
            _has(q, r"\bremaining\s+budget\b")
            or _has(q, r"\b(percent|percentage|%)\b")
        )
    )


def _asks_material_delivery_balance(q: str) -> bool:
    """Detect PO-item delivery shortfall questions."""

    return bool(
        _has(q, r"\bmaterials?\b")
        and _has(q, r"\b(deliver(?:y|ies|ed)|ordered\s+quantity|remaining\s+quantity)\b")
        and _has(
            q,
            r"\b(not\s+(?:been\s+)?fully\s+delivered|not\s+fully\s+delivered|"
            r"partially\s+delivered|remaining\s+quantity|outstanding\s+(?:delivery|quantity|materials?))\b",
        )
    )


def _asks_each_project_expenses(q: str) -> bool:
    return bool(
        _has(q, r"\b(each|every|per)\s+projects?\b")
        and _has(q, r"\b(total\s+)?(expense|expenses|spending|spent)\b")
    )



_CLAUSE_OUTPUT_PATTERNS: tuple[
    tuple[str, str, tuple[str, ...]],
    ...,
] = (
    (
        "project_name",
        r"\bprojects?(?:\s+names?)?\b",
        ("projects",),
    ),
    (
        "po_number",
        r"\bpo(?:\s+numbers?)?\b|\bpurchase\s+order\s+numbers?\b",
        ("purchase_orders",),
    ),
    (
        "vendor_name",
        r"\bvendors?(?:\s+names?)?\b|\bsuppliers?(?:\s+names?)?\b",
        ("vendors",),
    ),
    (
        "material_name",
        r"\bmaterials?(?:\s+names?)?\b",
        ("materials",),
    ),
    (
        "ordered_quantity",
        r"\bordered\s+quantity\b",
        ("purchase_order_items",),
    ),
    (
        "delivered_quantity",
        r"\bdelivered\s+quantity\b|\btotal\s+delivered\b",
        ("material_deliveries",),
    ),
    (
        "remaining_quantity",
        r"\bremaining\s+quantity\b|\boutstanding\s+quantity\b",
        (
            "purchase_order_items",
            "material_deliveries",
        ),
    ),
    (
        "approved_budget",
        r"\bapproved\s+budgets?\b",
        ("projects",),
    ),
    (
        "project_status",
        r"\bproject\s+status\b",
        ("projects",),
    ),
    (
        "performance_rating",
        r"\bperformance\s+ratings?\b",
        ("vendors",),
    ),
    (
        "expense_category",
        r"\bexpense\s+categor(?:y|ies)\b",
        ("project_expenses",),
    ),
)


def _split_question_into_instruction_units(
    question: str,
) -> list[str]:
    """
    Split the question into sentence/directive units without separating simple
    noun lists such as "project, PO and vendor".

    First split on real sentence punctuation. If the question is one sentence,
    also split only on conjunctions that clearly start another instruction,
    such as "and show", "then order", or "and return".
    """

    text = " ".join(
        str(question or "").strip().split()
    )
    if not text:
        return []

    units = [
        item.strip(" \t\r\n.;!?")
        for item in re.split(
            r"(?<=[.!?;])\s+",
            text,
        )
        if item.strip(" \t\r\n.;!?")
    ]

    if len(units) == 1:
        directive_parts = re.split(
            (
                r"\s+(?:and|then)\s+"
                r"(?=(?:show|list|display|return|include|give|"
                r"order|sort|rank|calculate|find|filter)\b)"
            ),
            units[0],
            flags=re.IGNORECASE,
        )
        directive_parts = [
            item.strip()
            for item in directive_parts
            if item.strip()
        ]
        if len(directive_parts) > 1:
            units = directive_parts

    return units


def _extract_clause_outputs(
    clause_text: str,
) -> tuple[
    tuple[str, ...],
    tuple[str, ...],
]:
    """Return deterministic output names and their real owner tables."""

    outputs: list[str] = []
    tables: list[str] = []

    for (
        output_name,
        pattern,
        owner_tables,
    ) in _CLAUSE_OUTPUT_PATTERNS:
        if not _has(
            clause_text,
            pattern,
        ):
            continue

        if output_name not in outputs:
            outputs.append(
                output_name
            )

        for table_name in owner_tables:
            if table_name not in tables:
                tables.append(
                    table_name
                )

    return (
        tuple(outputs),
        tuple(tables),
    )


def _clause_roles(
    clause_text: str,
    outputs: tuple[str, ...],
) -> tuple[str, ...]:
    """Classify one clause by the SQL responsibility it contributes."""

    roles: list[str] = []

    if (
        outputs
        and _has(
            clause_text,
            r"\b(show|list|display|return|include|give|which|what|find)\b",
        )
    ):
        roles.append("output/selection")

    if _has(
        clause_text,
        (
            r"\b(where|with|whose|having|active|delayed|late|"
            r"not\s+(?:been\s+)?fully\s+delivered|partially\s+delivered|"
            r"more\s+than|less\s+than|greater\s+than|below|above|under|over)\b"
        ),
    ):
        roles.append("condition/filter")

    delivery_balance_logic = bool(
        _has(
            clause_text,
            r"\b(not\s+(?:been\s+)?fully\s+delivered|partially\s+delivered|outstanding\s+(?:delivery|quantity|materials?))\b",
        )
        or "delivered_quantity" in outputs
        or "remaining_quantity" in outputs
    )

    if (
        delivery_balance_logic
        or _has(
            clause_text,
            r"\b(total|sum|count|average|avg|most|fewest|remaining\s+quantity)\b",
        )
    ):
        roles.append("aggregation")

    if _has(
        clause_text,
        r"\b(remaining\s+quantity|difference|percentage|percent|ratio)\b",
    ):
        roles.append("derived-value")

    if _has(
        clause_text,
        r"\b(order(?:ed)?(?:\s+\w+){0,2}\s+by|sort(?:ed)?|rank(?:ed)?|highest|largest|greatest|lowest|least|smallest|most|fewest)\b",
    ):
        roles.append("ordering/ranking")

    return tuple(roles)


def _clause_sql_operations(
    clause_text: str,
    outputs: tuple[str, ...],
    tables: tuple[str, ...],
) -> tuple[str, ...]:
    """
    Translate one natural-language clause into SQL responsibilities.

    These are planning responsibilities, not generated SQL text.
    """

    operations: list[str] = []

    if outputs:
        operations.append(
            "SELECT " + ", ".join(outputs)
        )

    delivery_aggregate_required = bool(
        _has(
            clause_text,
            r"\b(not\s+(?:been\s+)?fully\s+delivered|partially\s+delivered|outstanding\s+(?:delivery|quantity|materials?))\b",
        )
        or "delivered_quantity" in outputs
        or "remaining_quantity" in outputs
    )

    incomplete_delivery_filter = bool(
        _has(
            clause_text,
            r"\b(not\s+(?:been\s+)?fully\s+delivered|partially\s+delivered|outstanding\s+(?:delivery|quantity|materials?))\b",
        )
    )

    if delivery_aggregate_required:
        for item in (
            "SUM(material_deliveries.delivered_quantity) per po_item_id",
            "GROUP BY material_deliveries.po_item_id",
            "LEFT JOIN aggregated delivery totals so zero-delivery PO items survive",
        ):
            if item not in operations:
                operations.append(item)

        if incomplete_delivery_filter:
            operations.append(
                "FILTER COALESCE(delivered_quantity, 0) < purchase_order_items.ordered_quantity"
            )

    elif _has(
        clause_text,
        r"\b(total|sum)\b",
    ):
        operations.append("SUM required measure")

    if _has(
        clause_text,
        r"\bhow\s+many\b|\bcount\b|\bmost\b|\bfewest\b",
    ):
        operations.append("COUNT relevant rows per requested entity")

    if _has(
        clause_text,
        r"\baverage\b|\bavg\b",
    ):
        operations.append("AVG required measure")

    if _has(
        clause_text,
        r"\bremaining\s+quantity\b",
    ):
        operations.append(
            "CALCULATE remaining_quantity = purchase_order_items.ordered_quantity - COALESCE(delivered_quantity, 0)"
        )

    if _has(
        clause_text,
        r"\b(order(?:ed)?(?:\s+\w+){0,2}\s+by|sort(?:ed)?)\b",
    ):
        direction = (
            "ASC"
            if _has(
                clause_text,
                r"\b(ascending|lowest\s+to\s+highest|a\s*-\s*z)\b",
            )
            else "DESC"
            if _has(
                clause_text,
                r"\b(descending|highest\s+to\s+lowest)\b",
            )
            else "as requested"
        )
        operations.append(
            f"ORDER BY requested field {direction}"
        )

    if _has(
        clause_text,
        r"\b(highest|largest|greatest|most)\b",
    ):
        operations.append(
            "ORDER BY ranking metric DESC"
        )
        operations.append(
            "LIMIT 1 when the question asks for one winner"
        )

    if _has(
        clause_text,
        r"\b(lowest|least|smallest|fewest)\b",
    ):
        operations.append(
            "ORDER BY ranking metric ASC"
        )
        operations.append(
            "LIMIT 1 when the question asks for one winner"
        )

    if (
        len(set(tables)) > 1
        and "LEFT JOIN aggregated delivery totals so zero-delivery PO items survive"
        not in operations
    ):
        operations.append(
            "JOIN required tables only through schema-declared relationships"
        )

    return tuple(
        dict.fromkeys(
            operations
        )
    )


def decompose_question(
    question: str,
) -> list[QueryClause]:
    """
    Decompose the original request BEFORE SQL generation.

    The final SQL must satisfy the union of every clause.  This prevents a
    second sentence that lists output columns from replacing the condition or
    aggregation logic stated in the first sentence.
    """

    units = _split_question_into_instruction_units(
        question
    )

    clauses: list[QueryClause] = []

    for index, unit in enumerate(
        units,
        start=1,
    ):
        normalized = _normalize_question_text(
            unit
        )

        (
            outputs,
            tables,
        ) = _extract_clause_outputs(
            normalized
        )

        roles = _clause_roles(
            normalized,
            outputs,
        )

        operations = _clause_sql_operations(
            normalized,
            outputs,
            tables,
        )

        dependency_tables = list(
            tables
        )

        delivery_dependency = bool(
            _has(
                normalized,
                r"\b(not\s+(?:been\s+)?fully\s+delivered|partially\s+delivered|outstanding\s+(?:delivery|quantity|materials?))\b",
            )
            or "delivered_quantity" in outputs
            or "remaining_quantity" in outputs
        )

        if delivery_dependency:
            for dependency in (
                "purchase_order_items",
                "material_deliveries",
            ):
                if dependency not in dependency_tables:
                    dependency_tables.append(
                        dependency
                    )

        tables = tuple(
            dependency_tables
        )

        clauses.append(
            QueryClause(
                index=index,
                text=unit,
                roles=roles,
                requested_outputs=outputs,
                required_tables=tables,
                sql_operations=operations,
            )
        )

    return clauses


def build_question_decomposition_prompt(
    question: str,
) -> str:
    """
    Compact prompt representation of the clause decomposition.

    This is intentionally placed before A2/A4/A5 planning so the model first
    understands WHAT each instruction contributes, then resolves tables,
    joins, aggregates and filters.
    """

    clauses = decompose_question(
        question
    )

    if not clauses:
        return (
            "No decomposable instruction was found. "
            "Treat the original question as one clause."
        )

    lines = [
        "Execute ALL clauses together in ONE final SQL answer.",
        "A later output-list clause must not erase an earlier condition, "
        "aggregation, ranking or filter clause.",
    ]

    for clause in clauses:
        lines.append(
            clause.to_prompt()
        )

    return "\n".join(
        lines
    )


def build_query_plan(question: str) -> QueryPlan:
    """Return the strongest high-confidence plan for the current EPC question."""

    q = _normalize_question_text(question)
    intent = build_question_intent(question)

    # ------------------------------------------------------------------
    # Compound: highest percentage of budget + top-N expense categories.
    # ------------------------------------------------------------------
    if _asks_highest_budget_percentage_with_categories(q):
        top_n_match = re.search(r"\b(\d+)\s+(?:largest|highest|top)\s+expense\s+categor", q)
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
                    outputs=("project_id", "project_name", "approved_budget", "total_expenses", "percentage_spent"),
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
                    operations=("GROUP BY expense_category", "SUM(amount) AS category_expense"),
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
                    tables=("purchase_orders", "projects", "purchase_order_items", "materials"),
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
                    outputs=("project_name", "total_po_amount", "total_expenses", "difference"),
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
                            operations=("rank delivery events by actual_delivery_date and delivery_id DESC",),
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
                    operations=("HAVING SUM(amount) compared with approved_budget * requested ratio",),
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
        lines.append(
            "RESULT GRAIN: " + plan.result_grain
        )

    if plan.column_bindings:
        lines.append("COLUMN OWNERSHIP / DERIVATIONS:")
        for binding in plan.column_bindings:
            lines.append(
                "- " + binding.to_prompt()
            )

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
            "SELECT\n"
            + ",\n".join(cte_select)
            + "\nFROM projects p\n"
            "LEFT JOIN expense_totals et ON p.project_id = et.project_id"
            + order_clause
            + limit_clause
            + ";"
        )

        candidate_2 = (
            "SELECT\n"
            + ",\n".join(grouped_select)
            + "\nFROM projects p\n"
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
        threshold = float(percentage_match.group(1)) / 100.0 if percentage_match else 0.8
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
    if _has(q, r"\b(show|list|display|give)\b.*\bprojects?\b") and not _has(q, r"\b(expense|purchase\s+order|milestone|activity|vendor|material)\b"):
        return _sql_candidates_all_projects(q)

    return []
