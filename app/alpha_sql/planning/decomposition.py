"""
Clause decomposition of a question: decompose_question and build_question_decomposition_prompt.

Called by ``query_plan.QueryPlan.to_prompt`` and by A2/A4/A5 prompt building in
``action_executor``.
"""

from __future__ import annotations

import re

from app.alpha_sql.planning.model import QueryClause
from app.alpha_sql.planning.recognizers import _has, _normalize_question_text
from app.domain.vocabulary import (  # (schema knowledge, plan step 3.5)
    CLAUSE_OUTPUT_PATTERNS as _CLAUSE_OUTPUT_PATTERNS,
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

    text = " ".join(str(question or "").strip().split())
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
        directive_parts = [item.strip() for item in directive_parts if item.strip()]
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
            outputs.append(output_name)

        for table_name in owner_tables:
            if table_name not in tables:
                tables.append(table_name)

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

    if outputs and _has(
        clause_text,
        r"\b(show|list|display|return|include|give|which|what|find)\b",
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

    if delivery_balance_logic or _has(
        clause_text,
        r"\b(total|sum|count|average|avg|most|fewest|remaining\s+quantity)\b",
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
        operations.append("SELECT " + ", ".join(outputs))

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
        operations.append(f"ORDER BY requested field {direction}")

    if _has(
        clause_text,
        r"\b(highest|largest|greatest|most)\b",
    ):
        operations.append("ORDER BY ranking metric DESC")
        operations.append("LIMIT 1 when the question asks for one winner")

    if _has(
        clause_text,
        r"\b(lowest|least|smallest|fewest)\b",
    ):
        operations.append("ORDER BY ranking metric ASC")
        operations.append("LIMIT 1 when the question asks for one winner")

    if (
        len(set(tables)) > 1
        and "LEFT JOIN aggregated delivery totals so zero-delivery PO items survive"
        not in operations
    ):
        operations.append(
            "JOIN required tables only through schema-declared relationships"
        )

    return tuple(dict.fromkeys(operations))


def decompose_question(
    question: str,
) -> list[QueryClause]:
    """
    Decompose the original request BEFORE SQL generation.

    The final SQL must satisfy the union of every clause.  This prevents a
    second sentence that lists output columns from replacing the condition or
    aggregation logic stated in the first sentence.
    """

    units = _split_question_into_instruction_units(question)

    clauses: list[QueryClause] = []

    for index, unit in enumerate(
        units,
        start=1,
    ):
        normalized = _normalize_question_text(unit)

        (
            outputs,
            tables,
        ) = _extract_clause_outputs(normalized)

        roles = _clause_roles(
            normalized,
            outputs,
        )

        operations = _clause_sql_operations(
            normalized,
            outputs,
            tables,
        )

        dependency_tables = list(tables)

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
                    dependency_tables.append(dependency)

        tables = tuple(dependency_tables)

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

    clauses = decompose_question(question)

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
        lines.append(clause.to_prompt())

    return "\n".join(lines)
