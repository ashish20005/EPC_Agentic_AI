"""Intent-contract rules for expense aggregation and aggregate rankings.

Used by rules/intent_contract.py.
"""

from __future__ import annotations

import re

from app.alpha_sql.question_intent import QuestionIntent
from app.alpha_sql.validation.sql_relations import extract_derived_relation_sources
from app.alpha_sql.validation.sql_structure import (
    _top_level_sql_skeleton,
    extract_group_by_clause,
    extract_order_by_clause,
    extract_referenced_tables,
    extract_select_clause,
    extract_table_aliases,
    normalize_sql_fragment,
    split_select_expressions,
)


def _validate_contract_expense_aggregation(
    sql: str, intent: QuestionIntent
) -> list[str]:
    errors: list[str] = []
    normalized_sql = normalize_sql_fragment(sql)

    has_sum_amount = bool(
        re.search(
            r"\bsum\s*\(\s*(?:[a-z_][a-z0-9_]*\.)?amount\s*\)",
            normalized_sql,
        )
    )

    if intent.require_sum_expenses and not has_sum_amount:
        errors.append(
            "The question requires TOTAL project expenses, so SQL must use SUM(project_expenses.amount)."
        )

    if intent.require_group_by_project:
        group_clause = normalize_sql_fragment(extract_group_by_clause(sql))
        if not group_clause:
            errors.append(
                "The question requires project-level aggregation, but SQL has no GROUP BY."
            )
        elif not re.search(
            r"\b(?:[a-z_][a-z0-9_]*\.)?(project_id|project_name)\b",
            group_clause,
        ):
            errors.append("GROUP BY must group expense totals by project.")

    if intent.require_left_join_project_expenses:
        direct_left_join = bool(
            re.search(
                r"\bleft\s+(?:outer\s+)?join\s+project_expenses\b",
                normalized_sql,
            )
        )
        preaggregated_left_join = bool(
            re.search(
                r"\bfrom\s+project_expenses\b[\s\S]*\bgroup\s+by\s+(?:[a-z_][a-z0-9_]*\.)?project_id\b",
                normalized_sql,
            )
            and re.search(
                r"\bleft\s+(?:outer\s+)?join\s+[a-z_][a-z0-9_]*\b[\s\S]*\bproject_id\b",
                normalized_sql,
            )
        )

        # Inline derived relation form:
        #   FROM projects p
        #   LEFT JOIN (
        #       SELECT project_id, SUM(amount) AS total_expenses
        #       FROM project_expenses
        #       GROUP BY project_id
        #   ) e ON ...
        # The older regex only recognized LEFT JOIN <cte_name>, so it falsely
        # rejected this equally valid LEFT JOIN (<subquery>) form.
        derived_sources = extract_derived_relation_sources(sql)
        inline_preaggregated_left_join = any(
            "project_expenses" in sources
            and re.search(
                rf"\bleft\s+(?:outer\s+)?join\s*\([\s\S]*?\)\s+(?:as\s+)?{re.escape(alias)}\b",
                normalized_sql,
            )
            for alias, sources in derived_sources.items()
        )

        if not (
            direct_left_join
            or preaggregated_left_join
            or inline_preaggregated_left_join
        ):
            errors.append(
                "The question asks for each/every project, so preserve projects with no expense rows using a LEFT JOIN to project_expenses or an equivalent preaggregated expense-total relation."
            )

    if intent.require_zero_for_missing_expenses:
        direct_zero = bool(
            re.search(
                r"\bcoalesce\s*\(\s*sum\s*\(\s*(?:[a-z_][a-z0-9_]*\.)?amount\s*\)\s*,\s*0(?:\.0+)?\s*\)",
                normalized_sql,
            )
        )
        preaggregated_zero = bool(
            re.search(
                r"\bcoalesce\s*\(\s*(?:[a-z_][a-z0-9_]*\.)?total_expenses\s*,\s*0(?:\.0+)?\s*\)",
                normalized_sql,
            )
            and has_sum_amount
        )
        if not (direct_zero or preaggregated_zero):
            errors.append(
                "Projects with no expense rows must show total expense 0; use COALESCE on the aggregated project expense total."
            )

    return errors


def _aggregate_rank_entity_group_columns(
    entity: str | None,
) -> tuple[str, ...]:
    if entity == "vendor":
        return ("vendor_id", "vendor_name")
    if entity == "material":
        return ("material_id", "material_name")
    if entity == "project":
        return ("project_id", "project_name")
    return ()


def _aggregate_rank_entity_table_and_id(
    entity: str | None,
) -> tuple[str, str] | None:
    """Return the base entity table and correlation key for aggregate ranking."""
    if entity == "vendor":
        return "vendors", "vendor_id"
    if entity == "material":
        return "materials", "material_id"
    if entity == "project":
        return "projects", "project_id"
    return None


def _aggregate_rank_uses_correlated_subquery(
    sql: str,
    intent: QuestionIntent,
) -> bool:
    """
    Return True when the requested entity-level aggregate is implemented as a
    correlated scalar subquery instead of GROUP BY.

    Example accepted shape:

        SELECT v.vendor_name
        FROM vendors v
        ORDER BY (
            SELECT SUM(po.total_amount)
            FROM purchase_orders po
            WHERE po.vendor_id = v.vendor_id
        ) DESC
        LIMIT 1

    GROUP BY is unnecessary in this shape because the outer row already defines
    one vendor and the nested aggregate is correlated to that vendor.
    """
    entity_info = _aggregate_rank_entity_table_and_id(intent.aggregate_rank_entity)
    source_table = (intent.aggregate_rank_source_table or "").lower()

    if entity_info is None or not source_table:
        return False

    entity_table, entity_id = entity_info
    normalized = normalize_sql_fragment(sql)

    # A correlated scalar aggregate requires at least an outer SELECT and one
    # nested SELECT.
    if normalized.count("select") < 2:
        return False

    aggregate_pattern = _aggregate_expression_pattern(intent)
    if aggregate_pattern is None or re.search(aggregate_pattern, normalized) is None:
        return False

    # The source relation must be nested rather than raw-joined into the outer
    # entity query. This prevents a GROUP-BY-free raw join from being accepted.
    outer_sql = normalize_sql_fragment(_top_level_sql_skeleton(sql))
    if source_table in extract_referenced_tables(outer_sql):
        return False

    outer_aliases = extract_table_aliases(outer_sql)
    all_aliases = extract_table_aliases(sql)

    target_qualifiers = {
        qualifier
        for qualifier, table_name in outer_aliases.items()
        if table_name == entity_table
    }
    source_qualifiers = {
        qualifier
        for qualifier, table_name in all_aliases.items()
        if table_name == source_table
    }

    if not target_qualifiers or not source_qualifiers:
        return False

    for target_qualifier in target_qualifiers:
        target_ref = (
            rf"{re.escape(target_qualifier)}\."
            rf"{re.escape(entity_id)}"
        )

        for source_qualifier in source_qualifiers:
            source_ref = (
                rf"{re.escape(source_qualifier)}\."
                rf"{re.escape(entity_id)}"
            )

            # Qualified correlation:
            #   po.vendor_id = v.vendor_id
            # or the equivalent reversed equality.
            qualified = bool(
                re.search(
                    rf"\b{source_ref}\s*=\s*{target_ref}\b",
                    normalized,
                )
                or re.search(
                    rf"\b{target_ref}\s*=\s*{source_ref}\b",
                    normalized,
                )
            )
            if qualified:
                return True

            # Also accept an unqualified source key inside the nested source
            # query, e.g. WHERE vendor_id = v.vendor_id.
            unqualified_source = rf"(?<!\.)\b{re.escape(entity_id)}\b"
            if re.search(
                rf"{unqualified_source}\s*=\s*{target_ref}\b",
                normalized,
            ) or re.search(
                rf"\b{target_ref}\s*=\s*{unqualified_source}",
                normalized,
            ):
                return True

    return False


def _aggregate_expression_pattern(
    intent: QuestionIntent,
) -> str | None:
    function_name = (intent.aggregate_rank_function or "").lower()
    column = (intent.aggregate_rank_column or "").lower()

    if function_name == "sum" and column:
        return (
            rf"\bsum\s*\(\s*"
            rf"(?:[a-z_][a-z0-9_]*\.)?"
            rf"{re.escape(column)}\s*\)"
        )

    if function_name == "count":
        # COUNT(*) and COUNT([DISTINCT] qualified/unqualified-column) are all
        # valid row-count spellings at the entity grain. allowed_tables keeps
        # unrelated one-to-many relations out of the query.
        return (
            r"\bcount\s*\(\s*(?:distinct\s+)?"
            r"(?:\*|(?:[a-z_][a-z0-9_]*\.)?[a-z_][a-z0-9_]*)\s*\)"
        )

    return None


def _aggregate_aliases_for_pattern(
    sql: str,
    aggregate_pattern: str,
) -> set[str]:
    """
    Return aliases assigned to the requested aggregate expression.

    Aggregate-ranking SQL can be written in two equivalent shapes:

    1. Aggregate directly in the outer SELECT and ORDER BY that alias.
    2. Aggregate inside a CTE/derived subquery, then ORDER BY the exposed
       aggregate alias from the outer query.

    The old implementation inspected only the outer SELECT list, so a valid
    shape such as:

        JOIN (
            SELECT material_id,
                   SUM(ordered_quantity) AS total_quantity
            FROM purchase_order_items
            GROUP BY material_id
        ) poi
        ORDER BY poi.total_quantity DESC

    was incorrectly rejected even though total_quantity is exactly the
    requested entity-level aggregate.
    """
    aliases: set[str] = set()

    # Keep the existing outer/top-level SELECT handling.
    select_clause = extract_select_clause(sql)

    for expression in split_select_expressions(select_clause):
        normalized_expression = normalize_sql_fragment(expression)
        if not re.search(aggregate_pattern, normalized_expression):
            continue

        alias_match = re.search(
            r"\bas\s+([a-z_][a-z0-9_]*)\s*$",
            normalized_expression,
        )
        if alias_match is None:
            # Also accept the SQLite form: SUM(x) total_value
            alias_match = re.search(
                r"\)\s+([a-z_][a-z0-9_]*)\s*$",
                normalized_expression,
            )

        if alias_match is not None:
            aliases.add(alias_match.group(1).lower())

    # Also collect aliases assigned to the requested aggregate anywhere in
    # the SQL text. This intentionally supports CTE/derived-table aggregate
    # aliases while still requiring the exact requested aggregate_pattern.
    normalized_sql = normalize_sql_fragment(sql)
    nested_alias_pattern = re.compile(
        rf"(?:{aggregate_pattern})\s+(?:as\s+)?"
        r"([a-z_][a-z0-9_]*)\b",
        flags=re.IGNORECASE,
    )

    for match in nested_alias_pattern.finditer(normalized_sql):
        aliases.add(match.group(1).lower())

    return aliases


def _validate_generic_aggregate_ranking(
    sql: str,
    intent: QuestionIntent,
) -> list[str]:
    """
    Validate the reusable entity-by-aggregate ranking contract.

    The invariant is semantic rather than query-template specific:
      aggregate the requested metric at the requested entity grain,
      apply grounded filters, rank by that aggregate, and return one top row.
    """

    if not intent.require_aggregate_ranking:
        return []

    normalized = normalize_sql_fragment(sql)
    errors: list[str] = []
    aggregate_pattern = _aggregate_expression_pattern(intent)

    if aggregate_pattern is None:
        return ["The aggregate-ranking intent is incomplete and cannot be validated."]

    aggregate_match = re.search(
        aggregate_pattern,
        normalized,
    )
    if aggregate_match is None:
        function_name = (intent.aggregate_rank_function or "aggregate").upper()
        column = intent.aggregate_rank_column or "the requested metric"
        if column == "*":
            metric_text = (
                f"rows from {intent.aggregate_rank_source_table}"
                if intent.aggregate_rank_source_table
                else "the metric rows"
            )
        else:
            metric_text = column
        errors.append(
            "The ranking must use the requested aggregate metric: "
            f"{function_name}({metric_text})."
        )

    # The aggregate must be computed per target entity rather than once over
    # the whole result set.
    group_clause = normalize_sql_fragment(extract_group_by_clause(sql))
    group_columns = _aggregate_rank_entity_group_columns(intent.aggregate_rank_entity)
    groups_by_target = bool(
        group_clause
        and any(
            re.search(
                rf"\b(?:[a-z_][a-z0-9_]*\.)?{re.escape(column)}\b",
                group_clause,
            )
            for column in group_columns
        )
    )

    # GROUP BY is one valid way to compute an entity-level aggregate, but it is
    # not the only one. A scalar aggregate subquery correlated to the current
    # outer entity row has the same entity grain without requiring GROUP BY.
    correlated_entity_aggregate = _aggregate_rank_uses_correlated_subquery(
        sql,
        intent,
    )

    if not (groups_by_target or correlated_entity_aggregate):
        errors.append(
            "The aggregate ranking must compute the requested metric at the "
            f"{intent.aggregate_rank_entity or 'entity'} grain. Use GROUP BY "
            "the target entity, a preaggregated relation grouped by that entity, "
            "or an equivalent correlated aggregate subquery."
        )

    order_clause = normalize_sql_fragment(extract_order_by_clause(sql))
    aliases = _aggregate_aliases_for_pattern(
        sql,
        aggregate_pattern,
    )
    orders_by_aggregate = bool(
        order_clause
        and (
            re.search(aggregate_pattern, order_clause)
            or any(
                re.search(
                    rf"\b{re.escape(alias)}\b",
                    order_clause,
                )
                for alias in aliases
            )
        )
    )

    if not orders_by_aggregate:
        errors.append(
            "The query must ORDER BY the entity-level aggregate metric itself "
            "(or its SELECT alias), not by an individual row value or identifier."
        )
    else:
        required_direction = (intent.aggregate_rank_direction or "DESC").lower()
        if not re.search(
            rf"\b{re.escape(required_direction)}\b",
            order_clause,
        ):
            errors.append(
                "The aggregate ranking uses the wrong direction; expected "
                f"{required_direction.upper()}."
            )

    # Singular highest/lowest ranking requests intentionally select one row.
    top_level = normalize_sql_fragment(_top_level_sql_skeleton(sql))
    if not re.search(r"\blimit\s+1\b", top_level):
        errors.append(
            "The aggregate-ranking question asks for one top entity, so the "
            "final query must use LIMIT 1."
        )

    # Guard the observed class of COUNT mistakes generically: an identifier's
    # MAX/MIN is not the maximum/minimum COUNT of grouped rows.
    if (intent.aggregate_rank_function or "").lower() == "count" and re.search(
        r"\b(?:max|min)\s*\(\s*(?:[a-z_][a-z0-9_]*\.)?"
        r"(?:[a-z_][a-z0-9_]*_id|id)\s*\)",
        normalized,
    ):
        errors.append(
            "Do not use MAX/MIN(identifier) as a substitute for ranking grouped COUNT(...)."
        )

    return errors
