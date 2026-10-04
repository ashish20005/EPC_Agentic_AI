"""Pure SQL text parsing helpers for the semantic validator.

Clause extraction (SELECT/WHERE/ORDER BY/GROUP BY), select-list splitting,
CTE names, referenced tables, table aliases and normalisation helpers. No schema
access. Used by every rule module, quality.py and validator.py.
"""

from __future__ import annotations

import re


def normalize_sql_fragment(
    value: str | None,
) -> str:
    """
    Normalize text for comparison.
    """

    if not value:
        return ""

    normalized = value.lower()

    normalized = normalized.replace(
        "`",
        "",
    )

    normalized = normalized.replace(
        '"',
        "'",
    )

    normalized = re.sub(
        r"\s+",
        " ",
        normalized,
    )

    return normalized.strip()


def strip_table_qualifier(
    expression: str,
) -> str:
    """
    Remove a simple table qualifier from a column.
    """

    value = normalize_sql_fragment(expression)

    value = re.sub(
        r"^[a-z_][a-z0-9_]*\.",
        "",
        value,
    )

    return value


def extract_select_clause(
    sql: str,
) -> str:
    """
    Return the SELECT list of the outer/top-level query.

    The previous implementation returned the first SELECT in the SQL text.
    That breaks valid WITH/CTE queries because the first SELECT belongs to a
    CTE, not the final answer projection.  This scanner tracks parentheses and
    uses only SELECT/FROM tokens at depth zero.
    """

    text = sql.strip()
    lower = text.lower()
    depth = 0
    in_single = False
    in_double = False
    select_start: int | None = None
    index = 0

    while index < len(text):
        char = text[index]

        if char == "'" and not in_double:
            if in_single and index + 1 < len(text) and text[index + 1] == "'":
                index += 2
                continue
            in_single = not in_single
            index += 1
            continue

        if char == '"' and not in_single:
            in_double = not in_double
            index += 1
            continue

        if in_single or in_double:
            index += 1
            continue

        if char == "(":
            depth += 1
            index += 1
            continue

        if char == ")":
            depth = max(depth - 1, 0)
            index += 1
            continue

        if depth == 0:
            if lower.startswith("select", index):
                before_ok = index == 0 or not (
                    lower[index - 1].isalnum() or lower[index - 1] == "_"
                )
                after_pos = index + 6
                after_ok = after_pos >= len(lower) or not (
                    lower[after_pos].isalnum() or lower[after_pos] == "_"
                )
                if before_ok and after_ok:
                    select_start = after_pos
                    index = after_pos
                    continue

            if select_start is not None and lower.startswith("from", index):
                before_ok = index == 0 or not (
                    lower[index - 1].isalnum() or lower[index - 1] == "_"
                )
                after_pos = index + 4
                after_ok = after_pos >= len(lower) or not (
                    lower[after_pos].isalnum() or lower[after_pos] == "_"
                )
                if before_ok and after_ok:
                    return text[select_start:index].strip()

        index += 1

    return ""


def extract_where_clause(
    sql: str,
) -> str:
    """
    Return the WHERE clause without GROUP BY,
    ORDER BY or LIMIT.
    """

    match = re.search(
        (
            r"\bwhere\b(.*?)"
            r"(?=\bgroup\s+by\b|"
            r"\border\s+by\b|"
            r"\blimit\b|$)"
        ),
        sql,
        flags=(re.IGNORECASE | re.DOTALL),
    )

    if not match:
        return ""

    return match.group(1).strip()


def extract_order_by_clause(
    sql: str,
) -> str:
    """
    Return the ORDER BY clause without LIMIT.
    """

    match = re.search(
        r"\border\s+by\b(.*?)(?=\blimit\b|$)",
        sql,
        flags=(re.IGNORECASE | re.DOTALL),
    )

    if not match:
        return ""

    return match.group(1).strip()


def split_select_expressions(
    select_clause: str,
) -> list[str]:
    """
    Split SELECT expressions by top-level commas.
    """

    expressions: list[str] = []
    current: list[str] = []
    parenthesis_depth = 0

    for character in select_clause:
        if character == "(":
            parenthesis_depth += 1

        elif character == ")":
            parenthesis_depth = max(
                parenthesis_depth - 1,
                0,
            )

        if character == "," and parenthesis_depth == 0:
            expression = "".join(current).strip()

            if expression:
                expressions.append(expression)

            current = []
            continue

        current.append(character)

    final_expression = "".join(current).strip()

    if final_expression:
        expressions.append(final_expression)

    return expressions


def normalize_select_expression(
    expression: str,
) -> str:
    """
    Normalize a SELECT expression for duplicate
    detection.
    """

    normalized = normalize_sql_fragment(expression)

    normalized = re.sub(
        r"\s+as\s+[a-zA-Z_][a-zA-Z0-9_]*$",
        "",
        normalized,
    )

    return normalized.strip()


def extract_simple_selected_columns(
    sql: str,
) -> list[str]:
    """
    Extract simple selected column names.

    Expressions such as COUNT(...), CASE expressions and
    arithmetic expressions are ignored because the current
    quality penalty is intended for obvious extra raw
    columns.
    """

    select_clause = extract_select_clause(sql)

    if not select_clause:
        return []

    columns: list[str] = []

    for expression_index, expression in enumerate(
        split_select_expressions(select_clause)
    ):
        normalized = normalize_select_expression(expression)

        # SELECT DISTINCT / SELECT ALL are query-level modifiers, not part of
        # the first projected column name.  Without stripping the modifier, a
        # valid first field such as ``purchase_orders.order_date`` is parsed as
        # ``distinct purchase_orders.order_date`` and disappears from the
        # inferred result schema.
        if expression_index == 0:
            normalized = re.sub(
                r"^(?:distinct|all)\s+",
                "",
                normalized,
                count=1,
                flags=re.IGNORECASE,
            ).strip()

        # Literal placeholders are useful in scope-separated UNION results
        # (for example NULL AS project_material_name in an activity branch).
        # They are not raw schema columns and must not be penalized as such.
        if (
            normalized in {"null", "true", "false"}
            or re.fullmatch(r"-?\d+(?:\.\d+)?", normalized)
            or re.fullmatch(r"'(?:''|[^'])*'", normalized)
            or re.fullmatch(r'"(?:""|[^"])*"', normalized)
        ):
            continue

        if normalized == "*":
            columns.append("*")
            continue

        if "(" in normalized:
            continue

        if re.search(
            r"[+\-*/]",
            normalized,
        ):
            continue

        normalized = re.sub(
            r"\s+[a-z_][a-z0-9_]*$",
            "",
            normalized,
        )

        normalized = strip_table_qualifier(normalized)

        if re.fullmatch(
            r"[a-z_][a-z0-9_]*",
            normalized,
        ):
            columns.append(normalized)

    return columns


def extract_derived_selected_output_aliases(
    sql: str,
) -> list[str]:
    """
    Return aliases for calculated expressions exposed by the FINAL SELECT.

    This is intentionally limited to the outer answer projection. Helper
    aggregates inside a CTE/derived subquery are allowed because they are
    implementation details unless the outer SELECT exposes them.

    Examples detected:
        SUM(poi.ordered_quantity) AS total_ordered_quantity
        ROUND(...) AS percentage_spent
        approved_budget - total_expenses AS remaining_budget

    Simple raw-column renames are excluded; the existing
    extract_simple_selected_columns() quality rule handles raw outputs.
    """
    select_clause = extract_select_clause(sql)
    aliases: list[str] = []

    for expression in split_select_expressions(select_clause):
        normalized_expression = normalize_sql_fragment(expression)

        alias_match = re.search(
            r"\bas\s+([a-z_][a-z0-9_]*)\s*$",
            normalized_expression,
        )

        if alias_match is None:
            # SQLite also allows expression alias without AS. Restrict this
            # form to obviously calculated expressions so "table.column name"
            # style raw-column aliases are not misclassified here.
            if (
                "(" in normalized_expression
                or re.search(r"[+\-*/]", normalized_expression)
                or re.search(r"\bcase\b", normalized_expression)
            ):
                alias_match = re.search(
                    r"\s+([a-z_][a-z0-9_]*)\s*$",
                    normalized_expression,
                )

        if alias_match is None:
            continue

        alias = alias_match.group(1).lower()

        expression_body = re.sub(
            r"\s+as\s+[a-z_][a-z0-9_]*\s*$",
            "",
            normalized_expression,
        ).strip()

        if expression_body == normalized_expression:
            expression_body = re.sub(
                r"\s+[a-z_][a-z0-9_]*\s*$",
                "",
                normalized_expression,
            ).strip()

        # A plain qualified/unqualified column is a raw projection, not a
        # calculated/derived output. Leave it to the existing raw-column rule.
        if re.fullmatch(
            r"(?:[a-z_][a-z0-9_]*\.)?[a-z_][a-z0-9_]*",
            expression_body,
        ):
            continue

        if alias not in aliases:
            aliases.append(alias)

    return aliases


def extract_cte_names(
    sql: str,
) -> set[str]:
    """Return names declared by WITH ... AS (...) clauses."""

    normalized_sql = normalize_sql_fragment(sql)
    names = re.findall(
        r"(?:\bwith\b|,)\s*([a-z_][a-z0-9_]*)\s+as\s*\(",
        normalized_sql,
        flags=re.IGNORECASE,
    )
    return {name.lower() for name in names}


def extract_referenced_tables(
    sql: str,
) -> set[str]:
    """
    Return base table names referenced by FROM or JOIN.

    CTE aliases are intentionally removed.  Treating a CTE name as a base
    table caused valid complex SQL to fail the allowed-table contract.
    """

    normalized_sql = normalize_sql_fragment(sql)
    matches = re.findall(
        r"\b(?:from|join)\s+([a-z_][a-z0-9_]*)",
        normalized_sql,
        flags=re.IGNORECASE,
    )
    cte_names = extract_cte_names(sql)
    return {table.lower() for table in matches if table.lower() not in cte_names}


def extract_table_aliases(
    sql: str,
) -> dict[str, str]:
    """
    Return SQL qualifier -> base-table mappings.

    Important parser detail:
    the table matcher deliberately stops immediately after the table name.
    The old regex allowed the next SQL keyword (especially JOIN) to be
    consumed as a rejected "alias".  That caused the following table to be
    skipped completely:

        FROM projects
        JOIN project_expenses ...

    As a result, perfectly valid unaliased foreign-key joins could be
    reported as having "no validated foreign-key relationship".
    """

    normalized_sql = normalize_sql_fragment(sql)

    aliases: dict[str, str] = {}

    # Match ONLY FROM/JOIN + table here. Alias parsing happens separately
    # from the text immediately following the table, so a reserved keyword
    # is never consumed by this regex.
    table_pattern = re.compile(
        r"\b(?:from|join)\s+([a-z_][a-z0-9_]*)",
        flags=re.IGNORECASE,
    )

    reserved_words = {
        "on",
        "where",
        "join",
        "inner",
        "left",
        "right",
        "full",
        "cross",
        "group",
        "order",
        "limit",
        "having",
        "union",
        "select",
    }

    for match in table_pattern.finditer(normalized_sql):
        table_name = match.group(1).lower()
        aliases[table_name] = table_name

        tail = normalized_sql[match.end() :]

        alias_match = re.match(
            r"\s+(?:as\s+)?([a-z_][a-z0-9_]*)\b",
            tail,
            flags=re.IGNORECASE,
        )

        if alias_match is None:
            continue

        alias = alias_match.group(1).lower()

        if alias not in reserved_words:
            aliases[alias] = table_name

    return aliases


def extract_group_by_clause(
    sql: str,
) -> str:
    """
    Return GROUP BY text without HAVING / ORDER BY / LIMIT.
    """

    match = re.search(
        (
            r"\bgroup\s+by\b(.*?)"
            r"(?=\bhaving\b|\border\s+by\b|\blimit\b|$)"
        ),
        sql,
        flags=(re.IGNORECASE | re.DOTALL),
    )

    if not match:
        return ""

    return match.group(1).strip()


def _top_level_sql_skeleton(
    sql: str,
) -> str:
    """
    Return only SQL text that exists at parenthesis depth zero.

    Characters inside CTE bodies, derived tables, scalar subqueries and
    function calls are replaced by spaces.  This lets semantic checks reason
    about the OUTER query shape without confusing an inner FROM/JOIN with the
    final project-selection query.
    """

    output: list[str] = []
    depth = 0
    quote: str | None = None
    index = 0

    while index < len(sql):
        character = sql[index]

        if quote is not None:
            if character == quote:
                # Preserve SQL's doubled-quote escaping.
                if index + 1 < len(sql) and sql[index + 1] == quote:
                    output.extend((" ", " "))
                    index += 2
                    continue

                quote = None

            output.append(" ")
            index += 1
            continue

        if character in {"'", '"'}:
            quote = character
            output.append(" ")
            index += 1
            continue

        if character == "(":
            depth += 1
            output.append(" ")
            index += 1
            continue

        if character == ")":
            depth = max(depth - 1, 0)
            output.append(" ")
            index += 1
            continue

        if depth == 0:
            output.append(character)
        else:
            output.append(" ")

        index += 1

    return "".join(output)
