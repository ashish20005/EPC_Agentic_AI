"""SQL relation parsing for join validation.

Derived-table and CTE relation sources, qualified column equalities and simple
JOIN ... ON clauses. Used by rules/joins.py and rules/contract_aggregation.py.
"""

from __future__ import annotations

import re

from app.alpha_sql.validation.sql_structure import (
    extract_referenced_tables,
    normalize_sql_fragment,
)
from app.database.schema_reader import read_database_schema


def extract_derived_relation_sources(
    sql: str,
) -> dict[str, set[str]]:
    """
    Return derived-table alias -> referenced base tables.

    Example:
        JOIN (
            SELECT project_id, SUM(amount) AS total_expenses
            FROM project_expenses
            GROUP BY project_id
        ) pe ON ...

    returns:
        {"pe": {"project_expenses"}}

    This lets join grounding validate outer joins through a derived relation
    instead of falsely reporting that no foreign-key relationship exists.
    """

    normalized = normalize_sql_fragment(sql)
    lower = normalized.lower()
    results: dict[str, set[str]] = {}

    search_position = 0

    while search_position < len(normalized):
        candidates = []

        for keyword in ("from", "join"):
            match = re.search(
                rf"\b{keyword}\s*\(",
                lower[search_position:],
                flags=re.IGNORECASE,
            )
            if match is not None:
                candidates.append(
                    (
                        search_position + match.start(),
                        search_position + match.end() - 1,
                    )
                )

        if not candidates:
            break

        _, open_paren = min(candidates)
        depth = 0
        quote: str | None = None
        close_paren = -1
        index = open_paren

        while index < len(normalized):
            char = normalized[index]

            if quote is not None:
                if char == quote:
                    if index + 1 < len(normalized) and normalized[index + 1] == quote:
                        index += 2
                        continue
                    quote = None
                index += 1
                continue

            if char in {"'", '"'}:
                quote = char
                index += 1
                continue

            if char == "(":
                depth += 1
            elif char == ")":
                depth -= 1
                if depth == 0:
                    close_paren = index
                    break

            index += 1

        if close_paren < 0:
            break

        after = normalized[close_paren + 1 :]
        alias_match = re.match(
            r"\s*(?:as\s+)?([a-z_][a-z0-9_]*)\b",
            after,
            flags=re.IGNORECASE,
        )

        if alias_match is not None:
            alias = alias_match.group(1).lower()
            subquery = normalized[open_paren + 1 : close_paren]
            results[alias] = extract_referenced_tables(subquery)

        search_position = close_paren + 1

    return results


def extract_cte_relation_sources(
    sql: str,
) -> dict[str, set[str]]:
    """Return CTE name -> live base tables referenced by that CTE.

    The parser is intentionally lightweight but parenthesis/quote aware.  It
    supports the ordinary SQLite shape:

        WITH a AS (...), b AS (...) SELECT ...

    and expands dependencies between CTEs so an outer join through a CTE can be
    validated against the base-table foreign keys instead of being falsely
    rejected as an unrelated relation.
    """

    normalized = normalize_sql_fragment(sql)
    lower = normalized.lower().lstrip()
    offset = len(normalized) - len(normalized.lstrip())

    if not lower.startswith("with "):
        return {}

    position = offset + 4
    recursive_match = re.match(
        r"\s*recursive\b",
        normalized[position:],
        flags=re.IGNORECASE,
    )
    if recursive_match is not None:
        position += recursive_match.end()

    raw_sources: dict[str, set[str]] = {}

    while position < len(normalized):
        name_match = re.match(
            r"\s*([a-z_][a-z0-9_]*)\s*",
            normalized[position:],
            flags=re.IGNORECASE,
        )
        if name_match is None:
            break

        cte_name = name_match.group(1).lower()
        position += name_match.end()

        # Optional explicit CTE column list: cte(col1, col2) AS (...)
        if position < len(normalized) and normalized[position:].lstrip().startswith(
            "("
        ):
            ws = len(normalized[position:]) - len(normalized[position:].lstrip())
            candidate_open = position + ws
            # Only treat this as a column list when AS follows its matching ')'.
            depth = 0
            quote: str | None = None
            close = -1
            index = candidate_open
            while index < len(normalized):
                ch = normalized[index]
                if quote is not None:
                    if ch == quote:
                        if (
                            index + 1 < len(normalized)
                            and normalized[index + 1] == quote
                        ):
                            index += 2
                            continue
                        quote = None
                    index += 1
                    continue
                if ch in {"'", '"'}:
                    quote = ch
                    index += 1
                    continue
                if ch == "(":
                    depth += 1
                elif ch == ")":
                    depth -= 1
                    if depth == 0:
                        close = index
                        break
                index += 1
            if close >= 0 and re.match(
                r"\s*as\s*\(",
                normalized[close + 1 :],
                flags=re.IGNORECASE,
            ):
                position = close + 1

        as_match = re.match(
            r"\s*as\s*\(",
            normalized[position:],
            flags=re.IGNORECASE,
        )
        if as_match is None:
            break

        open_paren = position + as_match.end() - 1
        depth = 0
        quote: str | None = None
        close_paren = -1
        index = open_paren

        while index < len(normalized):
            ch = normalized[index]
            if quote is not None:
                if ch == quote:
                    if index + 1 < len(normalized) and normalized[index + 1] == quote:
                        index += 2
                        continue
                    quote = None
                index += 1
                continue
            if ch in {"'", '"'}:
                quote = ch
                index += 1
                continue
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0:
                    close_paren = index
                    break
            index += 1

        if close_paren < 0:
            break

        body = normalized[open_paren + 1 : close_paren]
        # Keep all FROM/JOIN relation tokens for now; CTE dependencies are
        # expanded below and non-live names are discarded there.
        raw_sources[cte_name] = {
            item.lower()
            for item in re.findall(
                r"\b(?:from|join)\s+([a-z_][a-z0-9_]*)",
                body,
                flags=re.IGNORECASE,
            )
        }

        position = close_paren + 1
        comma_match = re.match(r"\s*,", normalized[position:])
        if comma_match is None:
            break
        position += comma_match.end()

    try:
        schema = read_database_schema()
        live_tables = {str(name).lower() for name in schema.get("tables", {})}
    except Exception:
        live_tables = set()

    expanded: dict[str, set[str]] = {}

    def expand(name: str, trail: set[str]) -> set[str]:
        if name in expanded:
            return set(expanded[name])
        if name in trail:
            return set()
        trail = set(trail)
        trail.add(name)
        result: set[str] = set()
        for source in raw_sources.get(name, set()):
            if source in live_tables:
                result.add(source)
            elif source in raw_sources:
                result.update(expand(source, trail))
        expanded[name] = result
        return set(result)

    for cte_name in raw_sources:
        expand(cte_name, set())

    return expanded


def extract_qualified_column_equalities(
    sql: str,
) -> list[
    tuple[
        tuple[str, str],
        tuple[str, str],
    ]
]:
    """
    Extract qualified column-to-column equality expressions.

    This catches JOIN ... ON predicates as well as old-style join
    predicates written in WHERE.
    """

    normalized_sql = normalize_sql_fragment(sql)

    pattern = re.compile(
        (
            r"\b([a-z_][a-z0-9_]*)"
            r"\.([a-z_][a-z0-9_]*)"
            r"\s*=\s*"
            r"([a-z_][a-z0-9_]*)"
            r"\.([a-z_][a-z0-9_]*)\b"
        ),
        flags=re.IGNORECASE,
    )

    return [
        (
            (
                match.group(1).lower(),
                match.group(2).lower(),
            ),
            (
                match.group(3).lower(),
                match.group(4).lower(),
            ),
        )
        for match in pattern.finditer(normalized_sql)
    ]


def resolve_qualified_column(
    qualifier: str,
    column: str,
    aliases: dict[str, str],
) -> tuple[str, str] | None:
    """
    Resolve an SQL alias-qualified column to a base table.
    """

    base_table = aliases.get(qualifier.lower())

    if not base_table:
        return None

    return (
        base_table.lower(),
        column.lower(),
    )


def _extract_simple_join_on_clauses(
    sql: str,
) -> list[tuple[str, str, str]]:
    """Return (joined_table, joined_qualifier, ON-clause) for simple base joins."""

    normalized_sql = normalize_sql_fragment(sql)
    join_pattern = re.compile(
        r"\b(?:left\s+(?:outer\s+)?|right\s+(?:outer\s+)?|"
        r"inner\s+|outer\s+|cross\s+)?join\s+"
        r"(?P<table>[a-z_][a-z0-9_]*)"
        r"(?:\s+(?:as\s+)?(?P<alias>[a-z_][a-z0-9_]*))?"
        r"\s+on\s+"
        r"(?P<on>.*?)"
        r"(?=(?:\b(?:left\s+(?:outer\s+)?|right\s+(?:outer\s+)?|"
        r"inner\s+|outer\s+|cross\s+)?join\b|"
        r"\bwhere\b|\bgroup\s+by\b|\border\s+by\b|"
        r"\bhaving\b|\blimit\b|\bunion\b|$))",
        flags=re.IGNORECASE | re.DOTALL,
    )

    stop_words = {
        "on",
        "where",
        "group",
        "order",
        "having",
        "limit",
        "join",
        "left",
        "right",
        "inner",
        "outer",
        "cross",
        "union",
        "except",
        "intersect",
    }

    clauses: list[tuple[str, str, str]] = []
    for match in join_pattern.finditer(normalized_sql):
        table_name = match.group("table").lower()
        alias = (match.group("alias") or table_name).lower()
        if alias in stop_words:
            alias = table_name
        clauses.append((table_name, alias, match.group("on").strip()))
    return clauses
