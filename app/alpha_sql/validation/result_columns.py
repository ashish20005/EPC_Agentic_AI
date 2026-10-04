"""Final result column names of a SQL query (CTE-aware projection parsing).

Resolves which output columns the outermost SELECT produces, following CTEs
and wildcards. Used by rules/projection.py, rules/scope.py,
rules/intent_contract.py and quality.py.
"""

from __future__ import annotations

import re

from app.alpha_sql.validation.schema import _schema_column_names_for_table
from app.alpha_sql.validation.sql_structure import (
    extract_select_clause,
    extract_table_aliases,
    normalize_sql_fragment,
    split_select_expressions,
)


def _extract_cte_definitions(
    sql: str,
) -> dict[str, tuple[str, list[str]]]:
    """Return CTE name -> (body SQL, explicit output columns).

    This parser is parenthesis/quote aware and intentionally mirrors the
    lightweight CTE parser already used for lineage. It exists because final
    result projection validation must understand queries such as:

        WITH target_entity_details AS (
            SELECT ...
        )
        SELECT * FROM target_entity_details
        UNION ALL ...

    In that shape, the final result columns are the CTE's output columns, not
    an unknown wildcard.
    """

    text = sql.strip()
    lower = text.lower()
    if not lower.startswith("with ") and not lower.startswith("with\n"):
        return {}

    position = 4
    recursive_match = re.match(
        r"\s*recursive\b",
        text[position:],
        flags=re.IGNORECASE,
    )
    if recursive_match is not None:
        position += recursive_match.end()

    definitions: dict[str, tuple[str, list[str]]] = {}

    while position < len(text):
        name_match = re.match(
            r"\s*([a-z_][a-z0-9_]*)\s*",
            text[position:],
            flags=re.IGNORECASE,
        )
        if name_match is None:
            break

        cte_name = name_match.group(1).lower()
        position += name_match.end()
        explicit_columns: list[str] = []

        # Optional CTE column list: cte(col1, col2) AS (...)
        remaining = text[position:]
        leading_ws = len(remaining) - len(remaining.lstrip())
        candidate_open = position + leading_ws
        if candidate_open < len(text) and text[candidate_open] == "(":
            depth = 0
            quote: str | None = None
            close = -1
            index = candidate_open
            while index < len(text):
                ch = text[index]
                if quote is not None:
                    if ch == quote:
                        if index + 1 < len(text) and text[index + 1] == quote:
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
                text[close + 1 :],
                flags=re.IGNORECASE,
            ):
                explicit_columns = [
                    item.strip().strip('`"[]').lower()
                    for item in text[candidate_open + 1 : close].split(",")
                    if item.strip()
                ]
                position = close + 1

        as_match = re.match(
            r"\s*as\s*\(",
            text[position:],
            flags=re.IGNORECASE,
        )
        if as_match is None:
            break

        open_paren = position + as_match.end() - 1
        depth = 0
        quote: str | None = None
        close_paren = -1
        index = open_paren

        while index < len(text):
            ch = text[index]
            if quote is not None:
                if ch == quote:
                    if index + 1 < len(text) and text[index + 1] == quote:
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

        body = text[open_paren + 1 : close_paren].strip()
        definitions[cte_name] = (body, explicit_columns)

        position = close_paren + 1
        comma_match = re.match(r"\s*,", text[position:])
        if comma_match is None:
            break
        position += comma_match.end()

    return definitions


def _top_level_relations_for_first_select(sql: str) -> list[str]:
    """Return FROM/JOIN relation names in the first top-level SELECT branch."""

    text = sql.strip()
    lower = text.lower()
    depth = 0
    quote: str | None = None
    seen_top_select = False
    relations: list[str] = []
    index = 0

    while index < len(text):
        ch = text[index]
        if quote is not None:
            if ch == quote:
                if index + 1 < len(text) and text[index + 1] == quote:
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
            index += 1
            continue
        if ch == ")":
            depth = max(depth - 1, 0)
            index += 1
            continue

        if depth == 0:
            if lower.startswith("select", index):
                before_ok = index == 0 or not (
                    lower[index - 1].isalnum() or lower[index - 1] == "_"
                )
                after = index + 6
                after_ok = after >= len(lower) or not (
                    lower[after].isalnum() or lower[after] == "_"
                )
                if before_ok and after_ok:
                    if seen_top_select:
                        # A second depth-zero SELECT occurs after UNION.
                        break
                    seen_top_select = True
                    index = after
                    continue

            if seen_top_select and lower.startswith("union", index):
                break

            if seen_top_select:
                token_match = re.match(
                    r"(?:from|join)\s+([a-z_][a-z0-9_]*)",
                    lower[index:],
                    flags=re.IGNORECASE,
                )
                if token_match is not None:
                    relation = token_match.group(1).lower()
                    if relation not in relations:
                        relations.append(relation)
                    index += token_match.end()
                    continue

        index += 1

    return relations


def _projection_column_names(
    sql: str,
    *,
    cte_outputs: dict[str, set[str]] | None = None,
) -> set[str]:
    """Resolve output column names for one SELECT/UNION result schema."""

    cte_outputs = cte_outputs or {}
    select_clause = extract_select_clause(sql)
    if not select_clause:
        return set()

    aliases = extract_table_aliases(sql)
    result: set[str] = set()

    for expression_index, expression in enumerate(
        split_select_expressions(select_clause)
    ):
        normalized = normalize_sql_fragment(expression)
        if not normalized:
            continue

        # DISTINCT and ALL belong to the SELECT statement, not to the first
        # output expression.  SQLite still names the result column from the
        # underlying expression, e.g. ``SELECT DISTINCT t.order_date`` exposes
        # ``order_date``.  Strip only the leading modifier on the first item so
        # qualified/unqualified columns and explicit aliases resolve identically.
        if expression_index == 0:
            normalized = re.sub(
                r"^(?:distinct|all)\s+",
                "",
                normalized,
                count=1,
                flags=re.IGNORECASE,
            ).strip()

        alias_match = re.search(
            r"\bas\s+([a-z_][a-z0-9_]*)\s*$",
            normalized,
            flags=re.IGNORECASE,
        )
        if alias_match is not None:
            result.add(alias_match.group(1).lower())
            continue

        simple_alias_match = re.fullmatch(
            r"(?:[a-z_][a-z0-9_]*\.)?[a-z_][a-z0-9_]*\s+"
            r"([a-z_][a-z0-9_]*)",
            normalized,
            flags=re.IGNORECASE,
        )
        if simple_alias_match is not None:
            result.add(simple_alias_match.group(1).lower())
            continue

        wildcard_match = re.fullmatch(
            r"(?:(?P<qualifier>[a-z_][a-z0-9_]*)\.)?\*",
            normalized,
            flags=re.IGNORECASE,
        )
        if wildcard_match is not None:
            qualifier = wildcard_match.group("qualifier")
            if qualifier:
                relation = aliases.get(
                    qualifier.lower(),
                    qualifier.lower(),
                )
                if relation in cte_outputs:
                    result.update(cte_outputs[relation])
                else:
                    result.update(_schema_column_names_for_table(relation))
            else:
                for relation in _top_level_relations_for_first_select(sql):
                    relation = aliases.get(relation, relation)
                    if relation in cte_outputs:
                        result.update(cte_outputs[relation])
                    else:
                        result.update(_schema_column_names_for_table(relation))
            continue

        raw_column_match = re.fullmatch(
            r"(?:(?:[a-z_][a-z0-9_]*)\.)?([a-z_][a-z0-9_]*)",
            normalized,
            flags=re.IGNORECASE,
        )
        if raw_column_match is not None:
            result.add(raw_column_match.group(1).lower())

    return result


def _cte_output_column_map(sql: str) -> dict[str, set[str]]:
    """Resolve output columns exposed by each CTE, including CTE-to-CTE chains."""

    definitions = _extract_cte_definitions(sql)
    if not definitions:
        return {}

    outputs: dict[str, set[str]] = {}

    # A few fixed-point passes cover ordinary dependency chains without making
    # the parser recursive or brittle.
    for _ in range(max(len(definitions), 1) + 1):
        changed = False
        for name, (body, explicit_columns) in definitions.items():
            if explicit_columns:
                resolved = {column.lower() for column in explicit_columns}
            else:
                resolved = _projection_column_names(
                    body,
                    cte_outputs=outputs,
                )
            if resolved and outputs.get(name) != resolved:
                outputs[name] = resolved
                changed = True
        if not changed:
            break

    return outputs


def _final_result_column_names(sql: str) -> set[str]:
    """Return the actual SQLite result-schema names of the first UNION branch.

    The first top-level SELECT defines UNION/UNION ALL output names. Wildcards
    that point at a CTE are resolved through that CTE's projection instead of
    being mistaken for an unknown base-table wildcard.
    """

    return _projection_column_names(
        sql,
        cte_outputs=_cte_output_column_map(sql),
    )
