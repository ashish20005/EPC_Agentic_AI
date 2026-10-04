"""Full-row (SELECT table.*) wildcard inference, checks and rewriting.

Infers which tables a "show all details" question needs in full and checks or
forces the wildcard projection. Used by rules/projection.py, quality.py and
action_executor (via the facade).
"""

from __future__ import annotations

import re

from app.alpha_sql.intent.pipeline import build_question_intent
from app.alpha_sql.validation.schema import _schema_table_column_map
from app.alpha_sql.validation.sql_structure import (
    extract_referenced_tables,
    extract_select_clause,
    extract_table_aliases,
    normalize_sql_fragment,
    split_select_expressions,
)


def _column_owner_tables(column_name: str) -> set[str]:
    """Return schema tables that own ``column_name``."""

    column_name = str(column_name).strip().lower()
    if not column_name:
        return set()

    return {
        table_name
        for table_name, columns in _schema_table_column_map().items()
        if column_name in columns
    }


def _grounded_filter_columns(identified_values: str | None) -> list[str]:
    """Extract filter column names from A3 output, including numeric values."""

    if not identified_values:
        return []

    matches = re.findall(
        r"(?:[a-zA-Z_][a-zA-Z0-9_]*\.)?"
        r"([a-zA-Z_][a-zA-Z0-9_]*)\s*"
        r"(?:=|==|!=|<>|<=|>=|<|>)\s*"
        r'(?:\'[^\']*\'|"[^"]*"|-?\d+(?:\.\d+)?)',
        identified_values,
    )

    return [match.lower() for match in matches]


def _infer_table_from_filter_columns(columns: list[str]) -> str | None:
    """Infer one unambiguous table that owns all grounded filter columns."""

    if not columns:
        return None

    owner_sets = [_column_owner_tables(column) for column in columns]
    owner_sets = [owners for owners in owner_sets if owners]
    if not owner_sets:
        return None

    common = set.intersection(*owner_sets)
    if len(common) == 1:
        return next(iter(common))

    if len(owner_sets) == 1 and len(owner_sets[0]) == 1:
        return next(iter(owner_sets[0]))

    return None


def _infer_table_from_sql_filters(sql: str | None) -> str | None:
    """Infer a wildcard target from SQL filter-column ownership."""

    if not sql:
        return None

    aliases = extract_table_aliases(sql)
    normalized_sql = normalize_sql_fragment(sql)

    # Prefer qualified filters because projects.client_name directly identifies
    # the target even if the candidate has an unnecessary join.
    qualified = re.findall(
        r"\b([a-z_][a-z0-9_]*)\.([a-z_][a-z0-9_]*)\s*"
        r"(?:=|==|!=|<>|<=|>=|<|>)",
        normalized_sql,
        flags=re.IGNORECASE,
    )
    qualified_tables: set[str] = set()
    for qualifier, _column in qualified:
        base_table = aliases.get(qualifier.lower())
        if base_table:
            qualified_tables.add(base_table.lower())

    if len(qualified_tables) == 1:
        return next(iter(qualified_tables))

    unqualified_columns = re.findall(
        r"(?<!\.)\b([a-z_][a-z0-9_]*)\s*"
        r"(?:=|==|!=|<>|<=|>=|<|>)",
        normalized_sql,
        flags=re.IGNORECASE,
    )
    inferred = _infer_table_from_filter_columns(
        [column.lower() for column in unqualified_columns]
    )
    if inferred is not None:
        return inferred

    referenced_tables = extract_referenced_tables(sql)
    if len(referenced_tables) == 1:
        return next(iter(referenced_tables))

    return None


def infer_full_row_wildcard_tables(
    question: str,
    identified_values: str | None = None,
    sql: str | None = None,
) -> set[str]:
    """Resolve every wildcard target for an all-details/all-values request.

    Explicitly named multi-table requests are authoritative.  Example:

        from tables construction_activities and contractors get me all values

    resolves to both tables, so the final projection must contain both
    ``construction_activities.*`` and ``contractors.*`` (or their aliases).

    If the question does not explicitly name a target table, the older
    single-table inference path remains in place through A3 grounded filters
    and SQL/schema ownership.
    """

    intent = build_question_intent(question)
    if not intent.require_full_row_wildcard:
        return set()

    explicit_tables = {
        str(table).strip().lower()
        for table in intent.required_full_row_tables
        if str(table).strip()
    }

    if intent.required_full_row_table is not None:
        explicit_tables.add(intent.required_full_row_table.strip().lower())

    if explicit_tables:
        return explicit_tables

    from_a3 = _infer_table_from_filter_columns(
        _grounded_filter_columns(identified_values)
    )
    if from_a3 is not None:
        return {from_a3}

    from_sql = _infer_table_from_sql_filters(sql)
    if from_sql is not None:
        return {from_sql}

    return set()


def infer_full_row_wildcard_table(
    question: str,
    identified_values: str | None = None,
    sql: str | None = None,
) -> str | None:
    """Backward-compatible singleton wildcard-target resolver."""

    tables = infer_full_row_wildcard_tables(
        question=question,
        identified_values=identified_values,
        sql=sql,
    )
    if len(tables) == 1:
        return next(iter(tables))
    return None


def build_full_row_wildcard_constraint(
    question: str,
    identified_values: str | None = None,
    sql: str | None = None,
) -> str:
    """Build the runtime A5/A6 prompt contract for strict wildcard output."""

    intent = build_question_intent(question)
    if not intent.require_full_row_wildcard:
        return "No full-row wildcard projection is required for this question."

    target_tables = infer_full_row_wildcard_tables(
        question=question,
        identified_values=identified_values,
        sql=sql,
    )

    if not target_tables:
        return (
            "MANDATORY FULL-ROW WILDCARD REQUEST. The user asked for all "
            "details / all values / all information. Resolve the target table "
            "from the grounded database value/filter and schema ownership. The "
            "FINAL SELECT MUST use SELECT * for the resolved single target table "
            "(or target_table.* / target_alias.* only when a join is genuinely "
            "required). NEVER manually enumerate the target columns and NEVER "
            "return only the name/identifier."
        )

    ordered_tables = sorted(target_tables)

    if len(ordered_tables) > 1:
        wildcard_example = ", ".join(f"{table}.*" for table in ordered_tables)
        return (
            "MANDATORY MULTI-TABLE FULL-ROW WILDCARD REQUEST. The user "
            "explicitly requested all values/details from these tables: "
            + ", ".join(ordered_tables)
            + ". The FINAL SELECT MUST return one qualified wildcard for "
            "EVERY requested table. Required projection shape: SELECT "
            + wildcard_example
            + " (or the equivalent aliases, e.g. ca.*, c.*). A single table "
            "wildcard such as SELECT construction_activities.* is INVALID. "
            "Unqualified SELECT * is also INVALID for this multi-table contract. "
            "Do not manually enumerate columns."
        )

    target_table = ordered_tables[0]
    return (
        "MANDATORY FULL-ROW WILDCARD REQUEST. Resolved target table: "
        f"{target_table}. The FINAL SELECT MUST use SELECT * when "
        f"{target_table} is the only returned base table, or SELECT "
        f"{target_table}.* / target_alias.* if a join is genuinely required. "
        "DO NOT enumerate columns manually. A partial projection such as only "
        "project_name/vendor_name is semantically invalid."
    )


def selects_required_wildcards(
    sql: str,
    table_names: set[str] | list[str] | tuple[str, ...],
) -> bool:
    """Return True only when the OUTER SELECT satisfies every wildcard target.

    Single-table accepted shapes:
        SELECT * FROM projects ...
        SELECT projects.* FROM projects ...
        SELECT p.* FROM projects AS p ...

    Multi-table accepted shapes:
        SELECT construction_activities.*, contractors.* ...
        SELECT ca.*, c.* ...

    Multi-table requests deliberately reject an unqualified ``SELECT *``.
    Qualified wildcards make it explicit that every requested table is
    represented and prevent a later unrelated join from silently expanding
    the output.
    """

    targets = {
        str(table).strip().lower() for table in table_names if str(table).strip()
    }
    if not targets:
        return False

    select_clause = extract_select_clause(sql)
    if not select_clause:
        return False

    expressions = [
        normalize_sql_fragment(expression)
        for expression in split_select_expressions(select_clause)
    ]
    referenced_tables = extract_referenced_tables(sql)
    aliases = extract_table_aliases(sql)

    if len(targets) == 1:
        target = next(iter(targets))

        if len(expressions) != 1:
            return False

        expression = expressions[0]

        if expression == "*":
            return referenced_tables == {target}

        valid_qualifiers = {target}
        valid_qualifiers.update(
            qualifier.lower()
            for qualifier, base_table in aliases.items()
            if base_table.lower() == target
        )

        return expression in {f"{qualifier}.*" for qualifier in valid_qualifiers}

    # Multi-table all-values requests must project exactly one qualified
    # wildcard per target table.  No unqualified * and no extra expressions.
    if len(expressions) != len(targets):
        return False

    projected_targets: set[str] = set()

    for expression in expressions:
        match = re.fullmatch(
            r"([a-z_][a-z0-9_]*)\.\*",
            expression,
            flags=re.IGNORECASE,
        )
        if match is None:
            return False

        qualifier = match.group(1).lower()
        base_table = aliases.get(qualifier, qualifier).lower()

        if base_table not in targets:
            return False

        projected_targets.add(base_table)

    return projected_targets == targets


def selects_required_wildcard(sql: str, table_name: str | None) -> bool:
    """Backward-compatible single-table wildcard checker."""

    table_name = str(table_name or "").strip().lower()
    if not table_name:
        return False

    return selects_required_wildcards(
        sql=sql,
        table_names={table_name},
    )


def _preferred_table_qualifier(
    table_name: str,
    aliases: dict[str, str],
) -> str:
    """Choose an explicit SQL alias when one exists, otherwise the table name."""

    table_name = table_name.lower()

    alias_candidates = sorted(
        qualifier
        for qualifier, base_table in aliases.items()
        if (base_table.lower() == table_name and qualifier.lower() != table_name)
    )
    if alias_candidates:
        return alias_candidates[0]

    return table_name


def force_full_row_wildcard_projection(
    sql: str,
    question: str,
    identified_values: str | None = None,
) -> str:
    """Normalize simple all-details/all-values SQL to required wildcard output.

    Single target:
        SELECT project_name ...  -> SELECT * ...

    Multiple explicit targets:
        SELECT construction_activities.* ...
        -> SELECT construction_activities.*, contractors.* ...

    The multi-table rewrite only runs when every required target table is
    already present in FROM/JOIN.  This function never invents a missing JOIN;
    a candidate missing a required table is left for semantic validation to
    reject.
    """

    if not sql:
        return sql

    intent = build_question_intent(question)
    if not intent.require_full_row_wildcard:
        return sql

    target_tables = infer_full_row_wildcard_tables(
        question=question,
        identified_values=identified_values,
        sql=sql,
    )
    if not target_tables:
        return sql

    if selects_required_wildcards(sql, target_tables):
        return sql.strip().rstrip(";").strip()

    stripped = sql.strip().rstrip(";").strip()
    if re.match(r"(?is)^with\b", stripped):
        return stripped

    referenced_tables = extract_referenced_tables(stripped)

    # Never manufacture FROM/JOIN structure.  If an explicitly requested
    # table is missing, the hard table/semantic validators must reject it.
    if not target_tables.issubset(referenced_tables):
        return stripped

    aliases = extract_table_aliases(stripped)

    if len(target_tables) == 1:
        target_table = next(iter(target_tables))

        if referenced_tables == {target_table}:
            wildcard_expression = "*"
        else:
            qualifier = _preferred_table_qualifier(
                target_table,
                aliases,
            )
            wildcard_expression = f"{qualifier}.*"
    else:
        wildcard_expression = ", ".join(
            f"{_preferred_table_qualifier(table, aliases)}.*"
            for table in sorted(target_tables)
        )

    # Simple SELECT / SELECT DISTINCT rewrite.  This intentionally does not
    # touch nested/CTE SQL; those candidates remain protected by validation.
    match = re.match(
        r"(?is)^\s*select\s+(?:distinct\s+)?(?P<select>.*?)\s+from\s+",
        stripped,
    )
    if match is None:
        return stripped

    select_start, select_end = match.span("select")
    rewritten = stripped[:select_start] + wildcard_expression + stripped[select_end:]
    return rewritten.strip()
