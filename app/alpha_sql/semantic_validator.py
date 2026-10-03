from __future__ import annotations
from app.alpha_sql.performance import timed

print('[AlphaSQL patch] semantic-validator-date-scope-v8 loaded')
print('[AlphaSQL patch] relational-scope-v11 loaded')
print('[AlphaSQL patch] scoped-full-details-validator-v2 loaded')
print('[AlphaSQL patch] cte-final-projection-v3 loaded')
print('[AlphaSQL patch] scoped-semantic-quality-v6 loaded')
print('[AlphaSQL patch] selective-projection-quality-v10 loaded')
print('[AlphaSQL patch] distinct-projection-parser-v11 loaded')

import re
from dataclasses import dataclass, field

import sqlglot
from sqlglot import exp

from app.alpha_sql.question_intent import (
    QuestionIntent,
    _direct_output_scope,
    build_question_intent,
    detect_direct_projection_columns,
)
from app.alpha_sql.query_planner import build_query_plan
from app.database.schema_reader import (
    get_allowed_join_pairs,
    get_table_columns,
    read_database_schema,
)


@dataclass
class SQLSemanticValidationResult:
    """
    Result of checking whether executable SQL still
    matches the reasoning and user question.

    errors:
        Hard semantic failures. A candidate with errors
        should not be treated as valid.

    warnings:
        Quality issues such as unnecessary columns or
        unnecessary ordering. These do not invalidate an
        otherwise correct query, but they lower reward.

    quality_score:
        Value from 0.0 to 1.0 used by reward.py.
    """

    is_valid: bool
    errors: list[str] = field(
        default_factory=list
    )
    warnings: list[str] = field(
        default_factory=list
    )
    quality_score: float = 1.0


COLUMN_ALIASES: dict[str, str] = {
    "approved budget": "approved_budget",
    "budget": "approved_budget",
    "project status": "project_status",
    "status": "project_status",
    "project name": "project_name",
    "name": "project_name",
    "start date": "start_date",
    "planned end date": "planned_end_date",
    "planned completion date": "planned_end_date",
    "actual end date": "actual_end_date",
    "actual completion date": "actual_end_date",
    "milestone planned date": "planned_date",
    "milestone actual date": "actual_date",
    "client name": "client_name",
    "client": "client_name",
    "location": "location",
    "expense": "amount",
    "expenses": "amount",
    "expense amount": "amount",
    "amount": "amount",
    "expense date": "expense_date",
    "expense category": "expense_category",
    "description": "description",
    "specialisation": "specialisation",
    "specialization": "specialisation",
    "specilisation": "specialisation",
    "specilization": "specialisation",
}


ENTITY_IDENTIFIER_COLUMNS: tuple[
    tuple[tuple[str, ...], str],
    ...,
] = (
    (
        (
            "project",
            "projects",
        ),
        "project_name",
    ),
    (
        (
            "material",
            "materials",
        ),
        "material_name",
    ),
    (
        (
            "vendor",
            "vendors",
        ),
        "vendor_name",
    ),
    (
        (
            "contractor",
            "contractors",
        ),
        "contractor_name",
    ),
    (
        (
            "activity",
            "activities",
        ),
        "activity_name",
    ),
)


def normalize_text(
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

    value = normalize_text(
        expression
    )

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
                before_ok = index == 0 or not (lower[index - 1].isalnum() or lower[index - 1] == "_")
                after_pos = index + 6
                after_ok = after_pos >= len(lower) or not (lower[after_pos].isalnum() or lower[after_pos] == "_")
                if before_ok and after_ok:
                    select_start = after_pos
                    index = after_pos
                    continue

            if select_start is not None and lower.startswith("from", index):
                before_ok = index == 0 or not (lower[index - 1].isalnum() or lower[index - 1] == "_")
                after_pos = index + 4
                after_ok = after_pos >= len(lower) or not (lower[after_pos].isalnum() or lower[after_pos] == "_")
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
        flags=(
            re.IGNORECASE
            | re.DOTALL
        ),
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
        flags=(
            re.IGNORECASE
            | re.DOTALL
        ),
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

        if (
            character == ","
            and parenthesis_depth == 0
        ):
            expression = "".join(
                current
            ).strip()

            if expression:
                expressions.append(
                    expression
                )

            current = []
            continue

        current.append(
            character
        )

    final_expression = "".join(
        current
    ).strip()

    if final_expression:
        expressions.append(
            final_expression
        )

    return expressions


def normalize_select_expression(
    expression: str,
) -> str:
    """
    Normalize a SELECT expression for duplicate
    detection.
    """

    normalized = normalize_text(
        expression
    )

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

    select_clause = (
        extract_select_clause(
            sql
        )
    )

    if not select_clause:
        return []

    columns: list[str] = []

    for expression_index, expression in enumerate(
        split_select_expressions(
            select_clause
        )
    ):
        normalized = (
            normalize_select_expression(
                expression
            )
        )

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

        normalized = (
            strip_table_qualifier(
                normalized
            )
        )

        if re.fullmatch(
            r"[a-z_][a-z0-9_]*",
            normalized,
        ):
            columns.append(
                normalized
            )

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
        normalized_expression = normalize_text(expression)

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


def extract_filter_requirements(
    identified_values: str | None,
) -> list[tuple[str, str]]:
    """
    Extract equality filter requirements from A3 output.
    """

    if not identified_values:
        return []

    pattern = re.compile(
        (
            r"(?:[a-zA-Z_][a-zA-Z0-9_]*\.)?"
            r"([a-zA-Z_][a-zA-Z0-9_]*)"
            r"\s*=\s*"
            r"['\"]([^'\"]+)['\"]"
        )
    )

    return [
        (
            match.group(1),
            match.group(2),
        )
        for match in pattern.finditer(
            identified_values
        )
    ]



def _schema_table_column_map() -> dict[str, set[str]]:
    """Return base-table -> lower-case column names from the live schema."""

    try:
        schema = read_database_schema()
    except Exception:
        return {}

    if not isinstance(schema, dict):
        return {}

    raw_tables = schema.get("tables", {})
    if not isinstance(raw_tables, dict):
        return {}

    result: dict[str, set[str]] = {}
    for raw_table_name, table_info in raw_tables.items():
        table_name = str(raw_table_name).strip().lower()
        if not table_name or not isinstance(table_info, dict):
            continue

        columns = table_info.get("columns", [])
        if not isinstance(columns, list):
            continue

        result[table_name] = {
            str(column.get("column_name", "")).strip().lower()
            for column in columns
            if isinstance(column, dict)
            and str(column.get("column_name", "")).strip()
        }

    return result



def _schema_table_columns_ordered() -> dict[str, list[str]]:
    """Return live base-table columns in SQLite schema order."""

    try:
        schema = read_database_schema()
    except Exception:
        return {}

    if not isinstance(schema, dict):
        return {}

    raw_tables = schema.get("tables", {})
    if not isinstance(raw_tables, dict):
        return {}

    result: dict[str, list[str]] = {}

    for raw_table_name, table_info in raw_tables.items():
        table_name = str(raw_table_name).strip()
        if not table_name or table_name.lower().startswith("sqlite_"):
            continue
        if not isinstance(table_info, dict):
            continue

        raw_columns = table_info.get("columns", [])
        if not isinstance(raw_columns, list):
            continue

        columns: list[str] = []
        for column_info in raw_columns:
            if not isinstance(column_info, dict):
                continue
            column_name = str(
                column_info.get("column_name", "")
            ).strip()
            if column_name:
                columns.append(column_name)

        if columns:
            result[table_name] = columns

    return result


def get_schema_wide_lookup_owner_tables(
    question: str,
) -> list[str]:
    """Return every live table that owns the requested lookup column."""

    intent = build_question_intent(question)

    if not intent.require_schema_wide_column_lookup:
        return []

    column_name = (
        intent.schema_wide_lookup_column or ""
    ).strip().lower()

    if not column_name:
        return []

    ordered_schema = _schema_table_columns_ordered()

    return [
        table_name
        for table_name, columns in ordered_schema.items()
        if column_name in {column.lower() for column in columns}
    ]


def _parse_single_sqlite_statement(sql: str) -> exp.Expression | None:
    """Parse one SQLite statement, or return None when it cannot be parsed."""

    try:
        statements = [
            statement
            for statement in sqlglot.parse(sql, read="sqlite")
            if statement is not None
        ]
    except sqlglot.errors.ParseError:
        return None

    if len(statements) != 1:
        return None
    return statements[0]


def _literal_matches(node: exp.Expression, expected: str) -> bool:
    """True when ``node`` is a literal equal to ``expected`` (text or number)."""

    if isinstance(node, exp.Neg) and isinstance(node.this, exp.Literal):
        text = "-" + node.this.this
    elif isinstance(node, exp.Literal):
        text = node.this
    else:
        return False

    try:
        return float(text) == float(expected)
    except ValueError:
        return text.strip().casefold() == str(expected).strip().casefold()


def _where_equalities(select: exp.Select) -> list[tuple[str, exp.Expression]]:
    """(column name, compared expression) for every ``col = value`` in WHERE."""

    where = select.args.get("where")
    if where is None:
        return []

    pairs: list[tuple[str, exp.Expression]] = []
    for equality in where.find_all(exp.EQ):
        left, right = equality.left, equality.right
        if isinstance(right, exp.Column) and not isinstance(left, exp.Column):
            left, right = right, left
        if isinstance(left, exp.Column):
            pairs.append((left.name.casefold(), right))
    return pairs


def _outer_table_names(select: exp.Select) -> list[str]:
    """Tables in this SELECT's own FROM/JOIN clauses (not in subqueries)."""

    names: list[str] = []
    sources = []
    # sqlglot >= 30 stores FROM under "from_"; older versions use "from".
    from_clause = select.args.get("from_") or select.args.get("from")
    if from_clause is not None:
        sources.append(from_clause.this)
    sources.extend(join.this for join in select.args.get("joins") or [])
    for source in sources:
        if isinstance(source, exp.Table):
            names.append(source.name.casefold())
    return names


def _union_branches(expression: exp.Expression) -> list[exp.Expression]:
    if isinstance(expression, exp.Union):
        return [
            *_union_branches(expression.left),
            *_union_branches(expression.right),
        ]
    return [expression]


def validate_schema_wide_column_lookup(
    sql: str,
    question: str,
) -> list[str]:
    """Check a schema-wide lookup against the question's rules.

    Any SQL formulation is accepted when it:
    - reads every live table that owns the lookup column, one branch each;
    - filters each branch on ``column = value``;
    - returns every live column of each table (``SELECT *`` for a single owner
      table, or ``json_object`` over all columns inside a UNION ALL);
    - never joins owner tables together.
    """

    intent = build_question_intent(question)

    if not intent.require_schema_wide_column_lookup:
        return []

    column_name = (intent.schema_wide_lookup_column or "").strip().casefold()
    value = intent.schema_wide_lookup_value
    owner_tables = get_schema_wide_lookup_owner_tables(question)

    if not column_name or value is None or not owner_tables:
        return [
            "The schema-wide lookup could not be checked because the requested "
            "column/value was not grounded or no live table owns the column."
        ]

    expected_owners = ", ".join(owner_tables)
    shape_error = (
        "The user requested all matching rows from EVERY live table that "
        f"contains {intent.schema_wide_lookup_column}. Expected owner tables: "
        f"{expected_owners}. Write one UNION ALL branch per owner table: "
        "SELECT '<table>' AS source_table, json_object(<every column name, "
        "column>) AS row_json FROM <table> WHERE "
        f"{intent.schema_wide_lookup_column} = <value>. Do not join owner "
        "tables together."
    )

    parsed = _parse_single_sqlite_statement(sql)
    if parsed is None:
        return [shape_error]

    ordered_schema = _schema_table_columns_ordered()
    errors: list[str] = []
    seen_tables: list[str] = []

    for branch in _union_branches(parsed):
        if not isinstance(branch, exp.Select):
            return [shape_error]

        tables = _outer_table_names(branch)
        if len(tables) != 1 or branch.args.get("joins"):
            errors.append(
                "Each schema-wide branch must read exactly one owner table "
                "without joins."
            )
            continue

        table = tables[0]
        seen_tables.append(table)

        if not any(
            name == column_name and _literal_matches(compared, value)
            for name, compared in _where_equalities(branch)
        ):
            errors.append(
                f"Branch for {table} must filter "
                f"{intent.schema_wide_lookup_column} = {value}."
            )

        live_columns = {
            column.casefold() for column in ordered_schema.get(table, [])
        }
        if any(isinstance(item, exp.Star) for item in branch.expressions):
            if len(owner_tables) > 1:
                errors.append(
                    f"Branch for {table}: SELECT * cannot be combined across "
                    "tables with different columns; use json_object over every "
                    "column."
                )
            continue

        json_columns = {
            column.name.casefold()
            for function in branch.find_all(exp.JSONObject)
            for column in function.find_all(exp.Column)
        }
        missing = sorted(live_columns - json_columns)
        if missing:
            errors.append(
                f"Branch for {table} must return every live column; missing: "
                + ", ".join(missing)
                + "."
            )

    expected = {table.casefold() for table in owner_tables}
    if sorted(seen_tables) != sorted(expected) or len(seen_tables) != len(set(seen_tables)):
        errors.insert(0, shape_error)

    return errors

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
    normalized_sql = normalize_text(sql)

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
        explicit_tables.add(
            intent.required_full_row_table.strip().lower()
        )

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
        wildcard_example = ", ".join(
            f"{table}.*" for table in ordered_tables
        )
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
        str(table).strip().lower()
        for table in table_names
        if str(table).strip()
    }
    if not targets:
        return False

    select_clause = extract_select_clause(sql)
    if not select_clause:
        return False

    expressions = [
        normalize_text(expression)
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

        return expression in {
            f"{qualifier}.*"
            for qualifier in valid_qualifiers
        }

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
        if (
            base_table.lower() == table_name
            and qualifier.lower() != table_name
        )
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
    rewritten = (
        stripped[:select_start]
        + wildcard_expression
        + stripped[select_end:]
    )
    return rewritten.strip()


def detect_requested_ordering(
    question: str,
) -> tuple[str, str] | None:
    """
    Detect ordering from the deterministic question-intent contract.

    This avoids a previous false positive where a question such as
    "highest total expenses ... percentage of approved budget" was
    incorrectly interpreted as ORDER BY approved_budget merely because
    the words "approved budget" appeared later in the question.
    """

    intent = build_question_intent(question)

    if not intent.order_by or not intent.order_direction:
        return None

    return (
        intent.order_by,
        intent.order_direction.lower(),
    )


def detect_required_identifier_columns(
    question: str,
) -> set[str]:
    """
    Detect the identifying column needed when the user
    asks to show/list entities.

    Example:
    "show me active projects" requires project_name to
    identify the projects being shown.
    """

    from app.database.project_profile import is_wrench_schema
    if is_wrench_schema():
        return set(build_question_intent(question).required_output_columns)


    normalized_question = normalize_text(
        _direct_output_scope(question)
    )

    # When the user explicitly names answer fields, those fields are
    # authoritative.  Generic entity words elsewhere in the same clause may
    # merely identify the row being filtered (for example "dates for project
    # Gamma") and must not force an extra *_name output.
    explicit_projection = set(
        detect_direct_projection_columns(question)
    )

    # Entity identifiers that occur only as filter keys are not answer fields.
    # Example: "vendor id of 6" is a WHERE condition, not a request to display
    # vendor_name. Mask these tokens before entity-name inference.
    normalized_question = re.sub(
        r"\b(project|vendor|material|contractor|activity)[_\s]+ids?\b",
        " ",
        normalized_question,
        flags=re.IGNORECASE,
    )

    request_words = (
        "show",
        "list",
        "display",
        "give",
        "which",
        "what",
        "find",
    )

    if not any(
        word in normalized_question
        for word in request_words
    ):
        return set()

    required: set[str] = set()

    project_entity_question = re.sub(
        r"\bproject\s+expenses?\b",
        " ",
        normalized_question,
        flags=re.IGNORECASE,
    )

    po_contractor_vendor_alias = bool(
        re.search(r"\bpurchase\s+orders?\b", normalized_question)
        and re.search(
            r"\b(contractor\s*/\s*vendor|contractor/vendor)\b",
            normalized_question,
        )
    )

    for (
        entity_words,
        identifier_column,
    ) in ENTITY_IDENTIFIER_COLUMNS:
        if identifier_column == "contractor_name" and po_contractor_vendor_alias:
            continue

        # An explicitly requested identity column is always required.  But once
        # any explicit projection exists, do not invent additional entity-name
        # outputs merely because the entity is mentioned as a target/filter.
        if identifier_column in explicit_projection:
            required.add(identifier_column)
            continue
        if explicit_projection:
            continue

        scan_question = (
            project_entity_question
            if identifier_column == "project_name"
            else normalized_question
        )
        if any(
            re.search(
                rf"\b{re.escape(word)}\b",
                scan_question,
            )
            for word in entity_words
        ):
            required.add(
                identifier_column
            )

    return required


def detect_explicit_output_columns(
    question: str,
) -> set[str]:
    """
    Detect columns explicitly requested in the question.

    Filter words such as "active" are intentionally not
    converted into output columns. They belong in WHERE,
    not necessarily in SELECT.
    """

    from app.database.project_profile import is_wrench_schema
    if is_wrench_schema():
        return set(build_question_intent(question).required_output_columns)


    normalized_question = (
        normalize_text(
            question
        )
    )

    requested: set[str] = set()

    for (
        phrase,
        column_name,
    ) in COLUMN_ALIASES.items():
        if phrase == "name":
            continue

        if re.search(
            rf"\b{re.escape(phrase)}\b",
            normalized_question,
        ):
            requested.add(
                column_name
            )

    requested.update(
        detect_required_identifier_columns(
            question
        )
    )

    return requested


def get_filter_columns(
    identified_values: str | None,
) -> set[str]:
    """
    Return columns used as required A3 filters.
    """

    return {
        column_name.lower()
        for column_name, _
        in extract_filter_requirements(
            identified_values
        )
    }


def validate_select_clause(
    sql: str,
) -> list[str]:
    """
    Detect invalid or repeated SELECT expressions.
    """

    errors: list[str] = []

    select_clause = (
        extract_select_clause(
            sql
        )
    )

    if not select_clause:
        return [
            (
                "The SQL does not contain "
                "a valid SELECT clause."
            )
        ]

    expressions = (
        split_select_expressions(
            select_clause
        )
    )

    seen_expressions: set[str] = set()

    for expression in expressions:
        normalized_expression = (
            normalize_text(
                expression
            )
        )

        if re.search(
            r"\s+(desc|asc)$",
            normalized_expression,
        ):
            errors.append(
                (
                    "The SELECT list incorrectly "
                    "contains an ordering expression: "
                    f"{expression}. ASC or DESC must "
                    "only appear inside ORDER BY."
                )
            )

        duplicate_key = (
            normalize_select_expression(
                expression
            )
        )

        # Two different output columns may legitimately use the same literal
        # placeholder in a UNION branch, e.g.
        #   NULL AS project_material_name, NULL AS project_po_number
        # They are distinct result columns because their aliases differ. Keep
        # the old duplicate protection for real column/expression repeats.
        alias_match = re.search(
            r"\bas\s+([a-z_][a-z0-9_]*)\s*$",
            normalize_text(expression),
            flags=re.IGNORECASE,
        )
        if (
            alias_match is not None
            and (
                duplicate_key in {"null", "true", "false"}
                or re.fullmatch(r"-?\d+(?:\.\d+)?", duplicate_key)
                or re.fullmatch(r"'(?:''|[^'])*'", duplicate_key)
                or re.fullmatch(r'"(?:""|[^"])*"', duplicate_key)
            )
        ):
            duplicate_key = (
                duplicate_key
                + "::alias="
                + alias_match.group(1).lower()
            )

        if duplicate_key in seen_expressions:
            errors.append(
                (
                    "The SELECT list contains a "
                    "repeated expression: "
                    f"{expression}."
                )
            )

        seen_expressions.add(
            duplicate_key
        )

    return errors


def validate_required_filters(sql: str, identified_values: str | None, authoritative_filters=()) -> list[str]:
    """Verify A3 obligations in reachable predicate scopes, including CTEs."""
    requirements=extract_filter_requirements(identified_values)
    # The frozen user contract is checked structurally. A3 suggestions must not
    # replace its operator/value (e.g. grounded prefix LIKE with guessed EQ).
    qualified={f.column.casefold() for f in authoritative_filters}
    bare={c.split('.')[-1] for c in qualified}
    requirements=[(c,v) for c,v in requirements
                  if (c.casefold() not in qualified if '.' in c else c.casefold() not in bare)]

    if not requirements:
        return []
    from app.alpha_sql.structural_validator import SQLStructure
    try:
        structure=SQLStructure(sql)
        proven=structure.guaranteed_predicates(structure.scopes[-1])
    except Exception as error:
        return [f"Cannot verify A3 filter scopes: {error}"]
    errors=[]
    for column,value in requirements:
        bare=column.split('.')[-1].lower()
        expected=normalize_text(value).strip("'")
        matching=[p for p in proven if p[1].lower()==bare]
        if not any(expected in [normalize_text(str(v)).strip("'") for v in (p[3] if isinstance(p[3],tuple) else (p[3],))] for p in matching):
            errors.append(f"The result query is missing the required A3 predicate: {column} = {value!r}.")
    return errors


def validate_requested_ordering(
    sql: str,
    question: str,
) -> list[str]:
    """Ensure SQL follows ordering explicitly required by the intent contract."""

    intent = build_question_intent(question)

    # In compound queries the ranking that selects an intermediate entity can
    # live inside a CTE/subquery while the final result has a different ORDER
    # BY (for example category rank or PO number).  Dedicated contract checks
    # validate those stage-level sorts.
    if (
        intent.require_top_expense_categories is not None
        or intent.require_lowest_vendor_active_project_stage
    ):
        return []

    requested_ordering = detect_requested_ordering(question)

    if requested_ordering is None:
        return []

    required_target, required_direction = requested_ordering
    order_by_clause = normalize_text(extract_order_by_clause(sql))

    if not order_by_clause:
        return [
            (
                "The SQL is missing ORDER BY. "
                f"The question requires ordering by {required_target} "
                f"{required_direction.upper()}."
            )
        ]

    errors: list[str] = []

    if required_target == "total_expenses":
        orders_by_total = bool(
            re.search(
                r"\bsum\s*\(\s*(?:[a-z_][a-z0-9_]*\.)?amount\s*\)",
                order_by_clause,
            )
            or re.search(
                r"\b(total_expense|total_expenses|total_spent|total_spending|total_amount)\b",
                order_by_clause,
            )
        )
        if not orders_by_total:
            errors.append(
                "The SQL must ORDER BY the aggregated total expenses, not an individual expense or approved budget."
            )
    elif required_target == "percentage_spent":
        orders_by_percentage = bool(
            "percentage_spent" in order_by_clause
            or (
                re.search(r"\bsum\s*\(", order_by_clause)
                and "approved_budget" in order_by_clause
                and "/" in order_by_clause
            )
        )
        if not orders_by_percentage:
            errors.append(
                "The SQL must rank by percentage_spent (total expenses / approved_budget), not by absolute total expenses."
            )
    elif required_target == "difference":
        if "difference" not in order_by_clause and "abs(" not in order_by_clause:
            errors.append(
                "The SQL must rank by the calculated absolute difference."
            )
    elif required_target not in order_by_clause:
        errors.append(
            (
                "The SQL orders by the wrong column. "
                f"It must order by {required_target}."
            )
        )

    if not re.search(
        rf"\b{re.escape(required_direction)}\b",
        order_by_clause,
    ):
        errors.append(
            (
                "The SQL uses the wrong ordering direction. "
                f"It must use {required_direction.upper()}."
            )
        )

    return errors


def _compact_sql_expression(value: str) -> str:
    return re.sub(r"\s+", "", normalize_text(value))


def sql_has_correct_budget_percentage_expression(sql: str) -> bool:
    """
    Detect the intended ratio: expenses / approved_budget * 100.

    We accept either SUM(amount) directly or an already-aggregated alias such
    as total_expenses in an outer query.
    """

    compact = _compact_sql_expression(sql)
    numerator = r"(?:sum\((?:[a-z_][a-z0-9_]*\.)?amount\)|total_expenses|total_expense|total_spent|total_spending)"
    budget = r"(?:nullif\((?:[a-z_][a-z0-9_]*\.)?approved_budget,0(?:\.0+)?\)|(?:[a-z_][a-z0-9_]*\.)?approved_budget)"

    patterns = (
        rf"{numerator}\*100(?:\.0+)?/{budget}",
        rf"100(?:\.0+)?\*{numerator}/{budget}",
        rf"{numerator}/{budget}\*100(?:\.0+)?",
        rf"\({numerator}/{budget}\)\*100(?:\.0+)?",
    )
    return any(re.search(pattern, compact) for pattern in patterns)


def sql_has_reversed_budget_percentage_expression(sql: str) -> bool:
    compact = _compact_sql_expression(sql)
    denominator = r"(?:sum\((?:[a-z_][a-z0-9_]*\.)?amount\)|total_expenses|total_expense|total_spent|total_spending)"
    budget = r"(?:[a-z_][a-z0-9_]*\.)?approved_budget"
    return bool(
        re.search(rf"{budget}\*100(?:\.0+)?/{denominator}", compact)
        or re.search(rf"{budget}/{denominator}\*100(?:\.0+)?", compact)
        or re.search(rf"100(?:\.0+)?\*{budget}/{denominator}", compact)
    )


def _select_expression_satisfies_output(
    sql: str,
    output_name: str,
) -> bool:
    """Return True when SELECT contains the required semantic output.

    A required output must be present as its own top-level SELECT expression.
    Merely using the value inside another calculation does not count as
    returning that output.  For example, SUM(amount) inside percentage_spent
    does not satisfy a separate requirement to return total_expenses.
    """

    raw_select_clause = extract_select_clause(sql)
    select_clause = normalize_text(raw_select_clause)
    simple_columns = set(extract_simple_selected_columns(sql))

    if "*" in simple_columns:
        return output_name not in {"total_expenses", "percentage_spent"}

    if output_name in simple_columns:
        return True

    # total_expenses is a semantic/derived output. It must be returned as its
    # own top-level projection. Merely using an expense total inside another
    # calculation (for example percentage_spent) does not count.
    #
    # A valid total can be produced directly with SUM(amount), or it can be
    # referenced from a CTE/subquery that already exposed a total-expense
    # column (for example COALESCE(ex.total_expenses, 0) AS total_expenses).
    if output_name == "total_expenses":
        sum_amount = (
            r"sum\s*\(\s*"
            r"(?:[a-z_][a-z0-9_]*\.)?amount"
            r"\s*\)"
        )
        total_reference = (
            r"(?:[a-z_][a-z0-9_]*\.)?"
            r"(?:total_expenses|total_expense|total_spent|total_spending)"
        )

        total_sources = (
            sum_amount,
            total_reference,
        )

        standalone_patterns: list[str] = []
        for source in total_sources:
            standalone_patterns.extend(
                (
                    rf"{source}",
                    rf"coalesce\s*\(\s*{source}\s*,\s*0(?:\.0+)?\s*\)",
                    rf"round\s*\(\s*{source}\s*,\s*\d+\s*\)",
                    rf"round\s*\(\s*coalesce\s*\(\s*{source}\s*,\s*0(?:\.0+)?\s*\)\s*,\s*\d+\s*\)",
                )
            )

        for expression in split_select_expressions(raw_select_clause):
            normalized_expression = normalize_text(expression)

            # Remove only the projection alias. The remaining expression must
            # itself be an expense-total expression/reference. This prevents
            # SUM(amount) buried inside percentage_spent from satisfying the
            # separate total_expenses output requirement.
            normalized_expression = re.sub(
                r"\s+as\s+[a-z_][a-z0-9_]*$",
                "",
                normalized_expression,
            ).strip()
            normalized_expression = re.sub(
                r"\s+(?:total_expenses|total_expense|total_spent|total_spending)$",
                "",
                normalized_expression,
            ).strip()

            if any(
                re.fullmatch(pattern, normalized_expression)
                for pattern in standalone_patterns
            ):
                return True

        return False

    # Accept qualified raw columns and SELECT DISTINCT qualified columns for
    # ordinary outputs.  Derived total_expenses is handled above so a mere
    # reference inside another calculation cannot satisfy it accidentally.
    if re.search(
        rf"\b(?:[a-z_][a-z0-9_]*\.)?{re.escape(output_name)}\b",
        select_clause,
    ):
        return True

    if output_name == "percentage_spent":
        # The final SELECT can reference percentage_spent calculated inside a
        # CTE, or it can calculate the ratio directly.
        if re.search(r"\bpercentage_spent\b", select_clause):
            return True
        return sql_has_correct_budget_percentage_expression(select_clause)

    return bool(
        re.search(
            rf"\bas\s+{re.escape(output_name)}\b",
            select_clause,
        )
    )


def detect_direct_requested_output_columns(
    question: str,
) -> set[str]:
    """Return fields explicitly requested for display, excluding WHERE filters.

    The previous implementation scanned the whole question. That incorrectly
    turned ``expense date`` into an additional ``amount`` output (because the
    word ``expense`` was present) and turned ``vendor id = 6`` into
    ``vendor_name``. The shared projection parser examines only the direct
    answer-field scope before WHOSE/WHERE and uses explicit field aliases.

    Keep a validator-side EPC identifier safeguard as well.  This specifically
    protects the material -> PO item -> PO -> project -> vendor query family
    from the old extra-column bug even while the broader intent parser evolves.
    """

    from app.database.project_profile import is_wrench_schema
    if is_wrench_schema():
        return set(build_question_intent(question).required_output_columns)


    requested = set(
        detect_direct_projection_columns(question)
    )

    direct_scope = normalize_text(
        _direct_output_scope(question).replace("_", " ")
    )

    epc_identifier_outputs = (
        ("material id", "material_id"),
        ("material name", "material_name"),
        ("po item id", "po_item_id"),
        ("purchase order item id", "po_item_id"),
        ("po id", "po_id"),
        ("purchase order id", "po_id"),
        ("po number", "po_number"),
        ("purchase order number", "po_number"),
        ("project id", "project_id"),
        ("project name", "project_name"),
        ("vendor id", "vendor_id"),
        ("vendor name", "vendor_name"),
    )

    for phrase, column_name in epc_identifier_outputs:
        if re.search(
            rf"\b{re.escape(phrase)}\b",
            direct_scope,
            flags=re.IGNORECASE,
        ):
            requested.add(column_name)

    return requested



def validate_project_expense_vendor_projection(
    sql: str,
    question: str,
) -> list[str]:
    """Check the selective project/expense/vendor filter contract.

    Any SQL formulation is accepted when it:
    - returns exactly the requested output columns, in the requested order;
    - filters project_id, the expense amount and vendor_id with the grounded
      values;
    - does not multiply expense rows through purchase_orders (use EXISTS/IN,
      or DISTINCT/GROUP BY when purchase_orders is joined directly).
    """

    intent = build_question_intent(question)
    outputs = list(
        intent.requested_output_order
        or sorted(intent.required_output_columns)
    )

    contract_error = (
        "This question has a selective output contract. project_id, expense "
        "amount and vendor_id are filters only; they must not automatically "
        "become output columns or force project_name/vendor_name. Required "
        "outputs: "
        + ", ".join(outputs)
        + ". Use project_expenses -> projects for the requested fields and "
        "an EXISTS check over purchase_orders.vendor_id for the vendor filter."
    )

    if not (
        intent.bundle_project_id
        and intent.bundle_expense_amount
        and intent.bundle_vendor_id
        and outputs
    ):
        return [
            "The selective project/expense/vendor contract could not be "
            "grounded from the question."
        ]

    parsed = _parse_single_sqlite_statement(sql)
    if not isinstance(parsed, exp.Select):
        return [contract_error]

    errors: list[str] = []

    selected: list[str] = []
    for item in parsed.expressions:
        inner = item.this if isinstance(item, exp.Alias) else item
        if isinstance(inner, exp.Column):
            selected.append(inner.name.casefold())
        else:
            selected.append(item.alias_or_name.casefold())

    if selected != [column.casefold() for column in outputs]:
        errors.append(
            contract_error
            + " The SELECT list returns: "
            + ", ".join(selected)
            + "."
        )

    all_equalities: list[tuple[str, exp.Expression]] = []
    for select in parsed.find_all(exp.Select):
        all_equalities.extend(_where_equalities(select))

    required_filters = (
        ("project_id", intent.bundle_project_id),
        ("amount", intent.bundle_expense_amount),
        ("vendor_id", intent.bundle_vendor_id),
    )
    for column, value in required_filters:
        if not any(
            name == column and _literal_matches(compared, value)
            for name, compared in all_equalities
        ):
            errors.append(f"Missing required filter {column} = {value}.")

    outer_tables = _outer_table_names(parsed)
    grain_protected = bool(
        parsed.args.get("distinct") or parsed.args.get("group")
    )
    if "purchase_orders" in outer_tables and not grain_protected:
        errors.append(
            "purchase_orders is joined directly, so several matching purchase "
            "orders duplicate each expense row. Use EXISTS over purchase_orders "
            "for the vendor filter."
        )

    if "project_expenses" not in outer_tables:
        errors.append(
            "The requested expense rows must come from project_expenses."
        )

    return errors


def _schema_column_names_for_table(
    table_name: str,
) -> set[str]:
    """Return the current SQLite column names for one trusted schema table."""

    try:
        columns = get_table_columns(table_name)
    except Exception:
        return set()

    return {
        str(column.get("column_name", "")).strip().lower()
        for column in columns
        if str(column.get("column_name", "")).strip()
    }


def selects_complete_table_row(
    sql: str,
    table_name: str,
) -> bool:
    """Return True when the FINAL SELECT exposes every column of table_name.

    Accepted shapes include:

        SELECT * FROM vendors ...
        SELECT vendors.* FROM vendors ...
        SELECT v.* FROM vendors AS v ...
        SELECT vendor_id, vendor_name, ...every remaining vendor column...

    An unqualified ``*`` is accepted only when the SQL references that single
    base table.  For joined queries the model must use ``table.*`` / ``alias.*``
    or explicitly list the target table's columns, otherwise unrelated joined
    columns would leak into an ``all details`` answer.
    """

    table_name = table_name.strip().lower()
    if not table_name:
        return False

    select_clause = extract_select_clause(sql)
    if not select_clause:
        return False

    expressions = [
        normalize_text(expression)
        for expression in split_select_expressions(select_clause)
    ]

    referenced_tables = extract_referenced_tables(sql)

    # SELECT * is a complete target-table row only when there is no second base
    # table whose columns would also be exposed by the wildcard.
    if "*" in expressions and referenced_tables == {table_name}:
        return True

    aliases = extract_table_aliases(sql)
    valid_qualifiers = {
        qualifier.lower()
        for qualifier, base_table in aliases.items()
        if base_table.lower() == table_name
    }
    valid_qualifiers.add(table_name)

    # SELECT vendors.* / SELECT v.*
    if any(
        f"{qualifier}.*" in expressions
        for qualifier in valid_qualifiers
    ):
        return True

    required_columns = _schema_column_names_for_table(table_name)
    if not required_columns:
        return False

    # Count only raw final-output columns that can belong to the requested
    # table. Qualified columns from another joined table do not satisfy the
    # target-table completeness contract.
    selected_target_columns: set[str] = set()

    for expression in split_select_expressions(select_clause):
        normalized = normalize_select_expression(expression)

        # Remove SQLite's optional alias-without-AS form for a raw column.
        # ``col alias`` and ``t.col alias`` are both valid SQLite syntax.
        normalized = re.sub(
            r"\s+[a-z_][a-z0-9_]*$",
            "",
            normalized,
        ).strip()

        match = re.fullmatch(
            r"(?:(?P<qualifier>[a-z_][a-z0-9_]*)\.)?"
            r"(?P<column>[a-z_][a-z0-9_]*)",
            normalized,
        )
        if match is None:
            continue

        qualifier = match.group("qualifier")
        column = match.group("column").lower()

        if column not in required_columns:
            continue

        if qualifier is None or qualifier.lower() in valid_qualifiers:
            selected_target_columns.add(column)

    return required_columns.issubset(selected_target_columns)


def _scope_prefixed_output_alias_satisfies(
    sql: str,
    output_name: str,
) -> bool:
    """Accept final-result aliases such as project_material_name.

    This is CTE-aware: SELECT * FROM a scope-tagged CTE is resolved to the
    CTE's exposed output columns before checking the suffix.
    """

    wanted = output_name.lower()
    return any(
        column != wanted and column.endswith("_" + wanted)
        for column in _final_result_column_names(sql)
    )


def validate_required_output_columns(
    sql: str,
    question: str,
    identified_values: str | None = None,
) -> list[str]:
    """Ensure required answer fields and strict wildcard semantics are met."""

    intent = build_question_intent(question)
    required_outputs = set(intent.required_output_columns)

    required_outputs.update(
        detect_direct_requested_output_columns(question)
    )

    if not intent.require_aggregate_ranking:
        required_outputs.update(
            detect_required_identifier_columns(question)
        )

    errors: list[str] = []
    wildcard_satisfied = False
    wildcard_tables: set[str] = set()
    wildcard_table_columns: set[str] = set()

    if intent.require_full_row_wildcard:
        wildcard_tables = infer_full_row_wildcard_tables(
            question=question,
            identified_values=identified_values,
            sql=sql,
        )

        if not wildcard_tables:
            errors.append(
                "The user requested all details / all values / all information, "
                "but the target table could not be resolved from the question, "
                "grounded filters, or SQL/schema ownership. A partial SELECT is "
                "not allowed for this request."
            )
        else:
            for table_name in wildcard_tables:
                wildcard_table_columns.update(
                    _schema_column_names_for_table(table_name)
                )

            wildcard_satisfied = selects_required_wildcards(
                sql=sql,
                table_names=wildcard_tables,
            )

            if not wildcard_satisfied:
                if len(wildcard_tables) > 1:
                    ordered_tables = sorted(wildcard_tables)
                    expected = ", ".join(
                        f"{table}.*" for table in ordered_tables
                    )
                    errors.append(
                        "The user requested all values/details from multiple "
                        "tables: "
                        + ", ".join(ordered_tables)
                        + ". The final SELECT MUST include a qualified wildcard "
                        "for EVERY requested table, for example SELECT "
                        + expected
                        + " (or equivalent aliases). Returning only one table's "
                        "wildcard, using unqualified SELECT *, manually enumerating "
                        "columns, or returning a subset is invalid."
                    )
                else:
                    wildcard_table = next(iter(wildcard_tables))
                    errors.append(
                        "The user requested all details / all values / all "
                        f"information for {wildcard_table}. The final SELECT MUST "
                        "use wildcard projection (*, target_table.*, or "
                        "target_alias.*). Manually enumerating columns or returning "
                        "only a subset is invalid."
                    )

    elif intent.required_full_row_table is not None:
        wildcard_tables = {intent.required_full_row_table}
        wildcard_table_columns = _schema_column_names_for_table(
            intent.required_full_row_table
        )
        wildcard_satisfied = selects_required_wildcards(
            sql=sql,
            table_names=wildcard_tables,
        )
        if not wildcard_satisfied:
            errors.append(
                f"The complete {intent.required_full_row_table} record was "
                "requested. Use wildcard projection rather than manually "
                "enumerating columns."
            )

    if not required_outputs:
        return errors

    select_clause = normalize_text(extract_select_clause(sql))
    if (
        intent.require_project_expense_rows
        and re.fullmatch(
            r"(?:[a-z_][a-z0-9_]*\.)?\*",
            select_clause,
        )
    ):
        return errors

    for output_name in sorted(required_outputs):
        if wildcard_satisfied and output_name in wildcard_table_columns:
            continue

        if _select_expression_satisfies_output(sql, output_name):
            continue

        if (
            intent.require_scoped_relationship_integrity
            and _scope_prefixed_output_alias_satisfies(
                sql,
                output_name,
            )
        ):
            continue

        errors.append(
            "The SELECT list is missing a required output: "
            f"{output_name}."
        )

    return errors


def extract_cte_names(
    sql: str,
) -> set[str]:
    """Return names declared by WITH ... AS (...) clauses."""

    normalized_sql = normalize_text(sql)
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

    normalized_sql = normalize_text(sql)
    matches = re.findall(
        r"\b(?:from|join)\s+([a-z_][a-z0-9_]*)",
        normalized_sql,
        flags=re.IGNORECASE,
    )
    cte_names = extract_cte_names(sql)
    return {table.lower() for table in matches if table.lower() not in cte_names}


def detect_required_topic_tables(
    question: str,
) -> set[str]:
    """
    Infer EPC topic tables directly from the current question.

    This acts as a deterministic guardrail against stale-pattern
    hallucinations such as answering an expense question with
    an active-projects query.
    """

    from app.database.project_profile import is_wrench_schema, mentioned_tables
    if is_wrench_schema():
        return mentioned_tables(question)


    q = normalize_text(question)
    required: set[str] = set()

    if re.search(
        r"\b(expense|expenses|spending|spent|expenditure)\b",
        q,
    ):
        required.add("project_expenses")

    if re.search(r"\b(material|materials)\b", q):
        required.add("materials")

        if re.search(
            r"\b(deliver|delivered|delivery|deliveries|late|delayed)\b",
            q,
        ):
            required.add("material_deliveries")

    if re.search(r"\b(vendor|vendors)\b", q):
        required.add("vendors")

    po_vendor_alias = bool(
        re.search(r"\bpurchase\s+orders?\b", q)
        and re.search(
            r"\b(contractor\s*/\s*vendor|contractor/vendor|vendors?|suppliers?)\b",
            q,
        )
    )

    if re.search(r"\b(contractor|contractors)\b", q) and not po_vendor_alias:
        required.add("contractors")

    if re.search(
        r"\b(construction activity|construction activities|activity|activities)\b",
        q,
    ):
        required.add("construction_activities")

    if re.search(r"\b(milestone|milestones)\b", q):
        required.add("project_milestones")

    if re.search(
        r"\b(purchase order|purchase orders)\b",
        q,
    ):
        required.add("purchase_orders")

    if (
        re.search(r"\b(project|projects)\b", q)
        and not re.search(
            r"\bproject expenses?\b",
            q,
        )
    ):
        required.add("projects")

    return required


def validate_question_topic_alignment(
    sql: str,
    question: str,
) -> list[str]:
    """
    Ensure SQL uses tables matching the current EPC topic.
    """

    intent = build_question_intent(question)

    # Generic aggregate-ranking questions are already resolved to a
    # schema-grounded metric source by question_intent.py.  Use that contract
    # instead of re-inferring every table from surface wording.
    #
    # Example:
    #   "Which material has the largest total ordered quantity across all
    #    purchase orders?"
    #
    # The metric lives in purchase_order_items.  purchase_orders is optional
    # because no header-level PO attribute is needed.  The old lexical topic
    # guard incorrectly required purchase_orders merely because those words
    # appeared in the question.
    if intent.require_aggregate_ranking:
        required_tables = set(intent.required_tables)
    else:
        required_tables = (
            detect_required_topic_tables(
                question
            )
        )

    if not required_tables:
        return []

    sql_lower = normalize_text(sql)
    referenced_tables = (
        extract_referenced_tables(
            sql
        )
    )

    errors: list[str] = []

    for table in sorted(required_tables):
        if (
            table not in referenced_tables
            and not re.search(
                rf"\b{re.escape(table)}\b",
                sql_lower,
            )
        ):
            errors.append(
                (
                    "The SQL does not match the current "
                    "question topic. The question requires "
                    f"data from {table}, but that table is "
                    "not used by the SQL."
                )
            )

    return errors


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

    normalized_sql = normalize_text(sql)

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

    for match in table_pattern.finditer(
        normalized_sql
    ):
        table_name = match.group(1).lower()
        aliases[table_name] = table_name

        tail = normalized_sql[match.end():]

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

    normalized = normalize_text(sql)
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
                    if (
                        index + 1 < len(normalized)
                        and normalized[index + 1] == quote
                    ):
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

        after = normalized[close_paren + 1:]
        alias_match = re.match(
            r"\s*(?:as\s+)?([a-z_][a-z0-9_]*)\b",
            after,
            flags=re.IGNORECASE,
        )

        if alias_match is not None:
            alias = alias_match.group(1).lower()
            subquery = normalized[
                open_paren + 1:close_paren
            ]
            results[alias] = extract_referenced_tables(
                subquery
            )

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

    normalized = normalize_text(sql)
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
        if position < len(normalized) and normalized[position:].lstrip().startswith("("):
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
                        close = index
                        break
                index += 1
            if close >= 0 and re.match(
                r"\s*as\s*\(",
                normalized[close + 1:],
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

        body = normalized[open_paren + 1:close_paren]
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
        live_tables = {
            str(name).lower()
            for name in schema.get("tables", {})
        }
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


def _relation_column_candidates(
    *,
    qualifier: str,
    column: str,
    aliases: dict[str, str],
    schema: dict[str, object],
    cte_sources: dict[str, set[str]],
    derived_sources: dict[str, set[str]],
) -> set[tuple[str, str]]:
    """Resolve a qualified column to every plausible live base-table source."""

    qualifier_key = qualifier.lower()
    column_key = column.lower()
    live_tables = {
        str(name).lower()
        for name in schema.get("tables", {})
    }

    result: set[tuple[str, str]] = set()
    base_name = aliases.get(qualifier_key, qualifier_key)

    if base_name in live_tables:
        result.add((base_name, column_key))
        return result

    source_tables: set[str] = set()
    for key in {qualifier_key, base_name}:
        source_tables.update(cte_sources.get(key, set()))
        source_tables.update(derived_sources.get(key, set()))

    for source_table in source_tables:
        table_info = schema.get("tables", {}).get(source_table, {})
        columns = {
            str(item.get("column_name", "")).strip().lower()
            for item in table_info.get("columns", [])
            if isinstance(item, dict)
        }
        if column_key in columns:
            result.add((source_table, column_key))

    return result


def _candidate_pair_matches_schema(
    left_candidates: set[tuple[str, str]],
    right_candidates: set[tuple[str, str]],
    allowed_pairs: set[
        tuple[
            tuple[str, str],
            tuple[str, str],
        ]
    ],
    *,
    left_qualifier: str,
    right_qualifier: str,
) -> bool:
    """Return True when candidate column sources form a legitimate relation."""

    for left_item in left_candidates:
        for right_item in right_candidates:
            if left_item == right_item:
                # Same table/column through different aliases is a legitimate
                # self-correlation/self-join (e.g. peer rows in the same table).
                if left_qualifier.lower() != right_qualifier.lower():
                    return True
                continue

            if left_item[0] == right_item[0]:
                # Same-table comparisons between different columns are local
                # predicates; they do not prove a cross-table FK join.
                continue

            if (
                (left_item, right_item) in allowed_pairs
                or (right_item, left_item) in allowed_pairs
            ):
                return True

    return False


def _derived_join_matches_schema(
    *,
    qualifier: str,
    column: str,
    other_resolved: tuple[str, str],
    derived_sources: dict[str, set[str]],
    allowed_pairs: set[
        tuple[
            tuple[str, str],
            tuple[str, str],
        ]
    ],
) -> bool:
    """Validate derived_alias.column against any source-table column."""

    sources = derived_sources.get(
        qualifier.lower()
    )

    if not sources:
        return False

    for source_table in sources:
        candidate = (
            source_table.lower(),
            column.lower(),
        )

        if (
            candidate,
            other_resolved,
        ) in allowed_pairs:
            return True

        if (
            other_resolved,
            candidate,
        ) in allowed_pairs:
            return True

    return False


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

    normalized_sql = normalize_text(sql)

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
        for match in pattern.finditer(
            normalized_sql
        )
    ]


def resolve_qualified_column(
    qualifier: str,
    column: str,
    aliases: dict[str, str],
) -> tuple[str, str] | None:
    """
    Resolve an SQL alias-qualified column to a base table.
    """

    base_table = aliases.get(
        qualifier.lower()
    )

    if not base_table:
        return None

    return (
        base_table.lower(),
        column.lower(),
    )



def validate_tautological_column_comparisons(
    sql: str,
) -> list[str]:
    """Reject equality predicates that compare a column with itself."""

    normalized_sql = normalize_text(sql)
    pattern = re.compile(
        r"(?<![a-z0-9_])"
        r"(?P<left>(?:[a-z_][a-z0-9_]*\.)?[a-z_][a-z0-9_]*)"
        r"\s*=\s*"
        r"(?P<right>(?:[a-z_][a-z0-9_]*\.)?[a-z_][a-z0-9_]*)"
        r"(?![a-z0-9_])",
        flags=re.IGNORECASE,
    )

    errors: list[str] = []
    for match in pattern.finditer(normalized_sql):
        left = match.group("left").lower()
        right = match.group("right").lower()
        if left != right:
            continue
        errors.append(
            "Tautological self-comparison is not a valid relational predicate: "
            f"{left} = {right}. A JOIN must compare columns from different "
            "schema-related tables; a WHERE filter must compare a column with "
            "a real value or expression."
        )
    return errors


def _extract_simple_join_on_clauses(
    sql: str,
) -> list[tuple[str, str, str]]:
    """Return (joined_table, joined_qualifier, ON-clause) for simple base joins."""

    normalized_sql = normalize_text(sql)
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
        "on", "where", "group", "order", "having", "limit", "join",
        "left", "right", "inner", "outer", "cross", "union", "except",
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


def validate_join_on_clause_coverage(
    sql: str,
) -> list[str]:
    """Ensure every LIVE base table introduced by JOIN is relationally connected.

    CTE/derived aliases are resolved back to their live source tables, so valid
    joins such as ``peer_activity.contractor_id = contractors.contractor_id`` are
    not rejected merely because ``peer_activity`` itself is not a schema table.
    """

    try:
        schema = read_database_schema()
    except Exception:
        return []

    live_tables = {
        str(name).lower()
        for name in schema.get("tables", {})
    }
    allowed_pairs = get_allowed_join_pairs(schema)
    aliases = extract_table_aliases(sql)
    cte_sources = extract_cte_relation_sources(sql)
    derived_sources = extract_derived_relation_sources(sql)
    errors: list[str] = []

    for joined_table, joined_qualifier, on_clause in _extract_simple_join_on_clauses(sql):
        if joined_table not in live_tables:
            # CTE / derived relation. Its internal base-table joins and any
            # live-table joins against it are validated through lineage below.
            continue

        connected = False
        for left, right in extract_qualified_column_equalities(on_clause):
            left_candidates = _relation_column_candidates(
                qualifier=left[0],
                column=left[1],
                aliases=aliases,
                schema=schema,
                cte_sources=cte_sources,
                derived_sources=derived_sources,
            )
            right_candidates = _relation_column_candidates(
                qualifier=right[0],
                column=right[1],
                aliases=aliases,
                schema=schema,
                cte_sources=cte_sources,
                derived_sources=derived_sources,
            )

            if not left_candidates or not right_candidates:
                continue

            # The joined live table must participate on at least one side.
            if not (
                any(item[0] == joined_table for item in left_candidates)
                or any(item[0] == joined_table for item in right_candidates)
            ):
                continue

            if _candidate_pair_matches_schema(
                left_candidates,
                right_candidates,
                allowed_pairs,
                left_qualifier=left[0],
                right_qualifier=right[0],
            ):
                connected = True
                break

        if not connected:
            errors.append(
                "JOIN coverage error: table "
                f"{joined_table} is introduced by JOIN, but its ON clause does "
                "not connect that table to another live relation through a "
                "schema-declared foreign key or valid CTE/derived-table lineage. "
                "The ON clause was: "
                f"{on_clause}."
            )

    return errors


def validate_join_relationships(
    sql: str,
) -> list[str]:
    """Reject unsupported column-to-column relationships.

    Live base tables are checked against SQLite foreign keys. CTEs and derived
    subqueries are resolved to their live source tables before the check. This
    preserves strict FK grounding without falsely rejecting legitimate CTE
    repairs or peer self-correlations.
    """

    referenced_tables = extract_referenced_tables(sql)
    if len(referenced_tables) <= 1:
        return []

    equalities = extract_qualified_column_equalities(sql)
    if not equalities:
        return [
            "The SQL references multiple tables but does not contain a "
            "qualified column-to-column relationship that can be validated "
            "against the database foreign keys."
        ]

    try:
        schema = read_database_schema()
    except Exception:
        return []

    allowed_pairs = get_allowed_join_pairs(schema)
    aliases = extract_table_aliases(sql)
    cte_sources = extract_cte_relation_sources(sql)
    derived_sources = extract_derived_relation_sources(sql)

    errors: list[str] = []
    valid_join_count = 0

    for left, right in equalities:
        left_candidates = _relation_column_candidates(
            qualifier=left[0],
            column=left[1],
            aliases=aliases,
            schema=schema,
            cte_sources=cte_sources,
            derived_sources=derived_sources,
        )
        right_candidates = _relation_column_candidates(
            qualifier=right[0],
            column=right[1],
            aliases=aliases,
            schema=schema,
            cte_sources=cte_sources,
            derived_sources=derived_sources,
        )

        # Unresolved qualifiers are handled by the existing ownership/SQLite
        # validation. Do not fabricate a relationship error here.
        if not left_candidates or not right_candidates:
            continue

        if _candidate_pair_matches_schema(
            left_candidates,
            right_candidates,
            allowed_pairs,
            left_qualifier=left[0],
            right_qualifier=right[0],
        ):
            valid_join_count += 1
            continue

        # Same live table through the exact same qualifier/column is a true
        # tautology. Different aliases are handled as valid self-correlation by
        # _candidate_pair_matches_schema().
        if (
            left[0].lower() == right[0].lower()
            and left[1].lower() == right[1].lower()
        ):
            errors.append(
                "Tautological self-comparison is not a valid JOIN relationship: "
                f"{left[0]}.{left[1]} = {right[0]}.{right[1]}."
            )
            continue

        left_text = ", ".join(
            f"{table}.{column}"
            for table, column in sorted(left_candidates)
        )
        right_text = ", ".join(
            f"{table}.{column}"
            for table, column in sorted(right_candidates)
        )
        errors.append(
            "Invalid JOIN relationship: no schema-declared foreign-key "
            "relationship supports "
            f"{left[0]}.{left[1]} = {right[0]}.{right[1]}. "
            f"Resolved left source(s): {left_text or 'unknown'}; "
            f"resolved right source(s): {right_text or 'unknown'}. "
            "Use the real schema path and required bridge tables."
        )

    if not errors and valid_join_count == 0:
        errors.append(
            "The SQL references multiple tables, but no validated "
            "foreign-key/lineage relationship connects them."
        )

    return errors


def detect_required_aggregation(
    question: str,
) -> tuple[str, str | None] | None:
    """
    Detect unambiguous aggregation requirements.
    """

    q = normalize_text(question)

    expense_topic = bool(
        re.search(
            (
                r"\b(expense|expenses|spent|spending|"
                r"expenditure|cost|costs|money)\b"
            ),
            q,
        )
    )

    project_topic = bool(
        re.search(
            r"\b(project|projects)\b",
            q,
        )
    )

    total_spending_intent = bool(
        expense_topic
        and (
            re.search(
                r"\b(total|sum|overall)\b",
                q,
            )
            or re.search(
                r"\bhow much\b.*\bspent\b",
                q,
            )
            or (
                project_topic
                and re.search(
                    r"\b(most|highest|largest|greatest|least|lowest|smallest)\b",
                    q,
                )
            )
        )
    )

    if total_spending_intent:
        return ("sum", "amount")

    if re.search(
        r"\b(how many|number of|count of|count)\b",
        q,
    ):
        return ("count", None)

    if re.search(
        r"\b(average|avg|mean)\b",
        q,
    ):
        return ("avg", None)

    return None


def validate_required_aggregation(
    sql: str,
    question: str,
) -> list[str]:
    """
    Require the aggregate function and target column implied by
    the user question.
    """

    requirement = (
        detect_required_aggregation(
            question
        )
    )

    if requirement is None:
        return []

    function_name, required_column = (
        requirement
    )

    normalized_sql = normalize_text(
        sql
    )

    if not re.search(
        rf"\b{re.escape(function_name)}\s*\(",
        normalized_sql,
    ):
        return [
            (
                "The SQL is missing the aggregation "
                "required by the question: "
                f"{function_name.upper()}(...)."
            )
        ]

    if required_column is not None:
        aggregate_match = re.search(
            (
                rf"\b{re.escape(function_name)}\s*\("
                r"\s*(?:[a-z_][a-z0-9_]*\.)?"
                rf"{re.escape(required_column)}\s*\)"
            ),
            normalized_sql,
        )

        if not aggregate_match:
            return [
                (
                    "The SQL uses the wrong aggregation target. "
                    "The question requires "
                    f"{function_name.upper()}"
                    f"({required_column})."
                )
            ]

    return []


def detect_project_spending_shape(question: str) -> str | None:
    """Read the upstream aggregation/ranking contract; never reinterpret words."""
    intent=build_question_intent(question)
    if intent.rank_by_budget_percentage or intent.require_separate_po_expense_preaggregation:
        return None
    if intent.require_left_join_project_expenses and intent.require_group_by_project:
        return "per_project_total"
    if intent.order_by == "total_expenses" and intent.limit == 1:
        return "highest_total" if intent.order_direction == "DESC" else "lowest_total"
    return None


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
        flags=(
            re.IGNORECASE
            | re.DOTALL
        ),
    )

    if not match:
        return ""

    return match.group(1).strip()


def validate_project_spending_aggregation_shape(
    sql: str,
    question: str,
) -> list[str]:
    """
    Validate the full semantic structure for project-spending
    questions.

    This prevents:
      - one grand total when the user asked for each project;
      - MAX(single expense) when the user asked for total spent;
      - ORDER BY individual expense for "spent the most".
    """

    shape = detect_project_spending_shape(
        question
    )

    if shape is None:
        return []

    normalized_sql = normalize_text(
        sql
    )

    errors: list[str] = []

    has_sum_amount = bool(
        re.search(
            (
                r"\bsum\s*\(\s*"
                r"(?:[a-z_][a-z0-9_]*\.)?"
                r"amount\s*\)"
            ),
            normalized_sql,
        )
    )

    if not has_sum_amount:
        errors.append(
            (
                "Project spending must be calculated with "
                "SUM(project_expenses.amount), not an individual "
                "expense value or MAX(amount)."
            )
        )

    group_by_clause = normalize_text(
        extract_group_by_clause(
            sql
        )
    )

    if not group_by_clause:
        errors.append(
            (
                "The question requires project-level aggregation, "
                "but SQL is missing GROUP BY."
            )
        )
    else:
        groups_by_project = bool(
            re.search(
                (
                    r"\b(?:projects\.)?"
                    r"(?:project_id|project_name)\b"
                ),
                group_by_clause,
            )
            or re.search(
                r"\bproject_expenses\.project_id\b",
                group_by_clause,
            )
        )

        if not groups_by_project:
            errors.append(
                (
                    "GROUP BY does not group results by project. "
                    "Group by a project identifier/name."
                )
            )

    select_clause = normalize_text(
        extract_select_clause(
            sql
        )
    )

    identifies_project = bool(
        re.search(
            (
                r"\b(?:projects\.)?"
                r"(?:project_name|project_id)\b"
            ),
            select_clause,
        )
        or re.search(
            r"\bproject_expenses\.project_id\b",
            select_clause,
        )
    )

    if not identifies_project:
        errors.append(
            (
                "The SELECT list does not identify which project "
                "each aggregated spending result belongs to."
            )
        )

    if shape in {
        "highest_total",
        "lowest_total",
    }:
        order_by_clause = normalize_text(
            extract_order_by_clause(
                sql
            )
        )

        if not order_by_clause:
            errors.append(
                (
                    "The ranked total-spending question requires "
                    "ORDER BY on the aggregated total."
                )
            )
        else:
            orders_by_aggregate = bool(
                re.search(
                    (
                        r"\bsum\s*\(\s*"
                        r"(?:[a-z_][a-z0-9_]*\.)?"
                        r"amount\s*\)"
                    ),
                    order_by_clause,
                )
                or re.search(
                    (
                        r"\b(total_spent|total_spending|"
                        r"total_expense|total_expenses|"
                        r"total_amount)\b"
                    ),
                    order_by_clause,
                )
            )

            if not orders_by_aggregate:
                errors.append(
                    (
                        "ORDER BY must rank the aggregated total "
                        "spending, not an individual expense row."
                    )
                )

            required_direction = (
                "desc"
                if shape == "highest_total"
                else "asc"
            )

            if not re.search(
                rf"\b{required_direction}\b",
                order_by_clause,
            ):
                errors.append(
                    (
                        "The aggregate ranking uses the wrong "
                        f"direction; expected "
                        f"{required_direction.upper()}."
                    )
                )

        if not (
            re.search(r"\blimit\s+1\b", normalized_sql)
            or re.search(r"\b(?:expense_rank|project_rank|rn)\s*=\s*1\b", normalized_sql)
        ):
            errors.append(
                (
                    "The question asks for one ranked project, so SQL must use "
                    "LIMIT 1 or an equivalent rank = 1 condition."
                )
            )

    return errors

def detect_relative_time_requirement(
    question: str,
) -> str | None:
    """
    Detect relative calendar periods needing SQL date
    filtering.
    """

    q = normalize_text(question)

    if re.search(
        r"\b(last month|previous month)\b",
        q,
    ):
        return "last_month"

    if re.search(
        r"\b(this month|current month)\b",
        q,
    ):
        return "this_month"

    return None


def validate_relative_time_filter(
    sql: str,
    question: str,
) -> list[str]:
    """
    Validate supported relative-time filtering.

    For expense questions, expense_date is the date column
    in project_expenses.
    """

    requirement = (
        detect_relative_time_requirement(
            question
        )
    )

    if requirement is None:
        return []

    q = normalize_text(question)
    normalized_sql = normalize_text(
        sql
    )

    date_column: str | None = None

    if re.search(
        r"\b(expense|expenses|spending|expenditure)\b",
        q,
    ):
        date_column = "expense_date"

    if date_column is None:
        return []

    errors: list[str] = []

    if not re.search(
        (
            rf"\b(?:[a-z_][a-z0-9_]*\.)?"
            rf"{re.escape(date_column)}\b"
        ),
        normalized_sql,
    ):
        errors.append(
            (
                "The SQL is missing the date column "
                "required for the relative-time request: "
                f"{date_column}."
            )
        )

    if "where" not in normalized_sql:
        errors.append(
            (
                "The SQL is missing a WHERE clause "
                "for the requested time period."
            )
        )

    if requirement == "last_month":
        has_dynamic_now = bool(
            re.search(
                (
                    r"\b(?:date|datetime|strftime)\s*"
                    r"\([^)]*['\"]now['\"]"
                ),
                normalized_sql,
            )
        )

        has_previous_month_logic = (
            "-1 month" in normalized_sql
            or "-1 months" in normalized_sql
        )

        if not (
            has_dynamic_now
            and has_previous_month_logic
        ):
            errors.append(
                (
                    "The SQL does not implement "
                    "'last month' as a dynamic "
                    "previous-calendar-month date filter."
                )
            )

    elif requirement == "this_month":
        has_dynamic_now = bool(
            re.search(
                (
                    r"\b(?:date|datetime|strftime)\s*"
                    r"\([^)]*['\"]now['\"]"
                ),
                normalized_sql,
            )
        )

        if not has_dynamic_now:
            errors.append(
                (
                    "The SQL does not implement "
                    "'this month' with a dynamic "
                    "current-date expression."
                )
            )

    return errors


def validate_forbidden_unrequested_active_filter(
    sql: str,
    question: str,
) -> list[str]:
    """
    Reject the recurring stale-pattern hallucination where
    an unrelated question is answered with Active projects.
    """

    q = normalize_text(question)
    normalized_sql = normalize_text(
        sql
    )

    active_requested = bool(
        re.search(
            r"\b(active|ongoing|current active)\b",
            q,
        )
        or re.search(
            r"\bcurrent\s+(?:epc\s+)?projects?\b",
            q,
        )
    )

    has_active_project_filter = bool(
        re.search(
            (
                r"\b(?:projects\.)?"
                r"project_status\s*=\s*"
                r"['\"]active['\"]"
            ),
            normalized_sql,
        )
    )

    if (
        has_active_project_filter
        and not active_requested
    ):
        return [
            (
                "The SQL adds "
                "project_status = 'Active', "
                "but the current user question did "
                "not ask for active projects."
            )
        ]

    return []


# Lowest soft-quality score a semantically VALID SQL can receive. Stacked soft
# penalties could otherwise push a valid query to 0.0, which the reward treats
# the same as broken SQL. Hard errors still force 0.0 in validate_sql_semantics().
VALID_SQL_MIN_SCORE = 0.10


def calculate_semantic_quality(
    sql: str,
    question: str,
    identified_values: str | None = None,
) -> tuple[float, list[str]]:
    """
    Calculate a soft semantic quality score from
    VALID_SQL_MIN_SCORE (0.10) to 1.0.

    Hard semantic failures are handled separately by
    validate_sql_semantics(). This function penalizes
    unnecessary but executable SQL.

    Penalties currently target:

    - SELECT * when not necessary;
    - extra raw columns not asked for;
    - extra calculated/derived outputs not asked for;
    - aggregate queries that select a non-aggregate column without
      explicitly grouping that column;
    - duplicate GROUP BY expressions;
    - ORDER BY when the question did not request ordering;
    - ordering by a filter column where every returned row
      has the same value.
    """

    score = 1.0
    warnings: list[str] = []

    selected_columns = (
        extract_simple_selected_columns(
            sql
        )
    )

    selected_column_set = set(
        selected_columns
    )

    requested_columns = (
        detect_explicit_output_columns(
            question
        )
    )
    intent = build_question_intent(question)

    # Keep the soft-quality output contract aligned with the hard validator.
    # Direct answer wording such as:
    #   "Show only the project names and approved budgets."
    # commonly pluralizes raw field names.  The broad legacy detector above
    # does not reliably recognize those plurals, while
    # detect_direct_requested_output_columns() intentionally does.
    #
    # Without this merge, a genuinely requested raw output such as
    # approved_budget can be misclassified as an unnecessary column and
    # incorrectly receive the standard -0.12 extra-column penalty.
    requested_columns.update(
        detect_direct_requested_output_columns(
            question
        )
    )

    # The deterministic intent contract may recognize derived/semantic
    # outputs (for example total_expenses, remaining_budget, po_number or
    # delivered_quantity) that the older phrase-to-column mapper does not.
    # Those requested fields must never be penalized as unnecessary.
    requested_columns.update(
        intent.required_output_columns
    )
    if intent.require_exact_direct_projection:
        requested_columns.update(intent.exact_direct_output_columns)

    # Scope-separated UNION results intentionally expose a discriminator so
    # broader parent-level fallback rows cannot be mistaken for entity rows.
    if intent.require_scoped_relationship_integrity:
        requested_columns.add("result_scope")

        # A relationship-scope fallback intentionally renames unsupported
        # entity-specific outputs to their truthful parent scope.  Example:
        #   material_name -> project_material_name
        #   po_number     -> project_po_number
        #
        # These aliases are REQUIRED by the hard scope validator, so treating
        # them as "unrequested extra columns" here is contradictory.  That old
        # contradiction capped otherwise-correct mixed-scope SQL at 0.76/0.80,
        # which in turn made the controller's >=0.95 convergence gate
        # impossible to satisfy and forced all 12 rollouts + recovery.
        _anchors, unsafe_scope_outputs, _safe_scope_outputs = (
            _relationship_scope_requirements(
                question=question,
                identified_values=identified_values,
                sql=sql,
            )
        )
        for output_name, (_owner_table, parent_table) in (
            unsafe_scope_outputs.items()
        ):
            requested_columns.add(
                f"{_scope_label(parent_table)}_{output_name}".lower()
            )

    if intent.require_scoped_anchor_full_details:
        anchors = _anchor_tables_from_identified_values(identified_values)
        if not anchors:
            anchors = _anchor_tables_from_sql(sql)
        for anchor in anchors:
            requested_columns.update(
                _schema_column_names_for_table(anchor)
            )

    # Resolve strict full-row wildcard targets dynamically, including
    # explicitly requested multi-table outputs.
    full_row_wildcard_tables = infer_full_row_wildcard_tables(
        question=question,
        identified_values=identified_values,
        sql=sql,
    )

    for full_row_table in full_row_wildcard_tables:
        requested_columns.update(
            _schema_column_names_for_table(
                full_row_table
            )
        )

    filter_columns = get_filter_columns(
        identified_values
    )

    # For exact selective projection, filter columns are allowed inside SQL but
    # are NOT allowed in the final SELECT. For broader/legacy contracts retain
    # the historical requested+filter allow-list behavior.
    if intent.require_exact_direct_projection:
        allowed_columns = set(intent.exact_direct_output_columns)
    else:
        allowed_columns = (
            requested_columns
            | filter_columns
        )

    if "*" in selected_column_set:
        full_row_wildcard_is_exact = bool(
            full_row_wildcard_tables
            and selects_required_wildcards(
                sql=sql,
                table_names=full_row_wildcard_tables,
            )
        )

        # Scope-separated answers frequently use a final ``SELECT *`` from a
        # deliberately shaped CTE (or aligned scope CTEs).  The hard semantic
        # validators already verify the target-detail columns, parent-scoped
        # aliases and result_scope discriminator.  Penalising that final CTE
        # wildcard by -0.20 was therefore another false quality penalty.
        #
        # Fail closed: the exemption applies only when the RESOLVED final
        # result schema is non-empty and every exposed column is already in
        # the semantic allow-list.  A broad/base-table SELECT * that leaks
        # extra columns still receives the normal penalty.
        resolved_final_columns = _final_result_column_names(sql)
        scoped_cte_wildcard_is_exact = bool(
            (
                intent.require_scoped_relationship_integrity
                or intent.require_scoped_anchor_full_details
            )
            and resolved_final_columns
            and "result_scope" in resolved_final_columns
            and resolved_final_columns.issubset(allowed_columns)
        )

        if (
            not intent.require_project_expense_rows
            and not full_row_wildcard_is_exact
            and not scoped_cte_wildcard_is_exact
        ):
            score -= 0.20

            warnings.append(
                (
                    "SELECT * returns more columns than "
                    "the user explicitly requested."
                )
            )

    else:
        extra_columns = [
            column
            for column in selected_columns
            if (
                allowed_columns
                and column
                not in allowed_columns
            )
        ]

        if extra_columns:
            penalty = min(
                0.12
                * len(extra_columns),
                0.36,
            )

            score -= penalty

            warnings.append(
                (
                    "The query selects unnecessary "
                    "column(s): "
                    + ", ".join(
                        extra_columns
                    )
                    + "."
                )
            )

    # ------------------------------------------------------------
    # Extra calculated/derived FINAL outputs
    # ------------------------------------------------------------
    # The raw-column check above intentionally ignores functions and
    # arithmetic. Inspect their top-level aliases separately so helper
    # calculations required for ranking/filtering can remain internal without
    # being exposed as extra answer fields.
    derived_output_aliases = extract_derived_selected_output_aliases(sql)

    extra_derived_outputs = [
        alias
        for alias in derived_output_aliases
        if (
            requested_columns
            and alias not in requested_columns
        )
    ]

    if extra_derived_outputs:
        penalty = min(
            0.12 * len(extra_derived_outputs),
            0.36,
        )
        score -= penalty

        warnings.append(
            "The query exposes unrequested derived output(s): "
            + ", ".join(extra_derived_outputs)
            + ". These values may be used internally for calculation or "
            "ranking without returning them in the final SELECT."
        )

    # ------------------------------------------------------------
    # Aggregate-query SQL quality (soft, not a hard correctness rule)
    # ------------------------------------------------------------
    # SQLite is permissive about selecting a non-aggregate column that is
    # not explicitly present in GROUP BY.  In this EPC project that can be
    # deterministic when another grouped key functionally identifies the
    # row, but the SQL is less explicit/portable than grouping every selected
    # non-aggregate output.  Apply only a small soft penalty.
    select_clause = extract_select_clause(sql)
    select_expressions = split_select_expressions(select_clause)
    group_by_clause = extract_group_by_clause(sql)
    group_expressions = split_select_expressions(group_by_clause)

    has_aggregate_expression = any(
        re.search(
            r"\b(?:count|sum|avg|min|max|group_concat|total)\s*\(",
            normalize_text(expression),
        )
        for expression in select_expressions
    )

    if has_aggregate_expression and group_expressions:
        normalized_group_expressions = [
            normalize_select_expression(expression)
            for expression in group_expressions
        ]

        # Duplicate GROUP BY expressions add no information and make two
        # otherwise equivalent candidates unnecessarily verbose.
        duplicate_group_count = (
            len(normalized_group_expressions)
            - len(set(normalized_group_expressions))
        )
        if duplicate_group_count > 0:
            penalty = min(0.02 * duplicate_group_count, 0.15)
            score -= penalty
            warnings.append(
                "The GROUP BY clause repeats an expression that is already grouped."
            )

        grouped_qualified = set(normalized_group_expressions)
        grouped_bare = {
            strip_table_qualifier(expression)
            for expression in normalized_group_expressions
        }

        ungrouped_selected_columns: list[str] = []

        for expression in select_expressions:
            normalized_expression = normalize_select_expression(expression)
            normalized_expression = re.sub(
                r"^distinct\s+",
                "",
                normalized_expression,
            ).strip()

            # Aggregate/arithmetic/CASE expressions are handled by semantic
            # correctness checks elsewhere.  This quality rule only targets
            # obvious raw-column projections.
            if not re.fullmatch(
                r"(?:[a-z_][a-z0-9_]*\.)?[a-z_][a-z0-9_]*",
                normalized_expression,
            ):
                continue

            bare_expression = strip_table_qualifier(normalized_expression)
            if (
                normalized_expression not in grouped_qualified
                and bare_expression not in grouped_bare
            ):
                ungrouped_selected_columns.append(bare_expression)

        if ungrouped_selected_columns:
            # Keep this intentionally small: SQLite can still return a
            # deterministic result when the grouped key functionally
            # determines the selected value.  This is a ranking-quality
            # signal, not a rejection rule.
            penalty = min(
                0.05 * len(set(ungrouped_selected_columns)),
                0.15,
            )
            score -= penalty
            warnings.append(
                "The aggregate query selects non-aggregate column(s) without "
                "explicitly grouping them: "
                + ", ".join(sorted(set(ungrouped_selected_columns)))
                + ". SQLite permits this in some cases, but explicitly grouping "
                "the selected columns is clearer and more portable."
            )

    requested_ordering = (
        detect_requested_ordering(
            question
        )
    )

    order_by_clause = normalize_text(
        extract_order_by_clause(
            sql
        )
    )

    if (
        requested_ordering is None
        and order_by_clause
        and not intent.require_material_delivery_balance
        and not intent.require_aggregate_ranking
    ):
        score -= 0.12

        warnings.append(
            (
                "The query adds ORDER BY even though "
                "the user did not request sorting."
            )
        )

        for filter_column in filter_columns:
            if filter_column in order_by_clause:
                score -= 0.05

                warnings.append(
                    (
                        "The query orders by "
                        f"{filter_column}, but that "
                        "column is already fixed by "
                        "the WHERE filter."
                    )
                )

                break

    return (
        round(
            min(
                max(score, VALID_SQL_MIN_SCORE),
                1.0,
            ),
            6,
        ),
        warnings,
    )




def _sql_has_required_filter(
    sql: str,
    column: str,
    operator: str,
    value: str,
    *,
    value_is_text: bool,
) -> bool:
    normalized_sql = normalize_text(sql)
    bare_column = column.split(".")[-1]
    qualified_column = rf"(?:[a-z_][a-z0-9_]*\.)?{re.escape(bare_column)}"
    operator_pattern = re.escape(operator)

    if value_is_text:
        value_pattern = re.escape(value.lower())
        return bool(
            re.search(
                rf"\b{qualified_column}\s*{operator_pattern}\s*['\"]{value_pattern}['\"]",
                normalized_sql,
                flags=re.IGNORECASE,
            )
        )

    return bool(
        re.search(
            rf"\b{qualified_column}\s*{operator_pattern}\s*{re.escape(value)}\b",
            normalized_sql,
            flags=re.IGNORECASE,
        )
    )


def _validate_contract_tables(sql: str, intent: QuestionIntent) -> list[str]:
    referenced = extract_referenced_tables(sql)
    errors: list[str] = []

    for table in sorted(intent.required_tables):
        if table not in referenced:
            errors.append(
                f"The question-intent contract requires table {table}, but the SQL does not use it."
            )

    if intent.allowed_tables is not None:
        extras = sorted(referenced - intent.allowed_tables)
        if extras:
            errors.append(
                "The SQL adds unrelated table(s) that are not needed for this question: "
                + ", ".join(extras)
                + ". Remove them to avoid row multiplication/fan-out errors."
            )

    return errors


def _validate_contract_filters(sql: str, intent: QuestionIntent) -> list[str]:
    errors: list[str] = []

    for requirement in intent.required_filters:
        entity = next((e for e in intent.entity_filters
                       if e.column == requirement.column.split(".")[-1]
                       and e.raw_text.casefold() == requirement.value.casefold()), None)
        if entity and entity.grounding_status == "grounded":
            from dataclasses import replace
            requirement = replace(requirement, column=entity.qualified_column, value=entity.canonical_value)
        if not _sql_has_required_filter(
            sql,
            requirement.column,
            requirement.operator,
            requirement.value,
            value_is_text=requirement.value_is_text,
        ):
            errors.append(
                "The SQL is missing the required grounded filter: "
                + requirement.to_sql_hint()
                + "."
            )

    if intent.forbid_unrequested_entity_name_filters:
        where_clause = normalize_text(extract_where_clause(sql))
        if re.search(
            r"\b(project_name|vendor_name|material_name|activity_name|milestone_name)\s*=\s*['\"]",
            where_clause,
        ):
            errors.append(
                "The SQL invents an entity-name filter even though the user did not request a specific entity."
            )

    if intent.forbid_unrequested_filters:
        where_clause = normalize_text(extract_where_clause(sql))
        has_having = re.search(r"\bhaving\b", normalize_text(sql)) is not None
        if where_clause or has_having:
            errors.append(
                "The user requested all rows without a filter, but the SQL adds a WHERE/HAVING condition."
            )

    return errors


def _validate_contract_expense_aggregation(sql: str, intent: QuestionIntent) -> list[str]:
    errors: list[str] = []
    normalized_sql = normalize_text(sql)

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
        group_clause = normalize_text(extract_group_by_clause(sql))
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
    entity_info = _aggregate_rank_entity_table_and_id(
        intent.aggregate_rank_entity
    )
    source_table = (
        intent.aggregate_rank_source_table or ""
    ).lower()

    if entity_info is None or not source_table:
        return False

    entity_table, entity_id = entity_info
    normalized = normalize_text(sql)

    # A correlated scalar aggregate requires at least an outer SELECT and one
    # nested SELECT.
    if normalized.count("select") < 2:
        return False

    aggregate_pattern = _aggregate_expression_pattern(intent)
    if (
        aggregate_pattern is None
        or re.search(aggregate_pattern, normalized) is None
    ):
        return False

    # The source relation must be nested rather than raw-joined into the outer
    # entity query. This prevents a GROUP-BY-free raw join from being accepted.
    outer_sql = normalize_text(
        _top_level_sql_skeleton(sql)
    )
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
            if (
                re.search(
                    rf"{unqualified_source}\s*=\s*{target_ref}\b",
                    normalized,
                )
                or re.search(
                    rf"\b{target_ref}\s*=\s*{unqualified_source}",
                    normalized,
                )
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
        normalized_expression = normalize_text(expression)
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
    normalized_sql = normalize_text(sql)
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

    normalized = normalize_text(sql)
    errors: list[str] = []
    aggregate_pattern = _aggregate_expression_pattern(intent)

    if aggregate_pattern is None:
        return [
            "The aggregate-ranking intent is incomplete and cannot be validated."
        ]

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
    group_clause = normalize_text(
        extract_group_by_clause(sql)
    )
    group_columns = _aggregate_rank_entity_group_columns(
        intent.aggregate_rank_entity
    )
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
    correlated_entity_aggregate = (
        _aggregate_rank_uses_correlated_subquery(
            sql,
            intent,
        )
    )

    if not (
        groups_by_target
        or correlated_entity_aggregate
    ):
        errors.append(
            "The aggregate ranking must compute the requested metric at the "
            f"{intent.aggregate_rank_entity or 'entity'} grain. Use GROUP BY "
            "the target entity, a preaggregated relation grouped by that entity, "
            "or an equivalent correlated aggregate subquery."
        )

    order_clause = normalize_text(
        extract_order_by_clause(sql)
    )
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
        required_direction = (
            intent.aggregate_rank_direction
            or "DESC"
        ).lower()
        if not re.search(
            rf"\b{re.escape(required_direction)}\b",
            order_clause,
        ):
            errors.append(
                "The aggregate ranking uses the wrong direction; expected "
                f"{required_direction.upper()}."
            )

    # Singular highest/lowest ranking requests intentionally select one row.
    top_level = normalize_text(
        _top_level_sql_skeleton(sql)
    )
    if not re.search(r"\blimit\s+1\b", top_level):
        errors.append(
            "The aggregate-ranking question asks for one top entity, so the "
            "final query must use LIMIT 1."
        )

    # Guard the observed class of COUNT mistakes generically: an identifier's
    # MAX/MIN is not the maximum/minimum COUNT of grouped rows.
    if (
        (intent.aggregate_rank_function or "").lower() == "count"
        and re.search(
            r"\b(?:max|min)\s*\(\s*(?:[a-z_][a-z0-9_]*\.)?"
            r"(?:[a-z_][a-z0-9_]*_id|id)\s*\)",
            normalized,
        )
    ):
        errors.append(
            "Do not use MAX/MIN(identifier) as a substitute for ranking grouped COUNT(...)."
        )

    return errors


def _validate_contract_budget_ratio(
    sql: str,
    intent: QuestionIntent,
) -> list[str]:
    """
    Validate aggregate-vs-budget threshold semantics.

    Accepted SQL shapes:
      1. direct grouped aggregate + HAVING;
      2. aggregate in a CTE/derived relation + outer WHERE on the
         aggregate alias.

    Requiring HAVING unconditionally was too strict and rejected valid
    post-aggregation SQL. The invariant is POST-AGGREGATION filtering,
    not a specific SQL spelling.
    """

    if intent.budget_ratio_threshold is None:
        return []

    normalized_sql = normalize_text(sql)
    errors: list[str] = []
    where_clause = normalize_text(
        extract_where_clause(sql)
    )

    # Never compare one raw expense row with approved_budget.
    if (
        "approved_budget" in where_clause
        and re.search(
            r"(?:[a-z_][a-z0-9_]*\.)?amount\s*(?:>=|<=|>|<)",
            where_clause,
        )
        and "sum(" not in where_clause
        and "total_expenses" not in where_clause
    ):
        errors.append(
            "Budget utilisation must compare aggregated project expenses, "
            "not one expense row, against approved_budget."
        )

    having_match = re.search(
        r"\bhaving\b(.*?)(?=\border\s+by\b|\blimit\b|$)",
        normalized_sql,
        flags=re.IGNORECASE | re.DOTALL,
    )
    having_clause = (
        having_match.group(1).strip()
        if having_match
        else ""
    )

    has_preaggregated_expenses = bool(
        re.search(
            r"\bsum\s*\(\s*(?:[a-z_][a-z0-9_]*\.)?amount\s*\)"
            r"\s+(?:as\s+)?total_expenses\b",
            normalized_sql,
        )
        and re.search(
            r"\bgroup\s+by\s+(?:[a-z_][a-z0-9_]*\.)?project_id\b",
            normalized_sql,
        )
    )

    direct_having = bool(
        having_clause
        and re.search(
            r"\bsum\s*\(\s*(?:[a-z_][a-z0-9_]*\.)?amount\s*\)",
            having_clause,
        )
        and "approved_budget" in having_clause
    )

    preaggregated_where = bool(
        has_preaggregated_expenses
        and where_clause
        and "total_expenses" in where_clause
        and "approved_budget" in where_clause
    )

    # An uncorrelated scalar budget subquery compares every project with an
    # arbitrary single projects row. Reject it even if SQLite executes it.
    scalar_budget_subquery = bool(
        re.search(
            r"\(\s*select\s+(?:[a-z_][a-z0-9_]*\.)?approved_budget"
            r"(?:\s*\*\s*[0-9.]+)?\s+from\s+projects\s*\)",
            normalized_sql,
        )
    )
    if scalar_budget_subquery:
        errors.append(
            "Budget utilisation must compare each project's aggregate "
            "expenses with that same project's approved_budget, not an "
            "uncorrelated scalar SELECT approved_budget FROM projects."
        )

    if not (direct_having or preaggregated_where):
        errors.append(
            "The percentage-of-budget condition must be post-aggregation: "
            "either GROUP BY + HAVING SUM(project_expenses.amount) ... "
            "approved_budget, or preaggregate total_expenses by project and "
            "filter that aggregate alias in an outer WHERE."
        )
        return errors

    condition = (
        having_clause
        if direct_having
        else where_clause
    )

    operator = intent.budget_ratio_operator or ">"
    operator_pattern = re.escape(operator)

    if not re.search(
        operator_pattern,
        condition,
    ):
        errors.append(
            "The budget-utilisation comparison must use "
            f"operator {operator}."
        )

    decimal = intent.budget_ratio_threshold
    percent = decimal * 100.0
    decimal_text = f"{decimal:g}"
    percent_text = f"{percent:g}"

    threshold_present = bool(
        re.search(
            rf"(?<![0-9.]){re.escape(decimal_text)}(?![0-9.])",
            condition,
        )
        or re.search(
            rf"(?<![0-9.]){re.escape(percent_text)}"
            r"(?:\.0+)?(?![0-9.])",
            condition,
        )
    )

    if not threshold_present:
        errors.append(
            "The post-aggregation budget condition does not contain "
            f"the requested {percent:g}% threshold."
        )

    return errors

def _validate_contract_percentage_output(sql: str, intent: QuestionIntent) -> list[str]:
    if not intent.require_budget_percentage_output:
        return []

    if _select_expression_satisfies_output(sql, "percentage_spent"):
        return []

    return [
        "The answer must return percentage_spent based on total project expenses / approved_budget * 100."
    ]


def _validate_contract_distinct_projects(sql: str, intent: QuestionIntent) -> list[str]:
    if not intent.require_distinct_projects:
        return []

    normalized_sql = normalize_text(sql)
    select_clause = normalize_text(extract_select_clause(sql))
    errors: list[str] = []

    if "activity_name" in select_clause:
        errors.append(
            "The user asked which projects are behind schedule; selecting activity_name can create multiple rows per project. Return project identifiers/names only."
        )

    has_distinct = bool(re.search(r"\bselect\s+distinct\b", normalized_sql))
    group_clause = normalize_text(extract_group_by_clause(sql))
    groups_project = bool(
        re.search(r"\b(?:[a-z_][a-z0-9_]*\.)?(project_id|project_name)\b", group_clause)
    )

    if not has_distinct and not groups_project:
        errors.append(
            "The question asks which projects match, so return each project once using SELECT DISTINCT or project-level GROUP BY."
        )

    return errors


def _validate_correct_budget_percentage_direction(
    sql: str,
    intent: QuestionIntent,
) -> list[str]:
    if not intent.require_correct_budget_percentage_direction:
        return []

    if sql_has_reversed_budget_percentage_expression(sql):
        return [
            "The budget percentage formula is reversed. Use total_expenses / approved_budget * 100, not approved_budget / total_expenses * 100."
        ]

    # Only require a visible percentage expression when the question asks to
    # output/rank by percentage. Threshold-only queries can compare SUM to a
    # budget multiple without selecting the ratio itself.
    #
    # IMPORTANT: the mere presence of an alias named percentage_spent is NOT
    # evidence that the formula is correct.  A candidate such as
    #
    #   approved_budget * 100.0 / approved_budget AS percentage_spent
    #
    # always returns 100 and previously slipped through because the alias was
    # present.  The SQL must contain the actual expense/budget ratio somewhere
    # in the query (directly or in a CTE/subquery).
    if (
        intent.require_budget_percentage_output
        or intent.rank_by_budget_percentage
    ) and not sql_has_correct_budget_percentage_expression(sql):
        return [
            "The SQL must calculate percentage_spent as total_expenses / approved_budget * 100."
        ]

    return []


def _validate_budget_percentage_ranking_stage(
    sql: str,
    intent: QuestionIntent,
) -> list[str]:
    if not intent.rank_by_budget_percentage:
        return []

    normalized = normalize_text(sql)
    errors: list[str] = []

    ranked_by_percentage = bool(
        re.search(r"\border\s+by\s+percentage_spent\s+desc\b", normalized)
        or re.search(
            r"\border\s+by\s+[^;]*sum\s*\([^;]*amount[^;]*\)[^;]*/[^;]*approved_budget[^;]*\bdesc\b",
            normalized,
        )
        or re.search(
            r"row_number\s*\(\s*\)\s*over\s*\([^)]*order\s+by[^)]*sum\s*\([^)]*amount[^)]*\)[^)]*/[^)]*approved_budget[^)]*desc",
            normalized,
        )
    )

    if not ranked_by_percentage:
        errors.append(
            "The top project must be selected by percentage_spent DESC, not by absolute SUM(amount) DESC."
        )

    selects_one_project = bool(
        re.search(r"\border\s+by\s+percentage_spent\s+desc[^;]*\blimit\s+1\b", normalized, flags=re.DOTALL)
        or re.search(r"\bproject_rank\s*=\s*1\b", normalized)
        or re.search(r"\brn\s*=\s*1\b", normalized)
    )
    if not selects_one_project:
        errors.append(
            "The percentage-ranking stage must select exactly one top project using LIMIT 1 or an equivalent rank = 1 condition."
        )

    return errors


def _validate_top_expense_categories(
    sql: str,
    intent: QuestionIntent,
) -> list[str]:
    top_n = intent.require_top_expense_categories
    if top_n is None:
        return []

    normalized = normalize_text(sql)
    errors: list[str] = []

    if "expense_category" not in normalized:
        errors.append("The compound query must return expense_category for the selected project.")

    has_category_sum = bool(
        re.search(
            r"sum\s*\(\s*(?:[a-z_][a-z0-9_]*\.)?amount\s*\)\s+(?:as\s+)?category_(?:expense|total|spending)",
            normalized,
        )
        or (
            "expense_category" in normalized
            and re.search(r"sum\s*\(\s*(?:[a-z_][a-z0-9_]*\.)?amount\s*\)", normalized)
        )
    )
    if not has_category_sum:
        errors.append(
            "Expense categories must be ranked by SUM(project_expenses.amount) per expense_category."
        )

    top_n_ok = bool(
        re.search(rf"\blimit\s+{top_n}\b", normalized)
        or re.search(rf"\b(?:category_rank|category_rn|rn)\s*<=\s*{top_n}\b", normalized)
        or re.search(rf"\b(?:category_rank|category_rn|rn)\s+between\s+1\s+and\s+{top_n}\b", normalized)
    )
    if not top_n_ok:
        errors.append(
            f"The query must return up to the top {top_n} expense categories using LIMIT {top_n} or an equivalent category rank condition."
        )

    orders_categories_desc = bool(
        re.search(r"order\s+by\s+(?:[a-z_][a-z0-9_]*\.)?(?:category_expense|category_total|category_spending)\s+desc", normalized)
        or re.search(r"row_number\s*\(\s*\)\s*over\s*\([^)]*order\s+by\s+sum\s*\([^)]*amount[^)]*\)\s+desc", normalized)
        or re.search(r"order\s+by\s+(?:[a-z_][a-z0-9_]*\.)?category_rank", normalized)
    )
    if not orders_categories_desc:
        errors.append(
            "The selected project's expense categories must be ranked from largest category total to smallest."
        )

    return errors


def _validate_remaining_budget(
    sql: str,
    intent: QuestionIntent,
) -> list[str]:
    if not intent.require_remaining_budget:
        return []

    select_text = extract_select_clause(sql)
    errors: list[str] = []

    remaining_expression: str | None = None
    for expression in split_select_expressions(select_text):
        normalized_expression = normalize_text(expression)
        if re.search(r"\bremaining_budget\b", normalized_expression):
            remaining_expression = normalized_expression
            break

    if remaining_expression is None:
        return [
            "The per-project budget report must return remaining_budget."
        ]

    minus_index = remaining_expression.find("-")
    budget_index = remaining_expression.find("approved_budget")
    expense_positions = [
        index
        for index in (
            remaining_expression.find("total_expenses"),
            remaining_expression.find("sum("),
        )
        if index >= 0
    ]
    expense_index = min(expense_positions) if expense_positions else -1

    if not (
        budget_index >= 0
        and minus_index > budget_index
        and expense_index > minus_index
    ):
        errors.append(
            "remaining_budget must be calculated as approved_budget - total_expenses, not the reverse."
        )

    normalized_sql = normalize_text(sql)
    if "total_expenses" not in normalized_sql and not re.search(
        r"sum\s*\(\s*(?:[a-z_][a-z0-9_]*\.)?amount\s*\)",
        normalized_sql,
    ):
        errors.append(
            "remaining_budget must use the aggregated total project expenses."
        )

    return errors


def _validate_current_delivery_problem(
    sql: str,
    intent: QuestionIntent,
) -> list[str]:
    """Validate the semantics of CURRENT procurement delivery problems.

    Current problems are unresolved PO-item shortages, not merely rows that
    carry a delivery-status value.  This keeps already-complete/on-time rows
    and historical late-but-complete rows out of a "currently has problems"
    answer.
    """

    if not getattr(intent, "require_current_delivery_problem", False):
        return []

    normalized = normalize_text(sql)
    errors: list[str] = []

    # Delivered quantity can have multiple events per PO item.  Require a
    # per-item SUM somewhere in the SQL (outer GROUP BY or CTE/derived table).
    has_delivery_sum = bool(
        re.search(
            r"sum\s*\(\s*(?:[a-z_][a-z0-9_]*\.)?delivered_quantity\s*\)",
            normalized,
        )
    )
    if not has_delivery_sum:
        errors.append(
            "Current delivery-problem queries must aggregate delivered_quantity with SUM(...) per purchase-order item."
        )

    # Preserve PO items that have zero delivery rows.  Either directly LEFT
    # JOIN material_deliveries, or LEFT JOIN a delivery-total CTE/derived table.
    has_left_delivery_source = bool(
        re.search(
            r"left\s+(?:outer\s+)?join\s+material_deliveries\b",
            normalized,
        )
        or (
            re.search(
                r"from\s+material_deliveries\b[\s\S]*group\s+by\s+(?:[a-z_][a-z0-9_]*\.)?po_item_id",
                normalized,
            )
            and re.search(
                r"left\s+(?:outer\s+)?join\s+[a-z_][a-z0-9_]*\b[\s\S]*po_item_id",
                normalized,
            )
        )
    )
    if not has_left_delivery_source:
        errors.append(
            "Current delivery-problem queries must preserve PO items with zero delivery rows by LEFT JOINing delivery data or an aggregated delivery-total relation."
        )

    # Authoritative CURRENT-problem predicate.  Require the aggregated/coalesced
    # delivered total to remain below ordered_quantity.
    has_outstanding_quantity_filter = bool(
        re.search(
            r"(?:where|having)[\s\S]*?"
            r"(?:coalesce\s*\([^)]*delivered_quantity[^)]*\)|"
            r"(?:[a-z_][a-z0-9_]*\.)?delivered_quantity|"
            r"sum\s*\([^)]*delivered_quantity[^)]*\))"
            r"[\s\S]*?<\s*(?:[a-z_][a-z0-9_]*\.)?ordered_quantity",
            normalized,
        )
    )
    if not has_outstanding_quantity_filter:
        errors.append(
            "A current delivery problem must be filtered by aggregated delivered_quantity < ordered_quantity."
        )

    # "Currently problematic" needs more than an outstanding quantity. A
    # future PO item can legitimately be not-yet-delivered. Accept either an
    # overdue expected date or an explicitly problematic grounded status.
    has_overdue_expected_date = bool(
        re.search(
            r"(?:[a-z_][a-z0-9_]*\.)?expected_delivery_date\s*(?:<|<=)\s*"
            r"(?:date\s*\(\s*'now'\s*\)|current_date)",
            normalized,
        )
    )
    has_problem_status = bool(
        re.search(
            r"(?:[a-z_][a-z0-9_]*\.)?(?:delivery_status|po_status)\s*"
            r"(?:=\s*'(?:delayed|partially delivered)'|"
            r"in\s*\([^)]*'(?:delayed|partially delivered)'[^)]*\))",
            normalized,
        )
    )

    if not (has_overdue_expected_date or has_problem_status):
        errors.append(
            "Current delivery-problem queries must establish that an outstanding item is due/overdue (expected_delivery_date <= CURRENT_DATE/date('now')) or explicitly Delayed/Partially Delivered."
        )

    # These predicates are over-broad for this database.  'On Time', 'Delayed',
    # 'Partially Delivered', and 'Pending' are all non-NULL, and an on-time row
    # is also not literally equal to 'Delivered'.  They therefore admit healthy
    # fully delivered rows and must never define CURRENT problem membership.
    if re.search(
        r"\b(?:[a-z_][a-z0-9_]*\.)?delivery_status\s+is\s+not\s+null\b",
        normalized,
    ):
        errors.append(
            "delivery_status IS NOT NULL is too broad for current delivery problems; it includes healthy completed deliveries."
        )

    if re.search(
        r"\b(?:[a-z_][a-z0-9_]*\.)?delivery_status\s*(?:<>|!=)\s*'delivered'",
        normalized,
    ):
        errors.append(
            "delivery_status <> 'Delivered' is not a valid current-problem test because statuses such as 'On Time' are also not equal to 'Delivered'."
        )

    # Do not OR the mandatory shortage predicate directly with a status/date
    # predicate.  The intended shape is:
    #   shortage AND (overdue OR explicitly_problematic_status)
    # not:
    #   shortage OR status/date
    shortage_atom = (
        r"(?:coalesce\s*\([^)]*delivered_quantity[^)]*\)|"
        r"(?:[a-z_][a-z0-9_]*\.)?delivered_quantity|"
        r"sum\s*\([^)]*delivered_quantity[^)]*\))"
        r"\s*<\s*(?:[a-z_][a-z0-9_]*\.)?ordered_quantity"
    )
    problem_atom = (
        r"(?:[a-z_][a-z0-9_]*\.)?expected_delivery_date\s*(?:<|<=)\s*"
        r"(?:date\s*\(\s*'now'\s*\)|current_date)|"
        r"(?:[a-z_][a-z0-9_]*\.)?(?:delivery_status|po_status)\s*"
        r"(?:=\s*'(?:delayed|partially delivered)'|"
        r"in\s*\([^)]*'(?:delayed|partially delivered)'[^)]*\))"
    )
    if (
        re.search(rf"{shortage_atom}\s*\)?\s+or\s+\(?\s*(?:{problem_atom})", normalized)
        or re.search(rf"(?:{problem_atom})\s*\)?\s+or\s+\(?\s*{shortage_atom}", normalized)
    ):
        errors.append(
            "For a CURRENT delivery-problem query, delivered_quantity < ordered_quantity must be mandatory (AND), not OR-broadened by a status/date condition."
        )

    return errors

def _validate_material_delivery_balance(
    sql: str,
    intent: QuestionIntent,
) -> list[str]:
    if not intent.require_material_delivery_balance:
        return []

    normalized = normalize_text(sql)
    select_clause = normalize_text(extract_select_clause(sql))
    errors: list[str] = []

    if intent.require_delivery_quantity_aggregation and not re.search(
        r"sum\s*\(\s*(?:[a-z_][a-z0-9_]*\.)?delivered_quantity\s*\)",
        normalized,
    ):
        errors.append(
            "Not-fully-delivered materials require SUM(material_deliveries.delivered_quantity) per purchase-order item."
        )

    has_left_delivery = bool(
        re.search(
            r"left\s+(?:outer\s+)?join\s+material_deliveries\b",
            normalized,
        )
        or (
            re.search(
                r"from\s+material_deliveries\b[\s\S]*group\s+by\s+(?:[a-z_][a-z0-9_]*\.)?po_item_id",
                normalized,
            )
            and re.search(
                r"left\s+(?:outer\s+)?join\s+[a-z_][a-z0-9_]*\b[\s\S]*po_item_id",
                normalized,
            )
        )
    )
    if not has_left_delivery:
        errors.append(
            "Outstanding material logic must preserve PO items with no delivery rows by using LEFT JOIN delivery aggregation."
        )

    if "remaining_quantity" not in select_clause:
        errors.append(
            "The answer must return remaining_quantity."
        )

    remaining_ok = bool(
        re.search(
            r"ordered_quantity[\s\S]*?-[\s\S]*?(?:delivered_quantity|sum\s*\([^)]*delivered_quantity[^)]*\))",
            select_clause,
        )
    )
    if not remaining_ok:
        errors.append(
            "remaining_quantity must equal ordered_quantity - aggregated delivered_quantity."
        )

    incomplete_filter = bool(
        re.search(
            r"(?:where|having)[\s\S]*?(?:delivered_quantity|sum\s*\([^)]*delivered_quantity[^)]*\)|coalesce\s*\([^)]*delivered_quantity[^)]*\))[\s\S]*?<\s*(?:[a-z_][a-z0-9_]*\.)?ordered_quantity",
            normalized,
        )
    )
    if not incomplete_filter:
        errors.append(
            "Not fully delivered must be filtered after quantity aggregation using delivered_quantity < ordered_quantity."
        )

    if (
        "delivery_status" in intent.required_output_columns
        and not re.search(r"\bdelivery_status\b", select_clause)
    ):
        errors.append(
            "The requested delivery_status must be returned."
        )

    return errors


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
                if (
                    index + 1 < len(sql)
                    and sql[index + 1] == quote
                ):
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


def _po_expense_difference_expression(
    sql: str,
) -> str:
    """
    Return the outer SELECT expression that calculates the PO-vs-expense
    difference, when one can be identified.
    """

    select_clause = extract_select_clause(sql)

    for expression in split_select_expressions(select_clause):
        normalized_expression = normalize_text(expression)

        if (
            re.search(r"\babs\s*\(", normalized_expression)
            or re.search(
                r"\bas\s+difference\b",
                normalized_expression,
            )
        ):
            return normalized_expression

    return ""


def _validate_po_expense_preaggregation(
    sql: str,
    intent: QuestionIntent,
) -> list[str]:
    if not intent.require_separate_po_expense_preaggregation:
        return []

    normalized = normalize_text(sql)
    errors: list[str] = []

    has_po_sum = bool(
        re.search(r"sum\s*\(\s*(?:[a-z_][a-z0-9_]*\.)?total_amount\s*\)", normalized)
    )
    has_expense_sum = bool(
        re.search(r"sum\s*\(\s*(?:[a-z_][a-z0-9_]*\.)?amount\s*\)", normalized)
    )
    if not has_po_sum:
        errors.append("The comparison must aggregate purchase_orders.total_amount per project.")
    if not has_expense_sum:
        errors.append("The comparison must aggregate project_expenses.amount per project.")

    # Raw joining both sibling tables in one FROM graph before aggregation is
    # the exact fan-out failure we want to prevent.  Accept CTE/subquery or
    # correlated-subquery formulations where each SUM is isolated.
    direct_raw_sibling_join = bool(
        re.search(
            r"from\s+projects\s+[a-z_][a-z0-9_]*[\s\S]*join\s+purchase_orders\b[\s\S]*join\s+project_expenses\b[\s\S]*group\s+by",
            normalized,
        )
        or re.search(
            r"from\s+projects\s+[a-z_][a-z0-9_]*[\s\S]*join\s+project_expenses\b[\s\S]*join\s+purchase_orders\b[\s\S]*group\s+by",
            normalized,
        )
    )
    has_isolation = bool(
        "with " in normalized
        or normalized.count("select") >= 3
    )
    if direct_raw_sibling_join and not has_isolation:
        errors.append(
            "Do not raw-join purchase_orders and project_expenses before SUM; pre-aggregate each sibling table separately to avoid fan-out."
        )

    if not has_isolation:
        errors.append(
            "The PO-vs-expense comparison requires separate CTE/subquery aggregation for the two independent child tables."
        )

    if not re.search(r"\babs\s*\(", normalized):
        errors.append("Largest difference must use ABS(total_po_amount - total_expenses).")

    # ------------------------------------------------------------
    # Project-preservation invariant
    # ------------------------------------------------------------
    # The comparison is across projects. A project can legitimately have a
    # total on only one side. Starting the outer query from the intersection
    # of the PO-total and expense-total relations silently removes such a
    # project and can therefore change which project has the largest
    # difference.
    #
    # Accepted shapes:
    #   1. projects is the OUTER driving relation and both child aggregates
    #      are brought in with LEFT JOIN;
    #   2. projects is the OUTER driving relation and the two totals are
    #      calculated with correlated scalar subqueries.
    outer_sql = normalize_text(
        _top_level_sql_skeleton(sql)
    )

    outer_from_projects = bool(
        re.search(
            r"\bfrom\s+projects\b",
            outer_sql,
        )
    )

    outer_left_join_count = len(
        re.findall(
            r"\bleft\s+(?:outer\s+)?join\b",
            outer_sql,
        )
    )

    # With all nested query text removed, zero top-level JOINs means the
    # isolated child aggregates must be scalar/correlated subqueries rather
    # than derived relations joined to projects.
    outer_join_count = len(
        re.findall(
            r"\b(?:left\s+(?:outer\s+)?|inner\s+|cross\s+|full\s+(?:outer\s+)?|right\s+(?:outer\s+)?|)join\b",
            outer_sql,
        )
    )

    uses_project_preserving_left_joins = (
        outer_from_projects
        and outer_left_join_count >= 2
    )

    uses_project_correlated_subqueries = (
        outer_from_projects
        and outer_join_count == 0
        and normalized.count("select") >= 3
    )

    if not (
        uses_project_preserving_left_joins
        or uses_project_correlated_subqueries
    ):
        errors.append(
            "The PO-vs-expense comparison must preserve every project. "
            "Drive the outer query from projects and LEFT JOIN the separately "
            "aggregated PO/expense totals, or use equivalent correlated "
            "subqueries. INNER JOINing the two totals excludes projects that "
            "have data on only one side."
        )

    # A missing aggregate must mean zero for the arithmetic comparison.
    # Requiring the zero-fill inside the final difference expression prevents
    # NULL from removing a one-sided project from the ranking.
    difference_expression = (
        _po_expense_difference_expression(sql)
    )

    coalesce_count = len(
        re.findall(
            r"\bcoalesce\s*\(",
            difference_expression,
        )
    )

    if coalesce_count < 2:
        errors.append(
            "The PO-vs-expense difference must treat a missing PO total or "
            "expense total as 0. Apply COALESCE(..., 0) to both sides of the "
            "ABS difference calculation."
        )

    if not re.search(r"\border\s+by\s+(?:[a-z_][a-z0-9_]*\.)?difference\s+desc\b", normalized):
        errors.append("The query must ORDER BY the calculated difference DESC.")

    if not re.search(r"\blimit\s+1\b", normalized):
        errors.append("The largest-difference query must LIMIT the result to 1 project.")

    return errors


def _validate_lowest_vendor_active_stage(
    sql: str,
    intent: QuestionIntent,
) -> list[str]:
    if not intent.require_lowest_vendor_active_project_stage:
        return []

    normalized = normalize_text(sql)
    errors: list[str] = []

    for table in ("vendors", "purchase_orders", "projects", "purchase_order_items", "materials"):
        if table not in extract_referenced_tables(sql):
            errors.append(f"The compound vendor query requires table {table}.")

    if not re.search(
        r"""(?:[a-z_][a-z0-9_]*\.)?project_status\s*=\s*['"]active['"]""",
        normalized,
    ):
        errors.append("Vendor eligibility must be restricted to projects.project_status = 'Active'.")

    ranks_lowest = bool(
        re.search(r"order\s+by\s+(?:[a-z_][a-z0-9_]*\.)?performance_rating\s+asc", normalized)
        or re.search(
            r"row_number\s*\(\s*\)\s*over\s*\([^)]*order\s+by\s+(?:[a-z_][a-z0-9_]*\.)?performance_rating\s+asc",
            normalized,
        )
    )
    if not ranks_lowest:
        errors.append("Eligible vendors must be ranked by performance_rating ASC.")

    selects_one_vendor = bool(
        re.search(r"order\s+by\s+(?:[a-z_][a-z0-9_]*\.)?performance_rating\s+asc[\s\S]*?limit\s+1", normalized)
        or re.search(r"\bvendor_rank\s*=\s*1\b", normalized)
    )
    if not selects_one_vendor:
        errors.append("The vendor-selection stage must select exactly one lowest-rated eligible vendor.")

    if "po_number" not in normalized or "material_name" not in normalized:
        errors.append("After selecting the vendor, return its purchase orders and associated materials.")

    return errors


def _validate_po_contractor_vendor_context(
    sql: str,
    intent: QuestionIntent,
) -> list[str]:
    if not intent.po_context_vendor_alias:
        return []

    referenced = extract_referenced_tables(sql)
    errors: list[str] = []
    if "contractors" in referenced:
        errors.append(
            "purchase_orders are linked to vendors, not contractors. Remove the contractors join for this PO vendor/project request."
        )
    if "vendors" not in referenced:
        errors.append("The purchase-order contractor/vendor wording must resolve to the vendors table.")
    return errors


def _validate_database_table_listing(
    sql: str,
    intent: QuestionIntent,
) -> list[str]:
    """
    Validate SQLite metadata queries that list user-created table names.

    A successful SQL statement is not enough here: selecting project_name from
    projects, or returning sqlite_sequence, does not answer "show the database
    table names".  These checks turn that intent mismatch into a hard semantic
    failure so reward.py assigns the candidate zero semantic quality.
    """

    if not intent.require_database_table_listing:
        return []

    normalized = normalize_text(sql)
    referenced = extract_referenced_tables(sql)
    selected_columns = set(extract_simple_selected_columns(sql))
    errors: list[str] = []

    if not ({"sqlite_master", "sqlite_schema"} & referenced):
        errors.append(
            "The question asks for database table names, so the SQL must read SQLite metadata from sqlite_master or sqlite_schema instead of an EPC business table."
        )

    if "name" not in selected_columns:
        errors.append(
            "The database-table listing must SELECT the metadata name column."
        )

    has_table_type_filter = bool(
        re.search(
            r"\b(?:[a-z_][a-z0-9_]*\.)?type\s*=\s*['\"]table['\"]",
            normalized,
            flags=re.IGNORECASE,
        )
    )
    if not has_table_type_filter:
        errors.append(
            "The SQLite metadata query must restrict type = 'table' so indexes and other schema objects are not returned."
        )

    excludes_sqlite_internal = bool(
        re.search(
            r"\b(?:[a-z_][a-z0-9_]*\.)?name\s+not\s+like\s+['\"]sqlite_%['\"]",
            normalized,
            flags=re.IGNORECASE,
        )
        or re.search(
            r"\b(?:[a-z_][a-z0-9_]*\.)?name\s+not\s+glob\s+['\"]sqlite_\*['\"]",
            normalized,
            flags=re.IGNORECASE,
        )
    )
    if not excludes_sqlite_internal:
        errors.append(
            "The database-table listing must exclude SQLite internal objects whose names start with sqlite_ (for example sqlite_sequence)."
        )

    return errors


def _validate_explicit_year_temporal_contract(
    sql: str,
    intent: QuestionIntent,
) -> list[str]:
    """Validate a deterministic calendar-year/date-column contract."""

    if (
        intent.required_temporal_column is None
        or intent.required_temporal_year is None
    ):
        return []

    required_bare_column = (
        intent.required_temporal_column
        .lower()
        .split(".")[-1]
    )
    year = int(intent.required_temporal_year)
    next_year = year + 1

    where_clause = normalize_text(
        extract_where_clause(sql)
    )
    errors: list[str] = []

    if not where_clause:
        return [
            "The SQL is missing the required temporal WHERE filter on "
            f"{intent.required_temporal_column} for calendar year {year}."
        ]

    column_pattern = (
        rf"(?:[a-z_][a-z0-9_]*\.)?"
        rf"{re.escape(required_bare_column)}"
    )

    if not re.search(
        rf"\b{column_pattern}\b",
        where_clause,
    ):
        errors.append(
            "The SQL must apply the requested year to "
            f"{intent.required_temporal_column}, not another date column."
        )

    if intent.forbid_other_temporal_columns:
        referenced_date_columns = {
            match.group(1).lower()
            for match in re.finditer(
                r"\b(?:[a-z_][a-z0-9_]*\.)?([a-z_][a-z0-9_]*_date)\b",
                where_clause,
            )
        }
        extras = sorted(
            column
            for column in referenced_date_columns
            if column != required_bare_column
        )
        if extras:
            errors.append(
                "The SQL adds an unrequested temporal filter on: "
                + ", ".join(extras)
                + f". Use only {intent.required_temporal_column} for this request."
            )

    year_text = str(year)

    like_year = bool(
        re.search(
            rf"\b{column_pattern}\b\s+like\s+['\"]{year_text}-%['\"]",
            where_clause,
        )
    )

    strftime_year = bool(
        re.search(
            rf"strftime\s*\(\s*['\"]%y['\"]\s*,\s*"
            rf"{column_pattern}\s*\)\s*=\s*['\"]{year_text}['\"]",
            where_clause,
        )
    )

    substr_year = bool(
        re.search(
            rf"substr\s*\(\s*{column_pattern}\s*,\s*1\s*,\s*4\s*\)"
            rf"\s*=\s*['\"]{year_text}['\"]",
            where_clause,
        )
    )

    lower_bound = bool(
        re.search(
            rf"\b{column_pattern}\b\s*>=\s*['\"]{year}-01-01['\"]",
            where_clause,
        )
    )
    upper_exclusive = bool(
        re.search(
            rf"\b{column_pattern}\b\s*<\s*['\"]{next_year}-01-01['\"]",
            where_clause,
        )
    )
    upper_inclusive = bool(
        re.search(
            rf"\b{column_pattern}\b\s*<=\s*['\"]{year}-12-31['\"]",
            where_clause,
        )
    )
    range_year = lower_bound and (
        upper_exclusive
        or upper_inclusive
    )

    between_year = bool(
        re.search(
            rf"\b{column_pattern}\b\s+between\s+"
            rf"['\"]{year}-01-01['\"]\s+and\s+"
            rf"['\"]{year}-12-31['\"]",
            where_clause,
        )
    )

    if not (
        like_year
        or strftime_year
        or substr_year
        or range_year
        or between_year
    ):
        errors.append(
            "The SQL does not correctly restrict "
            f"{intent.required_temporal_column} to calendar year {year}. "
            "Use LIKE 'YYYY-%', STRFTIME('%Y', column) = 'YYYY', "
            "or an equivalent year-boundary range."
        )

    # A %Y expression returns a 4-digit year.  Comparing it with a full date
    # or a different year is always wrong for this contract.
    for match in re.finditer(
        rf"strftime\s*\(\s*['\"]%y['\"]\s*,\s*"
        rf"{column_pattern}\s*\)\s*=\s*['\"]([^'\"]+)['\"]",
        where_clause,
    ):
        compared_value = match.group(1)
        if compared_value != year_text:
            errors.append(
                "STRFTIME('%Y', "
                f"{required_bare_column}) must be compared with "
                f"'{year_text}', not {compared_value!r}."
            )

    # A whole-year request must not be narrowed to one arbitrary retrieved date.
    exact_date_equality = re.search(
        r"\b(?:[a-z_][a-z0-9_]*\.)?"
        r"[a-z_][a-z0-9_]*_date\b\s*=\s*"
        r"['\"]\d{4}-\d{2}-\d{2}['\"]",
        where_clause,
    )
    if exact_date_equality:
        errors.append(
            "The user requested a whole calendar year, so an exact YYYY-MM-DD "
            "database value must not be added as an extra date filter."
        )

    return errors


def _validate_project_expense_row_listing(
    sql: str,
    intent: QuestionIntent,
) -> list[str]:
    """Preserve row-level project_expenses semantics for direct list-all requests."""

    if not intent.require_project_expense_rows:
        return []

    normalized = normalize_text(sql)
    errors: list[str] = []

    if re.search(
        r"\b(?:sum|count|avg|min|max|group_concat|total)\s*\(",
        normalized,
    ):
        errors.append(
            "The user asked for the project expense rows themselves, not an aggregate."
        )

    if re.search(r"\bgroup\s+by\b", normalized):
        errors.append(
            "The user asked for all project expense rows, so GROUP BY must not collapse them."
        )

    if re.search(r"\blimit\s+\d+\b", normalized):
        errors.append(
            "The user asked for all project expense rows, so the SQL must not add LIMIT."
        )

    return errors


def _validate_contractor_completion_projection_grain(
    sql: str,
    question: str,
) -> list[str]:
    """Keep completion-percentage predicates at contractor answer grain.

    A question such as::

        "give me contractor name and specialisation for completion percent is 100"

    asks for contractor fields while using completion_percentage only as a
    construction-activity filter.  The filter column must not be forced into
    SELECT, and joining one contractor to several matching activities must not
    duplicate the contractor-level answer.

    If the user explicitly asks to display an activity-level field (including
    completion_percentage), activity-grain rows are allowed and this guard does
    not force DISTINCT.
    """

    normalized_question = normalize_text(question.replace("_", " "))
    completion_filter = bool(
        re.search(
            r"\bcompletion\s+percent(?:age)?\b\s*"
            r"(?:is|equals?|equal\s+to|=|!=|<>|>=|<=|>|<)\s*"
            r"[-+]?\d+(?:\.\d+)?(?:\s*%)?\b",
            normalized_question,
            flags=re.IGNORECASE,
        )
    )
    if not completion_filter:
        return []

    requested = set(detect_direct_projection_columns(question))
    if "contractor_name" not in requested:
        return []

    errors: list[str] = []
    select_clause = normalize_text(extract_select_clause(sql))

    # completion_percentage is a WHERE/HAVING predicate here, not an answer
    # field, unless the user explicitly placed it in the display projection.
    if (
        "completion_percentage" not in requested
        and re.search(
            r"\b(?:[a-z_][a-z0-9_]*\.)?completion_percentage\b",
            select_clause,
            flags=re.IGNORECASE,
        )
    ):
        errors.append(
            "completion_percentage is a filter condition in this question, not a requested output. "
            "Keep it in the filter and return only the requested contractor fields."
        )

    activity_detail_outputs = {
        "activity_id",
        "activity_name",
        "activity_status",
        "completion_percentage",
    }
    if requested & activity_detail_outputs:
        return errors

    referenced_tables = extract_referenced_tables(sql)
    if "construction_activities" not in referenced_tables:
        return errors

    normalized_sql = normalize_text(sql)

    # A correlated EXISTS naturally preserves one row per contractor without
    # DISTINCT, so do not reject that equivalent formulation.
    if re.search(r"\bexists\s*\(", normalized_sql, flags=re.IGNORECASE):
        return errors

    has_distinct = bool(
        re.search(r"\bselect\s+distinct\b", normalized_sql, flags=re.IGNORECASE)
    )

    group_clause = normalize_text(extract_group_by_clause(sql))
    groups_contractor = bool(
        re.search(
            r"\b(?:[a-z_][a-z0-9_]*\.)?contractor_name\b",
            group_clause,
            flags=re.IGNORECASE,
        )
    )
    if "specialisation" in requested:
        groups_contractor = groups_contractor and bool(
            re.search(
                r"\b(?:[a-z_][a-z0-9_]*\.)?specialisation\b",
                group_clause,
                flags=re.IGNORECASE,
            )
        )

    if not has_distinct and not groups_contractor:
        errors.append(
            "The question asks for contractor-level results while filtering through construction_activities. "
            "A contractor can have multiple matching activities, so return each contractor once using "
            "SELECT DISTINCT, contractor-level GROUP BY, or an equivalent EXISTS formulation."
        )

    return errors



def _schema_relationship_edges() -> list[tuple[str, str]]:
    """Return directed FK table edges as (child_table, parent_table)."""

    try:
        schema = read_database_schema()
    except Exception:
        return []

    edges: list[tuple[str, str]] = []
    for child_table, table_info in schema.get("tables", {}).items():
        for foreign_key in table_info.get("foreign_keys", []):
            parent_table = str(
                foreign_key.get("referenced_table", "")
            ).strip().lower()
            if parent_table:
                edges.append((child_table.lower(), parent_table))
    return edges


def _schema_column_owner_map() -> dict[str, set[str]]:
    """Return column -> live owner tables."""

    try:
        schema = read_database_schema()
    except Exception:
        return {}

    owners: dict[str, set[str]] = {}
    for table_name, table_info in schema.get("tables", {}).items():
        for column in table_info.get("columns", []):
            name = str(column.get("column_name", "")).strip().lower()
            if name:
                owners.setdefault(name, set()).add(table_name.lower())
    return owners


def _schema_identifier_columns() -> dict[str, set[str]]:
    """Return likely row-identity columns for live tables."""

    try:
        schema = read_database_schema()
    except Exception:
        return {}

    result: dict[str, set[str]] = {}
    for table_name, table_info in schema.get("tables", {}).items():
        identifiers: set[str] = set()
        for column in table_info.get("columns", []):
            name = str(column.get("column_name", "")).strip().lower()
            if not name:
                continue
            if bool(column.get("primary_key")):
                identifiers.add(name)
            if (
                name.endswith("_id")
                or name.endswith("_name")
                or name.endswith("_number")
            ):
                identifiers.add(name)
        result[table_name.lower()] = identifiers
    return result


def _anchor_tables_from_identified_values(
    identified_values: str | None,
) -> set[str]:
    """Resolve A3 equality-filter columns to unique live table owners."""

    if not identified_values:
        return set()

    owner_map = _schema_column_owner_map()
    anchors: set[str] = set()

    pattern = re.compile(
        r"(?:(?P<table>[a-z_][a-z0-9_]*)\.)?"
        r"(?P<column>[a-z_][a-z0-9_]*)\s*=\s*"
        r"(?:'(?:''|[^'])*'|\"(?:\"\"|[^\"])*\"|-?\d+(?:\.\d+)?)",
        flags=re.IGNORECASE,
    )

    for match in pattern.finditer(identified_values):
        table = match.group("table")
        column = match.group("column").lower()

        if table:
            anchors.add(table.lower())
            continue

        owners = owner_map.get(column, set())
        if len(owners) == 1:
            anchors.update(owners)

    return anchors


def _anchor_tables_from_sql(sql: str) -> set[str]:
    """Find entity-like literal filters in SQL and resolve their owner tables."""

    aliases = extract_table_aliases(sql)
    identifiers = _schema_identifier_columns()
    referenced = extract_referenced_tables(sql)
    anchors: set[str] = set()

    pattern = re.compile(
        r"\b(?:(?P<qualifier>[a-z_][a-z0-9_]*)\.)?"
        r"(?P<column>[a-z_][a-z0-9_]*)\s*=\s*"
        r"(?:'(?:''|[^'])*'|\"(?:\"\"|[^\"])*\"|-?\d+(?:\.\d+)?)",
        flags=re.IGNORECASE,
    )

    for match in pattern.finditer(normalize_text(sql)):
        qualifier = match.group("qualifier")
        column = match.group("column").lower()

        if qualifier:
            table_name = aliases.get(qualifier.lower())
            if (
                table_name
                and column in identifiers.get(table_name.lower(), set())
            ):
                anchors.add(table_name.lower())
            continue

        owners = [
            table
            for table in referenced
            if column in identifiers.get(table.lower(), set())
        ]
        if len(owners) == 1:
            anchors.add(owners[0].lower())

    return anchors


def _scope_path_classification(
    anchor_table: str,
    target_table: str,
) -> tuple[bool, str | None]:
    """Return (scope_preserving, broadening_parent).

    A path becomes scope-broadening when it first moves child->parent (UP) and
    later parent->child (DOWN) into a sibling branch. DOWN...UP paths remain
    valid because a concrete child/bridge row can connect two parents.
    """

    anchor = anchor_table.lower()
    target = target_table.lower()
    if anchor == target:
        return True, None

    edges = _schema_relationship_edges()
    adjacency: dict[str, list[tuple[str, str]]] = {}
    for child, parent in edges:
        adjacency.setdefault(child, []).append((parent, "up"))
        adjacency.setdefault(parent, []).append((child, "down"))

    # First, see whether any scope-preserving path exists.
    queue: list[tuple[str, bool]] = [(anchor, False)]
    visited: set[tuple[str, bool]] = {(anchor, False)}

    while queue:
        current, seen_up = queue.pop(0)
        for neighbor, direction in adjacency.get(current, []):
            if seen_up and direction == "down":
                continue
            next_seen_up = seen_up or direction == "up"
            if neighbor == target:
                return True, None
            state = (neighbor, next_seen_up)
            if state in visited:
                continue
            visited.add(state)
            queue.append(state)

    # No safe path. Find the shortest ordinary path and record the ancestor
    # where the first UP->DOWN fan-out occurs.
    queue2: list[tuple[str, bool, str | None]] = [(anchor, False, None)]
    visited2: set[tuple[str, bool]] = {(anchor, False)}

    while queue2:
        current, seen_up, broadening_parent = queue2.pop(0)
        for neighbor, direction in adjacency.get(current, []):
            next_parent = broadening_parent
            if seen_up and direction == "down" and next_parent is None:
                next_parent = current
            next_seen_up = seen_up or direction == "up"

            if neighbor == target:
                return False, next_parent

            state = (neighbor, next_seen_up)
            if state in visited2:
                continue
            visited2.add(state)
            queue2.append((neighbor, next_seen_up, next_parent))

    return False, None


def _scope_label(table_name: str | None) -> str:
    """Return a compact semantic label for a table scope."""

    if not table_name:
        return "parent"
    value = table_name.lower()
    if value.endswith("ies"):
        return value[:-3] + "y"
    if value.endswith("s") and not value.endswith("ss"):
        return value[:-1]
    return value


def _relationship_scope_requirements(
    *,
    question: str,
    identified_values: str | None = None,
    sql: str | None = None,
) -> tuple[
    set[str],
    dict[str, tuple[str, str]],
    set[str],
]:
    """Return anchors, unsafe output requirements, and safe output names.

    unsafe mapping:
        output_name -> (owner_table, broadening_parent_table)
    """

    intent = build_question_intent(question)
    if not intent.require_scoped_relationship_integrity:
        return set(), {}, set()

    anchors = _anchor_tables_from_identified_values(identified_values)
    if not anchors and sql:
        anchors = _anchor_tables_from_sql(sql)
    if not anchors:
        return set(), {}, set()

    owner_map = _schema_column_owner_map()
    unsafe: dict[str, tuple[str, str]] = {}
    safe_outputs: set[str] = set()

    for output_name in intent.required_output_columns:
        owners = owner_map.get(output_name.lower(), set())
        if len(owners) != 1:
            continue
        owner = next(iter(owners))

        output_is_safe = False
        fallback_parent: str | None = None

        for anchor in anchors:
            is_safe, broadening_parent = _scope_path_classification(
                anchor,
                owner,
            )
            if is_safe:
                output_is_safe = True
                break
            if fallback_parent is None and broadening_parent:
                fallback_parent = broadening_parent

        if output_is_safe:
            safe_outputs.add(output_name)
        elif fallback_parent is not None:
            unsafe[output_name] = (owner, fallback_parent)

    return anchors, unsafe, safe_outputs


def _ordered_schema_columns_for_table(table_name: str) -> list[str]:
    """Return live schema columns in SQLite order for one base table."""

    ordered = _schema_table_columns_ordered()
    wanted = table_name.lower()
    for name, columns in ordered.items():
        if name.lower() == wanted:
            return [str(column) for column in columns]
    return sorted(_schema_column_names_for_table(table_name))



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
                text[close + 1:],
                flags=re.IGNORECASE,
            ):
                explicit_columns = [
                    item.strip().strip('`"[]').lower()
                    for item in text[candidate_open + 1:close].split(",")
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

        body = text[open_paren + 1:close_paren].strip()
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
        normalized = normalize_text(expression)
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


def validate_scoped_anchor_full_details(
    sql: str,
    question: str,
    identified_values: str | None = None,
) -> list[str]:
    """Require every live anchor-table column for scoped full-detail requests."""

    intent = build_question_intent(question)
    if not intent.require_scoped_anchor_full_details:
        return []

    anchors = _anchor_tables_from_identified_values(identified_values)
    if not anchors:
        anchors = _anchor_tables_from_sql(sql)
    if not anchors:
        return [
            "Scoped full-details error: the question asks for all details of a "
            "specific anchored entity, but its base table could not be resolved "
            "from grounded filters or SQL."
        ]

    result_columns = _final_result_column_names(sql)
    errors: list[str] = []

    for anchor in sorted(anchors):
        required_columns = {
            column.lower()
            for column in _ordered_schema_columns_for_table(anchor)
        }
        if not required_columns:
            continue

        missing = sorted(required_columns - result_columns)
        if missing:
            errors.append(
                "Scoped full-details error: all details were requested for the "
                f"anchored {anchor} entity, but the final result schema is missing "
                "live column(s): " + ", ".join(missing) + ". Include every anchor "
                "column in the TARGET entity-details result schema. For mixed-scope "
                "UNION answers, keep those columns aligned across branches and use "
                "NULL placeholders in peer/broader-scope branches instead of "
                "duplicating full target details onto every peer row."
            )

    return errors


def build_relationship_scope_contract(
    *,
    question: str,
    identified_values: str | None = None,
    sql: str | None = None,
) -> str:
    """Build a schema-derived A5/A6 prompt contract for mixed-scope questions."""

    intent = build_question_intent(question)
    if not intent.require_scoped_relationship_integrity:
        return "No additional relationship-scope contract."

    anchors, unsafe, safe_outputs = _relationship_scope_requirements(
        question=question,
        identified_values=identified_values,
        sql=sql,
    )

    if not unsafe and not intent.require_scoped_anchor_full_details:
        return "No unsupported entity-specific relationship was detected."

    lines = [
        "RELATIONSHIP-SCOPE PLAN:",
        "Anchored entity table(s): "
        + (", ".join(sorted(anchors)) if anchors else "unresolved")
        + ".",
    ]

    if intent.require_scoped_anchor_full_details:
        if anchors:
            for anchor in sorted(anchors):
                columns = _ordered_schema_columns_for_table(anchor)
                if columns:
                    lines.append(
                        "SCOPED FULL-DETAILS: include every live column from "
                        f"{anchor} for the TARGET entity-details branch: "
                        + ", ".join(columns)
                        + ". When peer comparison is also active, separate the "
                        "target from peers. Use result_scope='target_entity_details' "
                        "for the anchored target and result_scope='peer_comparison' "
                        "for the peer rows. The peer branch should contain only "
                        "identity + fields actually required for comparison; use "
                        "NULL placeholders for target-only detail fields. In a "
                        "mixed-scope UNION/UNION ALL answer, keep one aligned result "
                        "schema across every branch. Do not switch this into a "
                        "global wildcard over every related table mentioned in the "
                        "question."
                    )
        else:
            lines.append(
                "SCOPED FULL-DETAILS is active. Resolve the specifically filtered "
                "entity from retrieved/grounded values, then include every live "
                "column of that anchor table in the target_entity_details branch. "
                "If peers are requested, keep peer_comparison separate and compact."
            )

    if safe_outputs:
        lines.append(
            "Entity/relationship-safe outputs: "
            + ", ".join(sorted(safe_outputs))
            + "."
        )

    grouped: dict[str, list[str]] = {}
    for output_name, (_owner, parent) in unsafe.items():
        grouped.setdefault(parent, []).append(output_name)

    for parent, outputs in sorted(grouped.items()):
        label = _scope_label(parent)
        lines.append(
            "Broader-scope fallback required at "
            f"{parent}: "
            + ", ".join(sorted(outputs))
            + "."
        )
        lines.append(
            "Expose those broader-scope result columns with explicit "
            f"{label}_... aliases (for example "
            + ", ".join(
                f"{label}_{output}"
                for output in sorted(outputs)
            )
            + ")."
        )

    if safe_outputs:
        lines.extend(
            [
                "MIXED SCOPE RULE: do NOT attach broader-scope rows to "
                "entity/peer rows in the same relational row.",
                "Return scope-separated branches, preferably UNION ALL, with "
                "a result_scope discriminator. The entity/peer branch should "
                "use NULL placeholders for broader-scope columns; the broader "
                "scope branch should use NULL placeholders for entity-only "
                "columns. Keep the same result-column order in every branch.",
            ]
        )

    if intent.require_peer_comparison:
        lines.extend(
            [
                "PEER RULE: derive the peer set from the anchored entity's "
                "relational context; do not broaden to unrelated peers globally.",
                "TARGET/PEER RESULT-SCOPE RULE: when scoped full-details and peer "
                "comparison are both active, do not merge target and peers under "
                "one result_scope. Use a dedicated target_entity_details branch "
                "for the anchored row and a separate peer_comparison branch for "
                "the other rows. The peer branch must exclude the anchored target."
            ]
        )

    lines.append(
        "Never claim the broader-scope rows belong specifically to the "
        "anchored entity unless a direct scope-preserving FK path exists."
    )

    return "\n".join(lines)


def _has_scope_prefixed_alias(
    sql: str,
    *,
    output_name: str,
    parent_table: str,
) -> bool:
    """Check the final result schema for the required explicit parent prefix."""

    label = _scope_label(parent_table)
    expected = f"{label}_{output_name}".lower()
    return expected in _final_result_column_names(sql)


def _has_result_scope_column(sql: str) -> bool:
    """Return True when result_scope is exposed by the final result schema."""

    return "result_scope" in _final_result_column_names(sql)


def validate_scoped_relationship_integrity(
    sql: str,
    question: str,
    identified_values: str | None = None,
) -> list[str]:
    """Enforce truthful scope without blocking useful parent-level fallback."""

    intent = build_question_intent(question)
    if not intent.require_scoped_relationship_integrity:
        return []

    anchors, unsafe, safe_outputs = _relationship_scope_requirements(
        question=question,
        identified_values=identified_values,
        sql=sql,
    )

    if not unsafe:
        return []

    referenced = extract_referenced_tables(sql)
    errors: list[str] = []

    for output_name, (owner_table, parent_table) in sorted(unsafe.items()):
        if owner_table not in referenced:
            # Missing required table/output is reported by the existing topic /
            # projection validators. Avoid duplicating the same failure here.
            continue

        if not _has_scope_prefixed_alias(
            sql,
            output_name=output_name,
            parent_table=parent_table,
        ):
            errors.append(
                "Relationship-scope error: "
                f"{output_name} comes from {owner_table}, but relative to the "
                f"filtered entity in {', '.join(sorted(anchors))} the live FK "
                f"path broadens through {parent_table}. Return it only as "
                f"{_scope_label(parent_table)}_{output_name} (or an equivalent "
                "explicitly parent-scoped result column); do not present it as "
                "entity-specific ownership."
            )

    if unsafe and safe_outputs:
        normalized_sql = normalize_text(sql)
        if not re.search(r"\bunion(?:\s+all)?\b", normalized_sql):
            errors.append(
                "Relationship-scope separation error: this answer mixes "
                "entity/peer outputs with broader parent-scope outputs. Use "
                "separate result branches (normally UNION ALL) instead of "
                "joining the broader-scope rows onto every entity/peer row."
            )

        if not _has_result_scope_column(sql):
            errors.append(
                "Relationship-scope separation error: mixed-scope results need "
                "a result_scope output so entity/peer rows and broader-scope "
                "fallback rows cannot be mistaken for one another."
            )

    return errors


def _base_table_reference_count(sql: str, table_name: str) -> int:
    return len(
        re.findall(
            rf"\b(?:from|join)\s+{re.escape(table_name)}\b",
            normalize_text(sql),
            flags=re.IGNORECASE,
        )
    )


def validate_peer_comparison_coverage(
    sql: str,
    question: str,
    identified_values: str | None = None,
) -> list[str]:
    """Ensure an explicit target-vs-rest request contains a real peer scan."""

    intent = build_question_intent(question)
    if not intent.require_peer_comparison:
        return []

    anchors = _anchor_tables_from_identified_values(identified_values)
    if not anchors:
        anchors = _anchor_tables_from_sql(sql)
    if not anchors:
        return []

    errors: list[str] = []

    for anchor in sorted(anchors):
        # A valid peer comparison normally references the anchor relation once
        # to identify the target/context and again to scan the peer set.  This
        # covers CTE, correlated-subquery and self-join formulations without
        # forcing one specific SQL template.
        if _base_table_reference_count(sql, anchor) >= 2:
            continue

        errors.append(
            "Peer-comparison coverage error: the question asks to compare the "
            f"filtered {anchor} entity with the rest/other peers, but the SQL "
            "does not contain a separate target/context lookup and peer scan. "
            "Use a second reference to the peer relation (CTE, subquery, or "
            "self-join) and constrain the peers to the target's relational "
            "context."
        )

    return errors


def _result_scope_literals(sql: str) -> set[str]:
    """Return literal values projected as result_scope across UNION branches."""

    return {
        match.group(1).strip().lower()
        for match in re.finditer(
            r"['\"]([^'\"]+)['\"]\s+as\s+result_scope\b",
            sql,
            flags=re.IGNORECASE,
        )
        if match.group(1).strip()
    }


def validate_target_peer_scope_separation(
    sql: str,
    question: str,
) -> list[str]:
    """Keep a full-detail target row separate from compact comparison peers.

    A combined scope such as ``activity_peer_comparison`` makes the formatter
    unable to distinguish the specifically requested entity from comparison
    rows and encourages every peer to inherit all target-detail fields.
    """

    intent = build_question_intent(question)
    if not (
        intent.require_scoped_anchor_full_details
        and intent.require_peer_comparison
    ):
        return []

    scopes = _result_scope_literals(sql)
    has_target = any(
        ("target" in scope and ("detail" in scope or "entity" in scope))
        or scope == "target_entity_details"
        for scope in scopes
    )
    has_peer = any("peer" in scope for scope in scopes)

    errors: list[str] = []
    if not has_target or not has_peer:
        errors.append(
            "Target/peer scope separation error: all details were requested for "
            "the anchored target while comparison with peers was also requested. "
            "Return the anchored row in a dedicated result_scope such as "
            "'target_entity_details' and return the other comparison rows in a "
            "separate 'peer_comparison' scope. Do not combine target + peers in "
            "one scope such as 'activity_peer_comparison'."
        )

    # Separate target + peer branches require at least one UNION boundary.
    if has_target and has_peer and re.search(r"\bunion(?:\s+all)?\b", sql, re.IGNORECASE) is None:
        errors.append(
            "Target/peer scope separation error: target details and peer "
            "comparison must be emitted as separate UNION/UNION ALL branches."
        )

    return errors



def _validate_exact_direct_projection(
    sql: str,
    intent: QuestionIntent,
) -> list[str]:
    """Require exactly the fields explicitly requested for selective answers.

    This is intentionally about the FINAL answer projection only. Filter/join
    columns remain free to appear in WHERE/ON/EXISTS/GROUP BY as needed.
    """

    if not intent.require_exact_direct_projection:
        return []

    expected_order = list(intent.exact_direct_output_columns)
    expected = set(expected_order)
    if not expected:
        return []

    final_columns = _final_result_column_names(sql)
    if not final_columns:
        # Fall back to the simple parser for ordinary SELECTs if CTE resolution
        # cannot infer the final schema.
        final_columns = set(extract_simple_selected_columns(sql))

    errors: list[str] = []
    if "*" in final_columns:
        errors.append(
            "Exact selective projection error: the user named specific output "
            "fields, so SELECT * is not allowed. Return only: "
            + ", ".join(expected_order)
            + "."
        )
        return errors

    missing = sorted(expected - final_columns)
    extras = sorted(final_columns - expected)

    if missing:
        errors.append(
            "Exact selective projection error: the final SELECT is missing "
            "requested output field(s): " + ", ".join(missing) + "."
        )

    if extras:
        errors.append(
            "Exact selective projection error: the final SELECT exposes "
            "unrequested output field(s): " + ", ".join(extras) + ". "
            "Keep filter/join fields internal and do not add identity columns "
            "unless the user explicitly requested them."
        )

    return errors

def validate_question_intent_contract(sql: str, question: str, semantic_contract=None) -> list[str]:
    """Validate high-confidence semantics extracted directly from the question."""

    intent = semantic_contract or build_question_intent(question)
    if not intent.has_contract:
        return []

    errors: list[str] = []
    errors.extend(intent.contract_errors)
    errors.extend(_validate_database_table_listing(sql, intent))
    errors.extend(_validate_contract_tables(sql, intent))
    errors.extend(_validate_contract_filters(sql, intent))
    errors.extend(_validate_exact_direct_projection(sql, intent))
    errors.extend(_validate_explicit_year_temporal_contract(sql, intent))
    errors.extend(_validate_project_expense_row_listing(sql, intent))
    errors.extend(_validate_contract_expense_aggregation(sql, intent))
    errors.extend(_validate_generic_aggregate_ranking(sql, intent))
    errors.extend(_validate_contract_budget_ratio(sql, intent))
    errors.extend(_validate_contract_percentage_output(sql, intent))
    errors.extend(_validate_correct_budget_percentage_direction(sql, intent))
    errors.extend(_validate_budget_percentage_ranking_stage(sql, intent))
    errors.extend(_validate_top_expense_categories(sql, intent))
    errors.extend(_validate_remaining_budget(sql, intent))
    errors.extend(_validate_current_delivery_problem(sql, intent))
    errors.extend(_validate_material_delivery_balance(sql, intent))
    errors.extend(_validate_po_expense_preaggregation(sql, intent))
    errors.extend(_validate_lowest_vendor_active_stage(sql, intent))
    errors.extend(_validate_po_contractor_vendor_context(sql, intent))
    errors.extend(_validate_contract_distinct_projects(sql, intent))
    errors.extend(_validate_contractor_completion_projection_grain(sql, question))
    return errors


def _deduplicate_errors(errors: list[str]) -> list[str]:
    seen: set[str] = set()
    unique: list[str] = []
    for error in errors:
        key = " ".join(error.split()).lower()
        if key in seen:
            continue
        seen.add(key)
        unique.append(error)
    return unique


def _validate_sql_semantics_impl(
    sql: str,
    question: str,
    identified_values: str | None = None,
    identified_functions: str | None = None,
    semantic_contract=None,
) -> SQLSemanticValidationResult:
    """
    Check executable SQL against the user question and
    earlier Alpha-SQL reasoning.

    Hard correctness issues populate errors.

    Soft relevance/efficiency issues populate warnings and
    reduce quality_score without automatically rejecting an
    otherwise valid SQL query.
    """

    del identified_functions

    intent = semantic_contract or build_question_intent(question)

    # Schema-wide lookup is a special heterogeneous-result contract checked
    # against the LIVE schema, so normal single-table projection/topic
    # validators must not collapse it back to projects or reject its
    # additional owner tables.
    if intent.require_schema_wide_column_lookup:
        schema_wide_errors = validate_schema_wide_column_lookup(
            sql=sql,
            question=question,
        )

        return SQLSemanticValidationResult(
            is_valid=not schema_wide_errors,
            errors=_deduplicate_errors(schema_wide_errors),
            warnings=[],
            quality_score=0.0 if schema_wide_errors else 1.0,
        )

    if intent.require_project_expense_vendor_projection:
        projection_errors = validate_project_expense_vendor_projection(
            sql=sql,
            question=question,
        )

        return SQLSemanticValidationResult(
            is_valid=not projection_errors,
            errors=_deduplicate_errors(projection_errors),
            warnings=[],
            quality_score=0.0 if projection_errors else 1.0,
        )

    errors: list[str] = validate_canonical_entities(sql, intent.entity_filters) if semantic_contract is not None else []

    errors.extend(
        validate_question_intent_contract(
            sql=sql,
            question=question,
            semantic_contract=intent,
        )
    )

    errors.extend(
        validate_select_clause(
            sql
        )
    )

    errors.extend(
        validate_required_filters(
            sql=sql,
            identified_values=(
                identified_values
            ),
        )
    )

    errors.extend(
        validate_requested_ordering(
            sql=sql,
            question=question,
        )
    )

    errors.extend(
        validate_required_output_columns(
            sql=sql,
            question=question,
            identified_values=identified_values,
        )
    )

    errors.extend(
        validate_scoped_anchor_full_details(
            sql=sql,
            question=question,
            identified_values=identified_values,
        )
    )

    errors.extend(
        validate_question_topic_alignment(
            sql=sql,
            question=question,
        )
    )

    errors.extend(
        validate_tautological_column_comparisons(
            sql=sql,
        )
    )

    errors.extend(
        validate_join_on_clause_coverage(
            sql=sql,
        )
    )

    errors.extend(
        validate_join_relationships(
            sql=sql,
        )
    )

    errors.extend(
        validate_required_aggregation(
            sql=sql,
            question=question,
        )
    )

    errors.extend(
        validate_project_spending_aggregation_shape(
            sql=sql,
            question=question,
        )
    )

    errors.extend(
        validate_relative_time_filter(
            sql=sql,
            question=question,
        )
    )

    errors.extend(
        validate_forbidden_unrequested_active_filter(
            sql=sql,
            question=question,
        )
    )

    errors.extend(
        validate_scoped_relationship_integrity(
            sql=sql,
            question=question,
            identified_values=identified_values,
        )
    )

    errors.extend(
        validate_peer_comparison_coverage(
            sql=sql,
            question=question,
            identified_values=identified_values,
        )
    )

    errors.extend(
        validate_target_peer_scope_separation(
            sql=sql,
            question=question,
        )
    )

    (
        quality_score,
        warnings,
    ) = calculate_semantic_quality(
        sql=sql,
        question=question,
        identified_values=(
            identified_values
        ),
    )

    errors = _deduplicate_errors(errors)

    if errors:
        quality_score = 0.0

    return SQLSemanticValidationResult(
        is_valid=not errors,
        errors=errors,
        warnings=warnings,
        quality_score=quality_score,
    )

def validate_canonical_entities(sql, entities):
    """Hard errors for values the user stated explicitly (quoted or field = value)."""
    return [problem for problem, entity in _canonical_entity_problems(sql, entities)
            if getattr(entity, "explicit", False)]


def unconfirmed_entity_warnings(sql, entities):
    """
    Soft problems for values a parser only guessed from loose wording.

    A wrong guess must not reject every candidate: these lower the SQL's
    semantic score instead, and the candidates still reach human review.
    """
    return [problem for problem, entity in _canonical_entity_problems(sql, entities)
            if not getattr(entity, "explicit", False)]


def _canonical_entity_problems(sql, entities):
    """(problem, entity) for every canonical value obligation the SQL misses."""
    from app.alpha_sql.action_executor import extract_sql_text_filters, _extract_base_table_aliases
    aliases = _extract_base_table_aliases(sql)
    filters = extract_sql_text_filters(sql)
    errors = []
    for entity in entities:
        if entity.grounding_status != "grounded":
            errors.append((f"Explicit entity lookup could not be grounded: {entity.qualified_column} "
                           f"for {entity.raw_text!r} ({entity.grounding_status}). Do not delete or retype this condition.", entity))
            continue
        found = False
        # The entity's own field, plus other fields storing the same exact value.
        owners = [(entity.table, entity.column, entity.operator, entity.canonical_value)] + [
            (t, c, "=", v) for t, c, v in getattr(entity, "alternative_columns", ())
        ]
        for column, operator, value in filters:
            parts = column.casefold().split(".")
            table = aliases.get(parts[0], parts[0]) if len(parts) == 2 else None
            for owner_table, owner_column, owner_operator, owner_value in owners:
                if parts[-1] != owner_column or not (
                    table == owner_table or (table is None and owner_table in aliases.values())
                ):
                    continue
                if operator == owner_operator and value.casefold() == owner_value.casefold():
                    found = True
                # A unique prefix completion: "= value" returns the same rows.
                elif operator == "=" and value.casefold() in {
                    v.casefold() for v in getattr(entity, "equivalent_values", ())
                }:
                    found = True
        if not found:
            errors.append(("SQL dropped a strongly grounded entity condition: " + entity.to_prompt(), entity))
    return errors


@timed("semantic_validation")
def validate_sql_semantics(sql, question, identified_values=None, identified_functions=None, semantic_contract=None):

    from app.database.project_profile import is_wrench_schema
    if is_wrench_schema():
        from app.alpha_sql.wrench_contract import validate
        return validate(sql, question, identified_values, semantic_contract or build_question_intent(question))

    from app.alpha_sql.question_intent import _active_contract
    from app.alpha_sql.structural_validator import validate_structure
    intent = semantic_contract or build_question_intent(question)
    token = _active_contract.set(intent)
    try:
        result = _validate_sql_semantics_impl(sql,question,identified_values,identified_functions,semantic_contract)
        structural_errors = [] if intent.require_schema_wide_column_lookup else validate_structure(sql,intent,check_entities=semantic_contract is not None)
        result.errors = _deduplicate_errors(result.errors + structural_errors)
        result.is_valid = not result.errors
        if result.errors: result.quality_score = 0.0
        return result
    finally:
        _active_contract.reset(token)
