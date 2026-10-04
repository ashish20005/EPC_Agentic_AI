"""Projection / output-column rules.

Required identifier and explicitly requested output columns, the SELECT clause
check, budget-percentage expressions and the project-expense-vendor projection.
Used by validator.py, quality.py and rules/contract_budget.py.
"""

from __future__ import annotations

import re

from app.alpha_sql.intent.detectors.output_scope import _direct_output_scope
from app.alpha_sql.intent.detectors.projection import detect_direct_projection_columns
from app.alpha_sql.intent.pipeline import build_question_intent
from app.alpha_sql.validation.result_columns import _final_result_column_names
from app.alpha_sql.validation.rules.wildcards import (
    infer_full_row_wildcard_tables,
    selects_required_wildcards,
)
from app.alpha_sql.validation.schema import _schema_column_names_for_table
from app.alpha_sql.validation.sql_structure import (
    extract_referenced_tables,
    extract_select_clause,
    extract_simple_selected_columns,
    extract_table_aliases,
    normalize_select_expression,
    normalize_sql_fragment,
    split_select_expressions,
)
from app.domain.catalog import ENTITY_IDENTIFIER_COLUMNS
from app.domain.vocabulary import COLUMN_ALIASES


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

    normalized_question = normalize_sql_fragment(_direct_output_scope(question))

    # When the user explicitly names answer fields, those fields are
    # authoritative.  Generic entity words elsewhere in the same clause may
    # merely identify the row being filtered (for example "dates for project
    # Gamma") and must not force an extra *_name output.
    explicit_projection = set(detect_direct_projection_columns(question))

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

    if not any(word in normalized_question for word in request_words):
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
            required.add(identifier_column)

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

    normalized_question = normalize_sql_fragment(question)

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
            requested.add(column_name)

    requested.update(detect_required_identifier_columns(question))

    return requested


def validate_select_clause(
    sql: str,
) -> list[str]:
    """
    Detect invalid or repeated SELECT expressions.
    """

    errors: list[str] = []

    select_clause = extract_select_clause(sql)

    if not select_clause:
        return [("The SQL does not contain a valid SELECT clause.")]

    expressions = split_select_expressions(select_clause)

    seen_expressions: set[str] = set()

    for expression in expressions:
        normalized_expression = normalize_sql_fragment(expression)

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

        duplicate_key = normalize_select_expression(expression)

        # Two different output columns may legitimately use the same literal
        # placeholder in a UNION branch, e.g.
        #   NULL AS project_material_name, NULL AS project_po_number
        # They are distinct result columns because their aliases differ. Keep
        # the old duplicate protection for real column/expression repeats.
        alias_match = re.search(
            r"\bas\s+([a-z_][a-z0-9_]*)\s*$",
            normalize_sql_fragment(expression),
            flags=re.IGNORECASE,
        )
        if alias_match is not None and (
            duplicate_key in {"null", "true", "false"}
            or re.fullmatch(r"-?\d+(?:\.\d+)?", duplicate_key)
            or re.fullmatch(r"'(?:''|[^'])*'", duplicate_key)
            or re.fullmatch(r'"(?:""|[^"])*"', duplicate_key)
        ):
            duplicate_key = duplicate_key + "::alias=" + alias_match.group(1).lower()

        if duplicate_key in seen_expressions:
            errors.append(
                (f"The SELECT list contains a repeated expression: {expression}.")
            )

        seen_expressions.add(duplicate_key)

    return errors


def _compact_sql_expression(value: str) -> str:
    return re.sub(r"\s+", "", normalize_sql_fragment(value))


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
    select_clause = normalize_sql_fragment(raw_select_clause)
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
            normalized_expression = normalize_sql_fragment(expression)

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

    requested = set(detect_direct_projection_columns(question))

    direct_scope = normalize_sql_fragment(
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


def build_project_expense_vendor_projection_sql(
    question: str,
) -> str | None:
    """Build deterministic SQL for the selective filter-bundle contract.

    purchase_orders is used through EXISTS so multiple matching purchase orders
    cannot duplicate one matching expense row.
    """

    intent = build_question_intent(question)

    if not intent.require_project_expense_vendor_projection:
        return None

    if not (
        intent.bundle_project_id
        and intent.bundle_expense_amount
        and intent.bundle_vendor_id
    ):
        return None

    projection_map = {
        "expense_category": "pe.expense_category",
        "expense_date": "pe.expense_date",
        "amount": "pe.amount",
        "description": "pe.description",
        "location": "p.location",
        "project_name": "p.project_name",
        "approved_budget": "p.approved_budget",
        "project_status": "p.project_status",
        "start_date": "p.start_date",
        "planned_end_date": "p.planned_end_date",
        "actual_end_date": "p.actual_end_date",
        "client_name": "p.client_name",
    }

    output_order = intent.requested_output_order or sorted(
        intent.required_output_columns
    )

    if not output_order:
        return None

    # Vendor/PO display rows can have one-to-many cardinality and are left to
    # normal SQL planning. The deterministic shortcut handles outputs owned by
    # project_expenses/projects, which covers this failure mode exactly.
    if any(column not in projection_map for column in output_order):
        return None

    projection = ", ".join(projection_map[column] for column in output_order)

    return (
        f"SELECT {projection}\n"
        "FROM project_expenses AS pe\n"
        "JOIN projects AS p ON pe.project_id = p.project_id\n"
        f"WHERE p.project_id = {intent.bundle_project_id}\n"
        f"  AND pe.amount = {intent.bundle_expense_amount}\n"
        "  AND EXISTS (\n"
        "      SELECT 1\n"
        "      FROM purchase_orders AS po\n"
        "      WHERE po.project_id = p.project_id\n"
        f"        AND po.vendor_id = {intent.bundle_vendor_id}\n"
        "  )"
    )


def validate_project_expense_vendor_projection(
    sql: str,
    question: str,
) -> list[str]:
    """Hard-check a recognized selective bundle against deterministic SQL."""

    expected_sql = build_project_expense_vendor_projection_sql(question)
    if expected_sql is None:
        return [
            "The selective project/expense/vendor projection could not be "
            "constructed from the grounded question contract."
        ]

    def compact(value: str) -> str:
        return re.sub(
            r"\s+",
            " ",
            value.strip().rstrip(";").strip(),
        ).lower()

    if compact(sql) == compact(expected_sql):
        return []

    intent = build_question_intent(question)
    outputs = intent.requested_output_order or sorted(intent.required_output_columns)

    return [
        "This question has a selective output contract. project_id, expense "
        "amount and vendor_id are filters only; they must not automatically "
        "become output columns or force project_name/vendor_name. Required "
        "outputs: "
        + ", ".join(outputs)
        + ". Use project_expenses -> projects for the requested fields and "
        "an EXISTS check over purchase_orders.vendor_id for the vendor filter."
    ]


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
        normalize_sql_fragment(expression)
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
    if any(f"{qualifier}.*" in expressions for qualifier in valid_qualifiers):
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

    required_outputs.update(detect_direct_requested_output_columns(question))

    if not intent.require_aggregate_ranking:
        required_outputs.update(detect_required_identifier_columns(question))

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
                    expected = ", ".join(f"{table}.*" for table in ordered_tables)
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

    select_clause = normalize_sql_fragment(extract_select_clause(sql))
    if intent.require_project_expense_rows and re.fullmatch(
        r"(?:[a-z_][a-z0-9_]*\.)?\*",
        select_clause,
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

        errors.append(f"The SELECT list is missing a required output: {output_name}.")

    return errors
