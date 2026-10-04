"""Table topic and join relationship rules.

Question-topic table alignment, tautological comparisons, JOIN ... ON coverage
and join relationships checked against the schema's allowed join pairs. Used by
validator.py.
"""

from __future__ import annotations

import re

from app.alpha_sql.intent.pipeline import build_question_intent
from app.alpha_sql.validation.sql_relations import (
    _extract_simple_join_on_clauses,
    extract_cte_relation_sources,
    extract_derived_relation_sources,
    extract_qualified_column_equalities,
)
from app.alpha_sql.validation.sql_structure import (
    extract_referenced_tables,
    extract_table_aliases,
    normalize_sql_fragment,
)
from app.database.schema_reader import (
    get_allowed_join_pairs,
    read_database_schema,
)


def detect_required_topic_tables(
    question: str,
) -> set[str]:
    """
    Infer EPC topic tables directly from the current question.

    This acts as a deterministic guardrail against stale-pattern
    hallucinations such as answering an expense question with
    an active-projects query.
    """

    q = normalize_sql_fragment(question)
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

    if re.search(r"\b(project|projects)\b", q) and not re.search(
        r"\bproject expenses?\b",
        q,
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
        required_tables = detect_required_topic_tables(question)

    if not required_tables:
        return []

    sql_lower = normalize_sql_fragment(sql)
    referenced_tables = extract_referenced_tables(sql)

    errors: list[str] = []

    for table in sorted(required_tables):
        if table not in referenced_tables and not re.search(
            rf"\b{re.escape(table)}\b",
            sql_lower,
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
    live_tables = {str(name).lower() for name in schema.get("tables", {})}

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

            if (left_item, right_item) in allowed_pairs or (
                right_item,
                left_item,
            ) in allowed_pairs:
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

    sources = derived_sources.get(qualifier.lower())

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


def validate_tautological_column_comparisons(
    sql: str,
) -> list[str]:
    """Reject equality predicates that compare a column with itself."""

    normalized_sql = normalize_sql_fragment(sql)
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

    live_tables = {str(name).lower() for name in schema.get("tables", {})}
    allowed_pairs = get_allowed_join_pairs(schema)
    aliases = extract_table_aliases(sql)
    cte_sources = extract_cte_relation_sources(sql)
    derived_sources = extract_derived_relation_sources(sql)
    errors: list[str] = []

    for joined_table, joined_qualifier, on_clause in _extract_simple_join_on_clauses(
        sql
    ):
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
        if left[0].lower() == right[0].lower() and left[1].lower() == right[1].lower():
            errors.append(
                "Tautological self-comparison is not a valid JOIN relationship: "
                f"{left[0]}.{left[1]} = {right[0]}.{right[1]}."
            )
            continue

        left_text = ", ".join(
            f"{table}.{column}" for table, column in sorted(left_candidates)
        )
        right_text = ", ".join(
            f"{table}.{column}" for table, column in sorted(right_candidates)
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
