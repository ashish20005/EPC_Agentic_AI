"""Relationship scope contract rules (anchor entity, related scope, peers).

Anchors from identified values/SQL, scope path classification, the scoped
full-details / relationship-integrity / peer-comparison checks. Used by
validator.py, quality.py and action_executor (via the facade).
"""

from __future__ import annotations

import re

from app.alpha_sql.question_intent import build_question_intent
from app.alpha_sql.validation.result_columns import _final_result_column_names
from app.alpha_sql.validation.schema import (
    _ordered_schema_columns_for_table,
    _schema_column_owner_map,
    _schema_identifier_columns,
    _schema_relationship_edges,
)
from app.alpha_sql.validation.sql_structure import (
    extract_referenced_tables,
    extract_table_aliases,
    normalize_sql_fragment,
)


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

    for match in pattern.finditer(normalize_sql_fragment(sql)):
        qualifier = match.group("qualifier")
        column = match.group("column").lower()

        if qualifier:
            table_name = aliases.get(qualifier.lower())
            if table_name and column in identifiers.get(table_name.lower(), set()):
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
            column.lower() for column in _ordered_schema_columns_for_table(anchor)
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
            "Entity/relationship-safe outputs: " + ", ".join(sorted(safe_outputs)) + "."
        )

    grouped: dict[str, list[str]] = {}
    for output_name, (_owner, parent) in unsafe.items():
        grouped.setdefault(parent, []).append(output_name)

    for parent, outputs in sorted(grouped.items()):
        label = _scope_label(parent)
        lines.append(
            "Broader-scope fallback required at "
            f"{parent}: " + ", ".join(sorted(outputs)) + "."
        )
        lines.append(
            "Expose those broader-scope result columns with explicit "
            f"{label}_... aliases (for example "
            + ", ".join(f"{label}_{output}" for output in sorted(outputs))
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
                "the other rows. The peer branch must exclude the anchored target.",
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
        normalized_sql = normalize_sql_fragment(sql)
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
            normalize_sql_fragment(sql),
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
        intent.require_scoped_anchor_full_details and intent.require_peer_comparison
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
    if (
        has_target
        and has_peer
        and re.search(r"\bunion(?:\s+all)?\b", sql, re.IGNORECASE) is None
    ):
        errors.append(
            "Target/peer scope separation error: target details and peer "
            "comparison must be emitted as separate UNION/UNION ALL branches."
        )

    return errors
