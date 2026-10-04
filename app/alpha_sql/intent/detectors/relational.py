"""Relational and scope detectors: project/expense/vendor bundles, schema-wide
column lookups, project date scope, peer comparison and relational detail
outputs. Called by ``build_question_intent``.
"""

from __future__ import annotations

import re

from app.alpha_sql.intent.detectors.full_row import (
    _is_full_row_wildcard_request,
    _detect_full_row_tables,
)
from app.alpha_sql.intent.detectors.topics import _contains_project_topic
from app.alpha_sql.intent.normalize import (
    _normalize_and_repair_question,
    _has,
)


def _detect_project_expense_vendor_bundle(
    question: str,
) -> tuple[str, str, str] | None:
    """Detect the project_id + expense amount + vendor_id filter bundle.

    The same three filters can drive either an all-values answer or a selective
    projection. The detector is tolerant of common spelling variants seen in
    chat, including ``expence amont`` as well as ``expense amount``.
    """

    q = _normalize_and_repair_question(question)

    project_match = re.search(
        r"\bproject[_\s]*id\b\s*(?:=|==|is|equals?|of)?\s*"
        r"(?P<value>\d+)\b",
        q,
        flags=re.IGNORECASE,
    )

    amount_match = re.search(
        r"\b(?:expense|expence|expenditure|cost)\s+"
        r"(?:amount|amont|value)\b\s*(?:=|==|is|equals?|of)?\s*"
        r"(?P<value>\d+(?:\.\d+)?)\b",
        q,
        flags=re.IGNORECASE,
    )

    vendor_match = re.search(
        r"\bvendor[_\s]*id\b\s*(?:=|==|is|equals?|of)?\s*"
        r"(?P<value>\d+)\b",
        q,
        flags=re.IGNORECASE,
    )

    if not (project_match and amount_match and vendor_match):
        return None

    return (
        project_match.group("value"),
        amount_match.group("value"),
        vendor_match.group("value"),
    )


def _detect_schema_wide_column_lookup(
    question: str,
) -> tuple[str, str, str, bool] | None:
    """Detect requests to search every table that owns a filtered column.

    Example:
        show me all values of tables column values whose project_id is 1

    Returns:
        (column, operator, value, value_is_text)

    Explicitly named table requests are intentionally excluded. They continue
    to use the existing multi-table wildcard JOIN contract.
    """

    q = _normalize_and_repair_question(question)

    if not _is_full_row_wildcard_request(q):
        return None

    if _detect_full_row_tables(q):
        return None

    if not _has(
        q,
        r"\b(?:all\s+)?tables?\b|\bacross\s+(?:the\s+)?database\b|"
        r"\bevery\s+table\b|\ball\s+database\s+tables\b",
    ):
        return None

    # Accept SQL-like "=" and natural-language "is"/"equals".
    # The identifier must look like a real SQL column name.
    match = re.search(
        r"\b(?P<column>[a-zA-Z_][a-zA-Z0-9_]*)\s*"
        r"(?P<operator>=|==|\bis\b|\bequals?\b)\s*"
        r"(?P<value>"
        r"'[^']*'|\"[^\"]*\"|-?\d+(?:\.\d+)?|[a-zA-Z][a-zA-Z0-9_.-]*"
        r")",
        question,
        flags=re.IGNORECASE,
    )

    if match is None:
        return None

    column = match.group("column").strip().lower()
    raw_operator = match.group("operator").strip().lower()
    raw_value = match.group("value").strip()

    operator = "=" if raw_operator in {"=", "==", "is", "equal", "equals"} else "="

    value_is_text = (
        (raw_value.startswith("'") and raw_value.endswith("'"))
        or (raw_value.startswith('"') and raw_value.endswith('"'))
        or re.fullmatch(r"-?\d+(?:\.\d+)?", raw_value) is None
    )

    if (raw_value.startswith("'") and raw_value.endswith("'")) or (
        raw_value.startswith('"') and raw_value.endswith('"')
    ):
        value = raw_value[1:-1]
    else:
        value = raw_value

    return column, operator, value, value_is_text


def _detect_project_date_scope(question: str) -> str | None:
    """Resolve project date wording to project-end vs milestone schedule scope.

    Returns:
        "project_end" for explicit end/completion date wording.
        "milestone" for bare planned/actual date pairs in project context.
        None when this rule does not apply.
    """

    q = _normalize_and_repair_question(question.replace("_", " "))
    if not _contains_project_topic(q):
        return None

    explicit_end_pair = re.search(
        r"\bplanned(?P<planned_qual>\s+(?:end|completion))?\s*"
        r"(?:and|&|vs\.?|versus|/)\s*actual"
        r"(?P<actual_qual>\s+(?:end|completion))?\s+dates?\b",
        q,
        flags=re.IGNORECASE,
    )
    if explicit_end_pair is not None:
        if explicit_end_pair.group("planned_qual") or explicit_end_pair.group(
            "actual_qual"
        ):
            return "project_end"
        return "milestone"

    if re.search(
        r"\bplanned\s+date\s*(?:and|&|vs\.?|versus|/)\s*actual\s+date\b",
        q,
        flags=re.IGNORECASE,
    ):
        return "milestone"

    # Fully spelled explicit project end-date pairs should remain project-level.
    if re.search(r"\bplanned\s+(?:end|completion)\s+date\b", q) and re.search(
        r"\bactual\s+(?:end|completion)\s+date\b", q
    ):
        return "project_end"

    return None


def _requests_scoped_relationship_integrity(question: str) -> bool:
    """Detect possessive/relationship wording that claims entity-specific data.

    This is intentionally schema-agnostic.  The semantic validator later uses
    live foreign keys to decide whether the requested relationship is actually
    supported at that scope.
    """

    q = _normalize_and_repair_question(question)
    return bool(
        _has(
            q,
            r"\b(?:its|their|his|her)\b|"
            r"\b(?:related|linked|associated)\s+(?:to|with)\b|"
            r"\bbelong(?:s|ing)?\s+to\b|"
            r"\bused\s+(?:by|for)\b|"
            r"\bfor\s+(?:this|that)\s+(?:specific\s+)?"
            r"(?:record|entity|item|activity|project|vendor|material|"
            r"contractor|purchase\s+order)\b",
        )
    )


def _requests_peer_comparison(question: str) -> bool:
    """Detect explicit target-vs-peer comparison wording."""

    q = _normalize_and_repair_question(question)
    return bool(
        _has(q, r"\bcompar(?:e|ed|ing|ison)\b")
        and _has(
            q,
            r"\b(?:the\s+)?rest\b|"
            r"\bothers?\b|"
            r"\bother\s+(?:rows?|items?|activities|projects|vendors|"
            r"materials|contractors|orders?)\b|"
            r"\bpeers?\b",
        )
    )


def detect_relational_detail_outputs(question: str) -> set[str]:
    """Infer answer fields from natural relationship-detail phrasing.

    The normal projection parser is intentionally conservative and focuses on
    explicit SHOW/LIST output scopes.  Compound questions also use natural
    forms such as "its contractor", "materials used", "the purchase order",
    and "its progress".  These are answer requests, not filter values.
    """

    q = _normalize_and_repair_question(question.replace("_", " "))
    outputs: set[str] = set()

    if _has(
        q,
        r"\bmaterials?\s+used\b|"
        r"\b(?:its|their)\s+materials?\b|"
        r"\bmaterials?\s+(?:related|linked|associated)\s+(?:to|with)\b",
    ):
        outputs.add("material_name")

    if _has(
        q,
        r"\b(?:its|their)\s+contractors?\b|"
        r"\bcontractors?\s+(?:for|of)\s+(?:this|that|the)\b",
    ):
        outputs.add("contractor_name")

    if _has(
        q,
        r"\b(?:its|their|the)\s+(?:purchase|purchace)\s+orders?\b|"
        r"\b(?:its|their|the)\s+po\b|"
        r"\b(?:purchase|purchace)\s+orders?\s+"
        r"(?:number|numbers|details?)\b",
    ):
        outputs.add("po_number")

    if _has(
        q,
        r"\b(?:its|their)\s+progress\b|"
        r"\bprogress\s+(?:of|for)\b|"
        r"\bcompletion\s+percent(?:age)?\b",
    ):
        outputs.add("completion_percentage")

    # A peer comparison needs peer identity plus the progress metric when the
    # comparison is explicitly framed around activity/progress semantics.
    if _requests_peer_comparison(question) and _has(
        q,
        r"\b(?:construction\s+)?activit(?:y|ies)\b|\bprogress\b",
    ):
        outputs.update({"activity_name", "completion_percentage"})

    return outputs
