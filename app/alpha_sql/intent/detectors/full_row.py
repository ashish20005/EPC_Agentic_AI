"""Full-row ("all details") request detectors and the entity/table patterns
they use. Called by ``build_question_intent`` and the relational detectors.
"""

from __future__ import annotations

from app.alpha_sql.intent.normalize import _has


def _is_full_row_wildcard_request(q: str) -> bool:
    """Return True only for wording that asks for every field of a record.

    ``show all vendors`` means all vendor rows and therefore does NOT trigger
    this contract.  ``show all details/all values/all information`` does.
    """

    return bool(
        _has(
            q,
            r"\ball(?:\s+the)?(?:\s+[a-z][a-z0-9_-]*){0,3}\s+"
            r"(?:details?|detials?|deatils?|information|values?|fields?|columns?)\b",
        )
        or _has(
            q,
            r"\b(?:full|complete)(?:\s+the)?(?:\s+[a-z][a-z0-9_-]*){0,3}\s+"
            r"(?:details?|detials?|deatils?|information|records?|rows?)\b",
        )
        or _has(q, r"\beverything\s+about\b")
        or _has(q, r"\b(?:entire|full|complete)\s+(?:record|row)\b")
    )


def _is_scoped_anchor_full_detail_request(q: str) -> bool:
    """Detect 'all details about/related to one anchored entity' wording.

    This deliberately differs from a request such as 'all values from tables
    A and B'.  In scoped relational questions, later mentions (materials, POs,
    vendors, etc.) are often examples of related information, not independent
    requests for every column of every mentioned table.
    """

    if not _is_full_row_wildcard_request(q):
        return False

    # Explicit table-bundle wording keeps the legacy multi-table wildcard
    # semantics instead of becoming an anchor-only detail request.
    if _has(
        q,
        r"\b(?:from|across)\s+(?:the\s+)?tables?\b|"
        r"\btables?\s+[a-z_][a-z0-9_]*(?:\s*(?:,|and)\s*[a-z_][a-z0-9_]*)+",
    ):
        return False

    return bool(
        _has(
            q,
            r"\b(?:all(?:\s+the)?(?:\s+[a-z][a-z0-9_-]*){0,3}\s+"
            r"(?:details?|information)|everything)\b",
        )
        and _has(
            q,
            r"\b(?:related\s+to|about|for|of)\b",
        )
    )


def _full_row_entity_table_patterns() -> tuple[tuple[str, str], ...]:
    """Return ordered EPC entity/table patterns used by full-row detection."""

    # Put multi-word/specialized tables before their parent entity words so
    # ``project expenses`` is not mistaken for ``projects`` and ``material
    # deliveries`` is not mistaken for ``materials``.
    return (
        (
            r"\bproject[_\s]+expenses?\b|\bexpense\s+records?\b",
            "project_expenses",
        ),
        (
            r"\bpurchase[_\s]+order[_\s]+items?\b|\bpo\s+items?\b",
            "purchase_order_items",
        ),
        (
            r"\bmaterial[_\s]+deliver(?:y|ies)\b",
            "material_deliveries",
        ),
        (
            r"\bconstruction[_\s]+activit(?:y|ies)\b",
            "construction_activities",
        ),
        (
            r"\bproject[_\s]+milestones?\b|\bmilestones?\b",
            "project_milestones",
        ),
        (
            r"\bsafety[_\s]+incidents?\b",
            "safety_incidents",
        ),
        (
            r"\bpurchase[_\s]+orders?\b|\bpo\s+(?:record|records|details?)\b",
            "purchase_orders",
        ),
        (
            r"\bvendors?\b|\bsuppliers?\b|\bvendor[_\s]+name\b",
            "vendors",
        ),
        (
            r"\bmaterials?\b|\bmaterial[_\s]+name\b",
            "materials",
        ),
        (
            r"\bcontractors?\b|\bcontractor[_\s]+name\b",
            "contractors",
        ),
        (
            r"\bdrawings?\b",
            "drawings",
        ),
        (
            r"\bprojects?\b|\bproject[_\s]+name\b",
            "projects",
        ),
    )


def _detect_full_row_tables(q: str) -> set[str]:
    """Detect every explicitly named table/entity in a wildcard-row request.

    This is intentionally plural.  A question such as
    ``from tables construction_activities and contractors get me all values``
    must require BOTH ``construction_activities.*`` and ``contractors.*``.
    """

    if not _is_full_row_wildcard_request(q):
        return set()

    detected: set[str] = set()
    for entity_pattern, table_name in _full_row_entity_table_patterns():
        if _has(q, entity_pattern):
            detected.add(table_name)

    return detected


def _detect_full_row_table(q: str) -> str | None:
    """Backward-compatible singleton full-row table detector."""

    tables = _detect_full_row_tables(q)
    if len(tables) == 1:
        return next(iter(tables))
    return None
