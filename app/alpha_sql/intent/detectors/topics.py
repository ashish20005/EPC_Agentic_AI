"""Topic detectors: project/expense topics, purchase-order context, delivery
questions and table-listing questions. Called by ``build_question_intent``
and by other detectors.
"""

from __future__ import annotations

import re

from app.alpha_sql.intent.normalize import _has


def _contains_project_topic(q: str) -> bool:
    # In phrases such as "project expenses", the word "project" modifies the
    # expense-table topic; it does not independently request data from projects.
    without_expense_phrase = re.sub(
        r"\bproject\s+expenses?\b",
        " ",
        q,
        flags=re.IGNORECASE,
    )
    return _has(without_expense_phrase, r"\bprojects?\b")


def _contains_expense_topic(q: str) -> bool:
    """Return True for project-spending/expense semantics.

    ``standard cost`` is a materials attribute, not a project-expense topic.
    """

    if _has(
        q,
        r"\b(expense|expenses|spent|spending|expenditure|money)\b",
    ):
        return True

    without_material_standard_cost = re.sub(
        r"\bstandard\s+costs?\b",
        " ",
        q,
        flags=re.IGNORECASE,
    )

    return _has(without_material_standard_cost, r"\bcosts?\b")


def _is_po_context(q: str) -> bool:
    # "purchase order item" is an item-row topic, not automatically a
    # purchase_orders header-row request.  Header context is added separately
    # when PO id/number/amount/details are actually requested.
    return _has(
        q,
        r"\bpurchase\s+orders?\b(?!\s+items?\b)|"
        r"\bpo\s+(?:amount|number|numbers|details?|status)\b|"
        r"\border\s+date\b|"
        r"\bexpected\s+delivery\s+date\b",
    )


def _vendor_requested_in_po_context(q: str) -> bool:
    return bool(
        _is_po_context(q)
        and _has(
            q,
            r"\b(vendor|vendors|supplier|suppliers|contractor\s*/\s*vendor|contractor/vendor)\b",
        )
    )


def _detect_purchase_order_year_requirement(
    q: str,
) -> int | None:
    """Detect a calendar-year filter for POs placed/ordered/issued in that year."""

    if not _is_po_context(q):
        return None

    if not _has(q, r"\b(placed|ordered|issued)\b"):
        return None

    match = re.search(
        r"\b(?:in|during|for)\s+((?:19|20)\d{2})\b",
        q,
        flags=re.IGNORECASE,
    )

    if not match:
        return None

    return int(match.group(1))


def _is_material_delivery_balance_question(q: str) -> bool:
    """Return True for quantity-based outstanding material delivery questions."""

    material_topic = _has(q, r"\bmaterials?\b")
    delivery_topic = _has(
        q, r"\b(deliver(?:y|ies|ed)|remaining\s+quantity|ordered\s+quantity)\b"
    )
    incomplete_phrase = _has(
        q,
        r"\b(not\s+(?:been\s+)?fully\s+delivered|not\s+fully\s+delivered|"
        r"partially\s+delivered|remaining\s+quantity|outstanding\s+(?:delivery|quantity|materials?))\b",
    )
    return bool(material_topic and delivery_topic and incomplete_phrase)


def _is_current_delivery_problem_question(q: str) -> bool:
    """Return True for unresolved/current procurement delivery-problem requests.

    This deliberately distinguishes CURRENT problems from historical delivery
    performance.  For a current problem, the authoritative signal is that the
    PO item is not yet fully delivered.
    """

    current_scope = _has(
        q,
        r"\b(current|currently|ongoing|unresolved|still)\b",
    )
    delivery_problem = _has(
        q,
        r"\b(?:delivery|deliveries)\s+(?:problems?|issues?|failures?|delays?|shortfalls?|shortages?)\b|"
        r"\b(?:problematic|failed|late|overdue)\s+(?:delivery|deliveries)\b",
    )
    procurement_scope = _has(
        q,
        r"\b(procurement|purchase\s+orders?|po(?:s)?|materials?|ordered\s+quantity|delivered\s+quantity)\b",
    )

    return bool(current_scope and delivery_problem and procurement_scope)


def _is_direct_project_expense_row_listing(q: str) -> bool:
    """Return True for unfiltered requests to show/list the project_expenses rows."""

    normalized = q.strip().rstrip("?.!")
    patterns = (
        r"^(?:show|list|display|give)(?:\s+me)?\s+(?:all\s+|the\s+)?project\s+expenses?$",
        r"^(?:show|list|display|give)(?:\s+me)?\s+(?:all\s+|the\s+)?project\s+expense\s+(?:rows?|records?)$",
        r"^(?:what\s+are|show\s+me)\s+(?:all\s+)?(?:the\s+)?project\s+expenses?$",
    )
    return any(_has(normalized, pattern) for pattern in patterns)


def _is_database_table_listing_question(q: str) -> bool:
    """
    Return True when the user is asking for the database's table names.

    Keep this intentionally narrow so wording such as "show the projects table"
    is not mistaken for a request to inspect SQLite metadata.
    """

    patterns = (
        r"\btable\s+names?\b",
        r"\b(?:database|db|schema)\s+tables?\b",
        r"\btables?\s+(?:in|inside|from|of)\s+(?:the\s+)?(?:database|db|schema)\b",
        r"\b(?:show|list|display|give|what|which)\b[\s\S]*\b(?:all|entire|every)\s+(?:database\s+)?tables?\b",
        r"\bwhat\s+tables?\s+(?:are|exist|do)\b[\s\S]*\b(?:database|db|schema)\b",
    )

    return any(_has(q, pattern) for pattern in patterns)
