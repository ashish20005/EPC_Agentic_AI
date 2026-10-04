"""
Question-shape recognisers (``_asks_*``) used by ``planner.build_query_plan``.

Also holds the shared text helpers ``_normalize_question_text`` and ``_has``, which
``decomposition`` uses too. Definitions keep their original order.
"""

from __future__ import annotations

import re


def _normalize_question_text(question: str) -> str:
    return " ".join(question.lower().strip().split())


def _has(q: str, pattern: str) -> bool:
    return re.search(pattern, q, flags=re.IGNORECASE) is not None


def _asks_po_vendor_project_details(q: str) -> bool:
    return bool(
        _has(q, r"\bpurchase\s+orders?\b")
        and _has(q, r"\bprojects?\b")
        and _has(
            q,
            r"\b(vendor|vendors|supplier|suppliers|contractor\s*/\s*vendor|contractor/vendor)\b",
        )
        and _has(q, r"\b(show|list|display|give|along\s+with|details?)\b")
    )


def _asks_po_vs_expense_difference(q: str) -> bool:
    return bool(
        _has(q, r"\b(each|every|per)\s+projects?\b")
        and _has(q, r"\bpurchase\s+order\b|\bpo\b")
        and _has(q, r"\b(expense|expenses|spent|spending)\b")
        and _has(q, r"\b(difference|gap|variance)\b")
        and _has(q, r"\b(largest|highest|greatest|biggest)\b")
    )


def _asks_highest_budget_percentage_with_categories(q: str) -> bool:
    return bool(
        _has(q, r"\bprojects?\b")
        and _has(q, r"\b(highest|largest|greatest|most)\b")
        and _has(q, r"\b(percent|percentage|%)\b")
        and _has(q, r"\bapproved\s+budget\b")
        and _has(q, r"\bexpense\s+categor(?:y|ies)\b")
    )


def _asks_lowest_vendor_active_with_materials(q: str) -> bool:
    return bool(
        _has(q, r"\bvendors?\b")
        and _has(q, r"\b(lowest|least|smallest|worst)\b")
        and _has(q, r"\bperformance\s+rating\b")
        and _has(q, r"\bactive\s+projects?\b")
        and _has(q, r"\bpurchase\s+orders?\b")
        and _has(q, r"\bmaterials?\b")
    )


def _asks_highest_total_expense_percentage(q: str) -> bool:
    return bool(
        _has(q, r"\bprojects?\b")
        and _has(q, r"\b(highest|largest|greatest|most)\b")
        and _has(q, r"\btotal\s+(expense|expenses|spending|costs?)\b")
        and _has(q, r"\bapproved\s+budget\b")
        and _has(q, r"\b(percent|percentage|%)\b")
        and not _has(q, r"\bexpense\s+categor(?:y|ies)\b")
    )


def _asks_budget_threshold(q: str) -> bool:
    return bool(
        _has(q, r"\bprojects?\b")
        and _has(q, r"\b(spent|spending|expenses?)\b")
        and _has(q, r"\bapproved\s+budget\b")
        and _has(q, r"\d+(?:\.\d+)?\s*%")
    )


def _asks_project_budget_utilisation_report(q: str) -> bool:
    """Detect per-project budget/expense utilisation reports."""

    return bool(
        _has(q, r"\b(each|every|per)\s+projects?\b")
        and _has(q, r"\bapproved\s+budget\b")
        and _has(q, r"\b(expense|expenses|spent|spending)\b")
        and (
            _has(q, r"\bremaining\s+budget\b") or _has(q, r"\b(percent|percentage|%)\b")
        )
    )


def _asks_material_delivery_balance(q: str) -> bool:
    """Detect PO-item delivery shortfall questions."""

    return bool(
        _has(q, r"\bmaterials?\b")
        and _has(
            q, r"\b(deliver(?:y|ies|ed)|ordered\s+quantity|remaining\s+quantity)\b"
        )
        and _has(
            q,
            r"\b(not\s+(?:been\s+)?fully\s+delivered|not\s+fully\s+delivered|"
            r"partially\s+delivered|remaining\s+quantity|outstanding\s+(?:delivery|quantity|materials?))\b",
        )
    )


def _asks_each_project_expenses(q: str) -> bool:
    return bool(
        _has(q, r"\b(each|every|per)\s+projects?\b")
        and _has(q, r"\b(total\s+)?(expense|expenses|spending|spent)\b")
    )
