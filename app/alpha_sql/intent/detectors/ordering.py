"""Ordering, threshold and ranking detectors (budget order, completion
percentage, alphabetical order, generic aggregate ranking).
Called by ``build_question_intent``.
"""

from __future__ import annotations

import re

from app.alpha_sql.intent.detectors.topics import (
    _contains_project_topic,
    _is_po_context,
)
from app.alpha_sql.intent.normalize import _has


def _percentage_threshold(q: str) -> tuple[str, float] | None:
    match = re.search(
        r"\b(more than|greater than|over|above|at least|less than|below|under|at most)\s+"
        r"(\d+(?:\.\d+)?)\s*%",
        q,
    )
    if not match:
        return None

    operator_map = {
        "more than": ">",
        "greater than": ">",
        "over": ">",
        "above": ">",
        "at least": ">=",
        "less than": "<",
        "below": "<",
        "under": "<",
        "at most": "<=",
    }
    return operator_map[match.group(1)], float(match.group(2)) / 100.0


def _detect_simple_budget_order(q: str) -> tuple[str, str] | None:
    if not _has(q, r"\b(approved\s+budget|budgets?)\b"):
        return None
    if not _has(
        q,
        r"\b(order(?:ed)?|sort(?:ed)?)\b|\bhighest\s+to\s+lowest\b|"
        r"\blowest\s+to\s+highest\b|\bdescending\b|\bascending\b",
    ):
        return None

    if _has(q, r"\b(lowest\s+to\s+highest|ascending)\b"):
        return "approved_budget", "ASC"
    if _has(q, r"\b(highest\s+to\s+lowest|descending)\b"):
        return "approved_budget", "DESC"
    if _has(q, r"\b(lowest|smallest|least)\b"):
        return "approved_budget", "ASC"
    return "approved_budget", "DESC"


def _detect_completion_percentage_order(q: str) -> tuple[str, str] | None:
    """Detect direct ranking over construction_activities.completion_percentage.

    completion_percentage is a stored schema column, so phrases such as
    "least-completed activity" are simple raw-column rankings rather than
    derived percentage/ratio calculations.
    """

    low_rank = _has(
        q,
        r"\bleast[-\s]+completed\b|"
        r"\blowest\s+completion\s+percent(?:age)?\b|"
        r"\bsmallest\s+completion\s+percent(?:age)?\b|"
        r"\bminimum\s+completion\s+percent(?:age)?\b|"
        r"\bmin(?:imum)?\s+completion\s+percent(?:age)?\b",
    )
    high_rank = _has(
        q,
        r"\bmost[-\s]+completed\b|"
        r"\bhighest\s+completion\s+percent(?:age)?\b|"
        r"\bgreatest\s+completion\s+percent(?:age)?\b|"
        r"\bmaximum\s+completion\s+percent(?:age)?\b|"
        r"\bmax(?:imum)?\s+completion\s+percent(?:age)?\b",
    )

    if low_rank and not high_rank:
        return "completion_percentage", "ASC"
    if high_rank and not low_rank:
        return "completion_percentage", "DESC"
    return None


def _detect_completion_percentage_filter(q: str) -> tuple[str, str] | None:
    """Detect an explicit numeric filter on construction activity completion.

    Examples:
        completion percent is 100
        completion percentage >= 75
        completion percentage equals 50%

    The metric is a WHERE/HAVING predicate unless it is separately present in
    the direct output scope.
    """

    match = re.search(
        r"\bcompletion\s+percent(?:age)?\b\s*"
        r"(?P<operator>is|equals?|equal\s+to|==|=|!=|<>|>=|<=|>|<)\s*"
        r"(?P<value>[-+]?\d+(?:\.\d+)?)\s*%?\b",
        q,
        flags=re.IGNORECASE,
    )
    if match is None:
        return None

    raw_operator = match.group("operator").lower().strip()
    operator_map = {
        "is": "=",
        "equal": "=",
        "equals": "=",
        "equal to": "=",
        "==": "=",
        "=": "=",
        "!=": "!=",
        "<>": "!=",
        ">=": ">=",
        "<=": "<=",
        ">": ">",
        "<": "<",
    }
    return operator_map.get(raw_operator, "="), match.group("value")


def _detect_alphabetical_name_order(q: str) -> tuple[str, str] | None:
    """
    Detect explicit alphabetical ordering for named EPC entities.

    Examples:
        "List all vendors alphabetically" -> vendor_name ASC
        "Show materials in reverse alphabetical order" -> material_name DESC
        "Give project names Z to A" -> project_name DESC
    """

    alphabetical_requested = _has(
        q,
        r"\balphabetic(?:al|ally)?\b|"
        r"\ba\s*(?:-|to)\s*z\b|"
        r"\bz\s*(?:-|to)\s*a\b|"
        r"\breverse\s+alphabetic(?:al|ally)?\b",
    )
    if not alphabetical_requested:
        return None

    direction = (
        "DESC"
        if _has(
            q,
            r"\breverse\s+alphabetic(?:al|ally)?\b|"
            r"\bz\s*(?:-|to)\s*a\b",
        )
        else "ASC"
    )

    entity_targets = (
        (r"\bvendors?\b|\bsuppliers?\b", "vendor_name"),
        (r"\bmaterials?\b", "material_name"),
        (r"\bprojects?\b", "project_name"),
        (r"\bcontractors?\b", "contractor_name"),
        (r"\b(?:construction\s+)?activit(?:y|ies)\b", "activity_name"),
        (r"\bmilestones?\b", "milestone_name"),
    )

    for pattern, column in entity_targets:
        if _has(q, pattern):
            return column, direction

    return None


def _detect_generic_aggregate_ranking(q: str) -> dict[str, str] | None:
    """
    Detect a reusable "rank an entity by an aggregate metric" contract.

    This intentionally describes semantic components rather than emitting SQL.
    The supported EPC metric families are schema-grounded and reusable across
    wording variants:
      - vendor/project ranked by total purchase-order value;
      - project ranked by number of purchase orders;
      - material ranked by total ordered quantity;
      - project ranked by number of construction activities (optionally delayed).
    """

    high_rank = _has(q, r"\b(highest|largest|greatest|biggest|most|maximum|max)\b")
    low_rank = _has(q, r"\b(lowest|smallest|least|minimum|min)\b")
    if not (high_rank or low_rank):
        return None

    direction = "ASC" if low_rank and not high_rank else "DESC"

    entity: str | None = None
    output_column: str | None = None
    if _has(q, r"\b(vendor|vendors|supplier|suppliers)\b"):
        entity = "vendor"
        output_column = "vendor_name"
    elif _has(q, r"\bmaterials?\b"):
        entity = "material"
        output_column = "material_name"
    elif _contains_project_topic(q):
        entity = "project"
        output_column = "project_name"

    if entity is None or output_column is None:
        return None

    po_context = _is_po_context(q)
    construction_activity_topic = _has(
        q,
        r"\b(construction\s+activities|construction\s+activity|activities|activity)\b",
    )

    # Monetary PO total: SUM(purchase_orders.total_amount) per entity.
    po_value_metric = bool(
        po_context
        and _has(
            q,
            r"\b(total\s+value|total\s+amount|purchase\s+order\s+value|po\s+value|value|amount)\b",
        )
        and entity in {"vendor", "project"}
    )
    if po_value_metric:
        return {
            "entity": entity,
            "output_column": output_column,
            "function": "sum",
            "column": "total_amount",
            "source_table": "purchase_orders",
            "direction": direction,
        }

    # Number of POs: COUNT(purchase_orders rows) per project/vendor.
    po_count_metric = bool(
        po_context
        and entity in {"project", "vendor"}
        and (
            _has(q, r"\b(number|count)\s+of\s+purchase\s+orders?\b")
            or _has(q, r"\bmost\s+purchase\s+orders?\b")
            or _has(q, r"\bfewest\s+purchase\s+orders?\b")
        )
    )
    if po_count_metric:
        return {
            "entity": entity,
            "output_column": output_column,
            "function": "count",
            "column": "*",
            "source_table": "purchase_orders",
            "direction": direction,
        }

    # Material quantity: SUM(purchase_order_items.ordered_quantity) per material.
    ordered_quantity_metric = bool(
        entity == "material"
        and _has(q, r"\b(ordered\s+quantity|total\s+ordered|quantity\s+ordered)\b")
    )
    if ordered_quantity_metric:
        return {
            "entity": entity,
            "output_column": output_column,
            "function": "sum",
            "column": "ordered_quantity",
            "source_table": "purchase_order_items",
            "direction": direction,
        }

    # Activity count: COUNT(construction_activities rows) per project.
    activity_count_metric = bool(
        entity == "project"
        and construction_activity_topic
        and (
            _has(q, r"\bmost\b")
            or _has(q, r"\b(number|count)\s+of\b")
            or _has(q, r"\b(highest|largest|greatest|lowest|fewest)\b")
        )
    )
    if activity_count_metric:
        return {
            "entity": entity,
            "output_column": output_column,
            "function": "count",
            "column": "*",
            "source_table": "construction_activities",
            "direction": direction,
        }

    return None
