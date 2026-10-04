"""Intent-contract rules for deliveries, vendors and PO contractor context.

Used by rules/intent_contract.py.
"""

from __future__ import annotations

import re

from app.alpha_sql.question_intent import QuestionIntent
from app.alpha_sql.validation.sql_structure import (
    extract_referenced_tables,
    extract_select_clause,
    normalize_sql_fragment,
)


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

    normalized = normalize_sql_fragment(sql)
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
    if re.search(
        rf"{shortage_atom}\s*\)?\s+or\s+\(?\s*(?:{problem_atom})", normalized
    ) or re.search(
        rf"(?:{problem_atom})\s*\)?\s+or\s+\(?\s*{shortage_atom}", normalized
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

    normalized = normalize_sql_fragment(sql)
    select_clause = normalize_sql_fragment(extract_select_clause(sql))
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
        errors.append("The answer must return remaining_quantity.")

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

    if "delivery_status" in intent.required_output_columns and not re.search(
        r"\bdelivery_status\b", select_clause
    ):
        errors.append("The requested delivery_status must be returned.")

    return errors


def _validate_lowest_vendor_active_stage(
    sql: str,
    intent: QuestionIntent,
) -> list[str]:
    if not intent.require_lowest_vendor_active_project_stage:
        return []

    normalized = normalize_sql_fragment(sql)
    errors: list[str] = []

    for table in (
        "vendors",
        "purchase_orders",
        "projects",
        "purchase_order_items",
        "materials",
    ):
        if table not in extract_referenced_tables(sql):
            errors.append(f"The compound vendor query requires table {table}.")

    if not re.search(
        r"""(?:[a-z_][a-z0-9_]*\.)?project_status\s*=\s*['"]active['"]""",
        normalized,
    ):
        errors.append(
            "Vendor eligibility must be restricted to projects.project_status = 'Active'."
        )

    ranks_lowest = bool(
        re.search(
            r"order\s+by\s+(?:[a-z_][a-z0-9_]*\.)?performance_rating\s+asc", normalized
        )
        or re.search(
            r"row_number\s*\(\s*\)\s*over\s*\([^)]*order\s+by\s+(?:[a-z_][a-z0-9_]*\.)?performance_rating\s+asc",
            normalized,
        )
    )
    if not ranks_lowest:
        errors.append("Eligible vendors must be ranked by performance_rating ASC.")

    selects_one_vendor = bool(
        re.search(
            r"order\s+by\s+(?:[a-z_][a-z0-9_]*\.)?performance_rating\s+asc[\s\S]*?limit\s+1",
            normalized,
        )
        or re.search(r"\bvendor_rank\s*=\s*1\b", normalized)
    )
    if not selects_one_vendor:
        errors.append(
            "The vendor-selection stage must select exactly one lowest-rated eligible vendor."
        )

    if "po_number" not in normalized or "material_name" not in normalized:
        errors.append(
            "After selecting the vendor, return its purchase orders and associated materials."
        )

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
        errors.append(
            "The purchase-order contractor/vendor wording must resolve to the vendors table."
        )
    return errors
