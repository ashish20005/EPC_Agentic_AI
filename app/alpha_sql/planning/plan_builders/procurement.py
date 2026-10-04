"""
Plan builders for the procurement-centred plan kinds: PO vs expense difference,
material delivery balance, and PO + vendor + project details.

Each builder returns a ``QueryPlan`` when its recogniser matches, else ``None``.
"""

from __future__ import annotations

from app.alpha_sql.intent.model import QuestionIntent
from app.alpha_sql.planning.model import ColumnBinding, QueryStage
from app.alpha_sql.planning.query_plan import QueryPlan
from app.alpha_sql.planning.recognizers import (
    _asks_material_delivery_balance,
    _asks_po_vendor_project_details,
    _asks_po_vs_expense_difference,
    _has,
)
from app.domain.catalog import (
    ITEM_DELIVERY,
    ITEM_MATERIAL,
    PO_ITEM,
    PO_VENDOR,
    PROJECT_EXPENSE,
    PROJECT_PO,
)

# ----------------------------------------------------------------------
# Complex: compare totals from two sibling one-to-many tables.
# ----------------------------------------------------------------------


def _po_vs_expense_column_bindings() -> list[ColumnBinding]:
    """Bind each output column so both child totals are aggregated before joining."""
    return [
        ColumnBinding(
            "project_name",
            "projects.project_name",
        ),
        ColumnBinding(
            "total_po_amount",
            "SUM(purchase_orders.total_amount) GROUP BY purchase_orders.project_id",
            "aggregate independently before joining project_expenses totals",
        ),
        ColumnBinding(
            "total_expenses",
            "SUM(project_expenses.amount) GROUP BY project_expenses.project_id",
            "aggregate independently before joining purchase_orders totals",
        ),
        ColumnBinding(
            "difference",
            "ABS(COALESCE(total_po_amount, 0) - COALESCE(total_expenses, 0))",
            "derived after both child-table totals are at project grain",
        ),
    ]


def _po_vs_expense_stages() -> list[QueryStage]:
    """Stages: PO totals, expense totals, then compare the pre-aggregated totals."""
    return [
        QueryStage(
            name="po_totals",
            objective="Aggregate purchase order total_amount separately for each project.",
            tables=("purchase_orders",),
            operations=("SUM(total_amount) GROUP BY project_id",),
            outputs=("project_id", "total_po_amount"),
        ),
        QueryStage(
            name="expense_totals",
            objective="Aggregate recorded project expenses separately for each project.",
            tables=("project_expenses",),
            operations=("SUM(amount) GROUP BY project_id",),
            outputs=("project_id", "total_expenses"),
        ),
        QueryStage(
            name="compare",
            objective="Join the already-aggregated totals to projects and calculate their absolute difference.",
            tables=("projects",),
            operations=(
                "LEFT JOIN both totals to projects",
                "COALESCE missing totals to 0",
                "ABS(total_po_amount - total_expenses) AS difference",
                "ORDER BY difference DESC",
                "LIMIT 1",
            ),
            outputs=(
                "project_name",
                "total_po_amount",
                "total_expenses",
                "difference",
            ),
        ),
    ]


def build_po_vs_expense_difference(
    question: str, q: str, intent: QuestionIntent
) -> QueryPlan | None:
    """Complex: largest per-project difference between PO totals and expense totals."""
    if not _asks_po_vs_expense_difference(q):
        return None
    return QueryPlan(
        question=question,
        kind="project_po_vs_expense_difference",
        complexity="complex",
        allowed_tables={"projects", "purchase_orders", "project_expenses"},
        required_join_edges=[PROJECT_PO, PROJECT_EXPENSE],
        require_cte_or_subquery=True,
        require_separate_preaggregation=True,
        require_absolute_difference=True,
        result_grain=(
            "one project after purchase-order totals and expense totals "
            "have each been aggregated independently by project_id; "
            "the final ranking returns the single largest difference"
        ),
        column_bindings=_po_vs_expense_column_bindings(),
        stages=_po_vs_expense_stages(),
        notes=[
            "Never raw-join purchase_orders and project_expenses before SUM; that creates a many-to-many fan-out per project.",
        ],
    )


# ----------------------------------------------------------------------
# Complex: purchase-order item delivery balance.  Delivery events are
# one-to-many under a PO item, so quantities must be aggregated first.
# ----------------------------------------------------------------------


def _material_delivery_column_bindings() -> list[ColumnBinding]:
    """Bind delivery columns to PO-item grain so quantities are never fanned out."""
    return [
        ColumnBinding(
            "project_name",
            "projects.project_name",
        ),
        ColumnBinding(
            "po_number",
            "purchase_orders.po_number",
        ),
        ColumnBinding(
            "vendor_name",
            "vendors.vendor_name",
        ),
        ColumnBinding(
            "material_name",
            "materials.material_name",
        ),
        ColumnBinding(
            "ordered_quantity",
            "purchase_order_items.ordered_quantity",
            "direct PO-item value; NEVER purchase_orders.ordered_quantity",
        ),
        ColumnBinding(
            "delivered_quantity",
            "SUM(material_deliveries.delivered_quantity) GROUP BY material_deliveries.po_item_id",
            "aggregate all delivery events for the PO item; COALESCE to 0 after LEFT JOIN",
        ),
        ColumnBinding(
            "remaining_quantity",
            "purchase_order_items.ordered_quantity - COALESCE(aggregated delivered_quantity, 0)",
            "derived only after delivered quantity is aggregated to po_item_id grain",
        ),
        ColumnBinding(
            "delivery_join_key",
            "purchase_order_items.po_item_id = material_deliveries.po_item_id",
            "schema-declared relationship; never join delivery po_item_id to purchase_orders.po_id",
        ),
    ]


def _material_delivery_stages(delivery_status_requested: bool) -> list[QueryStage]:
    """Stages: delivery totals, optional latest status, then outstanding items."""
    return [
        QueryStage(
            name="delivery_totals",
            objective="Aggregate delivered quantity by purchase-order item while preserving zero-delivery items.",
            tables=("material_deliveries",),
            operations=("SUM(delivered_quantity) GROUP BY po_item_id",),
            outputs=("po_item_id", "delivered_quantity"),
        ),
        *(
            [
                QueryStage(
                    name="latest_status",
                    objective="Obtain one latest delivery_status for each purchase-order item when a delivery event exists.",
                    tables=("material_deliveries",),
                    operations=(
                        "rank delivery events by actual_delivery_date and delivery_id DESC",
                    ),
                    outputs=("po_item_id", "delivery_status"),
                )
            ]
            if delivery_status_requested
            else []
        ),
        QueryStage(
            name="outstanding_items",
            objective="Join PO/project/vendor/material context and keep items whose delivered total is below ordered quantity.",
            tables=(
                "purchase_order_items",
                "purchase_orders",
                "projects",
                "vendors",
                "materials",
            ),
            operations=(
                "LEFT JOIN delivery totals",
                "delivered_quantity = COALESCE(total delivered, 0)",
                "remaining_quantity = ordered_quantity - delivered_quantity",
                "filter delivered_quantity < ordered_quantity",
            ),
            outputs=(
                "project_name",
                "po_number",
                "vendor_name",
                "material_name",
                "ordered_quantity",
                "delivered_quantity",
                "remaining_quantity",
            )
            + (("delivery_status",) if delivery_status_requested else ()),
        ),
    ]


def build_material_delivery_balance(
    question: str, q: str, intent: QuestionIntent
) -> QueryPlan | None:
    """Complex: PO items whose aggregated deliveries are below the ordered quantity."""
    if not _asks_material_delivery_balance(q):
        return None
    delivery_status_requested = bool(
        _has(
            q,
            r"\bdelivery\s+status\b|\bstatus\s+of\s+(?:the\s+)?delivery\b",
        )
    )
    return QueryPlan(
        question=question,
        kind="material_delivery_balance",
        complexity="complex",
        allowed_tables={
            "projects",
            "purchase_orders",
            "vendors",
            "purchase_order_items",
            "materials",
            "material_deliveries",
        },
        required_join_edges=[
            PROJECT_PO,
            PO_VENDOR,
            PO_ITEM,
            ITEM_MATERIAL,
            ITEM_DELIVERY,
        ],
        require_cte_or_subquery=True,
        result_grain=(
            "one row per purchase_order_items.po_item_id after all "
            "material_deliveries rows for that po_item_id are aggregated"
        ),
        column_bindings=_material_delivery_column_bindings(),
        stages=_material_delivery_stages(delivery_status_requested),
        notes=[
            "Do not decide completeness from delivery_status alone; quantities are authoritative.",
            "Use LEFT JOIN for material_deliveries so an item with no delivery event is still outstanding.",
        ],
    )


# ----------------------------------------------------------------------
# Medium/complex: PO + vendor + project details.  In PO context,
# 'contractor/vendor' is resolved to vendor because the schema has no
# purchase_orders.contractor_id relationship.
# ----------------------------------------------------------------------


def build_po_vendor_project_details(
    question: str, q: str, intent: QuestionIntent
) -> QueryPlan | None:
    """Medium: purchase orders with their vendor and project (vendor, never contractor)."""
    if not _asks_po_vendor_project_details(q):
        return None
    return QueryPlan(
        question=question,
        kind="purchase_orders_vendor_project_details",
        complexity="medium",
        allowed_tables={"purchase_orders", "vendors", "projects"},
        required_join_edges=[PO_VENDOR, PROJECT_PO],
        stages=[
            QueryStage(
                name="po_details",
                objective="Return purchase orders with their linked vendor and project information.",
                tables=("purchase_orders", "vendors", "projects"),
                operations=("JOIN on the two schema foreign keys",),
                outputs=("po_number", "vendor_name", "project_name"),
                notes=(
                    "Do not join contractors: purchase_orders links to vendors, not contractors.",
                ),
            )
        ],
    )
