"""
EPC schema facts: tables, columns, which table owns a column, the foreign-key
join edges, and the columns that name or identify an entity.

THIS IS ONE OF THE FILES TO EDIT WHEN PORTING TO A NEW SCHEMA (see
docs/PORTING_TO_A_NEW_SCHEMA.md). ``tests/unit/test_domain_contract.py``
checks every name here against ``app/database/schema.sql``.

Values were moved here verbatim from the modules named in each comment
(plan steps 3.1 / 3.5). This module imports nothing from the rest of the app.
"""

from __future__ import annotations

from dataclasses import dataclass

# Tables and their columns, in schema.sql order (copied from the schema).
TABLE_COLUMNS: dict[str, tuple[str, ...]] = {
    "projects": (
        "project_id",
        "project_name",
        "client_name",
        "location",
        "start_date",
        "planned_end_date",
        "actual_end_date",
        "approved_budget",
        "project_status",
    ),
    "vendors": (
        "vendor_id",
        "vendor_name",
        "vendor_category",
        "contact_email",
        "performance_rating",
    ),
    "materials": (
        "material_id",
        "material_name",
        "material_category",
        "unit",
        "standard_cost",
    ),
    "purchase_orders": (
        "po_id",
        "po_number",
        "project_id",
        "vendor_id",
        "order_date",
        "expected_delivery_date",
        "total_amount",
        "po_status",
    ),
    "purchase_order_items": (
        "po_item_id",
        "po_id",
        "material_id",
        "ordered_quantity",
        "unit_price",
    ),
    "material_deliveries": (
        "delivery_id",
        "po_item_id",
        "actual_delivery_date",
        "delivered_quantity",
        "inspection_status",
        "delivery_status",
    ),
    "contractors": (
        "contractor_id",
        "contractor_name",
        "specialisation",
        "contact_email",
    ),
    "construction_activities": (
        "activity_id",
        "project_id",
        "contractor_id",
        "activity_name",
        "planned_start_date",
        "planned_end_date",
        "actual_start_date",
        "actual_end_date",
        "completion_percentage",
        "activity_status",
        "delay_reason",
    ),
    "project_expenses": (
        "expense_id",
        "project_id",
        "expense_category",
        "expense_date",
        "amount",
        "description",
    ),
    "project_milestones": (
        "milestone_id",
        "project_id",
        "milestone_name",
        "planned_date",
        "actual_date",
        "milestone_status",
    ),
}

TABLES: tuple[str, ...] = tuple(TABLE_COLUMNS)


# from app/alpha_sql/query_planner.py
@dataclass(frozen=True)
class JoinEdge:
    """One known EPC foreign-key relationship used by the planner."""

    left_table: str
    left_column: str
    right_table: str
    right_column: str

    def to_prompt(self) -> str:
        return (
            f"{self.left_table}.{self.left_column} = "
            f"{self.right_table}.{self.right_column}"
        )


# from app/alpha_sql/query_planner.py
# Canonical EPC relationship graph.  These are schema facts, not model guesses.
PROJECT_PO = JoinEdge("projects", "project_id", "purchase_orders", "project_id")


# from app/alpha_sql/query_planner.py
PO_VENDOR = JoinEdge("purchase_orders", "vendor_id", "vendors", "vendor_id")


# from app/alpha_sql/query_planner.py
PO_ITEM = JoinEdge("purchase_orders", "po_id", "purchase_order_items", "po_id")


# from app/alpha_sql/query_planner.py
ITEM_MATERIAL = JoinEdge(
    "purchase_order_items", "material_id", "materials", "material_id"
)


# from app/alpha_sql/query_planner.py
PROJECT_EXPENSE = JoinEdge("projects", "project_id", "project_expenses", "project_id")


# from app/alpha_sql/query_planner.py
PROJECT_ACTIVITY = JoinEdge(
    "projects", "project_id", "construction_activities", "project_id"
)


# from app/alpha_sql/query_planner.py
ACTIVITY_CONTRACTOR = JoinEdge(
    "construction_activities", "contractor_id", "contractors", "contractor_id"
)


# from app/alpha_sql/query_planner.py
PROJECT_MILESTONE = JoinEdge(
    "projects", "project_id", "project_milestones", "project_id"
)


# from app/alpha_sql/query_planner.py
ITEM_DELIVERY = JoinEdge(
    "purchase_order_items", "po_item_id", "material_deliveries", "po_item_id"
)


# from app/alpha_sql/question_intent.py
# Canonical ownership for explicit answer/filter fields. This is schema
# vocabulary, not a list of typo spellings or query-specific values.
COLUMN_OWNER_TABLES: dict[str, str] = {
    "project_id": "projects",
    "project_name": "projects",
    "approved_budget": "projects",
    "project_status": "projects",
    "start_date": "projects",
    "planned_end_date": "projects",
    "actual_end_date": "projects",
    "client_name": "projects",
    "location": "projects",
    "vendor_id": "vendors",
    "vendor_name": "vendors",
    "vendor_category": "vendors",
    "contact_email": "vendors",
    "performance_rating": "vendors",
    "material_id": "materials",
    "material_name": "materials",
    "material_category": "materials",
    "unit": "materials",
    "standard_cost": "materials",
    "contractor_id": "contractors",
    "contractor_name": "contractors",
    "specialisation": "contractors",
    "activity_name": "construction_activities",
    "activity_status": "construction_activities",
    "delay_reason": "construction_activities",
    "completion_percentage": "construction_activities",
    "activity_id": "construction_activities",
    "expense_id": "project_expenses",
    "expense_category": "project_expenses",
    "expense_date": "project_expenses",
    "description": "project_expenses",
    "milestone_id": "project_milestones",
    "milestone_name": "project_milestones",
    "milestone_status": "project_milestones",
    "planned_date": "project_milestones",
    "actual_date": "project_milestones",
    "po_id": "purchase_orders",
    "po_number": "purchase_orders",
    "po_status": "purchase_orders",
    "order_date": "purchase_orders",
    "expected_delivery_date": "purchase_orders",
    "total_amount": "purchase_orders",
    "po_item_id": "purchase_order_items",
    "ordered_quantity": "purchase_order_items",
    "unit_price": "purchase_order_items",
    "delivery_id": "material_deliveries",
    "delivery_status": "material_deliveries",
    "inspection_status": "material_deliveries",
    "actual_delivery_date": "material_deliveries",
    "delivered_quantity": "material_deliveries",
}


# from app/value_retrieval/retriever.py
# Entity-name columns deserve special treatment when a longer user phrase
# strongly matches a real database entity.  This lets a phrase such as
# "solar comp" outrank the weaker single-token category value "Solar".
ENTITY_NAME_COLUMNS = {
    "project_name",
    "vendor_name",
    "material_name",
    "contractor_name",
    "activity_name",
    "milestone_name",
}


# from app/alpha_sql/semantic_validator.py
ENTITY_IDENTIFIER_COLUMNS: tuple[
    tuple[tuple[str, ...], str],
    ...,
] = (
    (
        (
            "project",
            "projects",
        ),
        "project_name",
    ),
    (
        (
            "material",
            "materials",
        ),
        "material_name",
    ),
    (
        (
            "vendor",
            "vendors",
        ),
        "vendor_name",
    ),
    (
        (
            "contractor",
            "contractors",
        ),
        "contractor_name",
    ),
    (
        (
            "activity",
            "activities",
        ),
        "activity_name",
    ),
)


# from app/alpha_sql/action_executor.py
ENTITY_LOOKUP_COLUMN_PATTERNS: tuple[tuple[str, str], ...] = (
    (r"\bmaterials?\b|\bmaterial[_\s]+(?:ids?|names?|cost)\b", "material_name"),
    (r"\bvendors?\b|\bsuppliers?\b|\bvendor[_\s]+(?:ids?|names?)\b", "vendor_name"),
    (r"\bcontractors?\b|\bcontractor[_\s]+(?:ids?|names?)\b", "contractor_name"),
    (r"\bprojects?\b|\bproject[_\s]+(?:ids?|names?)\b", "project_name"),
    (r"\bactivities?\b|\bactivity[_\s]+(?:ids?|names?)\b", "activity_name"),
    (r"\bmilestones?\b|\bmilestone[_\s]+(?:ids?|names?)\b", "milestone_name"),
)

# Every planner join edge, in the planner's definition order.
JOIN_EDGES: tuple[JoinEdge, ...] = (
    PROJECT_PO,
    PO_VENDOR,
    PO_ITEM,
    ITEM_MATERIAL,
    PROJECT_EXPENSE,
    PROJECT_ACTIVITY,
    ACTIVITY_CONTRACTOR,
    PROJECT_MILESTONE,
    ITEM_DELIVERY,
)
