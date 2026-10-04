"""
EPC vocabulary: the words, phrases, typos and display labels that map what
users write onto schema names, and the labels used in answers.

THIS IS ONE OF THE FILES TO EDIT WHEN PORTING TO A NEW SCHEMA (see
docs/PORTING_TO_A_NEW_SCHEMA.md). The order of tuples here can be
load-bearing (first match wins), so keep it unless a golden test proves a
reorder changes nothing.

Values were moved here verbatim from the modules named in each comment
(plan steps 3.2 / 3.5). This module imports nothing from the rest of the app.
"""

from __future__ import annotations


# from app/alpha_sql/query_planner.py
CLAUSE_OUTPUT_PATTERNS: tuple[
    tuple[str, str, tuple[str, ...]],
    ...,
] = (
    (
        "project_name",
        r"\bprojects?(?:\s+names?)?\b",
        ("projects",),
    ),
    (
        "po_number",
        r"\bpo(?:\s+numbers?)?\b|\bpurchase\s+order\s+numbers?\b",
        ("purchase_orders",),
    ),
    (
        "vendor_name",
        r"\bvendors?(?:\s+names?)?\b|\bsuppliers?(?:\s+names?)?\b",
        ("vendors",),
    ),
    (
        "material_name",
        r"\bmaterials?(?:\s+names?)?\b",
        ("materials",),
    ),
    (
        "ordered_quantity",
        r"\bordered\s+quantity\b",
        ("purchase_order_items",),
    ),
    (
        "delivered_quantity",
        r"\bdelivered\s+quantity\b|\btotal\s+delivered\b",
        ("material_deliveries",),
    ),
    (
        "remaining_quantity",
        r"\bremaining\s+quantity\b|\boutstanding\s+quantity\b",
        (
            "purchase_order_items",
            "material_deliveries",
        ),
    ),
    (
        "approved_budget",
        r"\bapproved\s+budgets?\b",
        ("projects",),
    ),
    (
        "project_status",
        r"\bproject\s+status\b",
        ("projects",),
    ),
    (
        "performance_rating",
        r"\bperformance\s+ratings?\b",
        ("vendors",),
    ),
    (
        "expense_category",
        r"\bexpense\s+categor(?:y|ies)\b",
        ("project_expenses",),
    ),
)


# from app/alpha_sql/question_intent.py
PROJECTION_ALIASES: tuple[tuple[tuple[str, ...], str], ...] = (
    (
        (
            "expense category",
            "expense catogery",
            "expence category",
            "expence catogery",
        ),
        "expense_category",
    ),
    (("expense date", "expence date"), "expense_date"),
    (("location",), "location"),
    (
        (
            "expense amount",
            "expence amount",
            "expense amont",
            "expence amont",
            "amount",
        ),
        "amount",
    ),
    (("description",), "description"),
    (("project id", "project ids"), "project_id"),
    (("expense id", "expense ids"), "expense_id"),
    (("project name", "project", "projects"), "project_name"),
    (("approved budget",), "approved_budget"),
    (("project status",), "project_status"),
    (("order date",), "order_date"),
    (("start date",), "start_date"),
    (("planned end date", "planned completion date"), "planned_end_date"),
    (("actual end date", "actual completion date"), "actual_end_date"),
    (("client name", "client"), "client_name"),
    (("vendor id", "vendor ids"), "vendor_id"),
    (("vendor name",), "vendor_name"),
    (("vendor category",), "vendor_category"),
    (("contact email",), "contact_email"),
    (("performance rating",), "performance_rating"),
    (("material id", "material ids"), "material_id"),
    (("material category",), "material_category"),
    (("material unit",), "unit"),
    (("material name",), "material_name"),
    (("standard cost",), "standard_cost"),
    (("contractor id", "contractor ids"), "contractor_id"),
    (("contractor name", "contractor", "contractors"), "contractor_name"),
    (
        ("specialisation", "specialization", "specilisation", "specilization"),
        "specialisation",
    ),
    (("activity id", "activity ids"), "activity_id"),
    (("activity status",), "activity_status"),
    (("delay reason", "delay reasons"), "delay_reason"),
    (("activity name", "activity", "activities"), "activity_name"),
    (("milestone id", "milestone ids"), "milestone_id"),
    (("milestone name", "milestone", "milestones"), "milestone_name"),
    (("milestone planned date",), "planned_date"),
    (("milestone actual date",), "actual_date"),
    (("milestone status",), "milestone_status"),
    (
        (
            "po item id",
            "po item ids",
            "purchase order item id",
            "purchase order item ids",
        ),
        "po_item_id",
    ),
    (("po id", "po ids", "purchase order id", "purchase order ids"), "po_id"),
    (
        ("po number", "po numbers", "purchase order number", "purchase order numbers"),
        "po_number",
    ),
    (("po status", "purchase order status"), "po_status"),
    (
        ("total amount", "po total amount", "purchase order total amount"),
        "total_amount",
    ),
    (("affected purchase order",), "po_number"),
    (("ordered quantity",), "ordered_quantity"),
    (("unit price", "price per unit"), "unit_price"),
    (("delivered quantity",), "delivered_quantity"),
    (("expected delivery date",), "expected_delivery_date"),
    (("actual delivery date",), "actual_delivery_date"),
    (("delivery id", "delivery ids"), "delivery_id"),
    (("delivery status",), "delivery_status"),
    (("inspection status",), "inspection_status"),
    (
        ("average completion percentage", "avg completion percentage"),
        "average_completion_percentage",
    ),
    (("completion percentage", "completion percent"), "completion_percentage"),
)


# from app/value_retrieval/retriever.py
# Natural-language names that map directly
# to actual database tables.
TABLE_PHRASE_ALIASES = {
    "projects": {
        "project",
        "projects",
    },
    "vendors": {
        "vendor",
        "vendors",
        "supplier",
        "suppliers",
    },
    "materials": {
        "material",
        "materials",
    },
    "purchase_orders": {
        "purchase order",
        "purchase orders",
        "po",
        "pos",
    },
    "purchase_order_items": {
        "purchase order item",
        "purchase order items",
        "po item",
        "po items",
    },
    "material_deliveries": {
        # Keep only explicit table phrases here. Generic words such as
        # "delivery" also occur in column names like expected_delivery_date
        # and must not hard-restrict value retrieval to this table.
        "material delivery",
        "material deliveries",
    },
    "contractors": {
        "contractor",
        "contractors",
    },
    "construction_activities": {
        "construction activity",
        "construction activities",
        "activity",
        "activities",
    },
    "project_expenses": {
        # Generic words such as "expense" and "cost" are useful semantic
        # context, but they are too broad for a hard table restriction.
        "project expense",
        "project expenses",
    },
    "project_milestones": {
        "project milestone",
        "project milestones",
        "milestone",
        "milestones",
    },
}


# from app/value_retrieval/retriever.py
SCHEMA_SYNONYMS = {
    "project": {
        "project",
        "projects",
    },
    "vendor": {
        "vendor",
        "vendors",
        "supplier",
        "suppliers",
    },
    "material": {
        "material",
        "materials",
    },
    "delivery": {
        "delivery",
        "deliveries",
        "delivered",
    },
    "activity": {
        "activity",
        "activities",
        "construction",
    },
    "milestone": {
        "milestone",
        "milestones",
    },
    "expense": {
        "expense",
        "expenses",
        "cost",
        "costs",
    },
    "purchase": {
        "purchase",
        "order",
        "orders",
        "po",
    },
    "contractor": {
        "contractor",
        "contractors",
    },
    "status": {
        "status",
        "active",
        "completed",
        "pending",
        "delayed",
        "cancelled",
        "approved",
    },
    "name": {
        "name",
        "named",
        "called",
    },
}


# from app/alpha_sql/semantic_validator.py
COLUMN_ALIASES: dict[str, str] = {
    "approved budget": "approved_budget",
    "budget": "approved_budget",
    "project status": "project_status",
    "status": "project_status",
    "project name": "project_name",
    "name": "project_name",
    "start date": "start_date",
    "planned end date": "planned_end_date",
    "planned completion date": "planned_end_date",
    "actual end date": "actual_end_date",
    "actual completion date": "actual_end_date",
    "milestone planned date": "planned_date",
    "milestone actual date": "actual_date",
    "client name": "client_name",
    "client": "client_name",
    "location": "location",
    "expense": "amount",
    "expenses": "amount",
    "expense amount": "amount",
    "amount": "amount",
    "expense date": "expense_date",
    "expense category": "expense_category",
    "description": "description",
    "specialisation": "specialisation",
    "specialization": "specialisation",
    "specilisation": "specialisation",
    "specilization": "specialisation",
}


# from app/alpha_sql/action_executor.py
GENERIC_ENTITY_TARGET_WORDS = {
    "a",
    "all",
    "an",
    "any",
    "each",
    "every",
    "my",
    "that",
    "the",
    "this",
    "active",
    "activity",
    "activities",
    "completed",
    "contractor",
    "contractors",
    "delayed",
    "details",
    "highest",
    "id",
    "ids",
    "least",
    "lowest",
    "material",
    "materials",
    "milestone",
    "milestones",
    "most",
    "name",
    "names",
    "order",
    "orders",
    "project",
    "projects",
    "purchase",
    "responsible",
    "status",
    "vendor",
    "vendors",
}


# from app/alpha_sql/action_executor.py
FILTER_PREDICATE_FIELD_WORDS = {
    "amount",
    "budget",
    "category",
    "completion",
    "cost",
    "count",
    "date",
    "duration",
    "email",
    "id",
    "ids",
    "location",
    "number",
    "percent",
    "percentage",
    "progress",
    "quantity",
    "rating",
    "reason",
    "specialisation",
    "specialization",
    "status",
}


# from app/alpha_sql/final_answer.py
COLUMN_LABELS: dict[str, str] = {
    "project_id": "project ID",
    "project_name": "project",
    "client_name": "client",
    "location": "location",
    "start_date": "start date",
    "planned_start_date": "planned start date",
    "actual_start_date": "actual start date",
    "planned_end_date": "planned end date",
    "actual_end_date": "actual end date",
    "approved_budget": "approved budget",
    "project_status": "project status",
    "vendor_id": "vendor ID",
    "vendor_name": "vendor",
    "vendor_category": "vendor category",
    "performance_rating": "performance rating",
    "material_id": "material ID",
    "material_name": "material",
    "material_category": "material category",
    "unit": "unit",
    "standard_cost": "standard cost",
    "po_id": "purchase order ID",
    "po_number": "purchase order",
    "order_date": "order date",
    "expected_delivery_date": "expected delivery date",
    "total_amount": "total amount",
    "po_status": "purchase order status",
    "ordered_quantity": "ordered quantity",
    "unit_price": "unit price",
    "delivery_status": "delivery status",
    "inspection_status": "inspection status",
    "actual_delivery_date": "actual delivery date",
    "delivered_quantity": "delivered quantity",
    "contractor_id": "contractor ID",
    "contractor_name": "contractor",
    "activity_id": "activity ID",
    "activity_name": "activity",
    "activity_status": "activity status",
    "completion_percentage": "completion percentage",
    "delay_reason": "delay reason",
    "expense_category": "expense category",
    "expense_date": "expense date",
    "amount": "amount",
    "total_expense": "total expense",
    "total_expenses": "total expenses",
    "total_po_amount": "total purchase order amount",
    "difference": "difference",
    "percentage_spent": "percentage spent",
    "category_expense": "category expense",
    "milestone_name": "milestone",
    "milestone_status": "milestone status",
    "result_scope": "result scope",
    "project_material_name": "project-level material",
    "project_po_number": "project-level purchase order",
}


# from app/alpha_sql/final_answer.py
ANSWER_IDENTITY_COLUMNS: tuple[str, ...] = (
    "project_name",
    "vendor_name",
    "po_number",
    "material_name",
    "contractor_name",
    "activity_name",
    "milestone_name",
    "expense_category",
)


# from app/alpha_sql/final_answer.py
PREFERRED_DETAIL_COLUMNS: tuple[str, ...] = (
    "project_name",
    "vendor_name",
    "po_number",
    "material_name",
    "contractor_name",
    "activity_name",
    "activity_status",
    "completion_percentage",
    "planned_start_date",
    "planned_end_date",
    "actual_start_date",
    "actual_end_date",
    "delay_reason",
    "expense_category",
    "total_expenses",
    "total_expense",
    "approved_budget",
    "percentage_spent",
    "total_po_amount",
    "difference",
    "performance_rating",
    "ordered_quantity",
    "po_status",
    "project_status",
)


# from app/services/intent_router.py
DATABASE_KEYWORDS = {
    "project",
    "projects",
    "budget",
    "budgets",
    "approved budget",
    "actual cost",
    "expense",
    "expenses",
    "vendor",
    "vendors",
    "supplier",
    "suppliers",
    "material",
    "materials",
    "activity",
    "activities",
    "milestone",
    "milestones",
    "purchase order",
    "purchase orders",
    "delivery",
    "deliveries",
    "incident",
    "incidents",
    "drawing",
    "drawings",
    "schedule",
    "delayed",
    "overdue",
    "active projects",
    "completed projects",
    "pending projects",
    "database",
    "table",
    "tables",
    "record",
    "records",
}
