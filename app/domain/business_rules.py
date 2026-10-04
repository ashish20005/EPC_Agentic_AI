"""
EPC business rules: the allowed status values of each status column and the
metric definitions the SQL rules rely on.

THIS IS ONE OF THE FILES TO EDIT WHEN PORTING TO A NEW SCHEMA (see
docs/PORTING_TO_A_NEW_SCHEMA.md). ``STATUS_VALUES`` is copied from the CHECK
constraints in ``app/database/schema.sql`` and the contract test keeps the two
equal. Code that compares against a status (for example ``'Active'`` or
``'Delayed'``) still contains the literal inline today; the porting guide
lists where.
"""

from __future__ import annotations

# (table, status column) -> allowed values, in schema order.
STATUS_VALUES: dict[tuple[str, str], tuple[str, ...]] = {
    ("projects", "project_status"): (
        "Planning",
        "Active",
        "On Hold",
        "Completed",
        "Cancelled",
    ),
    ("purchase_orders", "po_status"): (
        "Draft",
        "Approved",
        "Partially Delivered",
        "Delivered",
        "Cancelled",
    ),
    ("material_deliveries", "inspection_status"): (
        "Pending",
        "Accepted",
        "Rejected",
        "Conditionally Accepted",
    ),
    ("material_deliveries", "delivery_status"): (
        "Pending",
        "On Time",
        "Delayed",
        "Partially Delivered",
    ),
    ("construction_activities", "activity_status"): (
        "Not Started",
        "In Progress",
        "Delayed",
        "Completed",
        "On Hold",
    ),
    ("project_milestones", "milestone_status"): (
        "Not Started",
        "In Progress",
        "Delayed",
        "Completed",
    ),
}

# Budget utilisation, as the semantic validator requires it in SQL
# (see ``sql_has_correct_budget_percentage_expression``):
#   total project expenses / projects.approved_budget * 100
BUDGET_UTILISATION_PERCENT = (
    "SUM(project_expenses.amount) / projects.approved_budget * 100"
)

# Output names that are computed in SQL, not stored in a table. Answers,
# labels and projections may use them; the contract test allows exactly these.
DERIVED_OUTPUT_NAMES: frozenset[str] = frozenset(
    {
        "average_completion_percentage",
        "category_expense",
        "difference",
        "percentage_spent",
        "project_material_name",
        "project_po_number",
        "remaining_quantity",
        "result_scope",
        "total_expense",
        "total_expenses",
        "total_po_amount",
    }
)
