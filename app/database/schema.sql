PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS projects (
    project_id INTEGER PRIMARY KEY AUTOINCREMENT,
    project_name TEXT NOT NULL UNIQUE,
    client_name TEXT NOT NULL,
    location TEXT NOT NULL,
    start_date TEXT NOT NULL,
    planned_end_date TEXT NOT NULL,
    actual_end_date TEXT,
    approved_budget REAL NOT NULL CHECK (approved_budget >= 0),
    project_status TEXT NOT NULL CHECK (
        project_status IN (
            'Planning',
            'Active',
            'On Hold',
            'Completed',
            'Cancelled'
        )
    )
);

CREATE TABLE IF NOT EXISTS vendors (
    vendor_id INTEGER PRIMARY KEY AUTOINCREMENT,
    vendor_name TEXT NOT NULL UNIQUE,
    vendor_category TEXT NOT NULL,
    contact_email TEXT,
    performance_rating REAL CHECK (
        performance_rating >= 0
        AND performance_rating <= 5
    )
);

CREATE TABLE IF NOT EXISTS materials (
    material_id INTEGER PRIMARY KEY AUTOINCREMENT,
    material_name TEXT NOT NULL UNIQUE,
    material_category TEXT NOT NULL,
    unit TEXT NOT NULL,
    standard_cost REAL NOT NULL CHECK (standard_cost >= 0)
);

CREATE TABLE IF NOT EXISTS purchase_orders (
    po_id INTEGER PRIMARY KEY AUTOINCREMENT,
    po_number TEXT NOT NULL UNIQUE,
    project_id INTEGER NOT NULL,
    vendor_id INTEGER NOT NULL,
    order_date TEXT NOT NULL,
    expected_delivery_date TEXT NOT NULL,
    total_amount REAL NOT NULL CHECK (total_amount >= 0),
    po_status TEXT NOT NULL CHECK (
        po_status IN (
            'Draft',
            'Approved',
            'Partially Delivered',
            'Delivered',
            'Cancelled'
        )
    ),

    FOREIGN KEY (project_id)
        REFERENCES projects(project_id)
        ON DELETE RESTRICT,

    FOREIGN KEY (vendor_id)
        REFERENCES vendors(vendor_id)
        ON DELETE RESTRICT
);

CREATE TABLE IF NOT EXISTS purchase_order_items (
    po_item_id INTEGER PRIMARY KEY AUTOINCREMENT,
    po_id INTEGER NOT NULL,
    material_id INTEGER NOT NULL,
    ordered_quantity REAL NOT NULL CHECK (ordered_quantity > 0),
    unit_price REAL NOT NULL CHECK (unit_price >= 0),

    FOREIGN KEY (po_id)
        REFERENCES purchase_orders(po_id)
        ON DELETE CASCADE,

    FOREIGN KEY (material_id)
        REFERENCES materials(material_id)
        ON DELETE RESTRICT
);

CREATE TABLE IF NOT EXISTS material_deliveries (
    delivery_id INTEGER PRIMARY KEY AUTOINCREMENT,
    po_item_id INTEGER NOT NULL,
    actual_delivery_date TEXT,
    delivered_quantity REAL NOT NULL CHECK (delivered_quantity >= 0),
    inspection_status TEXT NOT NULL CHECK (
        inspection_status IN (
            'Pending',
            'Accepted',
            'Rejected',
            'Conditionally Accepted'
        )
    ),
    delivery_status TEXT NOT NULL CHECK (
        delivery_status IN (
            'Pending',
            'On Time',
            'Delayed',
            'Partially Delivered'
        )
    ),

    FOREIGN KEY (po_item_id)
        REFERENCES purchase_order_items(po_item_id)
        ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS contractors (
    contractor_id INTEGER PRIMARY KEY AUTOINCREMENT,
    contractor_name TEXT NOT NULL UNIQUE,
    specialisation TEXT NOT NULL,
    contact_email TEXT
);

CREATE TABLE IF NOT EXISTS construction_activities (
    activity_id INTEGER PRIMARY KEY AUTOINCREMENT,
    project_id INTEGER NOT NULL,
    contractor_id INTEGER NOT NULL,
    activity_name TEXT NOT NULL,
    planned_start_date TEXT NOT NULL,
    planned_end_date TEXT NOT NULL,
    actual_start_date TEXT,
    actual_end_date TEXT,
    completion_percentage REAL NOT NULL DEFAULT 0 CHECK (
        completion_percentage >= 0
        AND completion_percentage <= 100
    ),
    activity_status TEXT NOT NULL CHECK (
        activity_status IN (
            'Not Started',
            'In Progress',
            'Delayed',
            'Completed',
            'On Hold'
        )
    ),
    delay_reason TEXT,

    FOREIGN KEY (project_id)
        REFERENCES projects(project_id)
        ON DELETE CASCADE,

    FOREIGN KEY (contractor_id)
        REFERENCES contractors(contractor_id)
        ON DELETE RESTRICT
);

CREATE TABLE IF NOT EXISTS project_expenses (
    expense_id INTEGER PRIMARY KEY AUTOINCREMENT,
    project_id INTEGER NOT NULL,
    expense_category TEXT NOT NULL,
    expense_date TEXT NOT NULL,
    amount REAL NOT NULL CHECK (amount >= 0),
    description TEXT,

    FOREIGN KEY (project_id)
        REFERENCES projects(project_id)
        ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS project_milestones (
    milestone_id INTEGER PRIMARY KEY AUTOINCREMENT,
    project_id INTEGER NOT NULL,
    milestone_name TEXT NOT NULL,
    planned_date TEXT NOT NULL,
    actual_date TEXT,
    milestone_status TEXT NOT NULL CHECK (
        milestone_status IN (
            'Not Started',
            'In Progress',
            'Delayed',
            'Completed'
        )
    ),

    FOREIGN KEY (project_id)
        REFERENCES projects(project_id)
        ON DELETE CASCADE
);