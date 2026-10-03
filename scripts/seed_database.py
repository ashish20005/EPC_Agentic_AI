from app.database.connection import get_connection


def clear_existing_data(connection) -> None:
    """
    Delete existing records so the seed script can be run again safely.

    Child tables must be cleared before parent tables because of
    foreign-key relationships.
    """

    tables = [
        "material_deliveries",
        "purchase_order_items",
        "purchase_orders",
        "construction_activities",
        "project_expenses",
        "project_milestones",
        "materials",
        "vendors",
        "contractors",
        "projects",
    ]

    for table in tables:
        connection.execute(f"DELETE FROM {table}")

    # Reset SQLite AUTOINCREMENT values.
    connection.execute("DELETE FROM sqlite_sequence")


def insert_projects(connection) -> None:
    projects = [
        (
            "Project Alpha Refinery Expansion",
            "Kerala Petrochemicals Ltd",
            "Kochi, Kerala",
            "2025-01-10",
            "2027-06-30",
            None,
            850_000_000,
            "Active",
        ),
        (
            "Project Beta Solar Power Plant",
            "GreenGrid Energy Ltd",
            "Palakkad, Kerala",
            "2025-04-01",
            "2026-12-31",
            None,
            420_000_000,
            "Active",
        ),
        (
            "Project Gamma Water Treatment Facility",
            "Coastal Infrastructure Authority",
            "Alappuzha, Kerala",
            "2024-08-15",
            "2026-03-31",
            None,
            310_000_000,
            "Active",
        ),
        (
            "Project Delta Industrial Warehouse",
            "Southern Logistics Pvt Ltd",
            "Coimbatore, Tamil Nadu",
            "2024-02-01",
            "2025-11-30",
            "2025-12-20",
            175_000_000,
            "Completed",
        ),
        (
            "Project Epsilon Metro Depot",
            "Urban Transit Corporation",
            "Kochi, Kerala",
            "2025-07-01",
            "2028-01-31",
            None,
            980_000_000,
            "Planning",
        ),
    ]

    connection.executemany(
        """
        INSERT INTO projects (
            project_name,
            client_name,
            location,
            start_date,
            planned_end_date,
            actual_end_date,
            approved_budget,
            project_status
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        projects,
    )


def insert_vendors(connection) -> None:
    vendors = [
        (
            "BuildSteel Industries",
            "Structural Steel",
            "sales@buildsteel.example",
            4.6,
        ),
        (
            "Prime Cement Suppliers",
            "Cement",
            "orders@primecement.example",
            4.2,
        ),
        (
            "ElectroTech Systems",
            "Electrical Equipment",
            "sales@electrotech.example",
            3.7,
        ),
        (
            "FlowLine Piping Solutions",
            "Pipes and Valves",
            "contact@flowline.example",
            4.4,
        ),
        (
            "SafeGear Industrial",
            "Safety Equipment",
            "orders@safegear.example",
            4.8,
        ),
        (
            "SolarEdge Components",
            "Solar Equipment",
            "procurement@solaredge.example",
            3.5,
        ),
        (
            "HeavyLift Machinery",
            "Construction Equipment",
            "sales@heavylift.example",
            4.1,
        ),
        (
            "AquaPure Systems",
            "Water Treatment Equipment",
            "sales@aquapure.example",
            4.3,
        ),
    ]

    connection.executemany(
        """
        INSERT INTO vendors (
            vendor_name,
            vendor_category,
            contact_email,
            performance_rating
        )
        VALUES (?, ?, ?, ?)
        """,
        vendors,
    )


def insert_materials(connection) -> None:
    materials = [
        ("Structural Steel Beam", "Structural", "tonne", 72_000),
        ("Portland Cement", "Civil", "bag", 430),
        ("Reinforcement Bar", "Structural", "tonne", 68_000),
        ("Industrial Control Panel", "Electrical", "unit", 185_000),
        ("High-Voltage Cable", "Electrical", "metre", 1_250),
        ("Carbon Steel Pipe", "Piping", "metre", 3_600),
        ("Gate Valve", "Piping", "unit", 14_500),
        ("Safety Helmet", "Safety", "unit", 850),
        ("Solar PV Module", "Solar", "unit", 18_500),
        ("Water Filtration Unit", "Mechanical", "unit", 420_000),
        ("Centrifugal Pump", "Mechanical", "unit", 275_000),
        ("Ready-Mix Concrete", "Civil", "cubic metre", 5_800),
    ]

    connection.executemany(
        """
        INSERT INTO materials (
            material_name,
            material_category,
            unit,
            standard_cost
        )
        VALUES (?, ?, ?, ?)
        """,
        materials,
    )


def insert_contractors(connection) -> None:
    contractors = [
        (
            "FoundationWorks India",
            "Civil and Foundation Works",
            "contact@foundationworks.example",
        ),
        (
            "MegaStructure Engineering",
            "Structural Construction",
            "projects@megastructure.example",
        ),
        (
            "VoltPro Contractors",
            "Electrical Installation",
            "admin@voltpro.example",
        ),
        (
            "PipeCraft Engineering",
            "Piping Installation",
            "projects@pipecraft.example",
        ),
        (
            "EcoBuild Construction",
            "Renewable Energy Construction",
            "office@ecobuild.example",
        ),
    ]

    connection.executemany(
        """
        INSERT INTO contractors (
            contractor_name,
            specialisation,
            contact_email
        )
        VALUES (?, ?, ?)
        """,
        contractors,
    )


def insert_purchase_orders(connection) -> None:
    purchase_orders = [
        (
            "PO-ALPHA-001",
            1,
            1,
            "2025-02-10",
            "2025-04-15",
            14_400_000,
            "Delivered",
        ),
        (
            "PO-ALPHA-002",
            1,
            4,
            "2025-03-05",
            "2025-06-01",
            8_250_000,
            "Partially Delivered",
        ),
        (
            "PO-ALPHA-003",
            1,
            3,
            "2025-05-20",
            "2025-08-15",
            5_900_000,
            "Approved",
        ),
        (
            "PO-BETA-001",
            2,
            6,
            "2025-05-01",
            "2025-07-31",
            37_000_000,
            "Partially Delivered",
        ),
        (
            "PO-BETA-002",
            2,
            3,
            "2025-06-10",
            "2025-09-10",
            6_500_000,
            "Approved",
        ),
        (
            "PO-GAMMA-001",
            3,
            8,
            "2024-10-15",
            "2025-01-31",
            12_600_000,
            "Delivered",
        ),
        (
            "PO-GAMMA-002",
            3,
            4,
            "2025-01-10",
            "2025-03-15",
            4_750_000,
            "Delivered",
        ),
        (
            "PO-DELTA-001",
            4,
            2,
            "2024-03-01",
            "2024-05-01",
            3_440_000,
            "Delivered",
        ),
    ]

    connection.executemany(
        """
        INSERT INTO purchase_orders (
            po_number,
            project_id,
            vendor_id,
            order_date,
            expected_delivery_date,
            total_amount,
            po_status
        )
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        purchase_orders,
    )


def insert_purchase_order_items(connection) -> None:
    purchase_order_items = [
        (1, 1, 120, 72_000),
        (1, 3, 80, 68_000),
        (2, 6, 1_500, 3_600),
        (2, 7, 150, 14_500),
        (3, 4, 20, 185_000),
        (3, 5, 1_500, 1_250),
        (4, 9, 2_000, 18_500),
        (5, 4, 25, 185_000),
        (5, 5, 1_500, 1_250),
        (6, 10, 20, 420_000),
        (6, 11, 12, 275_000),
        (7, 6, 900, 3_600),
        (7, 7, 100, 14_500),
        (8, 2, 8_000, 430),
    ]

    connection.executemany(
        """
        INSERT INTO purchase_order_items (
            po_id,
            material_id,
            ordered_quantity,
            unit_price
        )
        VALUES (?, ?, ?, ?)
        """,
        purchase_order_items,
    )


def insert_material_deliveries(connection) -> None:
    deliveries = [
        (1, "2025-04-12", 120, "Accepted", "On Time"),
        (2, "2025-04-20", 80, "Accepted", "Delayed"),
        (3, "2025-06-18", 1_000, "Accepted", "Partially Delivered"),
        (4, "2025-06-10", 100, "Conditionally Accepted", "Delayed"),
        (5, None, 0, "Pending", "Pending"),
        (6, None, 0, "Pending", "Pending"),
        (7, "2025-08-12", 1_200, "Accepted", "Partially Delivered"),
        (8, None, 0, "Pending", "Pending"),
        (9, None, 0, "Pending", "Pending"),
        (10, "2025-02-10", 20, "Accepted", "Delayed"),
        (11, "2025-01-25", 12, "Accepted", "On Time"),
        (12, "2025-03-12", 900, "Accepted", "On Time"),
        (13, "2025-03-20", 100, "Rejected", "Delayed"),
        (14, "2024-04-27", 8_000, "Accepted", "On Time"),
    ]

    connection.executemany(
        """
        INSERT INTO material_deliveries (
            po_item_id,
            actual_delivery_date,
            delivered_quantity,
            inspection_status,
            delivery_status
        )
        VALUES (?, ?, ?, ?, ?)
        """,
        deliveries,
    )


def insert_construction_activities(connection) -> None:
    activities = [
        (
            1,
            1,
            "Site preparation and excavation",
            "2025-01-15",
            "2025-03-15",
            "2025-01-18",
            "2025-03-25",
            100,
            "Completed",
            "Heavy rainfall caused a ten-day delay",
        ),
        (
            1,
            2,
            "Structural steel erection",
            "2025-04-01",
            "2025-09-30",
            "2025-04-10",
            None,
            58,
            "Delayed",
            "Late reinforcement steel delivery",
        ),
        (
            1,
            4,
            "Process piping installation",
            "2025-06-01",
            "2025-12-15",
            "2025-06-20",
            None,
            35,
            "Delayed",
            "Partial pipe and valve delivery",
        ),
        (
            1,
            3,
            "Electrical control-room installation",
            "2025-08-01",
            "2026-01-31",
            None,
            None,
            0,
            "Not Started",
            None,
        ),
        (
            2,
            1,
            "Solar plant foundation works",
            "2025-04-15",
            "2025-07-15",
            "2025-04-17",
            "2025-07-20",
            100,
            "Completed",
            "Minor weather delay",
        ),
        (
            2,
            5,
            "Solar module mounting structures",
            "2025-07-01",
            "2025-10-31",
            "2025-07-25",
            None,
            62,
            "Delayed",
            "Insufficient solar modules delivered",
        ),
        (
            2,
            3,
            "Inverter and cable installation",
            "2025-09-01",
            "2026-01-15",
            None,
            None,
            0,
            "Not Started",
            None,
        ),
        (
            3,
            1,
            "Water-treatment building foundation",
            "2024-09-01",
            "2024-12-15",
            "2024-09-05",
            "2024-12-10",
            100,
            "Completed",
            None,
        ),
        (
            3,
            4,
            "Treatment pipeline installation",
            "2025-01-15",
            "2025-06-30",
            "2025-01-20",
            "2025-07-12",
            100,
            "Completed",
            "Valve rejection caused rework",
        ),
        (
            3,
            3,
            "Control system commissioning",
            "2025-08-01",
            "2025-11-30",
            "2025-08-10",
            None,
            72,
            "In Progress",
            None,
        ),
    ]

    connection.executemany(
        """
        INSERT INTO construction_activities (
            project_id,
            contractor_id,
            activity_name,
            planned_start_date,
            planned_end_date,
            actual_start_date,
            actual_end_date,
            completion_percentage,
            activity_status,
            delay_reason
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        activities,
    )


def insert_project_expenses(connection) -> None:
    expenses = [
        (1, "Engineering", "2025-02-28", 18_500_000, "Process design"),
        (1, "Procurement", "2025-04-30", 31_200_000, "Steel and piping"),
        (1, "Construction", "2025-06-30", 42_500_000, "Civil works"),
        (1, "Labour", "2025-07-31", 12_800_000, "Site labour"),
        (2, "Engineering", "2025-05-31", 8_700_000, "Solar plant design"),
        (2, "Procurement", "2025-08-31", 39_500_000, "Solar modules"),
        (2, "Construction", "2025-09-30", 21_750_000, "Foundation works"),
        (3, "Engineering", "2024-10-31", 7_250_000, "Treatment design"),
        (3, "Procurement", "2025-02-28", 18_900_000, "Treatment equipment"),
        (3, "Construction", "2025-07-31", 35_400_000, "Pipeline works"),
        (4, "Construction", "2024-11-30", 82_500_000, "Warehouse structure"),
        (4, "Procurement", "2024-08-31", 47_750_000, "Civil materials"),
    ]

    connection.executemany(
        """
        INSERT INTO project_expenses (
            project_id,
            expense_category,
            expense_date,
            amount,
            description
        )
        VALUES (?, ?, ?, ?, ?)
        """,
        expenses,
    )


def insert_project_milestones(connection) -> None:
    milestones = [
        (
            1,
            "Engineering design completion",
            "2025-05-31",
            "2025-06-12",
            "Completed",
        ),
        (
            1,
            "Structural works completion",
            "2025-12-31",
            None,
            "Delayed",
        ),
        (
            1,
            "Mechanical completion",
            "2026-09-30",
            None,
            "Not Started",
        ),
        (
            2,
            "Foundation completion",
            "2025-07-15",
            "2025-07-20",
            "Completed",
        ),
        (
            2,
            "Solar module installation",
            "2025-11-30",
            None,
            "Delayed",
        ),
        (
            3,
            "Civil works completion",
            "2025-03-31",
            "2025-03-25",
            "Completed",
        ),
        (
            3,
            "Pipeline installation completion",
            "2025-06-30",
            "2025-07-12",
            "Completed",
        ),
        (
            3,
            "Plant commissioning",
            "2026-02-28",
            None,
            "In Progress",
        ),
        (
            4,
            "Warehouse handover",
            "2025-11-30",
            "2025-12-20",
            "Completed",
        ),
        (
            5,
            "Detailed engineering approval",
            "2026-02-28",
            None,
            "Not Started",
        ),
    ]

    connection.executemany(
        """
        INSERT INTO project_milestones (
            project_id,
            milestone_name,
            planned_date,
            actual_date,
            milestone_status
        )
        VALUES (?, ?, ?, ?, ?)
        """,
        milestones,
    )


def seed_database() -> None:
    connection = get_connection(read_only=False)

    try:
        clear_existing_data(connection)

        insert_projects(connection)
        insert_vendors(connection)
        insert_materials(connection)
        insert_contractors(connection)
        insert_purchase_orders(connection)
        insert_purchase_order_items(connection)
        insert_material_deliveries(connection)
        insert_construction_activities(connection)
        insert_project_expenses(connection)
        insert_project_milestones(connection)

        connection.commit()

        print("Synthetic EPC data inserted successfully.")

    except Exception as error:
        connection.rollback()

        print("Failed to insert synthetic EPC data.")
        print(f"Error: {error}")

        raise

    finally:
        connection.close()


if __name__ == "__main__":
    seed_database()