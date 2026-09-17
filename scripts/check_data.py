from app.database.connection import get_connection


TABLES = [
    "projects",
    "vendors",
    "materials",
    "contractors",
    "purchase_orders",
    "purchase_order_items",
    "material_deliveries",
    "construction_activities",
    "project_expenses",
    "project_milestones",
]


def check_data() -> None:
    connection = get_connection()

    try:
        print("EPC database record counts:\n")

        for table in TABLES:
            query = f"SELECT COUNT(*) AS record_count FROM {table}"

            row = connection.execute(query).fetchone()

            print(
                f"{table:<30} "
                f"{row['record_count']} records"
            )

    finally:
        connection.close()


if __name__ == "__main__":
    check_data()