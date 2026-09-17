from app.database.connection import get_connection


def check_database() -> None:
    connection = get_connection()

    try:
        query = """
        SELECT name
        FROM sqlite_master
        WHERE type = 'table'
        AND name NOT LIKE 'sqlite_%'
        ORDER BY name;
        """

        rows = connection.execute(query).fetchall()

        print("Tables in the EPC database:")

        for row in rows:
            print(f"- {row['name']}")

        print(f"\nTotal tables: {len(rows)}")

    finally:
        connection.close()


if __name__ == "__main__":
    check_database()