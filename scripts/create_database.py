from pathlib import Path
import sqlite3


BASE_DIR = Path(__file__).resolve().parents[1]

DATABASE_PATH = BASE_DIR / "data" / "epc_database.db"

SCHEMA_PATH = BASE_DIR / "app" / "database" / "schema.sql"


def create_database() -> None:
    """
    Create the EPC SQLite database using schema.sql.
    """

    if not SCHEMA_PATH.exists():
        raise FileNotFoundError(
            f"Schema file not found: {SCHEMA_PATH}"
        )

    DATABASE_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    schema_sql = SCHEMA_PATH.read_text(
        encoding="utf-8"
    )

    connection = sqlite3.connect(DATABASE_PATH)

    try:
        connection.execute(
            "PRAGMA foreign_keys = ON"
        )

        connection.executescript(schema_sql)

        connection.commit()

        print("EPC database created successfully.")
        print(f"Database location: {DATABASE_PATH}")

    except sqlite3.Error as error:
        connection.rollback()

        print("Database creation failed.")
        print(f"SQLite error: {error}")

        raise

    finally:
        connection.close()


if __name__ == "__main__":
    create_database()