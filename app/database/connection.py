from pathlib import Path
import sqlite3


BASE_DIR = (
    Path(__file__).resolve().parents[2]
)  # stores the path to your project’s main folder
DATABASE_PATH = BASE_DIR / "data" / "epc_database.db"


def get_connection() -> sqlite3.Connection:
    """
    Create and return a connection to the EPC SQLite database.
    """

    connection = sqlite3.connect(DATABASE_PATH)

    # Return rows that can be accessed using column names.
    connection.row_factory = sqlite3.Row

    # Enable foreign-key checking in SQLite.
    connection.execute("PRAGMA foreign_keys = ON")

    return connection
