from pathlib import Path
import sqlite3

from app.container import get_database

BASE_DIR = (
    Path(__file__).resolve().parents[2]
)  # stores the path to your project’s main folder
DATABASE_PATH = BASE_DIR / "data" / "epc_database.db"


def get_connection() -> sqlite3.Connection:
    """
    Create and return a connection to the EPC database configured in
    ``app.container`` (by default the SQLite file at ``DATABASE_PATH``).
    """

    return get_database().connect()
