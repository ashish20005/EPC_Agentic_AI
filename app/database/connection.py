import sqlite3


from app.config import DATABASE_PATH


def get_connection(read_only: bool = True) -> sqlite3.Connection:
    """
    Create and return a connection to the EPC SQLite database.

    The app only reads, so connections are read-only by default. Database
    setup scripts that write pass read_only=False.
    """

    if read_only:
        connection = sqlite3.connect(DATABASE_PATH.as_uri() + "?mode=ro", uri=True)
    else:
        connection = sqlite3.connect(DATABASE_PATH)

    # Return rows that can be accessed using column names.
    connection.row_factory = sqlite3.Row

    # Enable foreign-key checking in SQLite.
    connection.execute("PRAGMA foreign_keys = ON")

    return connection