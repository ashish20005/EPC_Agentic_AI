"""
SQL text helpers shared by several modules (plan step 1.6).

Only helpers that were byte-for-byte identical in their old homes live here;
the golden suite proves the merge changed nothing.
"""

import re


def remove_sql_comments(sql: str) -> str:
    """
    Remove single-line (``--``) and block (``/* */``) comments from SQL.

    Used before safety validation (``app.database.sql_validator``) and before
    candidate comparison (``app.alpha_sql.search.candidates``).
    """

    without_single_line_comments = re.sub(
        r"--.*?$",
        "",
        sql,
        flags=re.MULTILINE,
    )

    without_block_comments = re.sub(
        r"/\*.*?\*/",
        "",
        without_single_line_comments,
        flags=re.DOTALL,
    )

    return without_block_comments.strip()
