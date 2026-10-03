import re
from typing import Any

from app.database.query_executor import (
    execute_safe_query,
)
from app.database.schema_reader import (
    format_schema_for_llm,
)
from app.llm.client import (
    LLMConnectionError,
    WRENCH_CHAT_API_KEY,
    generate_chat_completion,
)
from app.llm.response_parser import (
    SQLParsingError,
    extract_sql_from_response,
)


SYSTEM_PROMPT = """
You are an expert SQLite Text-to-SQL assistant.

Your job is to convert a user's EPC project question
into one safe, read-only SQLite query.

Rules:
1. Use only tables and columns provided in the schema.
2. Generate only SELECT or WITH queries.
3. Never generate INSERT, UPDATE, DELETE, DROP,
   ALTER, CREATE, PRAGMA or other write operations.
4. Use the correct foreign-key joins.
5. Use exact database values when the question
   provides a project, vendor, material or status.
6. Do not invent tables or columns.
7. Return only the SQL query.
8. Do not include an explanation.
"""


def _offline_simple_table_query(question: str) -> str | None:
    """Return a safe single-table query for trivial database listing requests."""

    normalized = " ".join(question.strip().split()).lower()
    if not normalized:
        return None

    match = re.search(
        r"(?:show|list|display|get|view)\b.*?"
        r"(?:all\s+)?(?:values?|rows?|records?)?"
        r"(?:\s+inside|\s+from)?\s*(?:the\s+)?table\s+([a-zA-Z_][a-zA-Z0-9_]*)",
        normalized,
    )
    if not match:
        return None

    table_name = match.group(1)
    return f"SELECT * FROM {table_name} LIMIT 100;"


def generate_baseline_sql(
    question: str,
) -> dict[str, Any]:
    """
    Generate and execute one SQL query for a question.
    """

    if not question or not question.strip():
        return {
            "success": False,
            "message": "Question cannot be empty.",
            "question": question,
            "raw_llm_response": None,
            "generated_sql": None,
            "execution": None,
        }

    schema = format_schema_for_llm()

    user_prompt = f"""
DATABASE SCHEMA:

{schema}

USER QUESTION:

{question}

Generate one SQLite query that answers the question.
Return only SQL.
"""

    messages = [
        {
            "role": "system",
            "content": SYSTEM_PROMPT.strip(),
        },
        {
            "role": "user",
            "content": user_prompt.strip(),
        },
    ]

    try:
        raw_response = generate_chat_completion(
            messages=messages,
            temperature=0.0,
            max_tokens=800,
        )

        generated_sql = extract_sql_from_response(
            raw_response
        )

        execution_result = execute_safe_query(
            generated_sql,
            row_limit=100,
        )

        return {
            "success": execution_result["success"],
            "message": execution_result["message"],
            "question": question,
            "raw_llm_response": raw_response,
            "generated_sql": generated_sql,
            "execution": execution_result,
        }

    except (
        LLMConnectionError,
        SQLParsingError,
    ) as error:
        return {
            "success": False,
            "message": str(error),
            "question": question,
            "raw_llm_response": None,
            "generated_sql": None,
            "execution": None,
        }