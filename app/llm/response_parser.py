from __future__ import annotations

import re


class SQLParsingError(ValueError):
    """
    Raised when a usable SELECT/WITH query cannot be extracted
    from an LLM response.
    """




# A complete fenced block anywhere in the response, e.g. prose + ```sql ... ```.
_FENCED_BLOCK_PATTERN = re.compile(
    r"```(?:sql|sqlite)?[ \t]*\r?\n?(.*?)```",
    flags=re.IGNORECASE | re.DOTALL,
)

# SELECT, or WITH only when it starts a real CTE ("WITH name [(cols)] AS (").
# A bare \bWITH\b would also match prose such as "the query with a join".
_SQL_START_PATTERN = re.compile(
    r"\bSELECT\b"
    r"|\bWITH\s+(?:RECURSIVE\s+)?[\"`\[]?\w+[\"`\]]?\s*(?:\([^()]*\)\s*)?AS\s*\(",
    flags=re.IGNORECASE,
)


def extract_fenced_sql_block(
    text: str,
) -> str | None:
    """
    Return the first complete fenced block that contains SELECT/WITH SQL.
    """

    for match in _FENCED_BLOCK_PATTERN.finditer(text):
        block = match.group(1).strip()

        if _SQL_START_PATTERN.search(block):
            return block

    return None


def remove_markdown_code_fences(
    text: str,
) -> str:
    """
    Remove Markdown code fences from an LLM response.
    """

    cleaned = text.strip()

    cleaned = re.sub(
        r"^\s*```(?:sql|sqlite)?\s*",
        "",
        cleaned,
        flags=re.IGNORECASE,
    )

    cleaned = re.sub(
        r"\s*```\s*$",
        "",
        cleaned,
    )

    return cleaned.strip()


def strip_leading_explanation(
    text: str,
) -> str:
    """
    Remove leading natural-language text before SELECT/WITH.
    """

    match = _SQL_START_PATTERN.search(text)

    if match is None:
        return text.strip()

    return text[match.start():].strip()


def truncate_after_first_statement(
    sql: str,
) -> str:
    """
    Keep only the first SQL statement while ignoring semicolons
    inside quoted strings or identifiers.
    """

    in_single_quote = False
    in_double_quote = False
    index = 0

    while index < len(sql):
        character = sql[index]

        if (
            character == "'"
            and not in_double_quote
        ):
            if (
                in_single_quote
                and index + 1 < len(sql)
                and sql[index + 1] == "'"
            ):
                index += 2
                continue

            in_single_quote = not in_single_quote

        elif (
            character == '"'
            and not in_single_quote
        ):
            if (
                in_double_quote
                and index + 1 < len(sql)
                and sql[index + 1] == '"'
            ):
                index += 2
                continue

            in_double_quote = not in_double_quote

        elif (
            character == ";"
            and not in_single_quote
            and not in_double_quote
        ):
            return sql[: index + 1].strip()

        index += 1

    return sql.strip()


def remove_trailing_explanation(
    sql: str,
) -> str:
    """
    Remove conservative trailing explanation text when the LLM
    returns SQL followed by prose without a semicolon.
    """

    lines = sql.splitlines()

    if len(lines) <= 1:
        return sql.strip()

    cleaned_lines: list[str] = []

    explanation_prefixes = (
        "this query",
        "the query",
        "this sql",
        "explanation:",
        "note:",
        "here ",
    )

    for line in lines:
        stripped = line.strip()

        if (
            cleaned_lines
            and (
                stripped.lower().startswith(
                    explanation_prefixes
                )
                # A stray closing fence ends the SQL; anything after it
                # is commentary.
                or stripped.startswith("```")
            )
        ):
            break

        cleaned_lines.append(line)

    return "\n".join(cleaned_lines).strip()


def is_read_only_sql(
    sql: str,
) -> bool:
    """
    Return True when SQL begins with SELECT or WITH.
    """

    normalized = sql.lstrip().upper()

    return (
        normalized.startswith("SELECT")
        or normalized.startswith("WITH")
    )


def extract_sql_from_response(
    response: str,
) -> str:
    """
    Extract one read-only SELECT/WITH query from an LLM response.

    The Alpha-SQL action executor and reward module both depend
    on this function.
    """

    if not isinstance(response, str):
        raise SQLParsingError(
            "LLM response must be a string."
        )

    cleaned = response.strip()

    if not cleaned:
        raise SQLParsingError(
            "LLM response is empty."
        )

    # Prefer a complete fenced SQL block when the model wraps the query in
    # prose; otherwise fall back to stripping fences at the ends.
    fenced_sql = extract_fenced_sql_block(
        cleaned
    )

    cleaned = remove_markdown_code_fences(
        fenced_sql
        if fenced_sql is not None
        else cleaned
    )

    cleaned = strip_leading_explanation(
        cleaned
    )

    sql = truncate_after_first_statement(
        cleaned
    )

    sql = remove_trailing_explanation(
        sql
    ).strip()

    if not sql:
        raise SQLParsingError(
            "No SQL query was found in the LLM response."
        )

    if not is_read_only_sql(sql):
        raise SQLParsingError(
            "No SELECT or WITH query was found "
            "in the LLM response."
        )

    return sql