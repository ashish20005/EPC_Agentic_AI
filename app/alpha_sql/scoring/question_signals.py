"""Lightweight question / SQL text detectors (quoted phrases, numeric comparisons, grouped and
ranked totals). Pure helpers with no callers inside ``app/``; exercised by the golden tests.
"""

from __future__ import annotations

import re


def sql_contains_quoted_phrase(
    sql: str,
    phrase: str,
) -> bool:
    """
    Return True when a phrase appears as a quoted SQL literal.
    """

    escaped = re.escape(phrase.strip())

    pattern = rf"(?:'{escaped}'|\"{escaped}\")"

    return (
        re.search(
            pattern,
            sql,
            flags=re.IGNORECASE,
        )
        is not None
    )


def question_has_numeric_comparison(
    question: str,
) -> bool:
    """
    Detect natural-language numeric comparison intent.
    """

    q = " ".join(question.lower().split())

    return bool(
        re.search(
            (
                r"\b("
                r"above|greater than|more than|"
                r"over|higher than|"
                r"below|less than|under|lower than|"
                r"at least|at most"
                r")\s+-?\d+(?:\.\d+)?\b"
            ),
            q,
        )
    )


def sql_has_numeric_comparison_operator(
    sql: str,
) -> bool:
    """
    Detect a numeric comparison using >, <, >= or <=.
    """

    return bool(
        re.search(
            (
                r"(?:>=|<=|>|<)\s*"
                r"-?\d+(?:\.\d+)?\b"
            ),
            sql,
        )
    )


def question_requires_grouped_total(
    question: str,
) -> bool:
    """
    Detect questions such as:
      - how much has each project spent in total
      - total expenses for every project
    """

    q = " ".join(question.lower().split())

    has_group_scope = bool(
        re.search(
            r"\b(each|every|per)\b",
            q,
        )
    )

    has_total = bool(
        re.search(
            r"\b(total|sum|spent|spending|expenses?|costs?)\b",
            q,
        )
    )

    return has_group_scope and has_total


def question_requires_ranked_total(
    question: str,
) -> bool:
    """
    Detect questions asking which entity has the greatest total
    amount, e.g. "Which project has spent the most money?"
    """

    q = " ".join(question.lower().split())

    has_rank_word = bool(
        re.search(
            r"\b(most|highest|largest|greatest)\b",
            q,
        )
    )

    has_spending_word = bool(
        re.search(
            r"\b(spent|spending|expense|expenses|cost|costs|money)\b",
            q,
        )
    )

    return has_rank_word and has_spending_word
