"""Question phrase extraction and schema-token matching for value retrieval.

Tokenises questions, expands schema synonyms, detects which tables a question refers to
and builds the n-gram query phrases. Used by candidates, scoring and retriever.
"""

from __future__ import annotations


import re

from rapidfuzz.distance import Levenshtein

from app.value_retrieval.index import (
    normalize_value_text,
)
from app.value_retrieval.models import (
    DatabaseValue,
)
from app.domain.vocabulary import (  # noqa: F401  (schema knowledge, plan step 3.5)
    TABLE_PHRASE_ALIASES,
    SCHEMA_SYNONYMS,
)


MAX_QUERY_PHRASE_LENGTH = 4


STOP_WORDS = {
    "a",
    "all",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "do",
    "does",
    "for",
    "from",
    "give",
    "in",
    "is",
    "list",
    "me",
    "of",
    "on",
    "ordered",
    "please",
    "show",
    "the",
    "to",
    "what",
    "which",
    "who",
    "with",
}


def tokenize_text(
    text: str,
) -> set[str]:
    """
    Convert text into normalized tokens.
    """

    normalized = normalize_value_text(text)

    return {
        token
        for token in normalized.split()
        if (len(token) >= 2 and token not in STOP_WORDS)
    }


def tokenize_question(
    question: str,
) -> list[str]:
    """
    Extract meaningful ordered tokens.
    """

    normalized = normalize_value_text(question)

    return [
        token
        for token in normalized.split()
        if (len(token) >= 2 and token not in STOP_WORDS)
    ]


def expand_schema_tokens(
    tokens: set[str],
) -> set[str]:
    """
    Add related schema words to a token set.
    """

    expanded = set(tokens)

    for canonical_term, synonyms in SCHEMA_SYNONYMS.items():
        if tokens & synonyms:
            expanded.add(canonical_term)
            expanded.update(synonyms)

    return expanded


def _controlled_schema_token_close(
    user_token: str,
    canonical_token: str,
) -> bool:
    """Conservative typo match for table/schema vocabulary only.

    This is intentionally NOT a database-value spell checker. It is used only
    when comparing a user token with a known table alias such as ``vendor``.
    Database entity values continue through the normal LSH/edit/embedding
    retrieval pipeline.
    """

    user_token = normalize_value_text(user_token)
    canonical_token = normalize_value_text(canonical_token)

    if user_token == canonical_token:
        return True
    if not user_token or not canonical_token:
        return False
    if min(len(user_token), len(canonical_token)) <= 3:
        return False

    if len(user_token) == len(canonical_token):
        differences = [
            index
            for index, (left, right) in enumerate(
                zip(user_token, canonical_token, strict=True)
            )
            if left != right
        ]
        if len(differences) == 2 and differences[1] == differences[0] + 1:
            first, second = differences
            if (
                user_token[first] == canonical_token[second]
                and user_token[second] == canonical_token[first]
            ):
                return True

    distance = Levenshtein.distance(user_token, canonical_token)
    maximum_length = max(len(user_token), len(canonical_token), 1)
    similarity = 1.0 - (distance / maximum_length)
    max_distance = 1 if maximum_length <= 7 else 2
    return distance <= max_distance and similarity >= 0.75


def _fuzzy_table_alias_spans(
    question: str,
) -> list[tuple[int, int, int, int, str, str]]:
    """Return typo-tolerant matches for the controlled table vocabulary."""

    normalized_question = normalize_value_text(question)
    word_matches = list(re.finditer(r"[a-z0-9]+", normalized_question))
    if not word_matches:
        return []

    results: list[tuple[int, int, int, int, str, str]] = []

    for table_name, aliases in TABLE_PHRASE_ALIASES.items():
        for alias in aliases:
            normalized_alias = normalize_value_text(alias)
            alias_tokens = normalized_alias.split()
            width = len(alias_tokens)
            if not alias_tokens or width > len(word_matches):
                continue

            for start_index in range(len(word_matches) - width + 1):
                window = word_matches[start_index : start_index + width]
                user_tokens = [item.group(0) for item in window]
                if user_tokens == alias_tokens:
                    continue
                if not all(
                    _controlled_schema_token_close(user_token, alias_token)
                    for user_token, alias_token in zip(
                        user_tokens, alias_tokens, strict=True
                    )
                ):
                    continue
                results.append(
                    (
                        width,
                        len(normalized_alias),
                        window[0].start(),
                        window[-1].end(),
                        table_name,
                        normalized_alias,
                    )
                )

    return results


def detect_referenced_tables(
    question: str,
) -> set[str]:
    """
    Detect every table that is explicitly referenced by the question.

    Specific multi-word aliases suppress shorter aliases only when the text
    spans overlap.  This preserves separate mentions in a multi-table query.

    Examples:

    - "Show delayed material deliveries"
      -> {"material_deliveries"}

    - "show the material name and purchase order item ids"
      -> {"materials", "purchase_order_items"}

    The old implementation kept only the globally longest alias in the entire
    question.  That incorrectly dropped ``materials`` whenever the same query
    also contained a longer phrase such as ``purchase order item``.
    """

    normalized_question = normalize_value_text(question)

    if not normalized_question:
        return set()

    # (token_count, character_count, start, end, table_name, alias)
    matches: list[tuple[int, int, int, int, str, str]] = []

    for table_name, aliases in TABLE_PHRASE_ALIASES.items():
        for alias in aliases:
            normalized_alias = normalize_value_text(alias)

            if not normalized_alias:
                continue

            # Word boundaries prevent short aliases such as ``po`` from
            # matching inside unrelated words.  ``normalize_value_text`` leaves only
            # letters/digits/spaces, so an escaped literal pattern is enough.
            pattern = r"(?<![a-z0-9])" + re.escape(normalized_alias) + r"(?![a-z0-9])"

            for match in re.finditer(pattern, normalized_question):
                matches.append(
                    (
                        len(normalized_alias.split()),
                        len(normalized_alias),
                        match.start(),
                        match.end(),
                        table_name,
                        normalized_alias,
                    )
                )

    # Add conservative typo-tolerant matches for the controlled table-alias
    # vocabulary. This lets ``vender`` establish vendors-table context while
    # leaving approximate database VALUE matching to the normal retriever.
    matches.extend(_fuzzy_table_alias_spans(question))

    if not matches:
        return set()

    # Resolve overlapping aliases locally, not globally.  Long/specific table
    # phrases win for the same span (``purchase order item`` over
    # ``purchase order``; ``material deliveries`` over ``material``).
    matches.sort(
        key=lambda item: (
            item[0],
            item[1],
        ),
        reverse=True,
    )

    accepted_spans: list[tuple[int, int]] = []
    detected_tables: set[str] = set()

    for (
        _token_count,
        _character_count,
        start,
        end,
        table_name,
        _alias,
    ) in matches:
        overlaps_existing = any(
            start < accepted_end and end > accepted_start
            for accepted_start, accepted_end in accepted_spans
        )

        if overlaps_existing:
            continue

        accepted_spans.append((start, end))
        detected_tables.add(table_name)

    return detected_tables


def extract_query_phrases(
    question: str,
) -> list[str]:
    """
    Generate single-word and multi-word phrases
    from the user's question.
    """

    tokens = tokenize_question(question)

    phrases: list[str] = []

    maximum_size = min(
        MAX_QUERY_PHRASE_LENGTH,
        len(tokens),
    )

    for phrase_size in range(
        1,
        maximum_size + 1,
    ):
        for start in range(len(tokens) - phrase_size + 1):
            phrase = " ".join(tokens[start : start + phrase_size])

            phrases.append(phrase)

    phrases.sort(
        key=lambda phrase: (
            len(phrase.split()),
            len(phrase),
        ),
        reverse=True,
    )

    return list(dict.fromkeys(phrases))


def is_explicit_database_value_mention(
    question: str,
    database_value: DatabaseValue,
) -> bool:
    """
    Return True when a real database value appears explicitly in the
    user's question.

    This is a deterministic safety check around approximate retrieval.
    A real value typed by the user must not disappear merely because its
    table name was not explicitly mentioned or because a fuzzy retrieval
    stage failed to return it.

    Example:
        question:
            "Tell me about Site preparation and excavation, its contractor
             and purchase orders"

        database value:
            construction_activities.activity_name
            = "Site preparation and excavation"

    The activity value must survive even when the words
    "construction activity" are not present in the question.
    """

    normalized_question = normalize_value_text(question)
    normalized_value = normalize_value_text(str(database_value.value))

    if not normalized_question or not normalized_value:
        return False

    # Very short values are too ambiguous to use as a deterministic
    # cross-table rescue signal.
    if len(normalized_value) < 3:
        return False

    padded_question = f" {normalized_question} "
    padded_value = f" {normalized_value} "

    return padded_value in padded_question
