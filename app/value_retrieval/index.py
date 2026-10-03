from __future__ import annotations

print('[AlphaSQL patch] lsh-quality-v1 index loaded')

import re
from dataclasses import dataclass, field
from typing import Any

from datasketch import MinHash, MinHashLSH

from app.database.connection import get_connection
from app.database.schema_reader import (
    get_table_columns,
    get_table_names,
)
from app.value_retrieval.models import DatabaseValue


MINHASH_PERMUTATIONS = 128
LSH_THRESHOLD = 0.20
CHARACTER_NGRAM_SIZE = 3
TOKEN_STEM_LENGTH = 5
TOKEN_PREFIX_MIN_LENGTH = 3
TOKEN_PREFIX_MAX_LENGTH = 6
TOKEN_PREFIX_WEIGHT = 3

MAX_DISTINCT_VALUES_PER_COLUMN = 500


def normalize_text(text: str) -> str:
    """
    Normalize text before MinHash, edit-distance
    and embedding comparison.
    """

    normalized = str(text).lower().strip()

    normalized = re.sub(
        r"[_\-]+",
        " ",
        normalized,
    )

    normalized = re.sub(
        r"[^\w\s]",
        " ",
        normalized,
    )

    normalized = re.sub(
        r"\s+",
        " ",
        normalized,
    )

    # Keep Unicode letters and punctuation-only values searchable as well.
    return normalized.strip() or str(text).casefold().strip()


def create_character_ngrams(
    text: str,
    ngram_size: int = CHARACTER_NGRAM_SIZE,
) -> set[str]:
    """
    Convert text into character n-grams used
    by MinHash.
    """

    normalized = normalize_text(text)

    if not normalized:
        return set()

    padded = f"  {normalized}  "

    if len(padded) <= ngram_size:
        return {padded}

    return {
        padded[index:index + ngram_size]
        for index in range(
            len(padded) - ngram_size + 1
        )
    }


def create_lsh_features(text: str) -> set[str]:
    """
    Build typo-tolerant MinHash features for a database value or query phrase.

    The original implementation used only padded whole-string character
    trigrams.  That works well for ordinary spelling errors, but shortened
    multi-token names can have too little overlap, for example::

        Reinf Barr      -> Reinforcement Bar
        Solar PV Mod    -> Solar PV Module

    Keep the original trigram signal, then add *multi-token-only* token-prefix
    and short-stem features.  Prefix features are deliberately disabled for
    one-token inputs so a broad word such as ``solar`` does not become strong
    abbreviation evidence for every multi-token value beginning with Solar.
    """

    normalized = normalize_text(text)

    if not normalized:
        return set()

    # Preserve the original whole-string trigram representation.  Names that
    # already worked under the old index therefore retain the same base signal.
    features = {
        f"whole3:{shingle}"
        for shingle in create_character_ngrams(
            normalized,
            CHARACTER_NGRAM_SIZE,
        )
    }

    tokens = normalized.split()

    # A single-token query/value keeps only the conservative old-style lexical
    # evidence plus an exact-token feature.  This protects against the previous
    # ``solar`` -> unrelated Solar* entity failure mode.
    if len(tokens) < 2:
        features.update(
            f"token:{token}"
            for token in tokens
        )
        return features

    for token_index, token in enumerate(tokens):
        if not token:
            continue

        # Short leading stems make common abbreviations stable:
        # reinforcement -> reinf, FlowLine -> flowl, Solutions -> solut.
        stem = token[: min(TOKEN_STEM_LENGTH, len(token))]
        features.add(
            f"stem:{token_index}:{stem}"
        )

        # Add 2-grams from only the leading stem rather than the whole token.
        # This improves recall without flooding the signature with unrelated
        # suffix characters from long database values.
        if len(stem) >= 2:
            for start in range(len(stem) - 1):
                features.add(
                    f"stem2:{token_index}:{stem[start:start + 2]}"
                )

        # Prefix ladders are the main abbreviation signal.  Multiple namespace
        # copies intentionally give this evidence more MinHash weight while the
        # positional token index preserves multi-word structure.
        maximum_prefix_length = min(
            TOKEN_PREFIX_MAX_LENGTH,
            len(token),
        )

        for prefix_length in range(
            TOKEN_PREFIX_MIN_LENGTH,
            maximum_prefix_length + 1,
        ):
            prefix = token[:prefix_length]

            for copy_number in range(TOKEN_PREFIX_WEIGHT):
                features.add(
                    f"prefix{copy_number}:{token_index}:{prefix}"
                )

    return features


def create_minhash(text: str) -> MinHash:
    """Generate a MinHash signature from the improved LSH features."""

    minhash = MinHash(
        num_perm=MINHASH_PERMUTATIONS
    )

    features = create_lsh_features(text)

    if not features:
        normalized = normalize_text(text)
        if normalized:
            features = {f"token:{normalized}"}

    for feature in sorted(features):
        minhash.update(
            feature.encode("utf-8")
        )

    return minhash


def quote_identifier(identifier: str) -> str:
    """
    Quote a trusted SQLite schema identifier.
    """

    escaped = identifier.replace('"', '""')

    return f'"{escaped}"'


def is_searchable_column(
    column: dict[str, Any],
) -> bool:
    """
    Return True for columns likely to hold
    natural-language filtering values.
    """

    column_name = str(
        column["column_name"]
    ).lower()

    data_type = str(
        column.get("data_type") or ""
    ).upper()

    if column_name.endswith("_id"):
        return False

    searchable_types = (
        "TEXT",
        "CHAR",
        "VARCHAR",
        "DATE",
        "DATETIME",
        "TIMESTAMP",
    )

    return (
        not data_type
        or any(
            type_name in data_type
            for type_name in searchable_types
        )
    )


def read_distinct_values(
    table_name: str,
    column_name: str,
    limit: int = MAX_DISTINCT_VALUES_PER_COLUMN,
) -> list[Any]:
    """
    Retrieve distinct non-null values from SQLite.
    """

    quoted_table = quote_identifier(table_name)
    quoted_column = quote_identifier(column_name)

    query = f"""
    SELECT DISTINCT
        {quoted_column} AS retrieved_value
    FROM {quoted_table}
    WHERE {quoted_column} IS NOT NULL
      AND TRIM(CAST({quoted_column} AS TEXT)) != ''
    ORDER BY {quoted_column}
    LIMIT ?;
    """

    connection = get_connection()

    try:
        rows = connection.execute(
            query,
            (limit,),
        ).fetchall()

        return [
            row["retrieved_value"]
            for row in rows
        ]

    finally:
        connection.close()


def load_database_values() -> list[DatabaseValue]:
    """
    Represent every cell in every user table, without type or value limits.

    Equal values in a column share one bucket entry and carry their occurrence
    count. SQLite storage type is part of identity, so NULL, empty text, zero,
    text zero and blobs remain distinguishable. No table data is modified.
    """

    database_values = []
    connection = get_connection()
    try:
        connection.execute('BEGIN')
        for table_name in get_table_names():
            for column in get_table_columns(table_name):
                column_name = column['column_name']
                quoted = quote_identifier(column_name)
                rows = connection.execute(
                    f'SELECT {quoted}, typeof({quoted}), COUNT(*) '
                    f'FROM {quote_identifier(table_name)} '
                    f'GROUP BY typeof({quoted}), {quoted} COLLATE BINARY')
                for value, storage_type, count in rows:
                    text = value.hex() if isinstance(value, bytes) else '' if value is None else str(value)
                    database_values.append(DatabaseValue(
                        value_id=f'value-{len(database_values)+1}',
                        table_name=table_name, column_name=column_name,
                        value=value, normalized_value=normalize_text(text),
                        cell_count=count, storage_type=storage_type))
    finally:
        connection.close()
    return database_values


@dataclass
class ValueLSHIndex:
    """
    In-memory MinHash LSH index of real database values.
    """

    lsh: MinHashLSH
    values_by_id: dict[str, DatabaseValue]
    signatures_by_id: dict[str, MinHash] = field(
        default_factory=dict
    )

    def query(
        self,
        phrase: str,
    ) -> list[DatabaseValue]:
        """
        Retrieve similar database-value candidates
        without scoring or ranking them.
        """

        normalized_phrase = normalize_text(phrase)

        if not normalized_phrase:
            return []

        query_signature = create_minhash(
            normalized_phrase
        )

        candidate_ids = self.lsh.query(
            query_signature
        )

        return [
            self.values_by_id[candidate_id]
            for candidate_id in candidate_ids
            if candidate_id in self.values_by_id
        ]


def build_value_lsh_index() -> ValueLSHIndex:
    """
    Offline preprocessing stage:

    1. Load database values.
    2. Compute MinHash signatures.
    3. Add signatures to the LSH buckets.
    """

    lsh = MinHashLSH(
        threshold=LSH_THRESHOLD,
        num_perm=MINHASH_PERMUTATIONS,
    )

    values_by_id: dict[str, DatabaseValue] = {}
    signatures_by_id: dict[str, MinHash] = {}

    database_values = load_database_values()

    signature_cache = {}
    for database_value in database_values:
        # NULL and blank cells are represented, but are not spelling targets.
        # Their typed marker never replaces the original value in the mapping.
        marker = (database_value.storage_type, database_value.normalized_value)
        signature = signature_cache.get(marker)
        if signature is None:
            if database_value.value is None or not database_value.normalized_value:
                signature = MinHash(num_perm=MINHASH_PERMUTATIONS)
                signature.update(('empty-cell:' + database_value.storage_type + ':' + repr(database_value.value)).encode('utf-8'))
            else:
                signature = create_minhash(database_value.normalized_value)
            signature_cache[marker] = signature

        lsh.insert(
            database_value.value_id,
            signature,
        )

        values_by_id[
            database_value.value_id
        ] = database_value

        signatures_by_id[
            database_value.value_id
        ] = signature

    return ValueLSHIndex(
        lsh=lsh,
        values_by_id=values_by_id,
        signatures_by_id=signatures_by_id,
    )
