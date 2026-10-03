from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class DatabaseValue:
    """
    One distinct value obtained directly from SQLite.
    """

    value_id: str
    table_name: str
    column_name: str
    value: Any
    normalized_value: str
    cell_count: int = 1
    storage_type: str = ""

    @property
    def qualified_column(self) -> str:
        return (
            f"{self.table_name}."
            f"{self.column_name}"
        )


@dataclass
class RetrievedCandidate:
    """
    One database value retrieved by LSH and ranked with Reciprocal Rank
    Fusion of:

    - edit-distance similarity
    - embedding similarity
    - schema-context relevance
    """

    database_value: DatabaseValue
    matched_phrase: str

    edit_distance: int
    normalized_edit_distance: float
    edit_similarity: float

    embedding_similarity: float
    schema_context_score: float

    edit_rank: int = 0
    embedding_rank: int = 0
    schema_rank: int = 0

    combined_rank_score: float = 0.0

    @property
    def table_name(self) -> str:
        return self.database_value.table_name

    @property
    def column_name(self) -> str:
        return self.database_value.column_name

    @property
    def value(self) -> Any:
        return self.database_value.value

    @property
    def qualified_column(self) -> str:
        return self.database_value.qualified_column

    def to_prompt_text(self) -> str:
        """
        Format the candidate for an Alpha-SQL prompt.
        """

        if isinstance(self.value, str):
            formatted_value = repr(self.value)
        else:
            formatted_value = str(self.value)

        return (
            f"{self.qualified_column} = "
            f"{formatted_value} "
            f"[edit_rank={self.edit_rank}, "
            f"embedding_rank={self.embedding_rank}, "
            f"schema_rank={self.schema_rank}, "
            f"combined_score="
            f"{self.combined_rank_score:.4f}]"
        )