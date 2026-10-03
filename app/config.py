"""
Project paths and import-time MCTS policy values.

Environment variables are read in ``app.settings`` (the only module that may
read them); the values here are captured once at import, exactly as before.
"""

from app.settings import BASE_DIR, settings

DATABASE_PATH = BASE_DIR / "data" / "epc_database.db"

SCHEMA_PATH = (
    BASE_DIR
    / "app"
    / "database"
    / "schema.sql"
)

LLM_TIMEOUT_SECONDS = settings.llm_timeout_seconds

# ------------------------------------------------------------------
# Alpha-SQL latency policy (v7)
# ------------------------------------------------------------------
# These settings reduce redundant local-LLM work without introducing
# prewritten SQL or bypassing semantic/value grounding. 12 remains the
# maximum complex-query rollout budget; early stopping is allowed only
# after several high-quality terminal results agree.
MCTS_RUNTIME_EXPANSION_SAMPLES = settings.mcts_runtime_expansion_samples

MCTS_COMPLEX_EARLY_STOP_ENABLED = settings.mcts_complex_early_stop_enabled

MCTS_COMPLEX_EARLY_STOP_MIN_ROLLOUTS = settings.mcts_complex_early_stop_min_rollouts

MCTS_COMPLEX_EARLY_STOP_MIN_MATCHING = settings.mcts_complex_early_stop_min_matching

MCTS_COMPLEX_EARLY_STOP_MIN_MATCH_RATIO = settings.mcts_complex_early_stop_min_match_ratio

MCTS_COMPLEX_EARLY_STOP_MIN_SEMANTIC_QUALITY = (
    settings.mcts_complex_early_stop_min_semantic_quality
)

__all__ = [
    "BASE_DIR",
    "DATABASE_PATH",
    "SCHEMA_PATH",
    "LLM_TIMEOUT_SECONDS",
    "MCTS_RUNTIME_EXPANSION_SAMPLES",
    "MCTS_COMPLEX_EARLY_STOP_ENABLED",
    "MCTS_COMPLEX_EARLY_STOP_MIN_ROLLOUTS",
    "MCTS_COMPLEX_EARLY_STOP_MIN_MATCHING",
    "MCTS_COMPLEX_EARLY_STOP_MIN_MATCH_RATIO",
    "MCTS_COMPLEX_EARLY_STOP_MIN_SEMANTIC_QUALITY",
]
