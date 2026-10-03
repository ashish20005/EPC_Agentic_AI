import os
from pathlib import Path

from dotenv import load_dotenv    #stores the project settings in one place


BASE_DIR = Path(__file__).resolve().parent.parent

load_dotenv(BASE_DIR / ".env")


DATABASE_PATH = BASE_DIR / "data" / "epc_database.db"

# Persistent ChromaDB store holding one embedding vector per database value.
CHROMA_PATH = BASE_DIR / "data" / "chroma"

SCHEMA_PATH = (
    BASE_DIR
    / "app"
    / "database"
    / "schema.sql"
)


MCTS_ROLLOUTS = 12
MCTS_EXPANSION_SAMPLES = 3
MCTS_REWARD_SAMPLES = 5
MCTS_EXPLORATION_CONSTANT = 1.414


LLM_BASE_URL = os.getenv(
    "LLM_BASE_URL",
    "http://127.0.0.1:8001/v1",
)

LLM_MODEL = os.getenv(
    "LLM_MODEL",
    "qwen2.5-coder",
)

LLM_API_KEY = os.getenv(
    "LLM_API_KEY",
    "local",
)

LLM_TIMEOUT_SECONDS = float(
    os.getenv(
        "LLM_TIMEOUT_SECONDS",
        "120",
    )
)

# ------------------------------------------------------------------
# Alpha-SQL latency policy (v7)
# ------------------------------------------------------------------
# These settings reduce redundant local-LLM work without introducing
# prewritten SQL or bypassing semantic/value grounding. 12 remains the
# maximum complex-query rollout budget; early stopping is allowed only
# after several high-quality terminal results agree.

def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


MCTS_RUNTIME_EXPANSION_SAMPLES = int(
    os.getenv("MCTS_RUNTIME_EXPANSION_SAMPLES", "1")
)

MCTS_COMPLEX_EARLY_STOP_ENABLED = _env_bool(
    "MCTS_COMPLEX_EARLY_STOP_ENABLED",
    True,
)

MCTS_COMPLEX_EARLY_STOP_MIN_ROLLOUTS = int(
    os.getenv("MCTS_COMPLEX_EARLY_STOP_MIN_ROLLOUTS", "5")
)

MCTS_COMPLEX_EARLY_STOP_MIN_MATCHING = int(
    os.getenv("MCTS_COMPLEX_EARLY_STOP_MIN_MATCHING", "3")
)

MCTS_COMPLEX_EARLY_STOP_MIN_MATCH_RATIO = float(
    os.getenv("MCTS_COMPLEX_EARLY_STOP_MIN_MATCH_RATIO", "0.60")
)

MCTS_COMPLEX_EARLY_STOP_MIN_SEMANTIC_QUALITY = float(
    os.getenv(
        "MCTS_COMPLEX_EARLY_STOP_MIN_SEMANTIC_QUALITY",
        "0.95",
    )
)