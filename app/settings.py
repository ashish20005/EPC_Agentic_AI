"""
All environment-variable configuration for the backend (plan step 1.5).

This is the ONLY module that reads ``.env`` or ``os.environ``. Every other
module asks ``settings`` (or one of the reader functions below) instead.

Why plain properties instead of pydantic-settings: the refactor must not
change behaviour, and the existing modules parse values in slightly different
ways (two different boolean rules, positive-int checks with specific error
messages) and at different times (some at import, some on every request).
Each property below re-reads the environment when accessed and uses exactly
the parser its module used before, so both the values and the timing are
unchanged. Modules that read a value at import still do so; modules that
read it per call still do so.

The environment variable NAMES are a frozen contract (plan §2.2); the full
list is ``ENV_VAR_NAMES`` and ``tests/unit/test_settings.py`` checks it.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent

load_dotenv(BASE_DIR / ".env")

logger = logging.getLogger(__name__)

# The real endpoint is organisation-specific and must be supplied via .env
# (see .env.example). The placeholder is deliberately unroutable.
WRENCH_CHAT_URL_PLACEHOLDER = "https://llm-endpoint.invalid/chat"

_TRUE_VALUES = {"1", "true", "yes", "on"}
_FALSE_VALUES = {"0", "false", "no", "off", "disabled"}

ENV_VAR_NAMES = (
    # LLM endpoint
    "WRENCH_CHAT_URL",
    "WRENCH_CHAT_MODEL",
    "WRENCH_CHAT_API_KEY",
    "WRENCH_CHAT_SEND_OPTIONAL_PARAMS",
    "LLM_TIMEOUT_SECONDS",
    # MCTS search
    "MCTS_PARALLEL_WORKERS",
    "MCTS_RECOVERY_PARALLEL_WORKERS",
    "MCTS_SIMPLE_ROLLOUTS",
    "MCTS_COMPLEX_ROLLOUTS",
    "MCTS_EXPANSION_SAMPLES",
    "MCTS_EXPANSION_TEMPERATURE",
    "MCTS_SIMULATION_TEMPERATURE",
    "MCTS_MAX_SIMULATION_STEPS",
    "MCTS_RUNTIME_EXPANSION_SAMPLES",
    "MCTS_COMPLEX_EARLY_STOP_ENABLED",
    "MCTS_COMPLEX_EARLY_STOP_MIN_ROLLOUTS",
    "MCTS_COMPLEX_EARLY_STOP_MIN_MATCHING",
    "MCTS_COMPLEX_EARLY_STOP_MIN_MATCH_RATIO",
    "MCTS_COMPLEX_EARLY_STOP_MIN_SEMANTIC_QUALITY",
    # Backend / answers
    "ALPHA_SQL_BACKEND_TIMEOUT_SECONDS",
    "FINAL_ANSWER_USE_LLM",
    # Action trace files
    "ALPHASQL_ACTION_TRACE",
    "ALPHASQL_ACTION_TRACE_DIR",
    "ALPHASQL_ACTION_TRACE_MAX_CHARS",
    "ALPHASQL_ACTION_TRACE_SESSION_RESET",
)

# These are still read, but the controller's fixed temperature policy
# overrides them (PROCESS_FLOW §15). Setting them logs a warning.
DEPRECATED_ENV_VAR_NAMES = (
    "MCTS_EXPANSION_TEMPERATURE",
    "MCTS_SIMULATION_TEMPERATURE",
)


# ------------------------------------------------------------------
# Reader functions: one per parsing rule used in the codebase.
# ------------------------------------------------------------------
def env_raw(name: str) -> str | None:
    return os.getenv(name)


def env_str(name: str, default: str) -> str:
    """String value with surrounding whitespace removed."""

    return os.getenv(name, default).strip()


def env_bool(name: str, default: bool) -> bool:
    """True only for 1/true/yes/on (case-insensitive)."""

    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in _TRUE_VALUES


def env_flag_unless_false(name: str, default: bool) -> bool:
    """True unless 0/false/no/off/disabled (used by the action trace)."""

    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() not in _FALSE_VALUES


def env_int(name: str, default: str) -> int:
    return int(os.getenv(name, default))


def env_float(name: str, default: str) -> float:
    return float(os.getenv(name, default))


def env_positive_int(name: str, default: int) -> int:
    """Positive integer; raises ValueError with a readable message."""

    raw_value = os.getenv(name)

    if raw_value is None:
        return default

    try:
        parsed_value = int(raw_value)

    except ValueError as error:
        raise ValueError(
            f"{name} must contain an integer."
        ) from error

    if parsed_value <= 0:
        raise ValueError(
            f"{name} must be greater than zero."
        )

    return parsed_value


def env_checked_float(name: str, default: float) -> float:
    """Float; raises ValueError with a readable message."""

    raw_value = os.getenv(name)

    if raw_value is None:
        return default

    if name in DEPRECATED_ENV_VAR_NAMES:
        _warn_deprecated(name)

    try:
        return float(raw_value)

    except ValueError as error:
        raise ValueError(
            f"{name} must contain a number."
        ) from error


_warned: set[str] = set()


def _warn_deprecated(name: str) -> None:
    if name in _warned:
        return
    _warned.add(name)
    logger.warning(
        "%s is deprecated and has no effect: the MCTS controller applies "
        "its own fixed temperature policy.",
        name,
    )


class Settings:
    """
    Named, documented access to every setting. Each property reads the
    environment at access time with the parser its consumer always used.
    """

    # --- LLM endpoint (read once by app.llm.client at import) ----------
    @property
    def wrench_chat_url(self) -> str:
        """Organisation chat endpoint. Unset -> unroutable placeholder."""
        return env_str("WRENCH_CHAT_URL", WRENCH_CHAT_URL_PLACEHOLDER)

    @property
    def wrench_chat_model(self) -> str:
        return env_str("WRENCH_CHAT_MODEL", "gpt-5.2-chat")

    @property
    def wrench_chat_api_key(self) -> str:
        return env_str("WRENCH_CHAT_API_KEY", "")

    @property
    def wrench_chat_send_optional_params(self) -> bool:
        return env_bool("WRENCH_CHAT_SEND_OPTIONAL_PARAMS", False)

    @property
    def llm_timeout_seconds(self) -> float:
        return env_float("LLM_TIMEOUT_SECONDS", "120")

    # --- MCTS search ----------------------------------------------------
    @property
    def mcts_parallel_workers(self) -> int:
        """Raw value; the controller clamps it to 1..3."""
        return env_int("MCTS_PARALLEL_WORKERS", "3")

    @property
    def mcts_recovery_parallel_workers(self) -> int:
        """Raw value; the controller clamps it to 1..3."""
        return env_int("MCTS_RECOVERY_PARALLEL_WORKERS", "3")

    @property
    def mcts_simple_rollouts(self) -> int:
        return env_positive_int("MCTS_SIMPLE_ROLLOUTS", 6)

    @property
    def mcts_complex_rollouts(self) -> int:
        return env_positive_int("MCTS_COMPLEX_ROLLOUTS", 12)

    @property
    def mcts_runtime_expansion_samples(self) -> int:
        return env_int("MCTS_RUNTIME_EXPANSION_SAMPLES", "1")

    @property
    def mcts_complex_early_stop_enabled(self) -> bool:
        return env_bool("MCTS_COMPLEX_EARLY_STOP_ENABLED", True)

    @property
    def mcts_complex_early_stop_min_rollouts(self) -> int:
        return env_int("MCTS_COMPLEX_EARLY_STOP_MIN_ROLLOUTS", "5")

    @property
    def mcts_complex_early_stop_min_matching(self) -> int:
        return env_int("MCTS_COMPLEX_EARLY_STOP_MIN_MATCHING", "3")

    @property
    def mcts_complex_early_stop_min_match_ratio(self) -> float:
        return env_float("MCTS_COMPLEX_EARLY_STOP_MIN_MATCH_RATIO", "0.60")

    @property
    def mcts_complex_early_stop_min_semantic_quality(self) -> float:
        return env_float("MCTS_COMPLEX_EARLY_STOP_MIN_SEMANTIC_QUALITY", "0.95")

    # --- Answers ----------------------------------------------------------
    @property
    def final_answer_use_llm(self) -> bool:
        return env_bool("FINAL_ANSWER_USE_LLM", False)

    # --- Action trace files (read once by action_trace at import) -------
    @property
    def action_trace_enabled(self) -> bool:
        return env_flag_unless_false("ALPHASQL_ACTION_TRACE", True)

    @property
    def action_trace_max_chars(self) -> int:
        """Raw value; action_trace enforces a minimum of 1000."""
        return env_int("ALPHASQL_ACTION_TRACE_MAX_CHARS", "8000")

    @property
    def action_trace_dir(self) -> str | None:
        """None means "use the default logs/alpha_sql folder"."""
        return env_raw("ALPHASQL_ACTION_TRACE_DIR")

    @property
    def action_trace_session_reset(self) -> bool:
        return env_flag_unless_false("ALPHASQL_ACTION_TRACE_SESSION_RESET", False)


settings = Settings()
