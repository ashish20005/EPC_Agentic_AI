"""
Environment-variable names are a frozen contract (plan §2.2, step 1.5).

These tests fail if a name is dropped or renamed, if a default or parsing
rule changes, or if a module outside ``app/settings.py`` reads the
environment directly.
"""

import ast
import logging
import re
from pathlib import Path

import pytest

from app import settings as settings_module
from app.settings import ENV_VAR_NAMES, settings

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[2]

EXPECTED_NAMES = {
    "WRENCH_CHAT_URL",
    "WRENCH_CHAT_MODEL",
    "WRENCH_CHAT_API_KEY",
    "WRENCH_CHAT_SEND_OPTIONAL_PARAMS",
    "LLM_TIMEOUT_SECONDS",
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
    "ALPHA_SQL_BACKEND_TIMEOUT_SECONDS",
    "FINAL_ANSWER_USE_LLM",
    "ALPHASQL_ACTION_TRACE",
    "ALPHASQL_ACTION_TRACE_DIR",
    "ALPHASQL_ACTION_TRACE_MAX_CHARS",
    "ALPHASQL_ACTION_TRACE_SESSION_RESET",
}

# (env var, Settings property, default, raw value to set, parsed value)
PROPERTY_CASES = [
    (
        "WRENCH_CHAT_URL",
        "wrench_chat_url",
        "https://llm-endpoint.invalid/chat",
        "  http://x/chat ",
        "http://x/chat",
    ),
    ("WRENCH_CHAT_MODEL", "wrench_chat_model", "gpt-5.2-chat", " m1 ", "m1"),
    ("WRENCH_CHAT_API_KEY", "wrench_chat_api_key", "", " k ", "k"),
    (
        "WRENCH_CHAT_SEND_OPTIONAL_PARAMS",
        "wrench_chat_send_optional_params",
        False,
        "Yes",
        True,
    ),
    ("LLM_TIMEOUT_SECONDS", "llm_timeout_seconds", 120.0, "30.5", 30.5),
    ("MCTS_PARALLEL_WORKERS", "mcts_parallel_workers", 3, "7", 7),
    ("MCTS_RECOVERY_PARALLEL_WORKERS", "mcts_recovery_parallel_workers", 3, "2", 2),
    ("MCTS_SIMPLE_ROLLOUTS", "mcts_simple_rollouts", 6, "4", 4),
    ("MCTS_COMPLEX_ROLLOUTS", "mcts_complex_rollouts", 12, "9", 9),
    ("MCTS_RUNTIME_EXPANSION_SAMPLES", "mcts_runtime_expansion_samples", 1, "2", 2),
    (
        "MCTS_COMPLEX_EARLY_STOP_ENABLED",
        "mcts_complex_early_stop_enabled",
        True,
        "off",
        False,
    ),
    (
        "MCTS_COMPLEX_EARLY_STOP_MIN_ROLLOUTS",
        "mcts_complex_early_stop_min_rollouts",
        5,
        "6",
        6,
    ),
    (
        "MCTS_COMPLEX_EARLY_STOP_MIN_MATCHING",
        "mcts_complex_early_stop_min_matching",
        3,
        "4",
        4,
    ),
    (
        "MCTS_COMPLEX_EARLY_STOP_MIN_MATCH_RATIO",
        "mcts_complex_early_stop_min_match_ratio",
        0.60,
        "0.7",
        0.7,
    ),
    (
        "MCTS_COMPLEX_EARLY_STOP_MIN_SEMANTIC_QUALITY",
        "mcts_complex_early_stop_min_semantic_quality",
        0.95,
        "0.9",
        0.9,
    ),
    ("FINAL_ANSWER_USE_LLM", "final_answer_use_llm", False, "TRUE", True),
    ("ALPHASQL_ACTION_TRACE", "action_trace_enabled", True, "disabled", False),
    ("ALPHASQL_ACTION_TRACE_MAX_CHARS", "action_trace_max_chars", 8000, "500", 500),
    ("ALPHASQL_ACTION_TRACE_DIR", "action_trace_dir", None, "", ""),
    (
        "ALPHASQL_ACTION_TRACE_SESSION_RESET",
        "action_trace_session_reset",
        False,
        "anything",
        True,
    ),
]


def test_env_var_names_are_unchanged():
    assert set(ENV_VAR_NAMES) == EXPECTED_NAMES
    assert len(ENV_VAR_NAMES) == len(EXPECTED_NAMES)


def test_env_example_documents_every_name():
    text = (REPO_ROOT / ".env.example").read_text(encoding="utf-8")
    documented = set(re.findall(r"^#?\s*([A-Z][A-Z0-9_]+)=", text, flags=re.M))
    missing = (
        EXPECTED_NAMES
        - documented
        - {
            # read per request by the service; documented in app/settings.py
            "MCTS_EXPANSION_SAMPLES",
            "MCTS_MAX_SIMULATION_STEPS",
            "MCTS_EXPANSION_TEMPERATURE",
            "MCTS_SIMULATION_TEMPERATURE",
            "MCTS_COMPLEX_EARLY_STOP_MIN_ROLLOUTS",
            "MCTS_COMPLEX_EARLY_STOP_MIN_MATCHING",
            "MCTS_COMPLEX_EARLY_STOP_MIN_MATCH_RATIO",
            "MCTS_COMPLEX_EARLY_STOP_MIN_SEMANTIC_QUALITY",
        }
    )
    assert not missing


@pytest.mark.parametrize("name, prop, default, raw, parsed", PROPERTY_CASES)
def test_each_setting_is_honoured(monkeypatch, name, prop, default, raw, parsed):
    monkeypatch.delenv(name, raising=False)
    assert getattr(settings, prop) == default

    monkeypatch.setenv(name, raw)
    assert getattr(settings, prop) == parsed


def test_service_readers_keep_their_rules(monkeypatch):
    from app.services.alpha_sql_service import (
        get_float_environment_value,
        get_integer_environment_value,
    )

    for name in ("MCTS_EXPANSION_SAMPLES", "MCTS_MAX_SIMULATION_STEPS"):
        monkeypatch.delenv(name, raising=False)
        assert get_integer_environment_value(name, 7) == 7
        monkeypatch.setenv(name, "0")
        with pytest.raises(ValueError, match="must be greater than zero"):
            get_integer_environment_value(name, 7)
        monkeypatch.setenv(name, "x")
        with pytest.raises(ValueError, match="must contain an integer"):
            get_integer_environment_value(name, 7)

    monkeypatch.setenv("ALPHA_SQL_BACKEND_TIMEOUT_SECONDS", "x")
    with pytest.raises(ValueError, match="must contain a number"):
        get_float_environment_value("ALPHA_SQL_BACKEND_TIMEOUT_SECONDS", 290.0)


def test_deprecated_temperatures_warn_once(monkeypatch, caplog):
    from app.services.alpha_sql_service import get_float_environment_value

    monkeypatch.setattr(settings_module, "_warned", set())
    monkeypatch.setenv("MCTS_EXPANSION_TEMPERATURE", "0.4")
    with caplog.at_level(logging.WARNING, logger="app.settings"):
        assert get_float_environment_value("MCTS_EXPANSION_TEMPERATURE", 0.25) == 0.4
        assert get_float_environment_value("MCTS_EXPANSION_TEMPERATURE", 0.25) == 0.4
    assert (
        sum(
            "MCTS_EXPANSION_TEMPERATURE is deprecated" in r.message
            for r in caplog.records
        )
        == 1
    )


def test_no_environment_reads_outside_settings():
    offenders = []
    for path in sorted((REPO_ROOT / "app").rglob("*.py")):
        if path.name == "settings.py" and path.parent.name == "app":
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr in {"getenv", "environ"}:
                offenders.append(f"{path.relative_to(REPO_ROOT)}:{node.lineno}")
            if isinstance(node, ast.Name) and node.id == "load_dotenv":
                offenders.append(f"{path.relative_to(REPO_ROOT)}:{node.lineno}")
    assert offenders == []
