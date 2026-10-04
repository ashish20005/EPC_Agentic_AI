"""
Shared pytest setup for the offline regression gate (plan Phase 0).

Guarantees for every test unless it opts out with a marker:

* no network: the LLM is a ``FakeLLMClient`` (default script raises
  ``LLMConnectionError``, the same outcome as an unreachable endpoint);
* no model download: the embedder is the deterministic ``HashingEmbedder``;
* a private SQLite database built from ``schema.sql`` + the seed script,
  never ``data/epc_database.db``;
* one MCTS worker and no action-trace files in ``logs/``.

Environment variables are set here, before any ``app`` module is imported,
because several modules read them at import time.
"""

from __future__ import annotations

import importlib
import os
import pkgutil
import random
import sqlite3
import tempfile
from pathlib import Path

import pytest

_TRACE_DIR = tempfile.mkdtemp(prefix="epc_test_traces_")

# The gate must not depend on a developer's .env or shell: ignore .env and
# drop every app setting, so each module falls back to its coded default.
import dotenv  # noqa: E402

dotenv.load_dotenv = lambda *args, **kwargs: False
for _name in list(os.environ):
    if _name.startswith(
        ("WRENCH_", "MCTS_", "LLM_", "ALPHASQL_", "ALPHA_SQL_", "FINAL_ANSWER_")
    ):
        del os.environ[_name]

os.environ["WRENCH_CHAT_URL"] = "http://127.0.0.1:9/chat"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["MCTS_PARALLEL_WORKERS"] = "1"
os.environ["MCTS_RECOVERY_PARALLEL_WORKERS"] = "1"
os.environ["ALPHASQL_ACTION_TRACE_DIR"] = _TRACE_DIR
os.environ["FINAL_ANSWER_USE_LLM"] = "false"

from tests.fakes.fake_llm import FakeLLMClient, install_fake_llm  # noqa: E402
from tests.fakes.hashing_embedder import HashingEmbedder  # noqa: E402
from tests.golden import snapshot  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
SCHEMA_PATH = REPO_ROOT / "app" / "database" / "schema.sql"

_OPT_IN_MARKERS = {
    "live_llm": "--run-live-llm",
    "needs_embeddings": "--run-embeddings",
}


def pytest_addoption(parser):
    parser.addoption(
        "--update-golden",
        action="store_true",
        default=False,
        help="Rewrite golden snapshots. Only in an approved snapshot-update change.",
    )
    parser.addoption(
        "--run-live-llm",
        action="store_true",
        default=False,
        help="Run tests that call the real LLM endpoint.",
    )
    parser.addoption(
        "--run-embeddings",
        action="store_true",
        default=False,
        help="Run tests that need the real SentenceTransformer model.",
    )


def pytest_configure(config):
    snapshot.set_update_mode(config.getoption("--update-golden"))


def pytest_collection_modifyitems(config, items):
    for item in items:
        for marker, option in _OPT_IN_MARKERS.items():
            if marker in item.keywords and not config.getoption(option):
                item.add_marker(pytest.mark.skip(reason=f"needs {option}"))


def _import_all_app_modules() -> None:
    import app

    for module_info in pkgutil.walk_packages(app.__path__, prefix="app."):
        importlib.import_module(module_info.name)


def build_test_database(path: Path) -> None:
    """Create the stand-in schema and seed data at ``path``."""

    from app.database import connection
    from scripts.seed_database import seed_database

    with sqlite3.connect(path) as db:
        db.execute("PRAGMA foreign_keys = ON")
        db.executescript(SCHEMA_PATH.read_text(encoding="utf-8"))

    original = connection.DATABASE_PATH
    connection.DATABASE_PATH = path
    try:
        seed_database()
    finally:
        connection.DATABASE_PATH = original


@pytest.fixture(scope="session", autouse=True)
def test_database(tmp_path_factory):
    """Point every DB access at a fresh seeded copy for the whole session."""

    from app.database import connection

    path = tmp_path_factory.mktemp("db") / "epc_test.db"
    build_test_database(path)

    original = connection.DATABASE_PATH
    connection.DATABASE_PATH = path
    yield path
    connection.DATABASE_PATH = original


@pytest.fixture(scope="session", autouse=True)
def _offline_embedder(request, test_database):
    """Use the deterministic embedder unless real embeddings were requested."""

    from app.value_retrieval import retriever

    if request.config.getoption("--run-embeddings"):
        yield None
        return

    original = retriever._embedding_model
    retriever._embedding_model = HashingEmbedder()
    retriever._value_index = None
    retriever.retrieve_relevant_values.cache_clear()
    # Build the value index up front: its MinHash construction consumes the
    # global ``random`` state, so a cold build inside a test would change MCTS
    # selection depending on which test ran first. Tests re-seed afterwards.
    lsh = retriever.get_value_index().lsh

    # datasketch's MinHashLSH.query returns ids from a set, so equally scored
    # retrieval candidates swap order with PYTHONHASHSEED and change the
    # retrieved-values prompt text. Sort them (test side only).
    original_query = lsh.query
    lsh.query = lambda signature: sorted(original_query(signature))

    yield retriever._embedding_model
    lsh.query = original_query
    retriever._embedding_model = original


@pytest.fixture(autouse=True)
def _clear_app_caches():
    """
    Start every test with empty module-level caches, so results never depend
    on which tests ran earlier. These caches only memoise; clearing them does
    not change what the code computes.
    """

    from app.alpha_sql import action_executor, reward
    from app.value_retrieval import retriever

    def clear() -> None:
        action_executor.clear_intermediate_action_cache()
        action_executor.get_cached_value_retrieval_context.cache_clear()
        reward.clear_reward_cache()
        retriever.retrieve_relevant_values.cache_clear()

    clear()
    yield
    clear()


def _offline_script(label, messages):
    from app.llm.client import LLMConnectionError

    raise LLMConnectionError("Offline test run: no LLM endpoint.")


@pytest.fixture(autouse=True)
def fake_llm(request):
    """
    Every test gets a scripted fake LLM. Assign ``fake_llm.script`` to give
    replies; by default every call fails like an unreachable endpoint.
    Tests marked ``live_llm`` keep the real client.
    """

    if "live_llm" in request.keywords:
        yield None
        return

    _import_all_app_modules()
    fake = FakeLLMClient(mode="scripted", script=_offline_script)
    uninstall = install_fake_llm(fake)
    yield fake
    uninstall()


@pytest.fixture(autouse=True)
def _fixed_global_random():
    """MCTS tie-breaks use the global ``random`` module; pin it per test."""

    state = random.getstate()
    random.seed(1234)
    yield
    random.setstate(state)
