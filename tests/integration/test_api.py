"""
HTTP contract tests through FastAPI's TestClient (plan step 0.6).

The real ``app.main.app`` is used, including its lifespan (value-index and
embedding-model warm-up). The conftest has already replaced the embedding model
with the deterministic ``HashingEmbedder``, so no model is downloaded.

Snapshots (``api__*``) record request and response JSON for:

* ``GET /``, ``GET /health``, ``GET /health/llm`` (offline and scripted LLM);
* ``POST /chat`` (instant reply, LLM general chat, database question,
  follow-up with history, empty message);
* ``POST /alpha-sql/search`` followed by ``POST /alpha-sql/select``
  (approve, reject, unknown search id, unavailable rank, invalid input);
* ``POST /execute-sql`` and ``POST /baseline-query``;
* the OpenAPI schema (``api__openapi_schema``), which freezes the contract.

Dynamic values (search ids) are replaced by placeholders but the keys stay.
The in-memory search store and the module caches are cleared around every test.
"""

from __future__ import annotations

import random
import re
from collections import Counter

import pytest
from fastapi.testclient import TestClient

from tests.golden.snapshot import assert_golden
from tests.integration import llm_scripts

pytestmark = [pytest.mark.integration, pytest.mark.golden]

RANDOM_SEED = 1234
MCTS_SEED_BASE = 20240601

_UUID_PATTERN = re.compile(
    r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}"
)


# --- Fixtures ----------------------------------------------------------------


def clear_server_state() -> None:
    """Forget stored searches and every per-search cache."""

    from app.alpha_sql.action_handlers.grounding import (
        get_cached_value_retrieval_context,
    )
    from app.alpha_sql.action_handlers.support_plan import (
        clear_intermediate_action_cache,
    )
    from app.alpha_sql.scoring.reward_cache import clear_reward_cache
    from app.services.search_store import clear_searches
    from app.value_retrieval import retriever

    clear_searches()
    clear_reward_cache()
    clear_intermediate_action_cache()
    get_cached_value_retrieval_context.cache_clear()
    retriever.retrieve_relevant_values.cache_clear()


class _FixedSeedSource:
    """Stand-in for ``random.SystemRandom`` with a fixed ``randint``."""

    def randint(self, low: int, high: int) -> int:
        return MCTS_SEED_BASE


@pytest.fixture
def client(monkeypatch):
    """A TestClient that runs the app lifespan (startup warm-up)."""

    # The service calls run_mcts_search without random_seed, so the controller
    # draws its per-rollout seed base from random.SystemRandom(). Pin it.
    monkeypatch.setattr(random, "SystemRandom", _FixedSeedSource)

    from app.main import app
    from app.container import get_embedder
    from tests.fakes.hashing_embedder import HashingEmbedder

    clear_server_state()
    random.seed(RANDOM_SEED)
    with TestClient(app) as test_client:
        # The warm-up must have used the offline embedder, not a downloaded model.
        assert isinstance(get_embedder(), HashingEmbedder)
        yield test_client
    clear_server_state()


@pytest.fixture
def scripted_llm(fake_llm):
    fake_llm.script = llm_scripts.scripted_reply
    return fake_llm


# --- Helpers -----------------------------------------------------------------


def scrub(value):
    """Replace uuids (search ids) with a placeholder, keeping the structure."""

    if isinstance(value, dict):
        return {key: scrub(item) for key, item in value.items()}
    if isinstance(value, list):
        return [scrub(item) for item in value]
    if isinstance(value, str):
        return _UUID_PATTERN.sub("<uuid>", value)
    return value


def exchange(client, method: str, path: str, body=None) -> dict:
    """Send one request and return a scrubbed ``{request, status, response}``."""

    if method == "GET":
        response = client.get(path)
    else:
        response = client.post(path, json=body)

    return {
        "request": scrub({"method": method, "path": path, "body": body}),
        "status_code": response.status_code,
        "response": scrub(response.json()),
    }


def llm_labels(fake_llm) -> dict:
    return dict(
        sorted(Counter(label or "<unlabelled>" for label, _ in fake_llm.calls).items())
    )


def run_search(client, question: str) -> tuple[dict, str]:
    """POST /alpha-sql/search; return the scrubbed exchange and the real id."""

    random.seed(RANDOM_SEED)  # MCTS selection uses the global random module.
    response = client.post("/alpha-sql/search", json={"question": question})
    search_id = response.json().get("search_id", "")
    record = {
        "request": {
            "method": "POST",
            "path": "/alpha-sql/search",
            "body": {"question": question},
        },
        "status_code": response.status_code,
        "response": scrub(response.json()),
    }
    return record, search_id


# --- Tests -------------------------------------------------------------------


def test_openapi_schema():
    from app.main import app

    assert_golden("api__openapi_schema", app.openapi())


def test_health_endpoints(client, fake_llm):
    snapshot = {
        "root": exchange(client, "GET", "/"),
        "health": exchange(client, "GET", "/health"),
        # Default fake LLM raises LLMConnectionError, like an unreachable endpoint.
        "health_llm_offline": exchange(client, "GET", "/health/llm"),
    }
    fake_llm.script = llm_scripts.scripted_reply
    snapshot["health_llm_scripted"] = exchange(client, "GET", "/health/llm")
    assert_golden("api__health", snapshot)


def test_chat_endpoint(client, scripted_llm):
    snapshot = {
        "greeting_instant_reply": exchange(
            client, "POST", "/chat", {"message": "hello"}
        ),
        "general_chat_llm": exchange(
            client, "POST", "/chat", {"message": "Can you explain what EPC stands for?"}
        ),
        "database_question": exchange(
            client, "POST", "/chat", {"message": llm_scripts.SIMPLE_LOOKUP_QUESTION}
        ),
        "classification_request": exchange(
            client, "POST", "/chat", {"message": "Classify this document for me."}
        ),
        "follow_up_with_history": exchange(
            client,
            "POST",
            "/chat",
            {
                "message": "What about the completed ones?",
                "history": [
                    {"role": "user", "content": "Which projects are active?"},
                    {"role": "assistant", "content": "Three projects are active."},
                ],
            },
        ),
        "whitespace_message": exchange(client, "POST", "/chat", {"message": "   "}),
        "empty_message": exchange(client, "POST", "/chat", {"message": ""}),
        "llm_calls_per_label": llm_labels(scripted_llm),
    }
    assert_golden("api__chat", snapshot)


def test_chat_endpoint_offline_llm(client, fake_llm):
    """Default fake LLM fails every call: today's general-chat fallback text."""

    snapshot = {
        "general_chat_llm_offline": exchange(
            client, "POST", "/chat", {"message": "Can you explain what EPC stands for?"}
        ),
        "follow_up_with_history_offline": exchange(
            client,
            "POST",
            "/chat",
            {
                "message": "and its budget?",
                "history": [{"role": "user", "content": "Show project Alpha."}],
            },
        ),
    }
    assert_golden("api__chat_offline_llm", snapshot)


def test_search_then_approve(client, scripted_llm):
    search, search_id = run_search(client, llm_scripts.JOIN_QUESTION)
    search_calls = llm_labels(scripted_llm)

    approve = exchange(
        client,
        "POST",
        "/alpha-sql/select",
        {"search_id": search_id, "candidate_rank": 1},
    )
    # A completed search is removed from the store: a second select is a 404.
    approve_again = exchange(
        client,
        "POST",
        "/alpha-sql/select",
        {"search_id": search_id, "candidate_rank": 1},
    )

    snapshot = {
        "search": search,
        "search_llm_calls_per_label": search_calls,
        "approve_rank_1": approve,
        "approve_again_after_completion": approve_again,
    }
    assert_golden("api__search_then_approve", snapshot)


def test_search_then_reject(client, scripted_llm):
    search, search_id = run_search(client, llm_scripts.SIMPLE_LOOKUP_QUESTION)
    search_calls = llm_labels(scripted_llm)

    unavailable_rank = exchange(
        client,
        "POST",
        "/alpha-sql/select",
        {"search_id": search_id, "candidate_rank": 3},
    )
    reject = exchange(
        client,
        "POST",
        "/alpha-sql/select",
        {"search_id": search_id, "candidate_rank": 0},
    )

    snapshot = {
        "search": search,
        "search_llm_calls_per_label": search_calls,
        "select_unavailable_rank_3": unavailable_rank,
        "reject_all": reject,
    }
    assert_golden("api__search_then_reject", snapshot)


def test_search_with_offline_llm(client, fake_llm):
    """Every LLM call fails: what the search endpoint returns today."""

    search, _ = run_search(client, llm_scripts.SIMPLE_LOOKUP_QUESTION)
    assert_golden(
        "api__search_offline_llm",
        {"search": search, "search_llm_calls_per_label": llm_labels(fake_llm)},
    )


def test_alpha_sql_error_cases(client, scripted_llm):
    snapshot = {
        "search_empty_question": exchange(
            client, "POST", "/alpha-sql/search", {"question": ""}
        ),
        "search_whitespace_question": exchange(
            client, "POST", "/alpha-sql/search", {"question": "   "}
        ),
        "search_missing_body_field": exchange(client, "POST", "/alpha-sql/search", {}),
        "select_unknown_search_id": exchange(
            client,
            "POST",
            "/alpha-sql/select",
            {"search_id": "does-not-exist", "candidate_rank": 1},
        ),
        "select_whitespace_search_id": exchange(
            client,
            "POST",
            "/alpha-sql/select",
            {"search_id": "   ", "candidate_rank": 1},
        ),
        "select_rank_out_of_range": exchange(
            client,
            "POST",
            "/alpha-sql/select",
            {"search_id": "does-not-exist", "candidate_rank": 4},
        ),
        "llm_calls_per_label": llm_labels(scripted_llm),
    }
    assert_golden("api__alpha_sql_errors", snapshot)


def test_execute_sql_and_baseline_query(client, scripted_llm):
    snapshot = {
        "execute_select": exchange(
            client,
            "POST",
            "/execute-sql",
            {
                "sql": "SELECT project_name, project_status FROM projects ORDER BY project_id"
            },
        ),
        "execute_non_select": exchange(
            client, "POST", "/execute-sql", {"sql": "DELETE FROM projects"}
        ),
        "execute_unknown_table": exchange(
            client, "POST", "/execute-sql", {"sql": "SELECT * FROM warranty_claims"}
        ),
        "baseline_query_scripted_llm": exchange(
            client,
            "POST",
            "/baseline-query",
            {"question": llm_scripts.SIMPLE_LOOKUP_QUESTION},
        ),
    }
    assert_golden("api__execute_sql_and_baseline", snapshot)
