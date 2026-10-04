"""Checks that the offline test harness itself behaves (plan steps 0.1-0.4)."""

import pytest

from tests.fakes.fake_llm import FakeLLMClient, request_key
from tests.fakes.hashing_embedder import HashingEmbedder

pytestmark = pytest.mark.unit


def test_database_is_a_private_seeded_copy(test_database):
    from app.database import connection

    assert connection.DATABASE_PATH == test_database
    assert "data" not in test_database.parts[-2:]
    with connection.get_connection() as db:
        assert db.execute("SELECT COUNT(*) FROM projects").fetchone()[0] > 0


def test_every_llm_caller_is_patched(fake_llm):
    import app.alpha_sql.action_executor as action_executor
    import app.api.chat as chat
    import app.llm.client as client

    assert action_executor.generate_chat_completion == fake_llm.generate_chat_completion
    assert chat.generate_chat_completion == fake_llm.generate_chat_completion
    assert client.generate_chat_completion == fake_llm.generate_chat_completion


def test_default_fake_fails_like_an_unreachable_endpoint(fake_llm):
    from app.llm.client import LLMConnectionError, generate_chat_completion  # noqa: F401
    import app.alpha_sql.query_complexity as qc

    with pytest.raises(LLMConnectionError):
        qc.generate_chat_completion(messages=[{"role": "user", "content": "hi"}])


def test_scripted_fake_records_calls(fake_llm):
    import app.api.chat as chat

    fake_llm.script = lambda label, messages: "pong"
    reply = chat.generate_chat_completion(
        messages=[{"role": "user", "content": "ping"}], request_label="T"
    )
    assert reply == "pong"
    assert fake_llm.calls == [("T", [{"role": "user", "content": "ping"}])]


def test_replay_mode_reports_misses(tmp_path):
    from app.llm.client import LLMConnectionError

    messages = [{"role": "user", "content": "q"}]
    recordings = tmp_path / "rec.json"
    recordings.write_text(
        f'{{"{request_key("A5", messages)}": "SELECT 1"}}', encoding="utf-8"
    )

    fake = FakeLLMClient(mode="replay", recordings_path=recordings)
    assert fake.generate_chat_completion(messages, request_label="A5") == "SELECT 1"
    with pytest.raises(LLMConnectionError):
        fake.generate_chat_completion(messages, request_label="A6")
    assert fake.misses == [request_key("A6", messages)]


def test_hashing_embedder_is_deterministic_and_normalised():
    import numpy as np

    embedder = HashingEmbedder()
    a = embedder.encode(
        ["Solar Park Phase 2", "steel rebar"], normalize_embeddings=True
    )
    b = embedder.encode(
        ["Solar Park Phase 2", "steel rebar"], normalize_embeddings=True
    )
    assert np.array_equal(a, b)
    assert np.allclose(np.linalg.norm(a, axis=1), 1.0)
    similar = embedder.encode(["solar park"], normalize_embeddings=True)[0]
    assert float(a[0] @ similar) > float(a[1] @ similar)


def test_retriever_uses_the_hashing_embedder():
    from app.value_retrieval import retriever

    assert isinstance(retriever.get_embedding_model(), HashingEmbedder)
