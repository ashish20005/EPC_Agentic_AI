"""Checks that the offline test harness itself behaves (plan steps 0.1-0.4)."""

import pytest

from tests.fakes.fake_llm import FakeLLMClient, request_key
from tests.fakes.hashing_embedder import HashingEmbedder

pytestmark = pytest.mark.unit


def test_database_is_a_private_seeded_copy(test_database):
    from app.database import connection

    from app.container import get_database

    assert get_database().path == test_database
    assert "data" not in test_database.parts[-2:]
    with connection.get_connection() as db:
        assert db.execute("SELECT COUNT(*) FROM projects").fetchone()[0] > 0


def test_the_container_serves_the_fake_llm(fake_llm):
    from app.container import get_llm

    assert get_llm() is fake_llm


def test_no_module_calls_the_http_client_directly():
    """Every LLM call must go through the port (plan step 2.1)."""

    import re
    from pathlib import Path

    app_dir = Path(__file__).resolve().parents[2] / "app"
    offenders = [
        str(path.relative_to(app_dir))
        for path in app_dir.rglob("*.py")
        if path.name not in {"client.py", "transport.py", "wrench_chat.py"}
        and re.search(r"\bgenerate_chat_completion\b", path.read_text(encoding="utf-8"))
    ]
    assert offenders == []


def test_default_fake_fails_like_an_unreachable_endpoint(fake_llm):
    from app.container import get_llm
    from app.llm.errors import LLMConnectionError

    with pytest.raises(LLMConnectionError):
        get_llm().complete(messages=[{"role": "user", "content": "hi"}])


def test_scripted_fake_records_calls(fake_llm):
    from app.container import get_llm

    fake_llm.script = lambda label, messages: "pong"
    reply = get_llm().complete(
        messages=[{"role": "user", "content": "ping"}], request_label="T"
    )
    assert reply == "pong"
    assert fake_llm.calls == [("T", [{"role": "user", "content": "ping"}])]


def test_replay_mode_reports_misses(tmp_path):
    from app.llm.errors import LLMConnectionError

    messages = [{"role": "user", "content": "q"}]
    recordings = tmp_path / "rec.json"
    recordings.write_text(
        f'{{"{request_key("A5", messages)}": "SELECT 1"}}', encoding="utf-8"
    )

    fake = FakeLLMClient(mode="replay", recordings_path=recordings)
    assert fake.complete(messages, request_label="A5") == "SELECT 1"
    with pytest.raises(LLMConnectionError):
        fake.complete(messages, request_label="A6")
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
    from app.container import get_embedder

    assert isinstance(get_embedder(), HashingEmbedder)
