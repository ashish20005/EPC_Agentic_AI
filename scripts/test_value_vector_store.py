import numpy as np
import pytest

import app.value_retrieval.vector_store as store
from app.value_retrieval.models import DatabaseValue


def _value(value_id, value, column="vendor_name"):
    return DatabaseValue(value_id, "vendors", column, value, value.lower())


class _CountingEncoder:
    """Deterministic fake model that records which texts it embedded."""

    def __init__(self):
        self.calls: list[list[str]] = []

    def __call__(self, texts):
        self.calls.append(list(texts))
        rows = [[len(text), sum(map(ord, text)) % 97, 1.0] for text in texts]
        array = np.asarray(rows, dtype=np.float32)
        return array / np.linalg.norm(array, axis=1, keepdims=True)


@pytest.fixture
def fresh_store(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "CHROMA_PATH", tmp_path / "chroma")
    monkeypatch.setattr(store, "_client", None)
    monkeypatch.setattr(store, "_collection", None)
    yield


def test_values_are_embedded_once_and_read_back(fresh_store):
    encoder = _CountingEncoder()
    values = [_value("1", "SafeGear Industrial"), _value("2", "SolarEdge Components")]

    assert store.sync_value_vectors(values, model_name="m", encode=encoder) == (2, 2, 0)
    assert store.sync_value_vectors(values, model_name="m", encode=encoder) == (2, 0, 0)
    assert len(encoder.calls) == 1

    # Lookups are pure reads, in the requested order.
    vectors = store.get_value_vectors(values[::-1], model_name="m", encode=encoder)
    assert len(encoder.calls) == 1
    np.testing.assert_allclose(vectors, encoder(["SolarEdge Components", "SafeGear Industrial"]), rtol=1e-6)


def test_sync_removes_stale_values(fresh_store):
    encoder = _CountingEncoder()
    old = [_value("1", "Old Vendor"), _value("2", "Kept Vendor")]
    store.sync_value_vectors(old, model_name="m", encode=encoder)

    assert store.sync_value_vectors(old[1:], model_name="m", encode=encoder) == (1, 0, 1)


def test_missing_vector_is_embedded_on_lookup(fresh_store):
    encoder = _CountingEncoder()
    store.sync_value_vectors([_value("1", "Known")], model_name="m", encode=encoder)

    store.get_value_vectors([_value("9", "Added Later")], model_name="m", encode=encoder)
    assert encoder.calls[-1] == ["Added Later"]
    store.get_value_vectors([_value("9", "Added Later")], model_name="m", encode=encoder)
    assert encoder.calls[-1] == ["Added Later"] and len(encoder.calls) == 2


def test_changing_the_model_rebuilds_the_store(fresh_store, monkeypatch):
    encoder = _CountingEncoder()
    values = [_value("1", "SafeGear Industrial")]
    store.sync_value_vectors(values, model_name="model-a", encode=encoder)

    monkeypatch.setattr(store, "_collection", None)
    assert store.sync_value_vectors(values, model_name="model-b", encode=encoder) == (1, 1, 0)
