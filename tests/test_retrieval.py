import pytest
import app.services.retrieval.embedding as emb
import app.services.retrieval.ranking_service as rank


class FakeResponse:
    def __init__(self, payload): self._p = payload
    def raise_for_status(self): pass
    def json(self): return self._p


def test_embedding_model_is_pinned_and_validated(monkeypatch):
    monkeypatch.setattr(emb.settings, "EMBEDDING_MODEL", "nonsense")
    monkeypatch.setattr(emb, "_model_type", None)
    with pytest.raises(ValueError):
        emb._init()


def test_embedding_dims_match_the_models():
    assert emb._DIMS == {"jina": 1024, "gemini": 3072, "local": 768}


def test_documents_and_questions_use_different_jina_tasks(monkeypatch):
    seen = []
    def fake_post(url, headers=None, json=None, timeout=None):
        seen.append(json["task"])
        return FakeResponse({"data": [{"index": i, "embedding": [0.0] * 1024} for i in range(len(json["input"]))]})
    monkeypatch.setattr(emb.requests, "post", fake_post)
    monkeypatch.setattr(emb.settings, "EMBEDDING_MODEL", "jina")
    monkeypatch.setattr(emb, "_model_type", "jina")
    emb.embed_query("q"); emb.embed_texts(["d1", "d2"])
    assert seen == ["retrieval.query", "retrieval.passage"]


def test_rerank_returns_jina_order(monkeypatch):
    monkeypatch.setattr(rank.requests, "post", lambda *a, **k: FakeResponse({"results": [{"index": 1, "document": {"text": "B"}}, {"index": 0, "document": "A"}]}))
    assert rank.rerank_documents("q", ["A", "B"], top_n=2) == ["B", "A"]


def test_rerank_falls_back_to_qdrant_order_when_jina_fails(monkeypatch):
    def fail(*a, **k): raise RuntimeError("jina down")
    monkeypatch.setattr(rank.requests, "post", fail)
    monkeypatch.setattr(rank._rerank.retry, "wait", lambda *a, **k: 0)   # no real sleeping between retries
    monkeypatch.setattr(rank._rerank.retry, "stop", lambda *a, **k: True)
    assert rank.rerank_documents("q", ["A", "B", "C"], top_n=2) == ["A", "B"]


def test_rerank_skips_jina_without_a_key(monkeypatch):
    monkeypatch.setattr(rank.settings, "JINA_API_KEY", "")
    assert rank.rerank_documents("q", ["A", "B", "C"], top_n=2) == ["A", "B"]
