"""Test setup: dummy settings so no test touches a real service, even when a real .env exists.

Variables are set BEFORE app code is imported; python-dotenv never overrides variables that are
already in the environment (not even empty ones), so the developer's .env cannot leak into tests.
"""
import os

os.environ.update({
    "RAG_API_KEY": "test-key",
    "GROQ_API_KEY": "test-groq",
    "CF_ACCOUNT_ID": "0" * 32,
    "CF_GATEWAY_ID": "test-gateway",
    "CF_AIG_TOKEN": "test-token",
    "JINA_API_KEY": "test-jina",
    "POSTGRES_URI": "",                 # in-memory conversation memory
    "UPSTASH_REDIS_REST_URL": "",       # in-memory rate limiting
    "UPSTASH_REDIS_REST_TOKEN": "",
    "QDRANT_CLUSTER_ENDPOINT": "http://localhost:1",
    "QDRANT_API_KEY": "test-qdrant",
    "LANGSMITH_TRACING": "false",
    "LANGSMITH_API_KEY": "",
    "LOGFIRE_TOKEN": "",
    "RATE_LIMIT_PER_MINUTE": "5",
    "RATE_LIMIT_PER_DAY": "1000",
    "STRICT_STARTUP": "false",
})

import pytest
from fastapi.testclient import TestClient

AUTH = {"Authorization": "Bearer test-key"}


class FakeAgent:
    """Stands in for the LangGraph agent so /query tests never call an LLM."""
    def invoke(self, state, config=None):
        return {"final_answer": "fake answer", "plan": ["Intent: Technical"], "status": "Response generated.", "documents": ["doc1"]}


@pytest.fixture()
def client(monkeypatch):
    import app.main as main
    monkeypatch.setattr(main, "rag_agent", FakeAgent())
    monkeypatch.setattr(main, "guard", lambda q: (False, None))      # guardrails off unless a test turns them on
    main.limiter.reset()                                              # every test starts with fresh rate-limit counters
    return TestClient(main.app)                                       # no `with`: startup (NeMo, health checks) does not run
