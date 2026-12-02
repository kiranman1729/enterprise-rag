"""Connectivity checks for every external service the API depends on.

Used at startup, by the /ready endpoint, and from the command line:
    source .venv/bin/activate
    python -m app.services.health.connection_checker
"""
from __future__ import annotations

import os
import sys
import time
from typing import Callable

import logfire
import requests

from app.config import settings


class ConnectionResult:
    """Result of one connectivity check."""

    def __init__(self, name: str, healthy: bool, message: str = "", required: bool = True):
        self.name, self.healthy, self.message, self.required = name, healthy, message, required

    def to_dict(self) -> dict:
        return {"status": "ok" if self.healthy else "unavailable", "message": self.message, "required": self.required}


def _check_postgres() -> ConnectionResult:
    if not settings.POSTGRES_URI:
        return ConnectionResult("postgres", True, "not configured: conversation memory is in RAM", required=False)
    try:
        import psycopg
        with psycopg.connect(settings.POSTGRES_URI, connect_timeout=5) as conn:
            conn.execute("SELECT 1")
        return ConnectionResult("postgres", True, "Neon Postgres reachable")
    except Exception as e:
        return ConnectionResult("postgres", False, str(e)[:160])


def _check_redis() -> ConnectionResult:
    if not settings.redis_url:
        return ConnectionResult("redis", True, "not configured: rate limits are per container", required=False)
    try:
        import redis
        redis.Redis.from_url(settings.redis_url, socket_connect_timeout=5, socket_timeout=5).ping()
        return ConnectionResult("redis", True, "Upstash Redis reachable")
    except Exception as e:
        return ConnectionResult("redis", False, str(e)[:160])


def _check_qdrant() -> ConnectionResult:
    try:
        from qdrant_client import QdrantClient
        client = QdrantClient(url=settings.QDRANT_URL, api_key=settings.QDRANT_API_KEY, timeout=5)
        names = [c.name for c in client.get_collections().collections]
        if settings.QDRANT_COLLECTION not in names:
            return ConnectionResult("qdrant", False, f"collection '{settings.QDRANT_COLLECTION}' not found: run ingestion")
        return ConnectionResult("qdrant", True, "Qdrant reachable")
    except Exception as e:
        return ConnectionResult("qdrant", False, str(e)[:160])


def _check_llm_gateway() -> ConnectionResult:
    """One tiny completion. The gateway caches it, so repeated checks cost no model tokens."""
    try:
        from app.gateway import chat_completion
        reply = chat_completion("Reply with the single word: ok", feature="healthcheck", temperature=0)
        return ConnectionResult("llm_gateway", bool(reply.content), f"Cloudflare gateway reachable (cache={reply.cache_status}, model={reply.model})")
    except Exception as e:
        return ConnectionResult("llm_gateway", False, str(e)[:160])


def _jina(url: str, body: dict) -> dict:
    r = requests.post(url, headers={"Authorization": f"Bearer {settings.JINA_API_KEY}", "Content-Type": "application/json"}, json=body, timeout=15)
    r.raise_for_status()
    return r.json()


def _check_jina_embeddings() -> ConnectionResult:
    if settings.EMBEDDING_MODEL != "jina":
        return ConnectionResult("jina_embeddings", True, f"not used: EMBEDDING_MODEL={settings.EMBEDDING_MODEL}", required=False)
    if not settings.JINA_API_KEY:
        return ConnectionResult("jina_embeddings", False, "JINA_API_KEY not set")
    try:
        data = _jina("https://api.jina.ai/v1/embeddings", {"model": "jina-embeddings-v3", "task": "retrieval.query", "normalized": True, "input": ["probe"]})
        return ConnectionResult("jina_embeddings", bool(data.get("data")), "Jina Embeddings API reachable")
    except Exception as e:
        return ConnectionResult("jina_embeddings", False, str(e)[:160])


def _check_jina_reranker() -> ConnectionResult:
    if not settings.JINA_API_KEY:
        return ConnectionResult("jina_reranker", False, "JINA_API_KEY not set", required=False)  # reranking falls back to Qdrant order
    try:
        data = _jina("https://api.jina.ai/v1/rerank", {"model": "jina-reranker-v3", "query": "health check", "documents": ["one", "two"], "top_n": 2})
        return ConnectionResult("jina_reranker", "results" in data, "Jina Reranker API reachable", required=False)
    except Exception as e:
        return ConnectionResult("jina_reranker", False, str(e)[:160], required=False)


def _check_logfire() -> ConnectionResult:
    ok = bool(os.getenv("LOGFIRE_TOKEN"))
    return ConnectionResult("logfire", ok, "configured" if ok else "LOGFIRE_TOKEN not set: spans are not exported", required=False)


def _check_langsmith() -> ConnectionResult:
    if not settings.LANGSMITH_API_KEY:
        return ConnectionResult("langsmith", False, "LANGSMITH_API_KEY not set: tracing disabled", required=False)
    try:
        r = requests.get(f"{settings.LANGSMITH_ENDPOINT}/ok", headers={"x-api-key": settings.LANGSMITH_API_KEY}, timeout=5)
        r.raise_for_status()
        return ConnectionResult("langsmith", True, "reachable", required=False)
    except Exception as e:
        return ConnectionResult("langsmith", False, str(e)[:160], required=False)


_CHECKERS: list[Callable[[], ConnectionResult]] = [
    _check_postgres, _check_redis, _check_qdrant, _check_llm_gateway,
    _check_jina_embeddings, _check_jina_reranker, _check_logfire, _check_langsmith,
]

_CACHE_SECONDS = 60          # a load balancer probing /ready must not hammer Jina, Groq and Qdrant
_cache: tuple[float, dict[str, ConnectionResult]] | None = None


def check_all_connections(use_cache: bool = True) -> dict[str, ConnectionResult]:
    global _cache
    if use_cache and _cache and time.time() - _cache[0] < _CACHE_SECONDS:
        return _cache[1]
    results = {}
    for checker in _CHECKERS:
        r = checker()
        results[r.name] = r
    _cache = (time.time(), results)
    return results


def required_ok(results: dict[str, ConnectionResult]) -> bool:
    return all(r.healthy for r in results.values() if r.required)


def log_connection_summary(results: dict[str, ConnectionResult]) -> bool:
    for name, r in results.items():
        icon = "✅" if r.healthy else ("❌" if r.required else "⚠️")
        logfire.info(f"{icon} {name}: {r.message}")
    ok = required_ok(results)
    (logfire.info if ok else logfire.warning)("🟢 All required connections healthy." if ok else "🟠 A required connection is unavailable.")
    return ok


if __name__ == "__main__":
    res = check_all_connections(use_cache=False)
    print("\nExternal connection report\n" + "=" * 60)
    for name, r in res.items():
        print(f"{'OK  ' if r.healthy else ('FAIL' if r.required else 'warn')} {name:18} {r.message}")
    ok = required_ok(res)
    print("=" * 60 + ("\nAll required connections healthy." if ok else "\nA required connection failed."))
    sys.exit(0 if ok else 1)
