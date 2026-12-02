import time

import logfire
import requests
from tenacity import before_sleep_log, retry, stop_after_attempt, wait_exponential

from app.config import settings

_JINA_RERANK_URL = "https://api.jina.ai/v1/rerank"
_JINA_RERANK_MODEL = "jina-reranker-v3"


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=1, max=5),
    reraise=True,
    before_sleep=before_sleep_log(logfire, "warning"),
)
def _rerank(query: str, documents: list[str], top_n: int) -> list[str]:
    """Jina Reranker API call (a cross-encoder hosted by Jina), retried on transient failures."""
    response = requests.post(
        _JINA_RERANK_URL,
        headers={"Authorization": f"Bearer {settings.JINA_API_KEY}", "Content-Type": "application/json"},
        json={
            "model": _JINA_RERANK_MODEL,
            "query": query,
            "documents": documents,
            "top_n": top_n,
            "return_documents": True,
        },
        timeout=60,
    )
    response.raise_for_status()

    reranked: list[str] = []
    for res in response.json().get("results", [])[:top_n]:   # already sorted by relevance, best first
        doc = res.get("document")
        if isinstance(doc, dict):                             # return_documents may wrap the text
            doc = doc.get("text")
        if doc is None and isinstance(res.get("index"), int) and 0 <= res["index"] < len(documents):
            doc = documents[res["index"]]
        if doc is not None:
            reranked.append(doc)
    return reranked


def rerank_documents(query: str, documents: list[str], top_n: int = 5) -> list[str]:
    """
    Re-scores the retrieved chunks against the query (Jina Reranker v3 via API).
    If reranking is unavailable or fails, falls back to Qdrant's own order so the user still gets an answer.
    """
    if not documents:
        return []

    if not settings.JINA_API_KEY:
        logfire.warning("⚠️ JINA_API_KEY not set — skipping reranking (using Qdrant order).")
        return documents[:top_n]

    start_time = time.time()
    logfire.info(f"📡 [Reranker] Sending {len(documents)} docs to Jina Reranker API...")
    try:
        reranked = _rerank(query, documents, top_n)
        if not reranked:
            raise RuntimeError("Jina returned no results")
        logfire.info(f"✅ [Reranker] Done in {time.time() - start_time:.2f}s.")
        return reranked
    except Exception as e:
        logfire.error(f"❌ [Reranker] Reranking failed after retries: {e}")
        return documents[:top_n]
