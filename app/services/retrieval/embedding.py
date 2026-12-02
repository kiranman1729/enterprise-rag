import time

import logfire
import requests
from tenacity import before_sleep_log, retry, stop_after_attempt, wait_exponential

from app.config import settings

BATCH_SIZE = 50
_DIMS = {"jina": 1024, "gemini": 3072, "local": 768}

_JINA_EMBEDDING_URL = "https://api.jina.ai/v1/embeddings"
_JINA_MODEL = "jina-embeddings-v3"

_active_model = None
_model_type: str | None = None  # "jina", "gemini" or "local", always equal to settings.EMBEDDING_MODEL


# ── Model initialisation ───────────────────────────────────────────────────────
# The model is PINNED by settings.EMBEDDING_MODEL. There is deliberately no automatic fallback:
# if ingestion used one model and queries used another, the vectors would not match
# (even at the same size, two models do not share a vector space).

def _load_jina():
    """Jina is a stateless API: verify the key with one call, nothing to keep in memory."""
    if not settings.JINA_API_KEY:
        raise RuntimeError("EMBEDDING_MODEL is 'jina' but JINA_API_KEY is not set in .env.")
    try:
        _embed_jina(["probe"], "retrieval.query")
    except Exception as e:
        raise RuntimeError(
            f"Jina embeddings unavailable: {e}. EMBEDDING_MODEL is pinned to 'jina', so there is "
            "no fallback. Fix the key/quota, or switch EMBEDDING_MODEL and re-run ingestion with --wipe."
        ) from e
    logfire.info("Jina Embeddings API ready (jina-embeddings-v3, 1024-dim).")
    return None


def _load_gemini():
    from langchain_google_genai import GoogleGenerativeAIEmbeddings   # only needed for EMBEDDING_MODEL='gemini'
    model = GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-2-preview",
        google_api_key=settings.GEMINI_API_KEY,
    )
    try:
        model.embed_query("probe")
    except Exception as e:
        raise RuntimeError(
            f"Gemini embeddings unavailable: {e}. EMBEDDING_MODEL is pinned to 'gemini', so there is "
            "no fallback. Fix the key/quota, or switch EMBEDDING_MODEL and re-run ingestion with --wipe."
        ) from e
    logfire.info("Gemini embeddings ready (gemini-embedding-2-preview, 3072-dim).")
    return model


def _load_local():
    from sentence_transformers import SentenceTransformer
    logfire.info("Loading local sentence-transformers model (all-mpnet-base-v2, 768-dim).")
    return SentenceTransformer("all-mpnet-base-v2")


def _init():
    """Load the pinned embedding model once per process. Called lazily on first use."""
    global _active_model, _model_type
    if _model_type is not None:
        return

    choice = settings.EMBEDDING_MODEL
    if choice not in _DIMS:
        raise ValueError(f"EMBEDDING_MODEL must be 'jina', 'gemini' or 'local', got {choice!r}.")

    loaders = {"jina": _load_jina, "gemini": _load_gemini, "local": _load_local}
    _active_model = loaders[choice]()
    _model_type = choice


# ── Public helpers ─────────────────────────────────────────────────────────────

def get_embedding_dim() -> int:
    """Return the vector dimension of the pinned model (no API call needed)."""
    return _DIMS[settings.EMBEDDING_MODEL]


# ── Jina API ───────────────────────────────────────────────────────────────────

@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=1, max=5),
    reraise=True,
    before_sleep=before_sleep_log(logfire, "warning"),
)
def _embed_jina(texts: list[str], task: str) -> list[list[float]]:
    """One Jina request. task: 'retrieval.passage' for documents, 'retrieval.query' for questions."""
    response = requests.post(
        _JINA_EMBEDDING_URL,
        headers={"Authorization": f"Bearer {settings.JINA_API_KEY}", "Content-Type": "application/json"},
        json={"model": _JINA_MODEL, "task": task, "normalized": True, "input": texts},
        timeout=60,
    )
    response.raise_for_status()
    results = sorted(response.json().get("data", []), key=lambda x: x.get("index", 0))
    if len(results) != len(texts):
        raise RuntimeError(f"Jina returned {len(results)} embeddings for {len(texts)} texts.")
    return [item["embedding"] for item in results]


# ── Batch embedding ────────────────────────────────────────────────────────────

def _embed_batch(batch: list[str]) -> list[list[float]]:
    if _model_type == "jina":
        return _embed_jina(batch, "retrieval.passage")
    if _model_type == "gemini":
        # Exponential backoff: 1 s → 2 s → 4 s → 8 s (4 attempts total)
        for attempt in range(4):
            try:
                return _active_model.embed_documents(batch)
            except Exception as e:
                err = str(e).lower()
                is_rate_limit = any(x in err for x in ("429", "rate", "quota", "resource_exhausted"))
                if is_rate_limit and attempt < 3:
                    wait = 2 ** attempt
                    logfire.warning(f"Gemini rate limit hit — retrying in {wait}s (attempt {attempt + 1}/4).")
                    time.sleep(wait)
                else:
                    logfire.error(f"Gemini embedding failed: {e}")
                    raise
        raise RuntimeError("Gemini rate limit persisted after 4 attempts.")
    return _active_model.encode(batch, show_progress_bar=False).tolist()


# ── Public API (same signatures as before) ─────────────────────────────────────

def embed_query(query: str) -> list[float]:
    _init()
    if _model_type == "jina":
        return _embed_jina([query], "retrieval.query")[0]
    if _model_type == "gemini":
        return _active_model.embed_query(query)
    return _active_model.encode([query])[0].tolist()


def embed_texts(texts: list[str]) -> list[list[float]]:
    _init()
    all_embeddings: list[list[float]] = []
    for i in range(0, len(texts), BATCH_SIZE):
        batch = texts[i : i + BATCH_SIZE]
        with logfire.span("Embed batch", model=_model_type, start=i, size=len(batch)):
            all_embeddings.extend(_embed_batch(batch))
    return all_embeddings
