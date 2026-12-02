"""
LLM Gateway — Cloudflare AI Gateway (stands in for the course's Portkey).

Planner and responder LLM calls go through the gateway's OpenAI-compatible endpoint
and its dynamic route `dynamic/rag-fallback`:

    Start -> groq / openai/gpt-oss-120b   (timeout 30 s, 1 retry)
               | fails after retries / times out
               v
             groq / openai/gpt-oss-20b

The gateway also:
  - caches identical requests (response header cf-aig-cache-status: HIT / MISS),
  - retries failed requests (gateway setting, 3 attempts),
  - logs every call (dashboard: AI > AI Gateway > enterprise-rag > Logs).

Guardrails (Prompt Guard + NeMo) still call Groq directly, as in the course.
"""
import json
from typing import NamedTuple

import logfire
from langchain_openai import ChatOpenAI
from openai import OpenAI

from app.config import settings


def _check_settings() -> None:
    missing = [name for name in ("CF_ACCOUNT_ID", "CF_GATEWAY_ID", "CF_AIG_TOKEN", "GROQ_API_KEY")
               if not getattr(settings, name)]
    if missing:
        raise RuntimeError(
            f"LLM gateway is not configured: set {', '.join(missing)} in .env "
            "(Cloudflare dashboard > AI > AI Gateway > your gateway > Overview)."
        )


_check_settings()

# OpenAI-compatible endpoint of the gateway. The route name goes in the "model" field.
GATEWAY_URL = (
    f"https://gateway.ai.cloudflare.com/v1/{settings.CF_ACCOUNT_ID}/{settings.CF_GATEWAY_ID}/compat"
)


def _gateway_headers(feature: str) -> dict:
    """Headers Cloudflare reads on every call (the Groq key itself goes in Authorization)."""
    headers = {
        # Gateway authentication (the gateway rejects requests without it: 401).
        "cf-aig-authorization": f"Bearer {settings.CF_AIG_TOKEN}",
        # Serve identical requests from cache for this many seconds.
        "cf-aig-cache-ttl": str(settings.GATEWAY_CACHE_TTL),
        # Only ever use our own Groq key: never fall back to Cloudflare-billed credits.
        "cf-aig-no-wholesale": "true",
        # Tag the call in the gateway logs (like the course's Portkey metadata).
        "cf-aig-metadata": json.dumps({"feature": feature}),
    }
    if settings.GATEWAY_SKIP_CACHE:
        # Eval runs: always ask the model, never answer from cache.
        headers["cf-aig-skip-cache"] = "true"
    return headers


def get_langchain_llm(feature: str = "rag", temperature: float = 0) -> ChatOpenAI:
    """
    LangChain chat model that talks to the gateway instead of Groq directly.
    Same .invoke() interface as the ChatGroq it replaces.
    """
    return ChatOpenAI(
        base_url=GATEWAY_URL,
        api_key=settings.GROQ_API_KEY,      # forwarded by the gateway to Groq
        model=settings.GATEWAY_ROUTE,       # "dynamic/rag-fallback"
        temperature=temperature,
        default_headers=_gateway_headers(feature),
    )


# Plain OpenAI SDK client: used where we need the gateway's response headers.
_client = OpenAI(base_url=GATEWAY_URL, api_key=settings.GROQ_API_KEY)


class GatewayReply(NamedTuple):
    content: str
    cache_status: str   # "HIT" or "MISS"
    model: str          # model that actually answered (shows when the fallback was used)


def chat_completion(prompt: str, feature: str, temperature: float = 0.1) -> GatewayReply:
    """
    One chat completion through the gateway, returning the answer plus what the gateway
    did with it: served from cache or not, and which model answered.
    """
    raw = _client.chat.completions.with_raw_response.create(
        model=settings.GATEWAY_ROUTE,
        messages=[{"role": "user", "content": prompt}],
        temperature=temperature,
        extra_headers=_gateway_headers(feature),
    )
    completion = raw.parse()
    reply = GatewayReply(
        content=completion.choices[0].message.content or "",
        cache_status=(raw.headers.get("cf-aig-cache-status") or "MISS").upper(),
        model=raw.headers.get("cf-aig-model") or completion.model or "",
    )
    logfire.info(
        f"🌐 Gateway reply | feature={feature} cache={reply.cache_status} model={reply.model}"
    )
    return reply
