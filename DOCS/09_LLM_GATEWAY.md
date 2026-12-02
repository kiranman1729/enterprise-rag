# 09 — LLM Gateway (Cloudflare AI Gateway)

Stage 5 of the course puts an **LLM gateway** between the app and the model provider.
The course uses Portkey. This project uses **Cloudflare AI Gateway** instead, because
Portkey's self-signup closed after the Palo Alto Networks acquisition (2026): its signup
page now redirects to a sales contact form.

## What goes through the gateway

```
user question
   │
   ▼
guard()  ── Prompt Guard + NeMo ──────────────► Groq (direct, unchanged)
   │
   ▼
planner ──┐
          ├──► Cloudflare AI Gateway ── route "dynamic/rag-fallback"
responder ┘         │                     ├─ groq / openai/gpt-oss-120b   (timeout 30 s, 1 retry)
                    │                     └─ on failure: groq / openai/gpt-oss-20b
                    ├─ cache  (identical request → cf-aig-cache-status: HIT)
                    ├─ retry  (gateway setting: 3 attempts)
                    └─ logs   (dashboard: AI > AI Gateway > enterprise-rag > Logs)
```

## Code

| File | Role |
|---|---|
| `app/gateway/client.py` | Gateway URL + headers; `get_langchain_llm()` (planner) and `chat_completion()` (responder) |
| `app/agents/nodes/planner.py` | `llm = get_langchain_llm(feature="planner")` — a LangChain `ChatOpenAI` pointed at the gateway |
| `app/agents/nodes/responder.py` | `chat_completion(...)` — plain OpenAI SDK, so it can read the gateway's response headers |
| `app/config.py` | `CF_*` settings, `GATEWAY_ROUTE`, `GATEWAY_PRIMARY_MODEL`, `GATEWAY_CACHE_TTL` |

Endpoint: `https://gateway.ai.cloudflare.com/v1/{CF_ACCOUNT_ID}/{CF_GATEWAY_ID}/compat/chat/completions`,
with `model = "dynamic/rag-fallback"`.

Headers sent on every call:

| Header | Purpose |
|---|---|
| `Authorization: Bearer <GROQ_API_KEY>` | Groq key, forwarded by the gateway (not stored at Cloudflare) |
| `cf-aig-authorization: Bearer <CF_AIG_TOKEN>` | Gateway authentication (401 without it) |
| `cf-aig-cache-ttl: 3600` | Serve identical requests from cache for 1 hour |
| `cf-aig-no-wholesale: true` | Never fall back to Cloudflare-billed credits |
| `cf-aig-metadata: {"feature": "planner" / "responder"}` | Tags each call in the gateway logs |

Response headers read by the responder:

| Header | Shown in the UI as |
|---|---|
| `cf-aig-cache-status: HIT` | step `Cache: Hit ⚡`, status "Cache hit — instant response." |
| `cf-aig-model` ≠ `openai/gpt-oss-120b` | step `Fallback model: <model>` |

## Setup (once)

1. Cloudflare dashboard → **AI → AI Gateway → Create Gateway** `enterprise-rag`
   (Collect Logs on, Cache Responses on, Retry Requests on, Standard billing).
2. Gateway → **Create token** (permission: AI Gateway Run only).
3. `.env`: `CF_ACCOUNT_ID`, `CF_GATEWAY_ID`, `CF_AIG_TOKEN` (see `.env.example`).
4. Gateway → **Routing** → dynamic route `rag-fallback` as in the diagram (deploy it).

## Behaviour to know

- **Cache needs a moment:** an identical request sent within ~1 s of the first was a MISS;
  a few seconds later it was a HIT (about 0.02–0.07 s instead of 0.5–4 s).
- **Cache matches identical requests only.** Prompts include the conversation history,
  so the same question hits the cache only with the same history (e.g. a new thread's first question).
- **New route versions take ~40 s** to go live after deploying.
- **Free plan:** logs are capped (shown as "Limit set to 100,000" when creating the gateway;
  oldest logs are deleted automatically).
- Logs store prompts and answers at Cloudflare — don't send private data through the gateway.
