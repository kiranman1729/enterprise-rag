# ============================================================
# CRITICAL: logfire MUST be configured before ALL other imports
# so that spans from all modules are captured from the start.
# ============================================================
import logfire
import os
from dotenv import load_dotenv
from typing import Optional

load_dotenv()
# "if-token-present": send traces only when a token exists (local login credentials or LOGFIRE_TOKEN);
# without either (e.g. inside a container) the app still starts and just logs to the console.
logfire.configure(token=os.getenv("LOGFIRE_TOKEN"), send_to_logfire="if-token-present")

# Now safe to import app modules - logfire is already active
import secrets
import uuid
from fastapi import Depends, FastAPI, HTTPException, Request, Response, status
from fastapi.responses import JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from slowapi import Limiter
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

from app.config import settings
from app.agents.graph import rag_agent
from app.guardrails import initialize_rails, guard
from app.health import router as health_router, ready_router
from app.logging import set_request_id
from app.services.health.connection_checker import check_all_connections, log_connection_summary, required_ok

from pydantic import BaseModel

# --- API key: refuse to start without one, so a deployment can never be open by accident ---
if not settings.RAG_API_KEY:
    raise RuntimeError(
        "RAG_API_KEY is not set. Add a long random value to .env (e.g. from "
        "python -c \"import secrets; print(secrets.token_urlsafe(32))\") and send it as "
        "'Authorization: Bearer <key>' from clients."
    )

_bearer = HTTPBearer(auto_error=False)


def verify_api_key(credentials: Optional[HTTPAuthorizationCredentials] = Depends(_bearer)) -> None:
    """Require 'Authorization: Bearer <RAG_API_KEY>'. Constant-time compare (no timing leaks)."""
    if credentials is None or not secrets.compare_digest(
        credentials.credentials.encode(), settings.RAG_API_KEY.encode()
    ):
        logfire.warning("🔒 Rejected request: missing or invalid API key.")
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing API key",
            headers={"WWW-Authenticate": "Bearer"},
        )


# --- Rate limiting: per client IP. Counters live in Upstash Redis when configured (shared by all
# containers behind a load balancer, and they survive restarts); otherwise in memory. ---
def _make_limiter() -> Limiter:
    if settings.redis_url:
        try:
            import redis
            redis.Redis.from_url(settings.redis_url, socket_connect_timeout=5).ping()   # really reachable?
            logfire.info("🚦 Rate limiting: Upstash Redis (shared counters).")
            return Limiter(key_func=get_remote_address, storage_uri=settings.redis_url)
        except Exception as e:
            logfire.warning(f"⚠️ Redis unavailable ({e}); rate limiting falls back to in-memory counters.")
    else:
        logfire.info("🚦 Rate limiting: in-memory counters (no Upstash credentials set).")
    return Limiter(key_func=get_remote_address)


limiter = _make_limiter()
QUERY_LIMITS = f"{settings.RATE_LIMIT_PER_MINUTE}/minute;{settings.RATE_LIMIT_PER_DAY}/day"


# Initialize FastAPI
app = FastAPI(title="Enterprise Agentic RAG API")
app.state.limiter = limiter


@app.exception_handler(RateLimitExceeded)
def rate_limit_exceeded(request: Request, exc: RateLimitExceeded):
    retry_after = exc.limit.limit.get_expiry()   # seconds in the window that was exceeded
    logfire.warning(f"🚦 Rate limit hit: {exc.detail} | client={get_remote_address(request)}")
    return JSONResponse(
        status_code=429,
        content={"detail": f"Rate limit exceeded ({exc.detail}). Try again later."},
        headers={"Retry-After": str(retry_after)},
    )


@app.middleware("http")
async def request_id_middleware(request: Request, call_next):
    """One id per request (taken from X-Request-ID if the caller sends one), echoed in the response."""
    rid = request.headers.get("x-request-id") or uuid.uuid4().hex[:12]
    set_request_id(rid)
    with logfire.span("request {rid}", rid=rid):
        response = await call_next(request)
    response.headers["X-Request-ID"] = rid
    return response


@app.on_event("startup")
def startup_event():
    initialize_rails()
    logfire.info(f"🔒 API key required on /query and /graph | rate limits: {QUERY_LIMITS} per client")
    results = check_all_connections(use_cache=False)
    log_connection_summary(results)
    if settings.STRICT_STARTUP and not required_ok(results):
        raise RuntimeError("STRICT_STARTUP is on and a required external service is unavailable (see log above).")


app.include_router(health_router)
app.include_router(ready_router(verify_api_key))


class QueryRequest(BaseModel):
    q: str
    thread_id: Optional[str]= "default_user"


@app.get("/")
def home():
    # Left open on purpose: load balancers and uptime checks call it without a key.
    return {"message": "Enterprise LangGraph RAG API is live."}


@app.get("/graph", dependencies=[Depends(verify_api_key)])
def get_graph_image():
    """
    Returns the Mermaid image of the agent's workflow.
    """
    try:
        png_bytes = rag_agent.get_graph().draw_mermaid_png()
        return Response(content=png_bytes, media_type="image/png")
    except Exception as e:
        return {"error": f"Could not generate graph image: {e}"}


@app.post("/query", dependencies=[Depends(verify_api_key)])
@limiter.limit(QUERY_LIMITS)
def query(request: Request, body: QueryRequest):
    """
    Executes the LangGraph RAG flow via a POST request.
    Requires the API key; limited per client by QUERY_LIMITS. Memory per thread_id (MemorySaver).
    """
    q = body.q
    thread_id = body.thread_id
    initial_state = {
        "messages": [{"role": "user", "content": q}],
        "current_query": q,
        "documents": [],
        "plan": ["Start"],
        "status": "Initializing Graph..."
    }
    config = {"configurable": {"thread_id": thread_id}}
    try:
                # Gate 1: NeMo Guardrails — blocks off-topic, jailbreaks, and handles dialog
        rail_fired, rail_response = guard(q)
        if rail_fired:
            logfire.info(f"🛡️ Request blocked by guardrails | thread={thread_id}")
            return {
                "question": q,
                "answer": rail_response,
                "thought_process": ["Intent: Guardrails Fired", "Retrieval: Skipped"],
                "status": "Blocked by guardrails.",
                "sources": []
            }

        # Gate 2: LangGraph RAG pipeline
        final_output = rag_agent.invoke(initial_state, config=config)

        return {
            "question": q,
            "answer": final_output.get("final_answer"),
            "thought_process": final_output.get("plan"),
            "status": final_output.get("status"),
            "sources": final_output.get("documents", [])
        }
    except Exception as e:
        logfire.error(f"❌ Backend Execution Failed: {e}")
        return {
            "question": q,
            "answer": "I apologize, but I encountered an internal error while processing your request. Please try again later.",
            "thought_process": ["Error encountered during execution."],
            "status": "error",
            "sources": []
        }