import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

class Settings:
    # --- GEMINI EMBEDDINGS ---
    GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

    # --- EMBEDDING MODEL (pinned) ---
    # Ingestion and queries MUST use the same model, so there is no automatic fallback.
    #   "jina"   -> jina-embeddings-v3 via API, 1024-dim (same as the course's deployment branch)
    #   "gemini" -> gemini-embedding-2-preview, 3072-dim
    #   "local"  -> sentence-transformers all-mpnet-base-v2, 768-dim
    # If you change this, re-run ingestion with --wipe (vectors from different models do not mix).
    EMBEDDING_MODEL = "jina"
    JINA_API_KEY = (os.getenv("JINA_API_KEY") or "").strip()   # also used for reranking

    # --- VECTOR DB (QDRANT) ---
    QDRANT_URL = os.getenv("QDRANT_CLUSTER_ENDPOINT")
    QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")
    QDRANT_COLLECTION = "enterprise_rag"

    # --- REASONING ENGINE (GROQ) ---
    GROQ_API_KEY = os.getenv("GROQ_API_KEY")
    GROQ_MODEL = "openai/gpt-oss-120b"
    GROQ_GUARD_MODEL = "openai/gpt-oss-20b"  # small, fast model for the guardrails gate (llama-3.1-8b-instant is retired on Groq)
    GROQ_FALLBACK_API_KEY = os.getenv("GROQ_FALLBACK_API_KEY")

    # --- ASSISTANT SCOPE (planner off-topic rule + responder scope rules) ---
    # Must cover everything in the knowledge base (DATA/true_data). The evals showed that a
    # narrower list ("Kubernetes, Intel, networking") refused the Databricks and Redis questions.
    KNOWLEDGE_SCOPE = (
        "Kubernetes (architecture, Deployments, Jobs, CronJobs, job monitoring, pod autoscaling "
        "with HPA/VPA, parallel work queues with Redis), Databricks job management (Jobs, CLI, "
        "REST API, SDK), Intel hardware, and enterprise networking"
    )

    # --- PROMPT-INJECTION CLASSIFIER (GROQ) ---
    # Llama Prompt Guard 2 returns a jailbreak probability (0..1) instead of chat text.
    PROMPT_GUARD_MODEL = "meta-llama/llama-prompt-guard-2-86m"
    PROMPT_GUARD_THRESHOLD = 0.5  # block when score > this

    # --- LLM GATEWAY (CLOUDFLARE AI GATEWAY) ---
    # Replaces the course's Portkey: Portkey self-signup closed after the Palo Alto
    # Networks acquisition (2026). Planner + responder calls go through this gateway;
    # guardrails (Prompt Guard + NeMo) still call Groq directly.
    CF_ACCOUNT_ID = os.getenv("CF_ACCOUNT_ID")
    CF_GATEWAY_ID = os.getenv("CF_GATEWAY_ID", "enterprise-rag")
    CF_AIG_TOKEN = os.getenv("CF_AIG_TOKEN")              # gateway auth token ("AI Gateway: Run")
    # Dynamic route on the gateway: groq/openai/gpt-oss-120b, on failure -> groq/openai/gpt-oss-20b
    GATEWAY_ROUTE = "dynamic/rag-fallback"
    GATEWAY_PRIMARY_MODEL = "openai/gpt-oss-120b"         # any other model in a reply = fallback was used
    GATEWAY_CACHE_TTL = 3600                              # seconds an identical request is served from cache
    # Set GATEWAY_SKIP_CACHE=true when running evals, so every eval call gets a fresh model
    # answer instead of a cached one from an earlier run.
    GATEWAY_SKIP_CACHE = os.getenv("GATEWAY_SKIP_CACHE", "false").strip().lower() == "true"


    # --- CONVERSATION MEMORY (Neon Postgres) ---
    # Empty = in-memory memory (lost on restart). Set it for any deployment.
    POSTGRES_URI = (os.getenv("POSTGRES_URI") or "").strip()

    # --- RATE-LIMIT STORE (Upstash Redis) ---
    # Shared counters for several API containers behind a load balancer. Empty = in-memory counters.
    UPSTASH_REDIS_REST_URL = (os.getenv("UPSTASH_REDIS_REST_URL") or "").strip().rstrip("/")
    UPSTASH_REDIS_REST_TOKEN = (os.getenv("UPSTASH_REDIS_REST_TOKEN") or "").strip()

    @property
    def redis_url(self) -> str:
        """TLS Redis URL derived from the Upstash REST credentials (same host; the token is the password)."""
        if not (self.UPSTASH_REDIS_REST_URL and self.UPSTASH_REDIS_REST_TOKEN):
            return ""
        host = self.UPSTASH_REDIS_REST_URL.replace("https://", "").replace("http://", "")
        return f"rediss://default:{self.UPSTASH_REDIS_REST_TOKEN}@{host}:6379"

    # --- STARTUP BEHAVIOUR ---
    # true = the API refuses to start when a required service (Qdrant, gateway, Jina, and Postgres/Redis
    # if configured) is unreachable. Use it in deployments so a broken container never takes traffic.
    STRICT_STARTUP = os.getenv("STRICT_STARTUP", "false").strip().lower() == "true"

    # --- API SECURITY ---
    # Clients must send "Authorization: Bearer <RAG_API_KEY>" to /query and /graph.
    # There is deliberately no "no key = open API" mode: main.py refuses to start without it,
    # so a deployment that forgets the key fails loudly instead of being open to everyone.
    RAG_API_KEY = (os.getenv("RAG_API_KEY") or "").strip()
    # Per-client (IP) limits on /query. They protect the free Groq budget
    # (8,000 tokens/min and 200,000 tokens/day per model; one question uses ~4-6k tokens).
    RATE_LIMIT_PER_MINUTE = int(os.getenv("RATE_LIMIT_PER_MINUTE", "10"))
    RATE_LIMIT_PER_DAY = int(os.getenv("RATE_LIMIT_PER_DAY", "100"))

    # --- OBSERVABILITY ---
    LANGSMITH_TRACING = os.getenv("LANGSMITH_TRACING", "true")
    LANGSMITH_API_KEY = os.getenv("LANGSMITH_API_KEY")
    LANGSMITH_PROJECT = os.getenv("LANGSMITH_PROJECT", "rag_scale_test")
    LANGSMITH_ENDPOINT = os.getenv("LANGSMITH_ENDPOINT", "https://api.smith.langchain.com")

# Apply LangChain environment variables for automatic tracing
os.environ["LANGCHAIN_TRACING_V2"] = os.getenv("LANGSMITH_TRACING", "true")
os.environ["LANGCHAIN_API_KEY"] = os.getenv("LANGSMITH_API_KEY", "")
os.environ["LANGCHAIN_PROJECT"] = os.getenv("LANGSMITH_PROJECT", "rag_scale_test")
os.environ["LANGCHAIN_ENDPOINT"] = os.getenv("LANGSMITH_ENDPOINT", "https://api.smith.langchain.com")

settings = Settings()
