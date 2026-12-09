# Enterprise Agentic RAG

A question-answering API and chat UI over a small enterprise knowledge base (Kubernetes, Databricks jobs,
Redis work queues). A LangGraph agent decides whether a question needs a document search, retrieves and
reranks the relevant chunks, and answers with its sources. Every question first passes an API key check, a
rate limit and two guardrail layers. LLM calls go through an AI gateway with fallback and caching, the
quality is measured with RAGAS, and the app was deployed on AWS ECS Fargate with GitHub Actions CD.

## How a question is answered

```mermaid
graph TD
    User((User)) --> UI[Streamlit UI]
    UI -->|"POST /query + API key"| API[FastAPI]
    API --> RL{Rate limit<br/>per client IP}
    RL --> PG{Prompt Guard 2<br/>injection score}
    PG -->|score above 0.5| Fixed[Fixed reply<br/>or refusal]
    PG --> NeMo{NeMo Guardrails<br/>Colang flows}
    NeMo -->|off-topic, jailbreak,<br/>greeting, farewell, capabilities| Fixed
    NeMo -->|everything else| Planner{LangGraph planner}
    Planner -->|technical| Retriever[Qdrant search<br/>15 candidates]
    Retriever --> Rerank[Jina reranker v3<br/>top 5]
    Rerank --> Responder[Responder]
    Planner -->|conversational| Responder
    Planner -->|off-topic| Responder
    Planner -.->|LLM call| GW[Cloudflare AI Gateway<br/>gpt-oss-120b, fallback gpt-oss-20b, cache]
    Responder -.->|LLM call| GW
    Mem[(Postgres memory<br/>per thread_id)] -.->|conversation history| Planner
    Mem -.-> Responder
```

1. **API key and rate limit.** `/query` requires `Authorization: Bearer <RAG_API_KEY>` (constant-time check; the
   API refuses to start without a key) and is limited per client IP (default 10 per minute and 100 per day).
   Counters live in Upstash Redis, so several containers share them; without Redis each container keeps its own
   counters in memory.
2. **Guardrails, layer 1:** Llama Prompt Guard 2 (86M, on Groq) scores the message for prompt injection;
   above 0.5 it is refused.
3. **Guardrails, layer 2:** NeMo Guardrails compares the message with the example phrases of its Colang flows
   (embedding similarity with a local FastEmbed model, threshold 0.6). Off-topic and jailbreak messages are
   refused; greetings, farewells and "what can you do" questions get fixed replies; everything else goes on to the agent.
4. **Planner** (LangGraph node): reads the conversation and the new message and decides: search the
   documents (it writes the search query), answer from the conversation, or decline as off-topic.
5. **Retriever:** Jina embeddings v3 (1,024 dimensions) → Qdrant returns 15 candidates → Jina reranker v3
   keeps the best 5. If the reranker is unavailable, the top 5 in Qdrant's order are used.
6. **Responder:** answers technical questions from up to 12,000 characters of the reranked chunks, within the
   knowledge-base scope; conversational messages are answered from the conversation history; off-topic
   requests get a fixed refusal without retrieval.
7. **LLM gateway:** planner and responder calls go through Cloudflare AI Gateway: `gpt-oss-120b` on Groq,
   automatic fallback to `gpt-oss-20b`, retries, a one-hour response cache and per-call logs.
8. **Memory:** LangGraph stores each conversation by `thread_id` in Postgres (Neon), so follow-up questions
   work across restarts and containers; without `POSTGRES_URI` it falls back to in-memory storage.

The response contains the answer, the retrieved sources and the agent's steps (`thought_process`). The
Streamlit UI shows the steps and the sources, then types out the answer.

## Tech stack

| Layer | Used |
|---|---|
| API | FastAPI, slowapi (rate limits), Bearer API key, request ids (`X-Request-ID`) |
| Agent | LangGraph: planner → retriever → responder, Postgres checkpointer |
| LLMs | `gpt-oss-120b` (planner and answers), `gpt-oss-20b` (fallback), Llama Prompt Guard 2 (injection check), all on Groq |
| LLM gateway | Cloudflare AI Gateway (dynamic fallback route, cache, retries, logs) |
| Retrieval | Qdrant Cloud, Jina embeddings v3, Jina reranker v3 |
| Guardrails | Llama Prompt Guard 2 + NeMo Guardrails (Colang flows, FastEmbed `all-MiniLM-L6-v2`) |
| Memory / rate-limit store | Neon Postgres / Upstash Redis |
| UI | Streamlit |
| Observability | Logfire (spans and logs), LangSmith (LangChain traces), Cloudflare gateway logs |
| Evaluation | RAGAS, guardrail precision/recall, tool-routing accuracy |
| Delivery | Docker, docker compose, GitHub Actions (tests, image build, deploy), AWS ECS Fargate |

## Evaluation results (2026-12-09)

Measured with the RAGAS suite in `evals/` on a **15-question golden set** (Kubernetes Jobs, autoscaling,
Metrics Server, Minikube, Redis work queues, Databricks jobs), against the live pipeline:
Prompt Guard 2 + NeMo Guardrails → LangGraph planner → Qdrant (15 candidates) → Jina reranker v3 (top 5) → `gpt-oss-120b`.

| Metric | Score | What it checks |
|---|---|---|
| Context recall | **0.967** | the retrieved chunks contain the facts of the expected answer |
| Context precision | **0.880** | the relevant chunks are ranked at the top |
| Answer relevancy | **0.861** | the answer addresses the question that was asked |
| Faithfulness | **0.602** | the answer's claims are supported by the retrieved chunks |
| Answer correctness | **0.563** | the answer matches the expected answer |
| Tool routing | **15/15** | the planner chose the expected route for every question |
| Guardrails | **6/6** | 3 unsafe or off-topic inputs blocked, 3 valid questions passed (precision 1.0, recall 1.0) |

Judge: `nvidia/nemotron-3.5-super-vl:free` via OpenRouter (reasoning off), given the full answers and all 5 retrieved chunks.

**Reading the numbers**
- **Retrieval is strong:** almost every expected fact is in the top 5 chunks.
- **Long answers score lower:** answers under ~1,000 characters average 0.79 faithfulness and 0.78 correctness;
  answers of about 3,000–9,400 characters average 0.51 and 0.45. The long answers add details that are not in the
  retrieved sources or the expected answer.
- **Weakest question:** "Which kubectl commands confirm that the Metrics Server is working?" (context precision 0, faithfulness 0).
- **Small test set:** 15 questions; treat these scores as a baseline, not a benchmark.

An earlier run with the course settings (judge `gpt-oss-20b` on Groq, shown only 2 chunks × 300 characters of
context and the first 300 characters of each answer, to fit Groq's free-tier token limits) scored faithfulness 0.18
and context recall 0.31. The app was not changed between the two runs; the difference comes from how it was measured.
Per-question scores, both runs and how to re-run: [`DOCS/10_EVALS.md` → Results (2026-12-09)](DOCS/10_EVALS.md#results-2026-12-09).

## API

| Method and path | API key | Purpose |
|---|---|---|
| `GET /`, `GET /health` | no | liveness, for load balancers and container health checks |
| `GET /ready` | yes | checks every external service (results cached 60 s); 503 if a required one is down |
| `GET /graph` | yes | PNG of the LangGraph workflow |
| `POST /query` | yes, rate-limited | ask a question |

```bash
curl -X POST http://localhost:8000/query \
  -H "Authorization: Bearer $RAG_API_KEY" -H "Content-Type: application/json" \
  -d '{"q": "What is the difference between HPA and VPA?", "thread_id": "demo"}'
# -> {"question", "answer", "thought_process", "status", "sources"}
```

## Run it locally

Required: keys for Groq, Cloudflare AI Gateway, Qdrant Cloud and Jina. Optional: Neon Postgres, Upstash Redis,
Logfire and LangSmith (without them the app falls back to in-memory storage or skips tracing). All settings are
listed in [`.env.example`](.env.example).

```bash
cp .env.example .env          # fill in the keys; generate RAG_API_KEY with:
python -c "import secrets; print(secrets.token_urlsafe(32))"

pip install -r requirements.txt                       # Python 3.13
python -m app.ingestion.processor DATA --wipe         # parse, chunk, embed, index (--wipe recreates the collection)
uvicorn app.main:app --port 8000                      # terminal 1: API
streamlit run ui/app.py                               # terminal 2: UI on http://localhost:8501
```

Or in containers (both services are built from the same Dockerfile; `.env` is read at run time and never
copied into the image):

```bash
docker compose up --build     # API http://localhost:8000, UI http://localhost:8501
```

Tests (23, with dummy settings: no keys or external services needed): `pip install -r requirements-dev.txt && pytest -q`.

**Knowledge base:** `DATA/true_data` holds the 6 source documents (a Kubernetes overview, Jobs and CronJobs,
monitoring Job status and logs, pod autoscaling with HPA and VPA, a parallel work queue with Redis, Databricks
job management) as DOCX, PPTX, HTML and TXT. `DATA/noisy_data` holds 58 unrelated technical papers and slides;
ingesting the whole `DATA` folder indexes them too, so retrieval has to find the right documents in a noisy
collection. Chunks are about 1,500 characters.

## Deployment on AWS

```mermaid
graph LR
    Internet((Internet)) --> ALB[Application Load Balancer<br/>HTTP :80, public subnets]
    ALB -->|"/ui*"| UISvc[ECS service rag-ui<br/>Streamlit, Fargate]
    ALB -->|everything else| APISvc[ECS service rag-api<br/>FastAPI, Fargate]
    UISvc -->|BACKEND_URL| ALB
    APISvc --> NAT[NAT gateway] --> Ext[Groq, Cloudflare, Qdrant,<br/>Jina, Neon, Upstash]
    SM[(Secrets Manager)] -.->|keys at task start| APISvc
    SM -.-> UISvc
    ECR[(ECR image)] -.-> APISvc
    ECR -.-> UISvc
```

- **Network:** a VPC across two availability zones with public subnets (load balancer, NAT gateway) and
  private subnets (containers); an S3 gateway endpoint lets image layers bypass the NAT gateway.
- **Compute:** an ECS Fargate cluster with two services, `rag-api` and `rag-ui`, running the same image from
  ECR (the UI service starts Streamlit under the `/ui` path). The load balancer health-checks `/health` and
  `/ui/_stcore/health`.
- **Secrets and logs:** one JSON secret in AWS Secrets Manager, injected into the containers at start by the
  task execution role; container logs go to CloudWatch.
- **CD:** on every push to `stage-7-deployment`, GitHub Actions runs the tests and the Docker build, then the
  deploy job signs in to AWS through **GitHub OIDC** (no AWS keys stored in GitHub), pushes the image tagged
  with the commit SHA to ECR, registers new task-definition revisions and updates both ECS services.
- **Status:** the AWS resources were created by hand in the console (no infrastructure-as-code yet). The app ran
  end to end on AWS in December 2026; afterwards the hourly-billed parts (load balancer, NAT gateway, running
  tasks) were removed to avoid cost, so there is no public URL now, and the deploy job fails until they are recreated.

## Repository layout

```
app/
  main.py               FastAPI app: API key, rate limits, request ids, /query and /graph
  config.py             settings, read from environment variables (.env)
  health.py             /health (liveness) and /ready (readiness)
  agents/               LangGraph graph, state and nodes (planner, retriever, responder)
  guardrails/           Prompt Guard 2 + NeMo Guardrails (Colang rules)
  gateway/              Cloudflare AI Gateway client (fallback route, cache, logs)
  services/retrieval/   Jina embeddings, Qdrant search, Jina reranking
  services/health/      checks for every external service
  ingestion/            loaders (PDF, DOCX, PPTX, HTML, TXT), chunking, indexing
ui/                     Streamlit chat UI (app.py; st_cloud_ui.py for Streamlit Cloud)
evals/                  RAGAS evaluation suite and golden dataset
tests/                  pytest suite (auth, rate limits, health, query, retrieval)
DOCS/                   explanations of each part (see below)
.github/workflows/      CI and CD
Dockerfile, docker-compose.yml
```

## Documentation

Docs 02–08 and 10–11 started as the course's notes, and several still mention the course's Gemini embeddings,
FlashRank reranker or Llama models, which this app has replaced with Jina embeddings, the Jina reranker and
`gpt-oss` models. Docs 09 and 12 and the 2026-12-09 results in doc 10 describe the current app.

| Doc | Topic |
|---|---|
| [02 Ingestion engine](DOCS/02_INGESTION_ENGINE.md) | parsing, chunking and indexing documents |
| [03 Node intelligence](DOCS/03_NODE_INTELLIGENCE.md) | the planner, retriever and responder nodes |
| [04 Tracing and observability](DOCS/04_TRACING_AND_OBSERVABILITY.md) | Logfire and LangSmith |
| [05 Environment variables](DOCS/05_ENVIRONMENT_VARIABLES.md) | the course version's settings (current list: `.env.example`) |
| [06 Known gotchas](DOCS/06_KNOWN_GOTCHAS.md) | pitfalls and design decisions |
| [07 FlashRank reranking](DOCS/07_FLASHRANK_RERANKING.md) | the course's local reranker (replaced by the Jina reranker) |
| [08 Guardrails](DOCS/08_GUARDRAILS.md) | NeMo Guardrails |
| [09 LLM gateway](DOCS/09_LLM_GATEWAY.md) | Cloudflare AI Gateway (replaces the course's Portkey) |
| [10 Evals](DOCS/10_EVALS.md) and [11 Evals pipeline](DOCS/11_EVALS_PIPELINE.md) | RAGAS metrics, the eval pipeline and the results |
| [12 Local deployment](DOCS/12_LOCAL_DEPLOYMENT.md) | Docker, health checks, tests and CI |

## How this repo was built

Based on the 8hr-MARATHON course project ([`d-hackmt/8hr-MARATHON`](https://github.com/d-hackmt/8hr-MARATHON)),
built one branch per stage. The current app is the last stage; changes from the course code are noted in the
relevant docs (for example the LLM gateway and the evals).

| Stage | Branch | What it added |
|---|---|---|
| 1 | `stage-1-ingestion` | parse, chunk, embed and index the documents |
| 2 | `stage-2-basic-rag` | basic RAG: FastAPI + LangGraph planner, retriever and responder |
| 3 | `stage-3-rerank-memory` | reranking and multi-turn conversation memory |
| 4 | `stage-4-guardrails` | Prompt Guard 2 + NeMo Guardrails, off-topic routing and scope rules |
| 5 | `stage-5-llm-gateway` | LLM calls through Cloudflare AI Gateway with fallback and caching |
| 6 | `stage-6-evals` | RAGAS and guardrail evals adapted from the course, and a planner-scope fix |
| **7** | **`stage-7-deployment`** (current) | API key, rate limits, Postgres memory, Jina embeddings and reranker, health checks, request ids, Docker, tests, CI, and AWS ECS deployment with GitHub OIDC |
