# 12 — Production-style local run (Docker), health checks, tests, CI

Everything needed before the AWS part. The AWS steps (ECR, ECS, load balancer, CD) follow the course's video 2.

## Services the app talks to (all hosted; nothing to run locally except the app)
| Service | Used for | Setting |
|---|---|---|
| Qdrant Cloud | vector search | `QDRANT_*` |
| Cloudflare AI Gateway | LLM calls (fallback, cache, retry) | `CF_*` |
| Groq | the models behind the gateway; guardrails | `GROQ_API_KEY` |
| Jina | embeddings (1024-dim) + reranker | `JINA_API_KEY`, `EMBEDDING_MODEL="jina"` |
| Neon Postgres | durable conversation memory | `POSTGRES_URI` (empty = in-memory) |
| Upstash Redis | shared rate-limit counters | `UPSTASH_REDIS_REST_*` (empty = per-container) |

## Run in containers
    docker compose up --build            # API http://localhost:8000, UI http://localhost:8501
    API_PORT=8100 UI_PORT=8600 docker compose up -d     # other host ports if 8000/8501 are busy

* One image (`Dockerfile`) serves both; compose picks the command. `.env` is read at run time and is
  never copied into the image (`.dockerignore`).
* `requirements-prod.txt` is pinned and leaves out ingestion parsers, evals and torch (~1.2 GB image).
  Run ingestion locally: `python -m app.ingestion.processor DATA --wipe`.
* `--proxy-headers` makes the rate limit use each user's real IP behind a load balancer. Only safe when the
  container is reachable only through that load balancer (otherwise clients can fake `X-Forwarded-For`).
* `STRICT_STARTUP=true` (set in compose): the API refuses to start if a required service is down.

## Endpoints
| Path | Key | Purpose |
|---|---|---|
| `GET /` , `GET /health` | no | liveness (load balancer / container health check) |
| `GET /ready` | yes | readiness: every service, results cached 60 s (503 if a required one is down) |
| `POST /query`, `GET /graph` | yes | the app (`Authorization: Bearer <RAG_API_KEY>`) |

Every response has an `X-Request-ID` header (taken from the request if sent). Command-line report:
`python -m app.services.health.connection_checker`.

## Tests and CI
    pip install -r requirements-prod.txt -r requirements-dev.txt
    pytest -q                            # 23 tests; dummy settings, no external services
`.github/workflows/ci.yml` runs the tests and a Docker build on every push.
