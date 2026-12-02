# One image for both the API and the Streamlit UI (compose / ECS choose the command).
FROM python:3.13-slim-bookworm

# uv: much faster than pip for installing the pinned requirements.
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

# Security patches for the base OS; libgomp1 is needed by onnxruntime (NeMo's embedding model).
RUN apt-get update && apt-get upgrade -y && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Layer: dependencies only. Rebuilt only when requirements-prod.txt changes, not on code edits.
COPY requirements-prod.txt .
RUN uv pip install --system --no-cache -r requirements-prod.txt

# Bake NeMo's small embedding model (~85 MB) into the image so startup doesn't download it.
ENV FASTEMBED_CACHE_PATH=/app/.cache/fastembed
RUN python -c "from fastembed import TextEmbedding; TextEmbedding('sentence-transformers/all-MiniLM-L6-v2')"

# Layer: source code.
COPY app/ ./app/
COPY ui/ ./ui/

# Run as a non-root user.
RUN useradd -m appuser && chown -R appuser /app
USER appuser

EXPOSE 8080

# --proxy-headers: behind a load balancer, use the real client IP (X-Forwarded-For) so each user
# gets their own rate limit. Only safe when the container is reachable ONLY through the load balancer
# (otherwise a client could fake the header to dodge the limit).
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8080", "--proxy-headers", "--forwarded-allow-ips", "*", "--timeout-graceful-shutdown", "5"]
