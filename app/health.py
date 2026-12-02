"""Liveness and readiness endpoints."""
import logfire
from fastapi import APIRouter, Depends
from fastapi.responses import JSONResponse

from app.services.health.connection_checker import check_all_connections, required_ok

router = APIRouter(tags=["health"])


@router.get("/health")
def health():
    """Liveness probe for the load balancer / container health check: 200 if the process runs. Open, no key."""
    return {"status": "ok"}


def ready_router(auth_dependency) -> APIRouter:
    """Readiness probe: checks every external dependency (results cached for 60 s). Needs the API key."""
    r = APIRouter(tags=["health"], dependencies=[Depends(auth_dependency)])

    @r.get("/ready")
    def ready():
        results = check_all_connections()
        healthy = required_ok(results)
        if not healthy:
            logfire.warning("Readiness check failed", checks={n: x.to_dict()["status"] for n, x in results.items()})
        return JSONResponse(status_code=200 if healthy else 503,
                            content={"status": "ready" if healthy else "not_ready",
                                     "checks": {n: x.to_dict() for n, x in results.items()}})
    return r
