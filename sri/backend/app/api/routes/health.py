from __future__ import annotations

from fastapi import APIRouter

from app.core.config import get_settings

router = APIRouter(tags=["health"])


@router.get("/api/health")
def health() -> dict:
    s = get_settings()
    return {"status": "ok", "app": s.APP_NAME, "env": s.APP_ENV}
