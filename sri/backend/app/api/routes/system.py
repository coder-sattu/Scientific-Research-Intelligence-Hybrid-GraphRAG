from __future__ import annotations

from fastapi import APIRouter

from app.services.hardware_service import hardware_status, system_health

router = APIRouter(prefix="/api/system", tags=["system"])


@router.get("/hardware")
def hardware() -> dict:
    """Live hardware status (values come from the running process)."""
    return hardware_status()


@router.get("/health")
def health() -> dict:
    return system_health()
