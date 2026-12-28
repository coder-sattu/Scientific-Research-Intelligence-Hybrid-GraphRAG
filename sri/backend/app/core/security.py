"""Secret handling and optional admin-token guard."""
from __future__ import annotations

import hmac

from fastapi import Header, HTTPException, status

from app.core.config import get_settings


def mask_secret(value: str | None) -> str:
    if not value:
        return ""
    return value[:2] + "…" + value[-2:] if len(value) > 8 else "••••"


def require_admin(x_admin_token: str | None = Header(default=None)) -> None:
    """Guard for mutating endpoints when ADMIN_API_TOKEN is set."""
    expected = get_settings().ADMIN_API_TOKEN
    if not expected:
        return
    if not x_admin_token or not hmac.compare_digest(x_admin_token, expected):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Invalid or missing X-Admin-Token")
