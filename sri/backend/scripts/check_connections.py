"""Check Neo4j connectivity/auth and Gemini API key from backend/.env.

Usage (from backend/ with .venv active):
    python -m scripts.check_connections
    python -m scripts.check_connections --generate   # also run a tiny Gemini prompt (uses tokens)
    python -m scripts.check_connections --json       # machine-readable JSON output
"""
from __future__ import annotations

import argparse
import json
import time
from typing import Any

from app.core.config import Settings, get_settings
from app.core.security import mask_secret
from app.graph.neo4j_client import Neo4jClient


def check_neo4j(settings: Settings, client: Neo4jClient | None = None) -> dict[str, Any]:
    """Verify Neo4j configuration, connectivity, authentication, and database read."""
    base: dict[str, Any] = {
        "configured": settings.neo4j_configured,
        "uri": settings.NEO4J_URI or None,
        "username": settings.NEO4J_USERNAME or None,
        "database": settings.NEO4J_DATABASE or None,
        "password": mask_secret(settings.NEO4J_PASSWORD),
    }
    if not settings.neo4j_configured:
        return {
            **base,
            "ok": False,
            "status": "not_configured",
            "latency_ms": None,
            "error": "NEO4J_URI or NEO4J_PASSWORD is empty in backend/.env",
        }

    own_client = client is None
    neo = client or Neo4jClient(settings)
    t0 = time.perf_counter()
    try:
        if not neo.available(max_age=0):
            return {
                **base,
                "ok": False,
                "status": "error",
                "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
                "error": neo.last_error or "Neo4j connectivity check failed",
            }
        rows = neo.read("RETURN 1 AS ok")
        ok = bool(rows and rows[0].get("ok") == 1)
        return {
            **base,
            "ok": ok,
            "status": "ok" if ok else "error",
            "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
            "error": None if ok else "Unexpected response from RETURN 1",
        }
    except Exception as exc:
        return {
            **base,
            "ok": False,
            "status": "error",
            "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
            "error": f"{type(exc).__name__}: {exc}",
        }
    finally:
        if own_client:
            neo.close()


def _build_genai_sdk(settings: Settings):
    from google import genai  # noqa: PLC0415
    from google.genai import types  # noqa: PLC0415

    return genai.Client(
        api_key=settings.GEMINI_API_KEY.strip(),
        http_options=types.HttpOptions(timeout=settings.GEMINI_TIMEOUT_SECONDS * 1000),
    )


def check_gemini(
    settings: Settings,
    *,
    generate: bool = False,
    sdk_client: Any = None,
) -> dict[str, Any]:
    """Verify Gemini API key (and configured model) without spending tokens unless generate=True."""
    api_key = settings.GEMINI_API_KEY.strip()
    model = settings.GEMINI_MODEL.strip()
    base: dict[str, Any] = {
        "api_key_set": bool(api_key),
        "api_key": mask_secret(api_key),
        "model": model or None,
    }
    if not api_key:
        return {
            **base,
            "ok": False,
            "status": "not_configured",
            "latency_ms": None,
            "error": "GEMINI_API_KEY is empty in backend/.env",
        }

    t0 = time.perf_counter()
    try:
        sdk = sdk_client or _build_genai_sdk(settings)
        if model:
            try:
                info = sdk.models.get(model=model)
                resolved_model = getattr(info, "name", None) or model
            except Exception as exc:
                code = getattr(exc, "code", None)
                if code == 404 or "not_found" in str(exc).lower():
                    # Distinguish an unknown model name from an invalid API key.
                    next(iter(sdk.models.list()), None)
                    return {
                        **base,
                        "ok": False,
                        "status": "model_not_found",
                        "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
                        "error": f"API key is valid, but GEMINI_MODEL '{model}' was not found: {exc}",
                    }
                raise
        else:
            first = next(iter(sdk.models.list()), None)
            resolved_model = getattr(first, "name", None) if first else None
            return {
                **base,
                "ok": False,
                "status": "model_not_configured",
                "resolved_model": resolved_model,
                "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
                "error": "API key is valid, but GEMINI_MODEL is empty in backend/.env",
            }

        out: dict[str, Any] = {
            **base,
            "ok": True,
            "status": "ok",
            "resolved_model": resolved_model,
            "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
            "error": None,
        }
        if generate:
            resp = sdk.models.generate_content(model=model, contents="Reply with OK.")
            out["generate_text"] = (getattr(resp, "text", None) or "").strip()[:100]
            out["latency_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        return out
    except Exception as exc:
        return {
            **base,
            "ok": False,
            "status": "error",
            "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
            "error": f"{type(exc).__name__}: {exc}",
        }


def run_checks(
    settings: Settings | None = None,
    *,
    include_neo4j: bool = True,
    include_gemini: bool = True,
    generate: bool = False,
) -> dict[str, Any]:
    s = settings or get_settings()
    results: dict[str, Any] = {}
    if include_neo4j:
        results["neo4j"] = check_neo4j(s)
    if include_gemini:
        results["gemini"] = check_gemini(s, generate=generate)
    results["all_ok"] = all(v["ok"] for v in results.values())
    return results


def _print_human(results: dict[str, Any]) -> None:
    if "neo4j" in results:
        n = results["neo4j"]
        badge = "OK" if n["ok"] else "FAIL"
        print(f"[Neo4j]  {badge} ({n['status']})")
        print(f"  URI:      {n['uri']}")
        print(f"  User:     {n['username']}  |  Database: {n['database']}  |  Password: {n['password'] or '(empty)'}")
        if n["latency_ms"] is not None:
            print(f"  Latency:  {n['latency_ms']} ms")
        if n["error"]:
            print(f"  Error:    {n['error']}")

    if "gemini" in results:
        g = results["gemini"]
        badge = "OK" if g["ok"] else "FAIL"
        print(f"[Gemini] {badge} ({g['status']})")
        print(f"  Model:    {g['model'] or '(empty)'}  |  API Key: {g['api_key'] or '(empty)'}")
        if g.get("resolved_model"):
            print(f"  Resolved: {g['resolved_model']}")
        if g.get("generate_text") is not None:
            print(f"  Reply:    {g['generate_text']}")
        if g["latency_ms"] is not None:
            print(f"  Latency:  {g['latency_ms']} ms")
        if g["error"]:
            print(f"  Error:    {g['error']}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Check Neo4j connection and Gemini API key from backend/.env")
    ap.add_argument("--neo4j-only", action="store_true", help="Only check Neo4j")
    ap.add_argument("--gemini-only", action="store_true", help="Only check Gemini")
    ap.add_argument("--generate", action="store_true", help="Also send a tiny test prompt to Gemini (uses tokens)")
    ap.add_argument("--json", action="store_true", help="Print JSON output")
    args = ap.parse_args(argv)

    include_neo4j = not args.gemini_only
    include_gemini = not args.neo4j_only
    results = run_checks(
        include_neo4j=include_neo4j,
        include_gemini=include_gemini,
        generate=args.generate,
    )
    if args.json:
        print(json.dumps(results, indent=2))
    else:
        _print_human(results)
    return 0 if results["all_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
