"""Google Gemini (google-genai SDK) client: structured JSON, retries, usage tracking.

Gemini runs in Google's cloud. It is never affected by USE_GPU.
On failure this client raises; callers must surface the error and must
not fabricate an answer.
"""
from __future__ import annotations

import json
import logging
import random
import threading
import time
from dataclasses import dataclass
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError

from app.core.config import Settings, get_settings

log = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)


class GeminiError(RuntimeError):
    user_message = "The language model request failed."

    def __init__(self, message: str, code: int | None = None):
        super().__init__(message)
        self.code = code


class GeminiNotConfigured(GeminiError):
    user_message = "Gemini is not configured. Set GEMINI_API_KEY and GEMINI_MODEL in backend/.env and restart."


class GeminiQuotaExceeded(GeminiError):
    user_message = "Gemini API quota or rate limit is exhausted. Please wait and retry, or check your Google AI quota."


class GeminiTimeout(GeminiError):
    user_message = "Gemini did not respond in time. Please retry."


class GeminiBadResponse(GeminiError):
    user_message = "Gemini returned a response that could not be validated."


@dataclass
class Usage:
    prompt_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    latency_ms: int = 0
    attempts: int = 1


def _record_usage(purpose: str, model: str, usage: Usage, ok: bool, err: str | None) -> None:
    try:
        from app.models.app_tables import LLMUsage
        from app.models.database import session_scope
        with session_scope() as s:
            s.add(LLMUsage(purpose=purpose, model=model, prompt_tokens=usage.prompt_tokens,
                           output_tokens=usage.output_tokens, total_tokens=usage.total_tokens,
                           latency_ms=usage.latency_ms, success=ok, error=(err or "")[:500] or None))
    except Exception as exc:  # never break a request on bookkeeping
        log.warning("usage logging failed: %s", exc)


class GeminiClient:
    def __init__(self, settings: Settings | None = None, sdk_client: Any = None):
        self.s = settings or get_settings()
        self._client = sdk_client
        self._lock = threading.Lock()

    @property
    def configured(self) -> bool:
        return self._client is not None or self.s.gemini_configured

    @property
    def model(self) -> str:
        return self.s.GEMINI_MODEL

    def _sdk(self):
        if self._client is not None:
            return self._client
        if not self.s.gemini_configured:
            raise GeminiNotConfigured("GEMINI_API_KEY/GEMINI_MODEL not set")
        with self._lock:
            if self._client is None:
                from google import genai
                from google.genai import types
                self._client = genai.Client(
                    api_key=self.s.GEMINI_API_KEY,
                    http_options=types.HttpOptions(timeout=self.s.GEMINI_TIMEOUT_SECONDS * 1000),
                )
        return self._client

    @staticmethod
    def _classify(exc: Exception) -> tuple[bool, type[GeminiError], int | None]:
        """(retryable, error class, code)."""
        code = getattr(exc, "code", None)
        name = type(exc).__name__
        msg = str(exc).lower()
        if isinstance(code, int):
            if code == 429 or "resource_exhausted" in msg:
                return True, GeminiQuotaExceeded, code
            if code in (500, 502, 503, 504):
                return True, GeminiError, code
            if code == 408:
                return True, GeminiTimeout, code
            return False, GeminiError, code
        if "timeout" in name.lower() or "timed out" in msg:
            return True, GeminiTimeout, None
        if name in ("ConnectError", "RemoteProtocolError", "ReadError"):
            return True, GeminiError, None
        return False, GeminiError, None

    def generate_json(self, prompt: str, schema: type[T], *, purpose: str, system: str | None = None,
                      temperature: float | None = None, max_output_tokens: int | None = None) -> tuple[T, Usage]:
        sdk = self._sdk()
        from google.genai import types

        cfg = types.GenerateContentConfig(
            system_instruction=system,
            temperature=self.s.GEMINI_TEMPERATURE if temperature is None else temperature,
            max_output_tokens=max_output_tokens or self.s.GEMINI_MAX_OUTPUT_TOKENS,
            response_mime_type="application/json",
            response_schema=schema,
        )
        usage = Usage()
        last: Exception | None = None
        t0 = time.perf_counter()
        for attempt in range(self.s.GEMINI_MAX_RETRIES + 1):
            usage.attempts = attempt + 1
            try:
                resp = sdk.models.generate_content(model=self.model, contents=prompt, config=cfg)
                um = getattr(resp, "usage_metadata", None)
                if um is not None:
                    usage.prompt_tokens += int(getattr(um, "prompt_token_count", 0) or 0)
                    usage.output_tokens += int(getattr(um, "candidates_token_count", 0) or 0) + int(
                        getattr(um, "thoughts_token_count", 0) or 0)
                    usage.total_tokens += int(getattr(um, "total_token_count", 0) or 0)
                parsed = getattr(resp, "parsed", None)
                if isinstance(parsed, schema):
                    obj = parsed
                else:
                    text = getattr(resp, "text", None) or ""
                    if not text.strip():
                        raise GeminiBadResponse("Empty response (possibly blocked or truncated)")
                    obj = schema.model_validate(json.loads(text))
                usage.latency_ms = int((time.perf_counter() - t0) * 1000)
                _record_usage(purpose, self.model, usage, True, None)
                return obj, usage
            except (GeminiBadResponse, ValidationError, json.JSONDecodeError) as exc:
                last = exc
                if attempt >= 1:
                    break
                continue  # one retry for malformed JSON
            except GeminiError:
                raise
            except Exception as exc:
                last = exc
                retryable, _, _ = self._classify(exc)
                if not retryable or attempt == self.s.GEMINI_MAX_RETRIES:
                    break
                delay = min(30.0, (2 ** attempt) + random.uniform(0, 1))
                log.warning("Gemini %s failed (%s); retry %d in %.1fs", purpose, exc, attempt + 1, delay)
                time.sleep(delay)
        usage.latency_ms = int((time.perf_counter() - t0) * 1000)
        err = f"{type(last).__name__}: {last}"
        _record_usage(purpose, self.model, usage, False, err)
        log.error("Gemini %s failed: %s", purpose, err)
        if isinstance(last, (ValidationError, json.JSONDecodeError, GeminiBadResponse)):
            raise GeminiBadResponse(err) from last
        _, cls, code = self._classify(last) if last else (False, GeminiError, None)
        raise cls(err, code=code) from last

    def ping(self) -> dict[str, Any]:
        """Lightweight config check (no token spend)."""
        return {"configured": self.configured, "model": self.model or None,
                "api_key_set": bool(self.s.GEMINI_API_KEY)}


_client: GeminiClient | None = None


def get_gemini() -> GeminiClient:
    global _client
    if _client is None:
        _client = GeminiClient()
    return _client


def set_gemini(client: GeminiClient | None) -> None:
    """Testing hook."""
    global _client
    _client = client
