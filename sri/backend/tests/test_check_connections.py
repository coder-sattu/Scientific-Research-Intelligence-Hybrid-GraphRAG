"""Unit tests for scripts.check_connections (uses fakes; no live network calls)."""
from __future__ import annotations

from types import SimpleNamespace

from app.core.config import Settings
from scripts.check_connections import check_gemini, check_neo4j, main


def _settings(**kw) -> Settings:
    return Settings(_env_file=None, **kw)


class _FakeNeo4j:
    def __init__(self, ok: bool = True, read_rows=None, error: str | None = None):
        self._ok = ok
        self._rows = read_rows if read_rows is not None else [{"ok": 1}]
        self.last_error = error
        self.closed = False

    def available(self, max_age: float = 0) -> bool:
        return self._ok

    def read(self, cypher: str, **params):
        return self._rows

    def close(self) -> None:
        self.closed = True


class _FakeModels:
    def __init__(self, *, get_err: Exception | None = None, list_items=None, reply: str = "OK"):
        self.get_err = get_err
        self.list_items = list_items if list_items is not None else [SimpleNamespace(name="models/gemini-2.5-flash")]
        self.reply = reply
        self.generated = False

    def get(self, model: str):
        if self.get_err is not None:
            raise self.get_err
        return SimpleNamespace(name=f"models/{model}")

    def list(self):
        return iter(self.list_items)

    def generate_content(self, model: str, contents: str):
        self.generated = True
        return SimpleNamespace(text=self.reply)


def test_neo4j_not_configured():
    res = check_neo4j(_settings(NEO4J_PASSWORD=""))
    assert res["ok"] is False and res["status"] == "not_configured"


def test_neo4j_ok_masks_password():
    s = _settings(NEO4J_URI="neo4j+s://demo.databases.neo4j.io", NEO4J_PASSWORD="super-secret-password")
    res = check_neo4j(s, client=_FakeNeo4j(ok=True))
    assert res["ok"] is True and res["status"] == "ok"
    assert "super-secret-password" not in str(res)


def test_neo4j_unavailable():
    s = _settings(NEO4J_URI="bolt://localhost:7687", NEO4J_PASSWORD="pw")
    res = check_neo4j(s, client=_FakeNeo4j(ok=False, error="connection refused"))
    assert res["ok"] is False and res["status"] == "error" and "connection refused" in res["error"]


def test_gemini_not_configured():
    res = check_gemini(_settings(GEMINI_API_KEY="", GEMINI_MODEL="gemini-2.5-flash"))
    assert res["ok"] is False and res["status"] == "not_configured"


def test_gemini_ok_and_generate():
    s = _settings(GEMINI_API_KEY="AIzaSyFakeKey123456", GEMINI_MODEL="gemini-2.5-flash")
    sdk = SimpleNamespace(models=_FakeModels())
    res = check_gemini(s, generate=True, sdk_client=sdk)
    assert res["ok"] is True and res["status"] == "ok"
    assert sdk.models.generated is True and res["generate_text"] == "OK"
    assert "AIzaSyFakeKey123456" not in str(res)


def test_gemini_valid_key_missing_model():
    err = RuntimeError("404 NOT_FOUND")
    err.code = 404  # type: ignore[attr-defined]
    s = _settings(GEMINI_API_KEY="AIzaSyFakeKey123456", GEMINI_MODEL="bad-model")
    sdk = SimpleNamespace(models=_FakeModels(get_err=err))
    res = check_gemini(s, sdk_client=sdk)
    assert res["ok"] is False and res["status"] == "model_not_found"


def test_gemini_empty_model_still_validates_key():
    s = _settings(GEMINI_API_KEY="AIzaSyFakeKey123456", GEMINI_MODEL="")
    sdk = SimpleNamespace(models=_FakeModels())
    res = check_gemini(s, sdk_client=sdk)
    assert res["ok"] is False and res["status"] == "model_not_configured"
    assert res["resolved_model"] == "models/gemini-2.5-flash"


def test_cli_exit_code_on_failure(env, capsys):
    code = main(["--json"])
    out = capsys.readouterr().out
    assert code == 1 and '"all_ok": false' in out
