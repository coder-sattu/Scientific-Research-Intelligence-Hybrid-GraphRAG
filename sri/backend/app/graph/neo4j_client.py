"""Thin Neo4j driver wrapper with lazy connect, retries and status."""
from __future__ import annotations

import logging
import threading
import time
from typing import Any

from app.core.config import Settings, get_settings

log = logging.getLogger(__name__)


class Neo4jUnavailable(RuntimeError):
    pass


class Neo4jClient:
    def __init__(self, settings: Settings | None = None):
        self.s = settings or get_settings()
        self._driver = None
        self._lock = threading.Lock()
        self.last_error: str | None = None
        self._last_check = 0.0
        self._ok = False

    def _connect(self):
        if self._driver is not None:
            return self._driver
        if not self.s.neo4j_configured:
            raise Neo4jUnavailable("NEO4J_PASSWORD is not set")
        from neo4j import GraphDatabase  # noqa: PLC0415
        try:
            drv = GraphDatabase.driver(self.s.NEO4J_URI, auth=(self.s.NEO4J_USERNAME, self.s.NEO4J_PASSWORD),
                                       connection_timeout=5, max_connection_lifetime=3600)
            drv.verify_connectivity()
        except Exception as exc:
            self.last_error = str(exc)
            raise Neo4jUnavailable(f"Cannot connect to Neo4j at {self.s.NEO4J_URI}: {exc}") from exc
        self._driver = drv
        self.last_error = None
        return drv

    def available(self, max_age: float = 15.0) -> bool:
        now = time.monotonic()
        if now - self._last_check < max_age:
            return self._ok
        with self._lock:
            self._last_check = now
            try:
                drv = self._connect()
                drv.verify_connectivity()
                self._ok = True
            except Exception as exc:
                self.last_error = str(exc)
                self._ok = False
                self._reset()
        return self._ok

    def _reset(self) -> None:
        if self._driver is not None:
            try:
                self._driver.close()
            except Exception:
                pass
        self._driver = None

    def read(self, cypher: str, **params: Any) -> list[dict[str, Any]]:
        return self._run(cypher, params, write=False)

    def write(self, cypher: str, **params: Any) -> list[dict[str, Any]]:
        return self._run(cypher, params, write=True)

    def _run(self, cypher: str, params: dict[str, Any], write: bool, retries: int = 2) -> list[dict[str, Any]]:
        last: Exception | None = None
        for attempt in range(retries + 1):
            try:
                drv = self._connect()
                with drv.session(database=self.s.NEO4J_DATABASE) as session:
                    fn = session.execute_write if write else session.execute_read
                    return fn(lambda tx: [r.data() for r in tx.run(cypher, **params)])
            except Neo4jUnavailable:
                raise
            except Exception as exc:
                last = exc
                transient = type(exc).__name__ in ("ServiceUnavailable", "SessionExpired", "TransientError")
                if not transient or attempt == retries:
                    break
                self._reset()
                time.sleep(0.5 * (2 ** attempt))
        self.last_error = str(last)
        raise last  # type: ignore[misc]

    def write_tx(self, statements: list[tuple[str, dict[str, Any]]]) -> None:
        """Run several statements in one write transaction."""
        drv = self._connect()
        with drv.session(database=self.s.NEO4J_DATABASE) as session:
            def work(tx):
                for cy, params in statements:
                    tx.run(cy, **params).consume()
            session.execute_write(work)

    def close(self) -> None:
        with self._lock:
            self._reset()


_client: Neo4jClient | None = None


def get_neo4j() -> Neo4jClient:
    global _client
    if _client is None:
        _client = Neo4jClient()
    return _client


def set_neo4j(client: Neo4jClient | None) -> None:
    """Testing hook."""
    global _client
    _client = client
