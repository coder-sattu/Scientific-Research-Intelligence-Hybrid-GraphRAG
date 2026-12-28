"""API endpoints via TestClient (fakes for models, Gemini; Neo4j absent → SQLite mirror)."""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from conftest import gemini_with


@pytest.fixture()
def client(ingested):
    from app.main import create_app
    with TestClient(create_app()) as c:
        yield c


def test_health_endpoints(client):
    assert client.get("/api/health").json()["status"] == "ok"
    h = client.get("/api/system/health").json()
    assert h["sqlite"]["status"] == "ok" and h["neo4j"]["status"] == "unavailable"
    assert h["gemini"]["status"] == "not_configured" and h["faiss"]["vectors"] > 0
    hw = client.get("/api/system/hardware").json()
    assert hw["active_mode"] == "CPU" and hw["device"] == "cpu" and hw["embedding_batch_size"] == 4


def test_dashboard_and_papers(client):
    d = client.get("/api/dashboard/stats").json()
    assert d["papers"] == 29 and d["unique_dois"] == 28 and d["duplicate_doi_records"] == 2
    lst = client.get("/api/papers", params={"page_size": 5, "material": "Ni3S2"}).json()
    assert lst["total"] > 0 and len(lst["items"]) <= 5
    pid = lst["items"][0]["paper_id"]
    det = client.get(f"/api/papers/{pid}").json()
    assert det["sections"] and det["raw_row"] and "Unnamed: 12" in det["raw_row"]
    assert client.get("/api/papers/missing").status_code == 404
    s = client.get("/api/papers/search", params={"q": "NiS@CNTs"}).json()
    assert s["items"][0]["excel_row"] == 2
    assert client.get("/api/papers", params={"duplicate_only": True}).json()["total"] == 2


def test_graph_endpoints(client):
    assert client.get("/api/graph/stats").json()["backend"] == "sqlite_mirror"
    r = client.post("/api/graph/query", json={"query_name": "papers_reporting_material", "params": {"formula": "Ni3S2"}})
    assert r.status_code == 200 and r.json()["rows"]
    assert client.post("/api/graph/query", json={"cypher": "MATCH (n) RETURN n"}).status_code == 403
    item = client.get("/api/graph/search", params={"q": "hydrothermal"}).json()["items"][0]
    ex = client.get(f"/api/graph/explore/{item['id']}", params={"limit": 10}).json()
    assert ex["node"]["id"] == item["id"] and len(ex["edges"]) <= 10


def test_search_chat_history(client):
    r = client.post("/api/search/hybrid", json={"query": "NiS@CNTs overpotential", "top_k": 5}).json()
    assert r["results"] and len(r["results"]) <= 5
    gemini_with("grounded")
    c = client.post("/api/chat", json={"question": "What is the overpotential of NiS@CNTs at 40 mA cm-2?"}).json()
    assert c["status"] == "verified"
    h = client.get("/api/chat/history", params={"conversation_id": c["conversation_id"]}).json()
    assert [m["role"] for m in h["messages"]] == ["user", "assistant"]
    assert client.post("/api/chat", json={"question": ""}).status_code == 422


def test_ingestion_and_eval_endpoints(client, small_xlsx):
    with open(small_xlsx, "rb") as f:
        up = client.post("/api/ingestion/upload", files={"file": ("small.xlsx", f.read())}).json()
    assert up["validation"]["rows_detected"] == 29
    bad = client.post("/api/ingestion/upload", files={"file": ("x.csv", b"a,b")})
    assert bad.status_code == 400
    assert client.get("/api/ingestion/status").status_code == 200
    m = client.get("/api/evaluation/metrics").json()
    assert m["benchmark_size"] > 50 and "A_bm25" in m["configs"]
    comp = client.get("/api/analytics/comparison", params={"current_density": 10}).json()
    assert all(r["current_density"] == 10 for r in comp["rows"]) and comp["groups"] is not None
