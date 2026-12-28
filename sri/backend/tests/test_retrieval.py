"""Graph retrieval, fusion, reranking, evidence selection, compression (on ingested sample data)."""
from __future__ import annotations

from app.agents.router import analyze
from app.graph.store import SqliteGraphStore
from app.retrieval import hybrid_retriever as HR
from app.retrieval.context_compressor import compress
from app.retrieval.evidence_selector import select_evidence


def test_router_examples():
    cases = {
        "What is the overpotential of Ni3S2 at 10 mA/cm2?": ("numerical_measurement", "measurement"),
        "Which materials were synthesized using hydrothermal methods?": ("synthesis_methodology", "graph"),
        "Compare nickel sulfide catalysts reported in different papers.": ("comparative", "graph"),
        "Which catalysts have better stability under alkaline conditions?": ("durability", "graph"),
        "How are synthesis method, morphology and electrochemical activity related?": ("multi_hop", "graph"),
    }
    for q, (t, strat) in cases.items():
        p = analyze(q)
        assert p.query_type == t, q
        assert strat in p.strategies
    assert analyze("Who won the 2022 football world cup?").query_type == "unanswerable"
    assert analyze("What is the overpotential of Ni3S2 at 10 mA/cm2?").current_density == (10.0, "mA cm-2")


def test_graph_retrieval_sqlite_mirror(ingested):
    idx = HR.get_index()
    plan = analyze("Which samples containing Ni3S2 were prepared by hydrothermal synthesis?")
    hits, trace, paths = HR.graph_search(plan and "Which samples containing Ni3S2 were prepared by hydrothermal "
                                         "synthesis?", plan, 10, idx, SqliteGraphStore())
    assert trace["backend"] == "sqlite_mirror"
    assert "Material" in trace["linked_entities"] and "SynthesisMethod" in trace["linked_entities"]
    assert hits and all(c in idx.chunks for c, _ in hits)
    assert any(paths.get(c) for c, _ in hits)


def test_named_queries_sqlite(ingested):
    st = SqliteGraphStore()
    rows = st.named_query("papers_reporting_material", {"formula": "Ni3S2"})
    assert rows and all(r["paper_id"].startswith("P") and r["evidence_chunks"] for r in rows)
    rows = st.named_query("oer_at_current_density", {"current_density": 10})
    assert rows and all(r["value"] for r in rows)
    assert st.named_query("samples_in_electrolyte", {"electrolyte": "1 M KOH"})
    assert st.named_query("catalysts_by_synthesis", {"method": "hydrothermal"})
    for name in ("samples_with_nickel_sulfide", "papers_comparing_modified_unmodified", "materials_with_durability",
                 "materials_and_methods"):
        st.named_query(name, {})  # must not raise
    assert st.explore(rows[0]["paper_id"] if False else st.search("Ni3S2", None, 1)[0]["id"])["edges"]


def test_rrf_fusion():
    fused = HR.rrf_fuse({"a": [("x", 1), ("y", 1)], "b": [("y", 1), ("z", 1)]}, {"a": 1.0, "b": 1.0}, 60)
    assert fused[0].chunk_id == "y" and set(fused[0].sources) == {"a", "b"}
    w = HR.rrf_fuse({"a": [("x", 1)], "b": [("z", 1)]}, {"a": 1.0, "b": 2.0}, 60)
    assert w[0].chunk_id == "z"


def test_hybrid_vector_bm25_measurement_rerank_select(ingested):
    idx = HR.get_index()
    q = "What is the overpotential of NiS@CNTs at 40 mA cm-2?"
    plan = analyze(q)
    v, vt = HR.vector_search(q, 10, idx)
    k, _ = HR.keyword_search(q, 10, idx)
    m, mt, recs = HR.measurement_search(q, plan, 10, idx)
    assert v and k and m and vt["device"] == "cpu"
    assert recs[0]["sample"] == "NiS@CNTs" and recs[0]["value"] == 330.0
    fused = HR.rrf_fuse({"vector": v, "keyword": k, "measurement": m}, plan.weights)
    ranked, rt = HR.rerank(q, fused, idx, 20)
    assert rt.get("device") == "cpu" and all(s is not None for _, s in ranked)
    plan.max_per_paper = 2
    ev, st = select_evidence(ranked, idx, plan, -100.0, {})
    from collections import Counter
    assert max(Counter(e.paper_id for e in ev).values()) <= 2
    assert ev[0].excel_row == 2


def test_compression_is_extractive(ingested):
    idx = HR.get_index()
    evs = [idx.chunks[c].to_evidence() for c in list(idx.chunks)[:30]]
    blocks, tr = compress(evs, "Ni3S2 overpotential", 1200)
    assert tr["approx_tokens"] <= 1200
    for b in blocks:
        for piece in b["text"].split(" … "):
            assert piece in idx.chunks[b["chunk_id"]].text
