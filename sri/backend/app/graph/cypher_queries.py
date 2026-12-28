"""All Cypher used by the application (labels are whitelisted, never user input)."""
from __future__ import annotations

from app.graph.schema import NODE_LABELS, REL_TYPES


def _lbl(label: str) -> str:
    if label not in NODE_LABELS:
        raise ValueError(f"Unknown label {label}")
    return label


def _rel(rtype: str) -> str:
    if rtype not in REL_TYPES:
        raise ValueError(f"Unknown relationship {rtype}")
    return rtype


# Write path
DELETE_PAPER_OWNED = """
MATCH (n:Entity) WHERE n.paper_id IN $pids AND (n:Sample OR n:Measurement OR n:Evidence OR n:ResearchFinding)
DETACH DELETE n
"""
DELETE_PAPER_RELS = """
MATCH (p:Paper)-[r]-() WHERE p.id IN $pids DELETE r
"""
DELETE_SHARED_RELS = """
MATCH (:Material)-[r:HAS_PHASE]->(:CrystalPhase) WHERE r.paper_id IN $pids DELETE r
"""
DELETE_ORPHANS = """
MATCH (n:Entity) WHERE NOT n:Paper AND NOT (n)--() DELETE n RETURN count(*) AS deleted
"""


def upsert_nodes(label: str) -> str:
    return f"""
UNWIND $rows AS row
MERGE (n:Entity {{id: row.id}})
SET n += row.props
SET n:{_lbl(label)}
"""


def upsert_rels(rtype: str, src_label: str, tgt_label: str) -> str:
    return f"""
UNWIND $rows AS row
MATCH (a:{_lbl(src_label)} {{id: row.s}})
MATCH (b:{_lbl(tgt_label)} {{id: row.t}})
MERGE (a)-[r:{_rel(rtype)} {{paper_id: row.pid}}]->(b)
SET r += row.props
"""


# Stats / explore
STATS_NODES = "MATCH (n:Entity) UNWIND labels(n) AS l WITH l WHERE l <> 'Entity' RETURN l AS label, count(*) AS count"
STATS_RELS = "MATCH ()-[r]->() RETURN type(r) AS type, count(*) AS count"

EXPLORE = """
MATCH (n:Entity {id: $id})
OPTIONAL MATCH (n)-[r]-(m:Entity)
WHERE ($types IS NULL OR type(r) IN $types) AND ($labels IS NULL OR any(l IN labels(m) WHERE l IN $labels))
WITH n, r, m ORDER BY coalesce(r.confidence, 0) DESC LIMIT $limit
RETURN n AS node, [l IN labels(n) WHERE l <> 'Entity'][0] AS node_label,
       collect(CASE WHEN m IS NULL THEN NULL ELSE {
          rel: type(r), rel_props: properties(r), out: startNode(r) = n,
          other: m, other_label: [l IN labels(m) WHERE l <> 'Entity'][0]} END) AS edges
"""

SEARCH_FT = """
CALL db.index.fulltext.queryNodes('entity_name_ft', $q) YIELD node, score
WITH node, score WHERE ($labels IS NULL AND NOT node:ResearchFinding) OR any(l IN labels(node) WHERE l IN $labels)
RETURN node.id AS id, [l IN labels(node) WHERE l <> 'Entity'][0] AS label, node.name AS name, score
ORDER BY score DESC LIMIT $limit
"""
SEARCH_EXACT = """
MATCH (n:Entity) WHERE n.normalized IN $keys AND ($labels IS NULL OR any(l IN labels(n) WHERE l IN $labels))
RETURN n.id AS id, [l IN labels(n) WHERE l <> 'Entity'][0] AS label, n.name AS name, 10.0 AS score
LIMIT $limit
"""

# Graph retrieval: papers linked (1-2 hops) to entity nodes, with evidence chunk ids
PAPERS_FOR_NODES = """
UNWIND $ids AS nid
MATCH (x:Entity {id: nid})
CALL (x) {
  MATCH (p:Paper)-[r]->(x)
  RETURN p, r, null AS s, 1 AS hops
  UNION
  MATCH (p:Paper)-[:REPORTS]->(s:Sample)-[r]->(x)
  RETURN p, r, s, 2 AS hops
  UNION
  MATCH (p:Paper)-[:HAS_MEASUREMENT]->(:Measurement)-[r:UNDER_CONDITION]->(x)
  RETURN p, r, null AS s, 2 AS hops
}
RETURN nid AS node_id, p.id AS paper_id, type(r) AS rel, r.basis AS basis, r.chunk_id AS chunk_id,
       r.evidence AS evidence, s.name AS sample, hops
LIMIT $limit
"""

# Multi-hop pattern: samples having all requested relation types
SAMPLES_WITH_RELS = """
MATCH (p:Paper)-[:REPORTS]->(s:Sample)
WHERE all(t IN $types WHERE EXISTS { MATCH (s)-[r]->() WHERE type(r) = t })
MATCH (s)-[r]->(x) WHERE type(r) IN $types
RETURN p.id AS paper_id, s.id AS sample_id, s.name AS sample,
       collect({rel: type(r), name: x.name, chunk_id: coalesce(r.chunk_id, x.chunk_id), basis: r.basis}) AS links
LIMIT $limit
"""

# Named research queries (Section 15)
NAMED: dict[str, str] = {
    "papers_reporting_material": """
MATCH (p:Paper)-[r:MENTIONS_MATERIAL]->(m:Material)
WHERE m.normalized = $formula OR toLower(m.name) = toLower($formula)
OPTIONAL MATCH (p)-[:REPORTS]->(s:Sample)-[:CONTAINS]->(m)
WITH p ORDER BY p.excel_row
RETURN p.id AS paper_id, p.title AS title, p.doi AS doi, collect(DISTINCT s.name) AS samples,
       collect(DISTINCT r.chunk_id) AS evidence_chunks
LIMIT $limit""",
    "catalysts_by_synthesis": """
MATCH (p:Paper)-[u:USES_METHOD]->(sm:SynthesisMethod)
WHERE toLower(sm.name) CONTAINS toLower($method)
OPTIONAL MATCH (p)-[:REPORTS]->(s:Sample)-[r:PREPARED_USING]->(sm)
WITH p, sm ORDER BY p.excel_row
RETURN p.id AS paper_id, p.title AS title, p.doi AS doi, sm.name AS method,
       collect(DISTINCT s.name) AS samples_linked_in_same_clause,
       collect(DISTINCT coalesce(r.chunk_id, u.chunk_id)) AS evidence_chunks
LIMIT $limit""",
    "samples_with_nickel_sulfide": """
MATCH (p:Paper)-[:REPORTS]->(s:Sample)-[r:CONTAINS]->(m:Material {is_nickel_sulfide: true})
WITH p, s ORDER BY p.excel_row
RETURN p.id AS paper_id, p.title AS title, p.doi AS doi, s.name AS sample, s.role AS role,
       collect(DISTINCT m.name) AS nickel_sulfides, collect(DISTINCT r.chunk_id) AS evidence_chunks
LIMIT $limit""",
    "oer_at_current_density": """
MATCH (p:Paper)-[:HAS_MEASUREMENT]->(x:Measurement {measurement_type: 'overpotential'})
WHERE x.current_density = $current_density AND x.current_density_unit = $unit AND x.reaction = 'OER'
OPTIONAL MATCH (s:Sample)-[:HAS_MEASUREMENT]->(x)
RETURN p.id AS paper_id, p.title AS title, p.doi AS doi, coalesce(s.name, x.sample_label) AS sample,
       x.value AS value, x.unit AS unit, x.electrolyte AS electrolyte, x.ir_compensation AS ir_compensation,
       x.confidence AS confidence, [x.chunk_id] AS evidence_chunks
ORDER BY x.value LIMIT $limit""",
    "samples_in_electrolyte": """
MATCH (p:Paper)-[:HAS_MEASUREMENT]->(x:Measurement)-[:UNDER_CONDITION]->(c:ExperimentalCondition)
WHERE c.normalized = $electrolyte_key
OPTIONAL MATCH (s:Sample)-[:HAS_MEASUREMENT]->(x)
WITH p, c ORDER BY p.excel_row
RETURN p.id AS paper_id, p.title AS title, p.doi AS doi, collect(DISTINCT coalesce(s.name, x.sample_label)) AS samples,
       c.name AS electrolyte, collect(DISTINCT x.chunk_id) AS evidence_chunks
LIMIT $limit""",
    "papers_comparing_modified_unmodified": """
MATCH (p:Paper)-[:REPORTS]->(ref:Sample {role: 'reference'})
MATCH (p)-[:REPORTS]->(mod:Sample) WHERE mod.role IN ['modified', 'variant']
OPTIONAL MATCH (p)-[:HAS_FINDING]->(f:ResearchFinding {statement_type: 'reported_comparison'})
WITH p ORDER BY p.excel_row
RETURN p.id AS paper_id, p.title AS title, p.doi AS doi, collect(DISTINCT ref.name) AS reference_samples,
       collect(DISTINCT mod.name) AS modified_samples, collect(DISTINCT f.chunk_id) AS evidence_chunks
LIMIT $limit""",
    "materials_with_durability": """
MATCH (p:Paper)-[:HAS_MEASUREMENT]->(x:Measurement)
WHERE x.measurement_type IN ['stability_duration', 'stability_cycles']
OPTIONAL MATCH (s:Sample)-[:HAS_MEASUREMENT]->(x)
OPTIONAL MATCH (s)-[:CONTAINS]->(m:Material)
WITH p, s, x ORDER BY p.excel_row
RETURN p.id AS paper_id, p.title AS title, p.doi AS doi, coalesce(s.name, x.sample_label) AS sample,
       collect(DISTINCT m.name) AS materials, x.value AS value, x.unit AS unit, x.current_density AS current_density,
       x.electrolyte AS electrolyte, [x.chunk_id] AS evidence_chunks
LIMIT $limit""",
    "materials_and_methods": """
MATCH (p:Paper)-[:REPORTS]->(s:Sample)-[:CONTAINS]->(m:Material)
MATCH (s)-[r:PREPARED_USING]->(sm:SynthesisMethod)
RETURN m.name AS material, sm.name AS method, count(DISTINCT p) AS papers,
       collect(DISTINCT p.id)[..10] AS paper_ids, collect(DISTINCT r.chunk_id)[..10] AS evidence_chunks
ORDER BY papers DESC LIMIT $limit""",
    "papers_reporting_phase": """
MATCH (p:Paper)-[r:REPORTS_PHASE]->(ph:CrystalPhase)
WHERE ph.formula = $formula AND ($crystal_system IS NULL OR ph.crystal_system = $crystal_system)
WITH p ORDER BY p.excel_row
RETURN p.id AS paper_id, p.title AS title, p.doi AS doi, collect(DISTINCT ph.name) AS phases,
       collect(DISTINCT r.chunk_id) AS evidence_chunks
LIMIT $limit""",
}
