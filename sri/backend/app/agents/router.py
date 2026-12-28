"""Rule-based query classification and retrieval planning (no LLM cost).

Picks the smallest retrieval strategy that can answer the question.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from app.ingestion.entity_extractor import CD_RX, find_electrolytes, find_formulas

QUERY_TYPES = [
    "factual", "paper_discovery", "material_discovery", "synthesis_methodology", "numerical_measurement",
    "experimental_conditions", "comparative", "multi_hop", "durability", "unanswerable",
]

DOMAIN_RX = re.compile(
    r"\b(OER|HER|oxygen|hydrogen|evolution|catalys\w*|electro\w*|overpotential|tafel|sulfide|sulphide|nickel|"
    r"ni\d?|sample|phase|crystal|synthes\w*|hydrothermal|solvothermal|dop\w*|heterostruct\w*|composite|morpholog\w*|"
    r"stability|durab\w*|chrono\w*|koh|alkaline|seawater|paper|doi|study|studies|material|electrode|current density|"
    r"mA|LSV|EIS|ECSA|Cdl|impedance|reconstruct\w*|water splitting|electrolysis|ldh|mof|foam|xrd|jcpds|anneal\w*|"
    r"precursor|benchmark|ruo2|iro2|faradaic|vacanc\w*|interface|activity|performance)\b", re.I)

PATTERNS: dict[str, str] = {
    "comparative": r"\bcompar\w*|\bversus\b|\bvs\.?\b|\bbetter\b|\bbest\b|\blowest\b|\bhighest\b|\brank\w*|\bwhich .* (?:lower|higher|outperform)|\bdifference\b|\bacross (?:different )?papers\b",
    "durability": r"stabilit|durab|degrad|long[- ]term|chrono|\bhours?\b|\bcycles\b|reconstruct",
    "synthesis_methodology": r"synthes|prepar|fabricat|hydrothermal|solvothermal|electrodeposit|anneal|calcin|sulfid|method",
    "numerical_measurement": r"overpotential|tafel|η|\bmv\b|ma ?/?\s?cm|current density|\bcdl\b|ecsa|resistance|\brct\b|faradaic|how (?:much|low|high)|value",
    "experimental_conditions": r"electrolyte|\bkoh\b|\bnaoh\b|\bph\b|temperature|reference electrode|ir[- ]?(?:correct|compens)|scan rate|condition|tested in|measured in",
    "paper_discovery": r"\bpapers?\b|\bstud(?:y|ies)\b|\barticles?\b|\bpublications?\b|\bdoi\b|\bwho\b|\blist\b|\bfind\b",
    "material_discovery": r"\bwhich (?:materials?|catalysts?|samples?)\b|\bmaterials?\b|\bcatalysts?\b|\bcompositions?\b|\bphases?\b|\bdopants?\b",
    "multi_hop": r"\brelat\w*|\bconnect\w*|\bcorrelat\w*|\binfluence\w*|\beffect of\b|\bhow (?:does|do) .* (?:affect|influence)|\band\b.*\band\b.*\b(?:related|linked)\b",
}


@dataclass
class QueryPlan:
    query_type: str
    secondary_types: list[str]
    strategies: list[str]  # vector, keyword, graph, measurement
    weights: dict[str, float]
    top_k: int
    retrieval_k: int
    max_per_paper: int
    complexity: str  # simple|moderate|complex
    needs_decomposition: bool
    entities: dict[str, list[str]] = field(default_factory=dict)
    current_density: tuple[float, str] | None = None
    electrolyte: str | None = None
    reasons: list[str] = field(default_factory=list)


def analyze(question: str, retrieval_k: int = 20, rerank_k: int = 8) -> QueryPlan:
    q = question.strip()
    scores = {t: len(re.findall(rx, q, re.I)) for t, rx in PATTERNS.items()}
    formulas = [f for f, _ in find_formulas(q)]
    els = find_electrolytes(q)
    if not els and re.search(r"\balkaline\b", q, re.I):
        els = ["alkaline"]
    cd = None
    m = CD_RX.search(q) or re.search(r"(\d+(?:\.\d+)?)\s*(mA|A)\s*/?\s*cm", q, re.I)
    if m:
        cd = (float(m.group(1)), "A cm-2" if m.group(2).lower() == "a" else "mA cm-2")
    doi = re.findall(r"10\.\d{4,9}/\S+", q)
    reasons: list[str] = []

    if not DOMAIN_RX.search(q) and not formulas and not doi:
        return QueryPlan("unanswerable", [], [], {}, 0, 0, 0, "simple", False,
                         reasons=["no scientific/dataset vocabulary detected"])

    if scores["multi_hop"] and (scores["synthesis_methodology"] + scores["numerical_measurement"]
                                + scores["durability"] + scores["material_discovery"]) >= 2:
        qtype = "multi_hop"
    elif scores["durability"]:
        qtype = "durability"
    elif scores["comparative"]:
        qtype = "comparative"
    elif scores["numerical_measurement"] and (cd or formulas):
        qtype = "numerical_measurement"
    elif scores["synthesis_methodology"]:
        qtype = "synthesis_methodology"
    elif scores["experimental_conditions"]:
        qtype = "experimental_conditions"
    elif scores["numerical_measurement"]:
        qtype = "numerical_measurement"
    elif doi or scores["paper_discovery"]:
        qtype = "paper_discovery"
    elif scores["material_discovery"]:
        qtype = "material_discovery"
    else:
        qtype = "factual"
    secondary = [t for t, v in sorted(scores.items(), key=lambda x: -x[1]) if v and t != qtype][:3]

    S: dict[str, tuple[list[str], dict[str, float], int, int, str]] = {
        # strategies, weights, top_k, max_per_paper, complexity
        "factual": (["vector", "keyword"], {"vector": 1.0, "keyword": 1.0}, 6, 4, "simple"),
        "paper_discovery": (["vector", "keyword", "graph"], {"vector": 1.0, "keyword": 1.0, "graph": 0.8}, 10, 2, "moderate"),
        "material_discovery": (["graph", "keyword", "vector"], {"graph": 1.2, "keyword": 1.0, "vector": 0.8}, 10, 2, "moderate"),
        "synthesis_methodology": (["graph", "keyword", "vector"], {"graph": 1.2, "keyword": 1.0, "vector": 0.8}, 10, 2, "moderate"),
        "numerical_measurement": (["vector", "keyword", "measurement"], {"vector": 1.0, "keyword": 1.1, "measurement": 1.3}, 8, 3, "moderate"),
        "experimental_conditions": (["vector", "keyword", "graph"], {"vector": 1.0, "keyword": 1.0, "graph": 0.7}, 8, 3, "moderate"),
        "comparative": (["vector", "keyword", "graph", "measurement"], {"vector": 1.0, "keyword": 1.0, "graph": 0.9, "measurement": 1.2}, 12, 2, "complex"),
        "durability": (["graph", "vector", "keyword", "measurement"], {"graph": 1.0, "vector": 1.0, "keyword": 0.9, "measurement": 1.1}, 10, 2, "moderate"),
        "multi_hop": (["graph", "vector", "keyword"], {"graph": 1.3, "vector": 1.0, "keyword": 0.8}, 12, 2, "complex"),
    }
    strategies, weights, top_k, mpp, complexity = S[qtype]
    strategies = list(strategies)
    weights = dict(weights)
    if formulas and qtype == "factual":
        strategies.append("graph")
        weights["graph"] = 0.7
        reasons.append("chemical formula present → graph lookup added")
    if doi:
        weights["keyword"] = weights.get("keyword", 1.0) + 0.5
        reasons.append("DOI present → keyword weight raised")
    if scores["numerical_measurement"] and "measurement" not in strategies and (cd or formulas):
        strategies.append("measurement")
        weights["measurement"] = 1.0
    reasons.append(f"classified as {qtype} (signals: {', '.join(f'{k}={v}' for k, v in scores.items() if v) or 'none'})")
    if qtype == "durability" and scores["comparative"]:
        top_k, complexity = 12, "complex"
    top_k = max(top_k, rerank_k) if complexity == "complex" else min(top_k, max(rerank_k, top_k))
    return QueryPlan(
        query_type=qtype, secondary_types=secondary, strategies=strategies, weights=weights, top_k=top_k,
        retrieval_k=retrieval_k if complexity != "complex" else int(retrieval_k * 1.5), max_per_paper=mpp,
        complexity=complexity, needs_decomposition=complexity == "complex" and len(q.split()) > 12,
        entities={"formulas": formulas, "electrolytes": els, "dois": doi}, current_density=cd,
        electrolyte=els[0] if els else None, reasons=reasons,
    )
