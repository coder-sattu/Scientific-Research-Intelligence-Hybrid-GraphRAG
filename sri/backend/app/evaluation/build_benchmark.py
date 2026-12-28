"""Generate a silver-standard benchmark from the ingested dataset.

Ground truth = paper ids derived from the source records (titles, DOIs,
unique sample labels, extracted entities). Deterministic (seeded).
These are silver labels: useful for comparing retrieval configurations,
not a substitute for expert-annotated relevance judgements.

Run:  python -m app.evaluation.build_benchmark
"""
from __future__ import annotations

import json
import random
import re
from collections import defaultdict
from pathlib import Path

from sqlalchemy import select

from app.models.database import init_db, session_scope
from app.models.measurement import Measurement
from app.models.paper import Paper, PaperEntity, Relation

OUT = Path(__file__).with_name("benchmark_questions.json")
UNANSWERABLE = [
    "What is the OER overpotential of LaCoO3 perovskite in 0.5 M H2SO4 at 10 mA cm-2?",
    "Which lithium-ion battery cathode materials were tested at 5C rate?",
    "What is the photoluminescence quantum yield of CsPbBr3 nanocrystals?",
    "Which papers report the CO2 reduction Faradaic efficiency of copper nanowires to ethylene?",
    "What is the tensile strength of graphene-reinforced aluminium composites?",
    "Who won the 2022 FIFA World Cup?",
]


def _ok_label(lbl: str) -> bool:
    return 3 <= len(lbl) <= 40 and bool(re.search(r"[A-Z]", lbl)) and lbl not in ("NF", "RuO2", "IrO2", "Pt/C")


def build(seed: int = 42, per_cat: int = 8) -> list[dict]:
    init_db()
    rnd = random.Random(seed)
    qs: list[dict] = []
    with session_scope() as s:
        papers = {p.paper_id: p for p in s.execute(select(Paper)).scalars()}
        ents = s.execute(select(PaperEntity)).scalars().all()
        rels = s.execute(select(Relation)).scalars().all()
        meas = s.execute(select(Measurement)).scalars().all()
    pids = sorted(papers)
    mname = {e.entity_id.removeprefix("SYN:"): e.name for e in ents if e.entity_type == "SynthesisMethod"}

    # label -> papers (uniqueness)
    label_papers: dict[str, set[str]] = defaultdict(set)
    for e in ents:
        if e.entity_type == "Sample":
            label_papers[e.name.lower()].add(e.paper_id)
    unique_labels = {k for k, v in label_papers.items() if len(v) == 1}

    def add(cat: str, q: str, gt: list[str], **extra):
        qs.append({"id": f"{cat}-{len([x for x in qs if x['category'] == cat]) + 1}", "category": cat,
                   "question": q, "relevant_paper_ids": sorted(set(gt)), **extra})

    # 1 direct factual (title)
    for pid in rnd.sample(pids, per_cat):
        add("direct_factual", f"Which samples and catalysts were studied in the paper \"{papers[pid].title}\"?", [pid])
    # 2 paper discovery (DOI + topic)
    for pid in rnd.sample(pids, per_cat // 2):
        if papers[pid].doi and not papers[pid].duplicate_doi:
            add("paper_discovery", f"What does the paper with DOI {papers[pid].doi} report about OER activity?", [pid])
    topic_p = defaultdict(set)
    for e in ents:
        if e.entity_type == "ResearchTopic":
            topic_p[e.name].add(e.paper_id)
    for t in ("seawater electrolysis", "urea oxidation", "AEM water electrolysis", "methanol oxidation"):
        if 0 < len(topic_p.get(t, ())) <= 25:
            add("paper_discovery", f"Which papers study {t} with nickel sulfide based catalysts?", list(topic_p[t]))
    # 3 composition / phases (rare phases)
    phase_p = defaultdict(set)
    for r in rels:
        if r.rel_type == "REPORTS_PHASE":
            phase_p[r.target_id].add(r.paper_id)
    rare = [k for k, v in phase_p.items() if 1 <= len(v) <= 4 and "|" in k and k.split("|")[1]]
    for k in rnd.sample(sorted(rare), min(per_cat, len(rare))):
        formula, system = k.removeprefix("PH:").split("|")[:2]
        add("chemical_composition", f"Which papers report {system} {formula} as a crystal phase?", list(phase_p[k]),
            phase=k)
    # 4 synthesis
    meth_mat = defaultdict(set)
    contains = defaultdict(set)
    for r in rels:
        if r.rel_type == "CONTAINS":
            contains[r.source_id].add(r.target_id.removeprefix("MAT:"))
    for r in rels:
        if r.rel_type == "PREPARED_USING":
            for m in contains.get(r.source_id, ()):
                meth_mat[(r.target_id.removeprefix("SYN:"), m)].add(r.paper_id)
    cands = sorted(k for k, v in meth_mat.items() if 1 <= len(v) <= 5)
    for meth, mat in rnd.sample(cands, min(per_cat, len(cands))):
        add("synthesis_methodology", f"Which {mat} samples were prepared using {mname.get(meth, meth)} synthesis?",
            list(meth_mat[(meth, mat)]))
    # 5 numerical (unique labels)
    numer = [m for m in meas if m.measurement_type == "overpotential" and m.sample_label and m.current_density
             and m.confidence >= 0.7 and m.sample_label.lower() in unique_labels and _ok_label(m.sample_label)
             and m.reaction == "OER"]
    for m in rnd.sample(numer, min(per_cat, len(numer))):
        add("numerical_measurement",
            f"What OER overpotential was reported for {m.sample_label} at {m.current_density:g} mA cm-2?",
            [m.paper_id], expected_value=m.value_text, expected_unit=m.unit)
    # 6 experimental conditions
    with_cond = sorted({(m.sample_label, m.paper_id) for m in numer})
    for lbl, pid in rnd.sample(with_cond, min(per_cat, len(with_cond))):
        add("experimental_conditions",
            f"Under what electrolyte, reference electrode and iR-correction conditions was {lbl} tested for OER?", [pid])
    # 7 comparative (reference vs modified in one paper)
    roles = defaultdict(lambda: defaultdict(list))
    for e in ents:
        if e.entity_type == "Sample" and e.name.lower() in unique_labels and _ok_label(e.name):
            roles[e.paper_id][(e.properties or {}).get("role")].append(e.name)
    comp = sorted(pid for pid, r in roles.items() if r.get("modified") and r.get("reference"))
    for pid in rnd.sample(comp, min(per_cat, len(comp))):
        r = roles[pid]
        add("comparative", f"Compare the OER performance of {r['modified'][0]} with the reference {r['reference'][0]}.",
            [pid])
    # 8 multi-hop: method + material + durability
    dur_s = {m.sample_id for m in meas if m.measurement_type.startswith("stability") and m.sample_id}
    mh = defaultdict(set)
    for r in rels:
        if r.rel_type == "PREPARED_USING" and r.source_id in dur_s:
            for mat in contains.get(r.source_id, ()):
                mh[(r.target_id.removeprefix("SYN:"), mat)].add(r.paper_id)
    mhc = sorted(k for k, v in mh.items() if 1 <= len(v) <= 4)
    for meth, mat in rnd.sample(mhc, min(per_cat, len(mhc))):
        add("multi_hop", f"Which {mname.get(meth, meth)}-prepared catalysts containing {mat} underwent long-term stability testing, "
                         f"and how did they perform?", list(mh[(meth, mat)]))
    # 9 durability
    dur = [m for m in meas if m.measurement_type == "stability_duration" and m.sample_label
           and m.sample_label.lower() in unique_labels and _ok_label(m.sample_label)]
    for m in rnd.sample(dur, min(per_cat, len(dur))):
        add("durability", f"How long was the stability test for {m.sample_label} and at what current density?",
            [m.paper_id], expected_value=m.value_text, expected_unit=m.unit)
    # 10 unanswerable
    for q in UNANSWERABLE:
        add("unanswerable", q, [])
    return qs


if __name__ == "__main__":
    qs = build()
    OUT.write_text(json.dumps(qs, indent=1, ensure_ascii=False), encoding="utf-8")
    from collections import Counter
    print(f"wrote {len(qs)} questions to {OUT}: {dict(Counter(q['category'] for q in qs))}")
