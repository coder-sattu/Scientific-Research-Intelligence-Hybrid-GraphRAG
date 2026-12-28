"""Deterministic (rule-based) scientific entity and measurement extraction.

Principles
- Only extract what the text states; absence of a match is not evidence of absence.
- Every entity keeps section, source column, clause text and method.
- Values are attributed to a sample only when its label appears in the same clause.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from app.ingestion.chunker import ChunkData, extract_locations, extract_refs
from app.ingestion.normalizer import PaperRecord, compact_key, search_normalize, stable_id

ELEMENTS = set("""H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr
Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re
Os Ir Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U Np Pu""".split())
FORMULA_STOP = {"CV", "CP", "CA", "SI", "NF", "CC", "ICP", "PB", "NS", "PS", "NC", "CN", "NP", "NW", "CF", "CFP",
                "SS", "OCV", "BN", "HF", "NB", "CS", "PC", "SC", "NO", "IS", "IN", "AS", "AT", "BE", "HE", "HI",
                "OH", "CO", "SN", "PN", "BI", "NI", "SO", "HO", "PO", "INS", "CNS", "NiF", "NO3", "SO4", "NH4",
                "PO4", "CO3", "II", "III", "IV", "VI", "VII", "VIII", "IX", "XI", "NOx", "CH3", "CN-"}
REAGENT_ELEMENTS = {"Na", "K", "Li", "Cl", "Br", "I", "F", "Cs", "Rb"}
REAGENTS = {"H2O", "O2", "H2", "CO2", "H2O2", "H2SO4", "HCl", "HNO3", "KOH", "NaOH", "LiOH", "N2", "Ar", "N2H4",
            "CH3OH", "C2H5OH", "NH3", "CS2", "H2S", "SO2", "NaBH4", "NH4F", "C2H6O", "CH4N2S", "CH4N2O"}
SUBS = str.maketrans("₀₁₂₃₄₅₆₇₈₉ₓᵧδ", "0123456789xyδ")
FORMULA_RX = re.compile(r"(?<![A-Za-z0-9])((?:[A-Z][a-z]?(?:[0-9₀-₉.]+|[xyₓδ](?![a-z]))?){1,8})(?![a-z])")
TOKEN_RX = re.compile(r"[A-Z][a-z]?")

NIS_PHASES = {"NiS", "NiS2", "Ni3S2", "Ni3S4", "Ni7S6", "Ni9S8", "Ni17S18", "NixSy", "Ni1-xS"}
CRYSTAL_SYSTEMS = r"hexagonal|cubic|orthorhombic|rhombohedral|trigonal|monoclinic|tetragonal|triclinic|pyrite[- ]type|pyrite|millerite|heazlewoodite|polydymite|vaesite|godlevskite|spinel|amorphous"
CARD_RX = re.compile(r"(JCPDS|PDF|ICSD|COD)\s*(?:card)?\s*(?:#|No\.?|:)?\s*([0-9]{2,3}[-–][0-9]{3,4}(?:[-–][0-9]{3,4})?|[0-9]{4,7})", re.I)

SYNTHESIS = {
    "hydrothermal": r"hydrotherm",
    "solvothermal": r"solvotherm",
    "electrodeposition": r"electrodeposit|electro-deposit|electrochemical deposition|electroplat",
    "sulfidation": r"sulfid(?:ation|ized|isation)|sulfuri[sz]ation|sulfuri[sz]ed|sulphid",
    "phosphorization": r"phosphori[sz]|phosphid(?:ation|ized)|phosphat(?:ion|ed)\b",
    "selenization": r"seleni[sz]ation|seleni[sz]ed",
    "calcination/annealing": r"calcin|anneal|pyroly",
    "chemical vapor deposition": r"chemical vapou?r deposition|\bCVD\b",
    "precipitation": r"co-?precipitat|precipitation",
    "ball milling": r"ball[- ]mill",
    "microwave-assisted synthesis": r"microwave",
    "sol-gel": r"sol[- ]gel",
    "ion exchange": r"ion[- ]exchange|cation exchange|anion exchange",
    "electrospinning": r"electrospin",
    "wet-chemical synthesis": r"wet[- ]chemical",
    "ultrasonic/sonochemical": r"sonochem|ultrasonic(?:ation|ally)? (?:synthes|treat|mix)",
    "chemical bath deposition": r"chemical bath",
    "corrosion/etching": r"corrosion engineer|etch(?:ing|ed)",
    "electrochemical activation/reconstruction": r"electrochemical(?:ly)? (?:activat|reconstruct|oxidat)",
    "impregnation": r"impregnat",
    "spray coating": r"spray[- ]coat",
    "drop-casting": r"drop[- ]cast",
    "thermal decomposition": r"thermal decomposition",
    "molten salt": r"molten[- ]salt",
    "plasma treatment": r"plasma",
    "laser ablation": r"laser",
}
MORPHOLOGY = {
    "nanosheets": r"nano-?sheets?", "nanowires": r"nano-?wires?", "nanorods": r"nano-?rods?",
    "nanoparticles": r"nano-?particles?", "nanoflowers": r"nano-?flowers?|flower-like",
    "nanotubes": r"nano-?tubes?(?! ?\()", "nanoplates": r"nano-?plates?|plate-like", "nanoneedles": r"needle-like|nano-?needles?",
    "nanoarrays": r"nano-?arrays?|array", "nanocubes": r"nano-?cubes?", "nanospheres": r"nano-?spheres?|micro-?spheres?|spherical",
    "core-shell": r"core[-–@ ]shell", "hollow": r"hollow", "porous": r"porous|sponge-like",
    "hierarchical": r"hierarch", "dendritic": r"dendrit", "amorphous": r"amorphous",
    "nanoflakes": r"nano-?flakes?|flake-like", "nanocrystals": r"nano-?crystals?",
}
COMPONENTS = {
    "carbon nanotubes": (r"\bCNTs?\b|carbon nanotubes?|MWCNT", "composite_component"),
    "graphene": (r"\bgraphene\b", "composite_component"),
    "reduced graphene oxide": (r"\brGO\b|reduced graphene oxide", "composite_component"),
    "MXene": (r"MXene|Ti3C2", "composite_component"),
    "layered double hydroxide": (r"\bLDHs?\b|layered double hydroxide", "composite_component"),
    "metal-organic framework": (r"\bMOFs?\b|metal[- ]organic framework", "composite_component"),
    "oxyhydroxide": (r"oxyhydroxide|OOH\b", "composite_component"),
    "nitrogen-doped carbon": (r"N-doped carbon|nitrogen-doped carbon|\bNC\b", "composite_component"),
    "Prussian blue analogue": (r"Prussian blue|\bPBAs?\b", "composite_component"),
    "nickel foam": (r"\bNF\b|nickel foam|Ni foam", "support_substrate"),
    "carbon cloth": (r"carbon cloth|\bCC\b", "support_substrate"),
    "carbon paper": (r"carbon paper|\bCFP\b|\bCP\b(?= substrate)", "support_substrate"),
    "iron foam": (r"iron foam|Fe foam", "support_substrate"),
    "copper foam": (r"copper foam|Cu foam", "support_substrate"),
    "titanium mesh": (r"Ti mesh|titanium mesh", "support_substrate"),
    "stainless steel": (r"stainless steel", "support_substrate"),
    "glassy carbon electrode": (r"glassy carbon|\bGCE\b", "support_substrate"),
    "NiFe foam": (r"NiFe foam|nickel[- ]iron foam", "support_substrate"),
}
TOPICS = {
    "oxygen evolution reaction": r"\bOER\b|oxygen evolution",
    "hydrogen evolution reaction": r"\bHER\b|hydrogen evolution",
    "overall water splitting": r"overall water splitting|full[- ]cell|two-electrode|bifunctional",
    "seawater electrolysis": r"seawater|saline",
    "AEM water electrolysis": r"AEMWE|anion[- ]exchange membrane",
    "urea oxidation": r"urea oxidation|\bUOR\b",
    "methanol oxidation": r"methanol",
    "hydrazine oxidation": r"hydrazine",
    "industrial current density": r"industrial|1 ?A cm|ampere-level|large current",
    "surface reconstruction": r"reconstruct",
    "vacancy engineering": r"vacanc",
    "heterostructure engineering": r"heterostruct|heterojunction|heterointerface",
    "DFT calculations": r"\bDFT\b|density functional",
    "photo-assisted electrocatalysis": r"photo(?:electro|catal|-assisted)|light-assisted",
}
INTERPRETATION_RX = re.compile(
    r"\bauthors?\s+(?:attribute|infer|interpret|link|propose|suggest|argue|claim|ascribe|conclude|relate)\w*"
    r"|\b(?:attributed|ascribed|interpreted|proposed|suggested)\s+(?:to|as)\b", re.I)


# Helpers
def ascii_formula(s: str) -> str:
    return s.translate(SUBS).replace("–", "-")


def is_formula(tok: str) -> bool:
    t = ascii_formula(tok)
    if t.upper() in FORMULA_STOP or t in FORMULA_STOP or len(t) < 2:
        return False
    parts = TOKEN_RX.findall(t)
    if not parts or any(p not in ELEMENTS for p in parts):
        return False
    rebuilt = re.sub(r"[0-9.xyδ]", "", t)
    if "".join(parts) != rebuilt:
        return False
    has_count = bool(re.search(r"[0-9xyδ]", t))
    if len(parts) == 1:
        return False  # bare element/ion
    if not has_count and t.isupper() and len(parts) > 2:
        return False  # likely acronym
    return True


def find_formulas(text: str) -> list[tuple[str, int]]:
    out = []
    for m in FORMULA_RX.finditer(text):
        tok = m.group(1).rstrip(".")
        nxt = text[m.end(1): m.end(1) + 2]
        prv = text[m.start(1) - 1: m.start(1)] if m.start(1) else ""
        if nxt[:1] in ("+", "⁺") or (nxt[:1] in ("−", "⁻") and not nxt[1:2].isalnum()):
            continue  # ion charge
        if nxt[:1] == "/" and nxt[1:2].islower():
            continue  # space group
        if prv == "(" and nxt[:1] == ")" and len(TOKEN_RX.findall(tok)) <= 2 and re.search(r"\d", tok) and tok in FORMULA_STOP:
            continue
        if is_formula(tok):
            out.append((ascii_formula(tok), m.start(1)))
    return out


def formula_class(f: str) -> str:
    """Material (catalyst-relevant) vs ChemicalCompound (reagent/precursor/electrolyte)."""
    els = set(TOKEN_RX.findall(f))
    if f in REAGENTS or els & REAGENT_ELEMENTS or "NO3" in f or re.search(r"SO4|NH4|\(OAc\)|CH3COO", f):
        return "ChemicalCompound"
    return "Material"


def is_nickel_sulfide(f: str) -> bool:
    parts = set(TOKEN_RX.findall(f))
    return parts == {"Ni", "S"}


def split_clauses(text: str) -> list[tuple[int, int]]:
    """Clause spans split on newline, ';' and sentence ends (outside brackets)."""
    spans, depth, start = [], 0, 0
    i, n = 0, len(text)
    while i < n:
        ch = text[i]
        if ch in "([":
            depth += 1
        elif ch in ")]":
            depth = max(0, depth - 1)
        cut = False
        if ch == "\n":
            cut = True
        elif depth == 0 and ch == ";":
            cut = True
        elif depth == 0 and ch == "." and i + 2 < n and text[i + 1] == " " and (text[i + 2].isupper() or text[i + 2] in "“\"-"):
            prev = text[max(0, i - 4):i]
            if not re.search(r"(Fig|Ref|No|vs|pp|p|ca|al|eq|Eq|approx)$", prev):
                cut = True
        if cut:
            if text[start:i].strip():
                spans.append((start, i))
            start = i + 1
        i += 1
    if text[start:].strip():
        spans.append((start, n))
    return spans


def sentence_of(text: str, pos: int) -> tuple[int, int]:
    s = max(text.rfind(". ", 0, pos + 1), text.rfind("\n", 0, pos + 1))
    e_candidates = [x for x in (text.find(". ", pos), text.find("\n", pos)) if x != -1]
    e = min(e_candidates) if e_candidates else len(text)
    return (s + 1 if s >= 0 else 0, e)


# Data classes
@dataclass
class Entity:
    type: str
    id: str
    name: str
    normalized: str
    props: dict[str, Any] = field(default_factory=dict)
    section: str | None = None
    source_column: str | None = None
    source_text: str | None = None
    chunk_id: str | None = None
    method: str = "rule"
    confidence: float = 0.8


@dataclass
class Mention:
    entity_id: str
    entity_type: str
    section: str
    source_column: str
    start: int  # within field text
    end: int
    clause: str


@dataclass
class SampleInfo:
    id: str
    label: str
    key: str
    role: str
    description: str
    aliases: list[str]
    source_column: str
    start: int


@dataclass
class PaperConditions:
    electrolytes: list[str]
    reference_electrodes: list[str]
    ir: str | None
    ph: str | None
    temperature: str | None
    scan_rate: str | None
    source_text: str


@dataclass
class MeasurementData:
    measurement_id: str
    paper_id: str
    sample_label: str | None
    sample_id: str | None
    measurement_type: str
    reaction: str | None
    value: float
    value_text: str
    unit: str
    current_density: float | None
    current_density_unit: str | None
    electrolyte: str | None
    ph: str | None
    temperature: str | None
    reference_electrode: str | None
    ir_compensation: str | None
    method: str | None
    condition_source: dict[str, str]
    evidence_refs: list[str]
    locations: list[str]
    source_text: str
    section: str
    source_column: str
    excel_row: int
    chunk_id: str | None
    extraction_method: str = "rule"
    confidence: float = 0.75


@dataclass
class PaperExtraction:
    paper_id: str
    entities: dict[str, Entity] = field(default_factory=dict)
    mentions: list[Mention] = field(default_factory=list)
    samples: list[SampleInfo] = field(default_factory=list)
    measurements: list[MeasurementData] = field(default_factory=list)
    conditions: PaperConditions | None = None
    doping_reported: bool | None = None
    notes: list[str] = field(default_factory=list)

    def add(self, e: Entity) -> Entity:
        if e.id in self.entities:
            cur = self.entities[e.id]
            cur.confidence = max(cur.confidence, e.confidence)
            for k, v in e.props.items():
                cur.props.setdefault(k, v)
            return cur
        self.entities[e.id] = e
        return e


# Samples
_GENERIC_WORDS = {"author", "authors", "prepared", "samples", "sample", "commercial", "benchmarks", "benchmark",
                  "controls", "control", "other", "literature", "catalysts", "comparison", "reference", "materials",
                  "the", "and", "all", "no", "not", "only", "none", "both", "these", "this", "three", "two",
                  "electrodes", "supported", "author-prepared", "authors-prepared", "authors’", "authors'"}


_PLURAL_GENERIC = re.compile(r"\b(controls|samples|series|catalysts|materials|comparators|electrodes|variants|"
                             r"comparisons|values|tests?|tested|reported|shown|used|cells)\b|\bbenchmark$", re.I)
_UNIT_IN_LABEL = re.compile(r"\b(mg|cm|mA|mV|M KOH|°C|wt%|mmol|mL|min|h)\b|cm[−\-⁻]")


def _label_like(s: str) -> bool:
    s = s.strip().strip("*").strip()
    if not s or len(s) > 70 or len(s) < 2:
        return False
    if re.match(r"^(no|not|none|n/a|unclear|other|literature|all|both|this|these|values|samples?)\b", s, re.I):
        return False
    if _PLURAL_GENERIC.search(s) or _UNIT_IN_LABEL.search(s):
        return False
    if s[0].islower() and not re.match(r"^[a-z]{1,2}[-–]", s):
        return False
    words = re.findall(r"[A-Za-z’'\-]+", s)
    lower_words = [w for w in words if w.islower() and len(w) > 2]
    if len(lower_words) > 1 and not find_formulas(s):
        return False
    if len(lower_words) > 2:
        return False
    if all(w.lower() in _GENERIC_WORDS for w in words if w):
        return False
    return bool(re.search(r"[A-Z0-9@]", s))


ROLE_RULES = [
    ("benchmark", r"benchmark|commercial"),
    ("substrate", r"substrate|bare (?:NF|nickel foam|CC|carbon)|current collector"),
    ("precursor", r"precursor|intermediate|template"),
    ("reference", r"\breference\b|unmodified|\bcontrol\b|pristine|undoped|\bbare\b|parent"),
    ("modified", r"optimi[sz]ed|best|combined|principal|composite|doped|modified|heterostructure|target|main catalyst|champion"),
    ("variant", r"variant|formulation|series|ratio|loading"),
]


def classify_role(desc: str) -> str:
    """Role = earliest role keyword in the description."""
    best: tuple[int, str] | None = None
    for role, rx in ROLE_RULES:
        m = re.search(rx, desc, re.I)
        if m and (best is None or m.start() < best[0]):
            best = (m.start(), role)
    return best[1] if best else "sample"


_QUALIFIER = re.compile(r"^(?:commercial|bare|pristine|pure|benchmark|authors?[’']?[- ]prepared|author-prepared)\s+", re.I)
_PAREN_TAIL = re.compile(r"\s*\(([^()]*)\)\s*$")


def _expand_labels(head: str) -> list[str]:
    head = _QUALIFIER.sub("", head.strip())
    parts = [p.strip(" *`") for p in re.split(r",\s*|\s+and\s+|\s*&\s*", head) if p.strip(" *`")]
    out: list[str] = []
    for p in parts:
        if out and re.match(r"^[-–]\s?\w{1,4}$", p):
            base = re.sub(r"[-–]\w{1,4}$", "", out[-1])
            out.append(base + p.replace("–", "-").replace(" ", ""))
        else:
            out.append(p)
    return [o for o in out if _label_like(o)]


def extract_samples(paper: PaperRecord) -> list[SampleInfo]:
    f = paper.field_for("sample_inventory")
    if not f:
        return []
    text = f.text
    samples: dict[str, SampleInfo] = {}
    last_added: list[SampleInfo] = []
    for s, e in split_clauses(text):
        seg = text[s:e]
        body = re.sub(r"^\s*[-•*]\s*", "", seg)
        offset = s + (len(seg) - len(body))
        # strip generic lead-in "Author-prepared ...:"
        m = re.match(r"^([^:]{3,60}):\s*(.+)$", body, re.S)
        if m and not _label_like(m.group(1)):
            offset += m.start(2)
            body = m.group(2)
        head, desc = None, ""
        tail_alias: list[str] = []
        for delim in (r":\s", r"\s[—–]\s", r"\s-\s", r",\s"):
            mm = re.search(delim, body)
            if mm and mm.start() > 0:
                cand = body[: mm.start()]
                pm = _PAREN_TAIL.search(cand)
                if pm and not re.fullmatch(r"\d+(?:\.\d+)?|[a-z]|\d:\d", pm.group(1)):
                    inner = re.sub(r"^(?:also\s+(?:written|labell?ed|called|denoted)|=|i\.e\.,?)\s*", "", pm.group(1), flags=re.I)
                    tail_alias = [a.strip() for a in re.split(r";\s*", inner) if _label_like(a.strip())]
                    cand = cand[: pm.start()]
                if _expand_labels(cand):
                    head, desc = cand, body[mm.end():]
                    break
        if head is None:
            # continuation clause: extend previous samples' description/role
            for smp in last_added:
                smp.description = (smp.description + "; " + body.strip())[:500]
                if smp.role == "sample":
                    smp.role = classify_role(body)
            continue
        last_added = []
        aliases = tail_alias + re.findall(r"also (?:written|called|denoted|labell?ed)\s+([^)\];,]+)", body, re.I)
        role = classify_role(head + " " + desc if _QUALIFIER.match(head.strip()) else desc)
        for lab in _expand_labels(head):
            key = compact_key(lab)
            if not key or key in samples:
                continue
            last_added.append(SampleInfo(
                id=stable_id("S", paper.paper_id, key), label=lab.strip(), key=key, role=role,
                description=desc.strip()[:500], aliases=[a.strip() for a in aliases][:4],
                source_column=f.source_column, start=offset,
            ))
            samples[key] = last_added[-1]
    return list(samples.values())


def match_samples(text: str, samples: list[SampleInfo]) -> list[tuple[SampleInfo, int]]:
    """Find sample labels in text (longest first, non-overlapping)."""
    norm = search_normalize(text)
    found: list[tuple[SampleInfo, int, int]] = []
    cands: list[tuple[str, SampleInfo]] = []
    for smp in samples:
        for name in [smp.label, *smp.aliases]:
            n = search_normalize(name).strip()
            if len(n) >= 2:
                cands.append((n, smp))
    cands.sort(key=lambda x: -len(x[0]))
    taken: list[tuple[int, int]] = []
    for n, smp in cands:
        for m in re.finditer(re.escape(n), norm):
            a, b = m.start(), m.end()
            # boundary checks
            if a > 0 and (norm[a - 1].isalnum() or norm[a - 1] in "@/-"):
                continue
            if b < len(norm) and (norm[b].isalnum() or (norm[b] in "@/-" and b + 1 < len(norm) and norm[b + 1].isalnum())):
                continue
            if any(not (b <= x or a >= y) for x, y in taken):
                continue
            taken.append((a, b))
            found.append((smp, a, b))
    found.sort(key=lambda x: x[1])
    return [(s, a) for s, a, _ in found]


# Conditions
ELECTROLYTE_RX = re.compile(
    r"(\d+(?:\.\d+)?)\s*(M|mol\s*L[−\-–]1|mol\s*L⁻¹|mol/L)\s*(KOH|NaOH|H2SO4|H₂SO₄|PBS|K2CO3|KHCO3|LiOH|HClO4|Na2SO4)"
    r"(?:\s*\+\s*(\d+(?:\.\d+)?)\s*M\s*(NaCl|urea|methanol|CH3OH|N2H4|hydrazine))?"
    r"|(alkaline (?:simulated |natural |real )?seawater|simulated seawater|natural seawater|seawater)", re.I)
REF_ELECTRODE_RX = re.compile(r"Hg/HgO|Ag/AgCl|saturated calomel|\bSCE\b|Hg/Hg2SO4|reversible hydrogen electrode", re.I)
IR_RX = re.compile(
    r"(\d{1,3})\s*%\s*iR|iR[- ](?:corrected|compensated|correction|compensation)|without iR|no iR|not iR[- ]corrected|iR[^.;]{0,40}not (?:reported|specified|stated)",
    re.I)
PH_RX = re.compile(r"pH\s*(?:=|≈|~|of)?\s*(\d{1,2}(?:\.\d+)?)")
TEMP_RX = re.compile(r"(\d{2,3})\s*°\s*C")
SCAN_RX = re.compile(r"(\d+(?:\.\d+)?)\s*mV\s*(?:s[−\-–⁻]1|s⁻¹|/s)")


def norm_electrolyte(m: re.Match) -> str:
    if m.group(6):
        return m.group(6).lower()
    conc = m.group(1).rstrip("0").rstrip(".") if "." in m.group(1) else m.group(1)
    salt = ascii_formula(m.group(3)).upper().replace("SO4", "SO4")
    salt = {"KOH": "KOH", "NAOH": "NaOH", "H2SO4": "H2SO4", "PBS": "PBS", "LIOH": "LiOH"}.get(salt, m.group(3))
    out = f"{conc} M {salt}"
    if m.group(4):
        add = m.group(5)
        out += f" + {m.group(4)} M {add}"
    return out


_NEG_RX = re.compile(r"(?:\bno|\bnot|\bwithout|\bnor|\bneither|\babsent)\b[^.;]{0,60}$", re.I)


def find_electrolytes(text: str) -> list[str]:
    t = ascii_formula(text)
    out = []
    for m in ELECTROLYTE_RX.finditer(t):
        if _NEG_RX.search(t[max(0, m.start() - 70): m.start()]):
            continue  # negated mention
        out.append(norm_electrolyte(m))
    return list(dict.fromkeys(out))


def find_ir(text: str) -> str | None:
    m = IR_RX.search(text)
    if not m:
        return None
    g = m.group(0).lower()
    if m.group(1):
        return f"{m.group(1)}% iR-compensated"
    if "without" in g or g.startswith("no ir") or "not ir" in g:
        return "no iR correction"
    if "not" in g:
        return "iR status not reported"
    return "iR-corrected (extent not stated)"


def extract_conditions(paper: PaperRecord) -> PaperConditions:
    t = paper.section_text("oer_conditions")
    refs = list(dict.fromkeys(m.group(0) for m in REF_ELECTRODE_RX.finditer(t)))
    ph = PH_RX.search(t)
    temp = None
    for m in TEMP_RX.finditer(t):
        ctx = t[max(0, m.start() - 60): m.end() + 30].lower()
        if any(k in ctx for k in ("temperature", "room", "measure", "electrolyte", "cell", "operat", "test")):
            temp = f"{m.group(1)} °C"
            break
    scan = SCAN_RX.search(t)
    return PaperConditions(
        electrolytes=find_electrolytes(t), reference_electrodes=refs, ir=find_ir(t),
        ph=ph.group(1) if ph else None, temperature=temp,
        scan_rate=f"{scan.group(1)} mV s-1" if scan else None, source_text=t[:2000],
    )


# Measurements
NUM = r"(\d+(?:\.\d+)?)"
CD_RX = re.compile(r"(?:at|@)\s*(?:a\s+)?(?:current density of\s*)?(?:j\s*=\s*)?(\d+(?:\.\d+)?)\s*(mA|A)\s*(?:·|\s)?cm\s*(?:[−\-–⁻]\s*2|⁻²|-2|2)?", re.I)
CD_BARE_RX = re.compile(r"\bat\s+(\d+(?:\.\d+)?)(?!\s*(?:mV|V|h|min|%|°|s\b|mA|A\b))\b")
ETA_SUB_RX = re.compile(r"η\s*_?\{?(\d{1,4})\}?")
MV_RX = re.compile(r"(?<![\d.])(\d{2,4}(?:\.\d+)?)\s*mV(?!\s*(?:·|\s|/)?\s*(?:dec|s[−\-–⁻/ ]?1|s⁻¹|/s|per\s+dec))")
TAFEL_RX = re.compile(r"(?<![\d.])(\d{1,3}(?:\.\d+)?)\s*mV\s*(?:·|\s|/)?\s*dec")
CDL_RX = re.compile(r"(?<![\d.])(\d+(?:\.\d+)?)\s*(mF|μF|µF)\s*(?:·|\s)?cm")
RCT_RX = re.compile(r"(?<![\d.])(\d+(?:\.\d+)?)\s*(Ω|ohm)", re.I)
FE_RX = re.compile(r"(?<![\d.])(\d{2,3}(?:\.\d+)?)\s*%")
DUR_RX = re.compile(r"(?<![\d.])(\d+(?:\.\d+)?)\s*(h|hours?|min)\b")
CYC_RX = re.compile(r"(?<![\d.])(\d{3,6})\s*(?:CV\s*)?cycles", re.I)
SERIES_VAL_RX = re.compile(r"(?<![\d.])(\d{2,4}(?:\.\d+)?(?:\s*/\s*\d{2,4}(?:\.\d+)?)+)\s*mV(?!\s*(?:·|\s)?dec)")
CD_ANY_RX = re.compile(r"(?<![\d./])(\d+(?:\.\d+)?)\s*(mA|A)\s*(?:·\s*)?cm(?!\s*(?:[−\-–⁻]\s*2|⁻²|-2|2)?\s*_?ECSA)")
CD_SERIES_RX = re.compile(r"(\d+(?:\.\d+)?(?:\s*/\s*\d+(?:\.\d+)?)+)\s*(mA|A)\s*(?:·\s*)?cm")
SERIES_LABEL_RX = re.compile(r"([A-Za-z0-9@()/\-–]+?[-–]?)(\d+)((?:\s*/\s*[-–]?\d+)+)")
RESP_RX = re.compile(r"((?:\d+(?:\.\d+)?\s*,\s*)+(?:and\s+)?\d+(?:\.\d+)?)\s*(mV\s*(?:·|\s)?dec[−\-–⁻]?1?|mV|mF\s*(?:·|\s)?cm[−\-–⁻]?2|Ω)\s*(?:dec[−\-–⁻]1)?\s*,?\s*(?:for|of)\s+(.+?),?\s+respectively", re.I)


_RELATIVE_AFTER = re.compile(
    r"\s*(?:/\s*\d+(?:\.\d+)?\s*mV\s*)?(?:lower|higher|above|below|smaller|larger|less|more|better|worse|reduction|"
    r"decrease|increase|improvement|shift|AC|amplitude|perturbation|positive|negative|cathodic|anodic)\b", re.I)
_RELATIVE_BEFORE = re.compile(r"(?:±|\+/-|change(?:d)?(?: of| about| by)?|by|Δη\s*=?|decrease(?:d)? of|increase(?:d)? of|"
                              r"reduced by|shift(?:ed)? by|lowered by|amplitude(?: of)?)\s*(?:about|~|≈|approximately)?\s*$", re.I)


def _cd_unit(u: str) -> str:
    return "A cm-2" if u.lower() == "a" else "mA cm-2"


class MeasurementExtractor:
    def __init__(self, paper: PaperRecord, samples: list[SampleInfo], cond: PaperConditions,
                 chunks: list[ChunkData]):
        self.p = paper
        self.samples = samples
        self.cond = cond
        self.chunks = chunks
        self.out: list[MeasurementData] = []
        self._seen: set[tuple] = set()
        self._clause = ""

    def chunk_for(self, source_column: str, pos: int) -> str | None:
        for c in self.chunks:
            if c.source_column == source_column and c.char_start <= pos < c.char_end:
                return c.chunk_id
        return None

    def _conditions(self, sentence: str) -> tuple[dict[str, Any], dict[str, str]]:
        src: dict[str, str] = {}
        el = find_electrolytes(sentence)
        if el:
            electrolyte, src["electrolyte"] = el[0], "measurement_text"
        elif len(self.cond.electrolytes) == 1:
            electrolyte, src["electrolyte"] = self.cond.electrolytes[0], "paper_conditions_section"
        else:
            electrolyte = None
            src["electrolyte"] = "ambiguous:" + "|".join(self.cond.electrolytes) if self.cond.electrolytes else "not_reported"
        ir = find_ir(sentence)
        if ir:
            src["ir_compensation"] = "measurement_text"
        elif self.cond.ir:
            ir, src["ir_compensation"] = self.cond.ir, "paper_conditions_section"
        ref = self.cond.reference_electrodes[0] if len(self.cond.reference_electrodes) == 1 else None
        return ({"electrolyte": electrolyte, "ir_compensation": ir, "reference_electrode": ref,
                 "ph": self.cond.ph, "temperature": self.cond.temperature}, src)

    def _reaction(self, sentence: str, clause: str = "") -> str:
        for s in (clause, sentence):  # clause signals win
            if re.search(r"\bHER\b|hydrogen evolution", s) and not re.search(r"\bOER\b|oxygen evolution", s):
                return "HER"
            if re.search(r"\bOER\b|oxygen evolution", s):
                break
        s = sentence
        if re.search(r"\bHER\b|hydrogen evolution", s) and not re.search(r"\bOER\b|oxygen evolution", s):
            return "HER"
        if re.search(r"cell voltage|overall|two-electrode|\|\|", s, re.I):
            return "overall"
        return "OER"

    def add(self, *, mtype: str, value: str, unit: str, sample: SampleInfo | None, raw_label: str | None,
            cd: tuple[float, str] | None, sentence: str, field_col: str, section: str, pos: int,
            method: str | None = None, conf: float = 0.75) -> None:
        try:
            v = float(value)
        except ValueError:
            return
        key = (mtype, sample.id if sample else raw_label, v, cd, section)
        if key in self._seen:
            return
        self._seen.add(key)
        cond, src = self._conditions(sentence)
        mid = stable_id("M", self.p.paper_id, section, str(pos), mtype, value, n=16)
        self.out.append(MeasurementData(
            measurement_id=mid, paper_id=self.p.paper_id,
            sample_label=sample.label if sample else raw_label, sample_id=sample.id if sample else None,
            measurement_type=mtype, reaction=self._reaction(sentence, self._clause), value=v, value_text=value, unit=unit,
            current_density=cd[0] if cd else None, current_density_unit=cd[1] if cd else None,
            method=method, condition_source=src, evidence_refs=extract_refs(sentence),
            locations=extract_locations(sentence), source_text=sentence.strip()[:1200], section=section,
            source_column=field_col, excel_row=self.p.excel_row, chunk_id=self.chunk_for(field_col, pos),
            confidence=conf if sample else min(conf, 0.5), **cond,
        ))

    def _nearest_sample(self, clause: str, pos_in_clause: int) -> tuple[SampleInfo | None, str | None]:
        hits = [(s, a) for s, a in match_samples(clause, self.samples) if a < pos_in_clause]
        if hits:
            return hits[-1][0], None
        # raw label before value
        head = clause[:pos_in_clause]
        m = re.search(r"([A-Za-z0-9@/().\-–₀-₉ₓ]{2,40}(?:\s[A-Za-z0-9@/().\-–₀-₉ₓ]{2,20})?)\s*[,:(]?\s*(?:η\w*\s*=?\s*)?$", head)
        if m and _label_like(m.group(1)) and find_formulas(m.group(1)):
            return None, m.group(1).strip()
        return None, None

    def _context_cd(self, sentence: str, upto: int) -> tuple[float, str] | None:
        found = None
        for m in CD_RX.finditer(sentence[:upto]):
            found = (float(m.group(1)), _cd_unit(m.group(2)))
        if found is None:
            # bare "10 mA cm-2:" header; only if unique
            vals = {(float(m.group(1)), _cd_unit(m.group(2))) for m in CD_ANY_RX.finditer(sentence[:upto])
                    if not CD_SERIES_RX.match(sentence[max(0, m.start() - 8):m.end()])}
            if len(vals) == 1:
                found = vals.pop()
        return found

    def run(self) -> list[MeasurementData]:
        for sec in ("oer_activity", "durability"):
            f = self.p.field_for(sec)
            if not f:
                continue
            for s, e in split_clauses(f.text):
                clause = f.text[s:e]
                self._clause = clause
                ss, se = sentence_of(f.text, s)
                sentence = f.text[ss:max(se, e)]
                if sec == "oer_activity":
                    self._activity_clause(clause, sentence, f.source_column, s, sec)
                else:
                    self._durability_clause(clause, sentence, f.source_column, s, sec)
        return self.out

    def _respectively(self, clause: str, sentence: str, col: str, base: int, sec: str) -> set[int]:
        used: set[int] = set()
        for m in RESP_RX.finditer(clause):
            vals = re.findall(r"\d+(?:\.\d+)?", m.group(1))
            labels = [x.strip() for x in re.split(r",\s*(?:and\s+)?|\s+and\s+", m.group(3)) if x.strip()]
            if len(vals) != len(labels):
                continue
            unit_txt = m.group(2).lower()
            mtype, unit = ("tafel_slope", "mV dec-1") if "dec" in unit_txt else (
                ("double_layer_capacitance", "mF cm-2") if "mf" in unit_txt else (
                    ("charge_transfer_resistance", "Ω") if "ω" in unit_txt else ("overpotential", "mV")))
            cd = self._context_cd(sentence, len(sentence)) if mtype == "overpotential" else None
            for v, lab in zip(vals, labels):
                hits = match_samples(lab, self.samples)
                smp = hits[0][0] if hits else None
                self.add(mtype=mtype, value=v, unit=unit, sample=smp, raw_label=None if smp else lab, cd=cd,
                         sentence=sentence, field_col=col, section=sec, pos=base + m.start(), conf=0.7)
            used.update(range(m.start(), m.end()))
        return used

    def _series(self, clause: str, sentence: str, col: str, base: int, sec: str, mtype: str, unit: str,
                cd: tuple[float, str] | None) -> set[int]:
        used: set[int] = set()
        cd_series: list[tuple[float, str]] = []
        for cm in CD_SERIES_RX.finditer(sentence):
            cd_series = [(float(x), _cd_unit(cm.group(2))) for x in cm.group(1).split("/")]
        for m in SERIES_VAL_RX.finditer(clause):
            vals = [v.strip() for v in m.group(1).split("/")]
            head = clause[: m.start()]
            if cd_series and len(cd_series) == len(vals):
                smp, raw = self._nearest_sample(clause, m.start())
                for i, v in enumerate(vals):
                    self.add(mtype=mtype, value=v, unit=unit, sample=smp, raw_label=raw, cd=cd_series[i],
                             sentence=sentence, field_col=col, section=sec, pos=base + m.start() + i, conf=0.7)
                used.update(range(m.start(), m.end()))
                continue
            labels: list[str] = []
            for lm in SERIES_LABEL_RX.finditer(head):
                base_lab, first, rest = lm.group(1), lm.group(2), lm.group(3)
                nums = [first] + [x.strip().lstrip("-–") for x in rest.split("/") if x.strip()]
                if len(nums) == len(vals):
                    labels = [f"{base_lab}{n}" if base_lab.endswith(("-", "–")) else f"{base_lab}{n}" for n in nums]
            eta = ETA_SUB_RX.search(head)
            cd_here = (float(eta.group(1)), "mA cm-2") if eta and not cd else cd
            for i, v in enumerate(vals):
                smp = None
                lab = labels[i] if labels else None
                if lab:
                    hits = match_samples(lab, self.samples)
                    smp = hits[0][0] if hits and compact_key(hits[0][0].label) == compact_key(lab) else None
                self.add(mtype=mtype, value=v, unit=unit, sample=smp, raw_label=None if smp else lab, cd=cd_here,
                         sentence=sentence, field_col=col, section=sec, pos=base + m.start() + i,
                         conf=0.7 if smp else 0.45)
            used.update(range(m.start(), m.end()))
        return used

    def _activity_clause(self, clause: str, sentence: str, col: str, base: int, sec: str) -> None:
        used = self._respectively(clause, sentence, col, base, sec)
        is_tafel_ctx = bool(re.search(r"tafel", clause, re.I))
        clause_cd = None
        cds = list(CD_RX.finditer(clause))
        # Tafel
        for m in TAFEL_RX.finditer(clause):
            if m.start() in used:
                continue
            smp, raw = self._nearest_sample(clause, m.start())
            self.add(mtype="tafel_slope", value=m.group(1), unit="mV dec-1", sample=smp, raw_label=raw, cd=None,
                     sentence=sentence, field_col=col, section=sec, pos=base + m.start())
            used.update(range(m.start(), m.end()))
        if is_tafel_ctx and not re.search(r"η|overpotential", clause, re.I):
            return
        # overpotential context
        ov_ctx = re.search(r"η|overpotential|\bOER\b|mA\s*(?:·\s*)?cm|at\s+\d", sentence, re.I)
        if ov_ctx:
            used |= self._series(clause, sentence, col, base, sec, "overpotential", "mV",
                                 self._context_cd(sentence, len(sentence)) if not ETA_SUB_RX.search(clause) else None)
            for m in MV_RX.finditer(clause):
                if m.start() in used:
                    continue
                after = clause[m.end(): m.end() + 40]
                before = clause[max(0, m.start() - 30): m.start()]
                if re.match(r"\s*(?:·|\s)?s", after) or _RELATIVE_AFTER.match(after) or _RELATIVE_BEFORE.search(before):
                    continue  # rate / difference / uncertainty / AC amplitude
                # current density: after value, else eta subscript, else earlier in sentence
                cd = None
                ma = CD_RX.match(after.lstrip(" ,"))
                if ma:
                    cd = (float(ma.group(1)), _cd_unit(ma.group(2)))
                else:
                    mb = CD_BARE_RX.match(after.lstrip(" ,"))
                    if mb and re.search(r"mA\s*(?:·\s*)?cm", sentence):
                        cd = (float(mb.group(1)), "mA cm-2")
                if cd is None:
                    eta = [x for x in ETA_SUB_RX.finditer(clause[: m.start()])]
                    if eta:
                        cd = (float(eta[-1].group(1)), "mA cm-2")
                if cd is None:
                    cd = self._context_cd(sentence, sentence.find(clause) + m.start() if clause in sentence else len(sentence))
                smp, raw = self._nearest_sample(clause, m.start())
                self.add(mtype="overpotential", value=m.group(1), unit="mV", sample=smp, raw_label=raw, cd=cd,
                         sentence=sentence, field_col=col, section=sec, pos=base + m.start(),
                         conf=0.75 if cd else 0.55)
        # other descriptors
        for rx, mtype, unit_fn, ctx in (
            (CDL_RX, "double_layer_capacitance", lambda m: f"{m.group(2).replace('µ', 'μ')} cm-2", r"Cdl|double[- ]layer|capacit"),
            (RCT_RX, "charge_transfer_resistance", lambda m: "Ω", r"R\s*ct|charge[- ]transfer|EIS|resistance"),
            (FE_RX, "faradaic_efficiency", lambda m: "%", r"Faradaic|\bFE\b"),
        ):
            if not re.search(ctx, clause, re.I):
                continue
            for m in rx.finditer(clause):
                if m.start() in used:
                    continue
                smp, raw = self._nearest_sample(clause, m.start())
                self.add(mtype=mtype, value=m.group(1), unit=unit_fn(m), sample=smp, raw_label=raw, cd=None,
                         sentence=sentence, field_col=col, section=sec, pos=base + m.start(), conf=0.65)
        _ = clause_cd, cds

    def _durability_clause(self, clause: str, sentence: str, col: str, base: int, sec: str) -> None:
        if not re.search(r"chrono|stabil|durab|continuous|operat|\bCP\b|\bCA\b|i-t|V-t|test", clause, re.I):
            return
        method = None
        mm = re.search(r"chronopotentiometr\w*|chronoamperometr\w*|\bCP\b|\bCA\b|CV cycl\w*|accelerated", clause, re.I)
        if mm:
            method = mm.group(0)
        cds = list(CD_RX.finditer(clause))
        cd = (float(cds[0].group(1)), _cd_unit(cds[0].group(2))) if cds else None
        for m in DUR_RX.finditer(clause):
            v = float(m.group(1))
            if m.group(2).startswith("min") and v < 30 and not re.search(r"stabil|durab|chrono", clause, re.I):
                continue
            smp, raw = self._nearest_sample(clause, m.start())
            unit = "min" if m.group(2).startswith("min") else "h"
            self.add(mtype="stability_duration", value=m.group(1), unit=unit, sample=smp, raw_label=raw, cd=cd,
                     sentence=sentence, field_col=col, section=sec, pos=base + m.start(), method=method, conf=0.65)
        for m in CYC_RX.finditer(clause):
            smp, raw = self._nearest_sample(clause, m.start())
            self.add(mtype="stability_cycles", value=m.group(1), unit="cycles", sample=smp, raw_label=raw, cd=None,
                     sentence=sentence, field_col=col, section=sec, pos=base + m.start(), method="CV cycling", conf=0.65)


# Entity extraction per paper
def _mention(px: PaperExtraction, ent: Entity, field_col: str, section: str, text: str, pos: int, length: int) -> None:
    s, e = next(((a, b) for a, b in split_clauses(text) if a <= pos < b), (pos, pos + length))
    px.mentions.append(Mention(entity_id=ent.id, entity_type=ent.type, section=section, source_column=field_col,
                               start=pos, end=pos + length, clause=text[s:e].strip()[:800]))


def _dict_scan(px: PaperExtraction, paper: PaperRecord, sections: tuple[str, ...], vocab: dict[str, Any],
               etype: str, prefix: str, kind_fn=None) -> None:
    for sec in sections:
        f = paper.field_for(sec)
        if not f:
            continue
        for name, spec in vocab.items():
            rx = spec[0] if isinstance(spec, tuple) else spec
            for m in re.finditer(rx, f.text, re.I if etype != "Component" else 0):
                if _negated(f.text, m.start(), m.end()):
                    continue
                props = {"kind": spec[1]} if isinstance(spec, tuple) else {}
                if kind_fn:
                    props.update(kind_fn(f.text, m))
                ent = px.add(Entity(type=etype, id=f"{prefix}:{compact_key(name)}", name=name,
                                    normalized=compact_key(name), props=props, section=sec,
                                    source_column=f.source_column, source_text=m.group(0)))
                _mention(px, ent, f.source_column, sec, f.text, m.start(), len(m.group(0)))


_NEG_BEFORE = re.compile(r"(?:\bno\b|\bnot\b|\bwithout\b|\bneither\b|\bnor\b|\babsent\b|\bnone\b)[^.;:]{0,160}$", re.I)
_NEG_AFTER = re.compile(r"^[^.;]{0,60}?\b(?:not (?:reported|performed|studied|tested|described|used|investigated|applied)|"
                        r"were not|was not|is not reported|are not reported)\b", re.I)


def _negated(text: str, start: int, end: int) -> bool:
    """Mention sits in a negated statement ("No seawater ... tests reported")."""
    cs = max(text.rfind(". ", 0, start), text.rfind(";", 0, start), text.rfind("\n", 0, start)) + 1
    if _NEG_BEFORE.search(text[cs:start]):
        return True
    return bool(_NEG_AFTER.match(text[end:end + 80]))


def _component_kind(text: str, m: re.Match) -> dict[str, Any]:
    s, e = sentence_of(text, m.start())
    if re.search(r"heterostruct|heterojunction|heterointerface|interface", text[s:e], re.I):
        return {"heterostructure_context": True}
    return {}


def extract_paper(paper: PaperRecord, chunks: list[ChunkData]) -> PaperExtraction:
    px = PaperExtraction(paper_id=paper.paper_id)

    # samples
    px.samples = extract_samples(paper)
    for smp in px.samples:
        ent = px.add(Entity(type="Sample", id=smp.id, name=smp.label, normalized=smp.key,
                            props={"role": smp.role, "description": smp.description, "aliases": smp.aliases,
                                   "paper_id": paper.paper_id},
                            section="sample_inventory", source_column=smp.source_column,
                            source_text=smp.description, confidence=0.85))
        px.mentions.append(Mention(entity_id=ent.id, entity_type="Sample", section="sample_inventory",
                                   source_column=smp.source_column, start=smp.start, end=smp.start + len(smp.label),
                                   clause=f"{smp.label}: {smp.description}"[:800]))

    # materials (formulas) in composition-relevant sections
    for sec in ("sample_inventory", "phases", "components", "doping", "summary", "article_identity"):
        f = paper.field_for(sec)
        if not f:
            continue
        for formula, pos in find_formulas(f.text):
            ftype = formula_class(formula)
            ent = px.add(Entity(type=ftype, id=("MAT:" if ftype == "Material" else "CHM:") + formula,
                                name=formula, normalized=formula,
                                props={"is_nickel_sulfide": is_nickel_sulfide(formula),
                                       "elements": sorted(set(TOKEN_RX.findall(formula)))},
                                section=sec, source_column=f.source_column, source_text=formula, confidence=0.8))
            _mention(px, ent, f.source_column, sec, f.text, pos, len(formula))

    # crystal phases
    f = paper.field_for("phases")
    if f:
        for s, e in split_clauses(f.text):
            clause = f.text[s:e]
            forms = find_formulas(clause)
            if not forms:
                continue
            systems = [(m.group(0).lower(), m.start()) for m in re.finditer(CRYSTAL_SYSTEMS, clause, re.I)]
            cards = [(f"{m.group(1).upper()} {m.group(2).replace('–', '-')}", m.start()) for m in CARD_RX.finditer(clause)]
            assigned: dict[str, dict[str, str]] = {}
            for label_, pos in cards:
                prev = [fm for fm in forms if fm[1] < pos]
                tgt = (prev[-1] if prev else forms[0])[0]
                assigned.setdefault(tgt, {})["card"] = label_
            negated = bool(re.match(r"^\s*(?:-\s*)?(?:no|not|none)\b", clause, re.I))
            for sysname, pos in systems:
                near = min(forms, key=lambda fm: abs(fm[1] - pos))
                if negated or abs(near[1] - pos) > 60:
                    continue
                assigned.setdefault(near[0], {}).setdefault("system", sysname.replace("-type", "").replace(" type", ""))
            for formula, info in assigned.items():
                system = info.get("system")
                card = info.get("card")
                pname = formula + (f" ({system})" if system else "") + (f" [{card}]" if card else "")
                pid = f"PH:{formula}|{system or ''}|{card or ''}"
                ent = px.add(Entity(type="CrystalPhase", id=pid, name=pname, normalized=compact_key(pname),
                                    props={"formula": formula, "crystal_system": system, "reference_card": card,
                                           "is_nickel_sulfide": is_nickel_sulfide(formula)},
                                    section="phases", source_column=f.source_column, source_text=clause.strip()[:600],
                                    confidence=0.75))
                _mention(px, ent, f.source_column, "phases", f.text, s, e - s)

    _dict_scan(px, paper, ("preparation", "summary", "article_identity", "components", "doping"),
               SYNTHESIS, "SynthesisMethod", "SYN")
    _dict_scan(px, paper, ("preparation", "summary"), MORPHOLOGY, "Morphology", "MOR")
    _dict_scan(px, paper, ("components", "sample_inventory", "preparation"), COMPONENTS, "Component", "CMP",
               kind_fn=_component_kind)
    _dict_scan(px, paper, ("article_identity", "summary"), TOPICS, "ResearchTopic", "TOP")

    # doping
    f = paper.field_for("doping")
    if f:
        if re.match(r"^\s*(?:-\s*)?(?:not applicable|no intentional|no explicit|none)", f.text, re.I):
            px.doping_reported = False
        dop_rx = re.compile(
            r"\b([A-Z][a-z]?)\s?[-–]?\s?(doped|doping|substitut\w*|incorporat\w*|co-doped)"
            r"|(?:doped|doping|substitution|substituted|incorporation)\s+(?:with|of|by)\s+([A-Z][a-z]?)\b")
        for m in dop_rx.finditer(f.text):
            el = m.group(1) or m.group(3)
            if el not in ELEMENTS:
                continue
            kind = "substitution" if (m.group(2) or "").startswith("substitut") or "substitut" in m.group(0) else "doping"
            s, e = sentence_of(f.text, m.start())
            sent = f.text[s:e]
            status = ("unclear" if re.search(r"unclear|ambiguous|not (?:established|confirmed|proven)|cannot", sent, re.I)
                      else "explicitly_claimed" if re.search(r"explicit|claim|confirm|intentional", sent, re.I)
                      else "reported")
            name = f"{el} {kind}"
            ent = px.add(Entity(type="DopingStrategy", id=f"DOP:{el}:{kind}", name=name, normalized=compact_key(name),
                                props={"dopant": el, "kind": kind, "claim_status": status},
                                section="doping", source_column=f.source_column, source_text=sent.strip()[:600],
                                confidence=0.7 if status != "unclear" else 0.5))
            _mention(px, ent, f.source_column, "doping", f.text, m.start(), len(m.group(0)))
            if px.doping_reported is None:
                px.doping_reported = True

    # findings: comparisons + author interpretations
    for sec in ("comparisons",):
        f = paper.field_for(sec)
        if not f:
            continue
        for i, (s, e) in enumerate(_blocks(f.text)):
            txt = f.text[s:e].strip()
            if len(txt) < 25:
                continue
            fid = stable_id("F", paper.paper_id, sec, str(i), n=16)
            ent = px.add(Entity(type="ResearchFinding", id=fid, name=txt[:120], normalized=fid,
                                props={"statement_type": "reported_comparison", "text": txt[:1500],
                                       "paper_id": paper.paper_id},
                                section=sec, source_column=f.source_column, source_text=txt[:1500], confidence=0.9))
            _mention(px, ent, f.source_column, sec, f.text, s, e - s)
    for f in paper.fields:
        for m in INTERPRETATION_RX.finditer(f.text):
            s, e = sentence_of(f.text, m.start())
            txt = f.text[s:e].strip()
            fid = stable_id("F", paper.paper_id, f.section, "interp", str(s), n=16)
            ent = px.add(Entity(type="ResearchFinding", id=fid, name=txt[:120], normalized=fid,
                                props={"statement_type": "author_interpretation", "text": txt[:1500],
                                       "paper_id": paper.paper_id},
                                section=f.section, source_column=f.source_column, source_text=txt[:1500],
                                confidence=0.8))
            _mention(px, ent, f.source_column, f.section, f.text, s, e - s)

    # conditions + measurements
    px.conditions = extract_conditions(paper)
    for el in px.conditions.electrolytes:
        px.add(Entity(type="ExperimentalCondition", id=f"COND:{compact_key(el)}", name=el, normalized=compact_key(el),
                      props={"kind": "electrolyte"}, section="oer_conditions", confidence=0.85))
    px.measurements = MeasurementExtractor(paper, px.samples, px.conditions, chunks).run()
    for m in px.measurements:
        if m.electrolyte:
            px.add(Entity(type="ExperimentalCondition", id=f"COND:{compact_key(m.electrolyte)}", name=m.electrolyte,
                          normalized=compact_key(m.electrolyte), props={"kind": "electrolyte"},
                          section=m.section, confidence=0.85))

    # chunk mapping
    for ent in px.entities.values():
        mm = next((x for x in px.mentions if x.entity_id == ent.id), None)
        if mm:
            ent.chunk_id = next((c.chunk_id for c in chunks if c.source_column == mm.source_column
                                 and c.char_start <= mm.start < c.char_end), None)
    return px


def _blocks(text: str) -> list[tuple[int, int]]:
    """Comparison blocks: bullet lines or sentences."""
    if "\n" in text:
        out, pos = [], 0
        for line in text.split("\n"):
            if line.strip():
                out.append((pos, pos + len(line)))
            pos += len(line) + 1
        return out
    return [(s, e) for s, e in split_clauses(text)]
