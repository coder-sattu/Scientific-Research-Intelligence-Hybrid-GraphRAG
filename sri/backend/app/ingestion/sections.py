"""Canonical scientific sections and header matching.

The workbook headers do not always describe the cell content. Three
layouts were observed (see normalizer.resolve_layout). Sections are
therefore resolved from content; the original header is always kept.
"""
from __future__ import annotations

import re

SECTIONS: dict[str, str] = {
    "summary": "Study summary",
    "article_identity": "Article identity & study relevance",
    "sample_inventory": "Sample inventory & roles",
    "phases": "Material composition & nickel sulfide phases",
    "doping": "Doping strategy & supporting evidence",
    "components": "Component addition, composites & heterostructures",
    "preparation": "Preparation, morphology & electrode construction",
    "oer_conditions": "OER measurement conditions",
    "oer_activity": "OER activity & electrochemical descriptors",
    "durability": "Durability, degradation & reconstruction",
    "comparisons": "Reference vs modified sample comparisons",
    "evidence_locations": "Evidence locations & unresolved issues",
}

# Header keyword -> semantic role (headers matched by text, not index)
HEADER_PATTERNS: list[tuple[str, str]] = [
    ("sr_no", r"^\s*s(r|l)\.?\s*no"),
    ("paper", r"^\s*paper\s*$|^\s*title\s*$"),
    ("doi", r"^\s*doi\s*$"),
    ("h_sample_inventory", r"sample\s+inventory"),
    ("h_phases", r"material\s+composition|phases"),
    ("h_article_identity", r"article\s+identity"),
    ("h_doping", r"doping"),
    ("h_components", r"component|composite|heterostructure"),
    ("h_preparation", r"preparation|morphology"),
    ("h_oer_conditions", r"measurement\s+condition"),
    ("h_oer_activity", r"oer\s+activity|electrochemical\s+descriptor"),
    ("h_durability", r"durability|degradation"),
    ("h_comparisons", r"comparison"),
    ("h_evidence_locations", r"evidence\s+location|unres"),
    ("unnamed", r"^unnamed"),
]

REQUIRED_ROLES = ["paper", "doi"]

# Expected header order for content columns (positional within header roles)
CONTENT_ROLE_ORDER = [
    "h_sample_inventory", "h_phases", "h_article_identity", "h_doping", "h_components",
    "h_preparation", "h_oer_conditions", "h_oer_activity", "h_durability",
    "h_comparisons", "h_evidence_locations", "unnamed",
]


def match_header(header: str) -> str | None:
    h = str(header).strip().lower()
    for role, pat in HEADER_PATTERNS:
        if re.search(pat, h):
            return role
    return None


def label(section: str) -> str:
    return SECTIONS.get(section, section.replace("_", " ").title())
