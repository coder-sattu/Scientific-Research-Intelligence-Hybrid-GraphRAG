"""Knowledge-graph schema: labels, relationship types, constraints, indexes."""
from __future__ import annotations

from app.ingestion.relationship_extractor import NODE_LABELS, REL_TYPES

# Paper-owned nodes: deleted and rebuilt when a paper's content changes
PAPER_OWNED = ("Sample", "Measurement", "Evidence", "ResearchFinding")

# Shared nodes: merged by normalized identity across papers
SHARED = ("Material", "ChemicalCompound", "CrystalPhase", "SynthesisMethod", "DopingStrategy", "Component",
          "Morphology", "ExperimentalCondition", "ResearchTopic", "Catalyst", "Author")

SEARCHABLE = ("Paper", "Sample", "Catalyst", "Material", "ChemicalCompound", "CrystalPhase", "SynthesisMethod",
              "DopingStrategy", "Component", "Morphology", "ExperimentalCondition", "ResearchTopic")

CONSTRAINTS = [
    "CREATE CONSTRAINT entity_id_unique IF NOT EXISTS FOR (n:Entity) REQUIRE n.id IS UNIQUE",
    *[f"CREATE CONSTRAINT {lbl.lower()}_id_unique IF NOT EXISTS FOR (n:{lbl}) REQUIRE n.id IS UNIQUE"
      for lbl in sorted(NODE_LABELS)],
]

INDEXES = [
    "CREATE INDEX paper_doi IF NOT EXISTS FOR (n:Paper) ON (n.doi_normalized)",
    "CREATE INDEX entity_paper IF NOT EXISTS FOR (n:Entity) ON (n.paper_id)",
    "CREATE INDEX entity_normalized IF NOT EXISTS FOR (n:Entity) ON (n.normalized)",
    "CREATE INDEX measurement_type_cd IF NOT EXISTS FOR (n:Measurement) ON (n.measurement_type, n.current_density)",
    "CREATE INDEX material_ns IF NOT EXISTS FOR (n:Material) ON (n.is_nickel_sulfide)",
    "CREATE INDEX phase_formula IF NOT EXISTS FOR (n:CrystalPhase) ON (n.formula)",
    "CREATE INDEX sample_role IF NOT EXISTS FOR (n:Sample) ON (n.role)",
    "CREATE FULLTEXT INDEX entity_name_ft IF NOT EXISTS FOR (n:" + "|".join(SEARCHABLE) + ") ON EACH [n.name, n.normalized]",
]

__all__ = ["NODE_LABELS", "REL_TYPES", "PAPER_OWNED", "SHARED", "SEARCHABLE", "CONSTRAINTS", "INDEXES"]
