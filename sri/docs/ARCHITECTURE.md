# Architecture and engineering decisions

## Flow
```
Excel ─► excel_loader ─► normalizer (layout resolution, stable IDs, duplicate-DOI flags) ─► validator (report)
     ─► chunker (section-aware, 1000/150, char offsets) ─► SQLite papers/chunks
     ─► entity_extractor (rules; optional Gemini gap-fill with verbatim-quote check)
     ─► relationship_extractor (edges carry basis + evidence) ─► Neo4j (MERGE) + SQLite mirror
     ─► embedding_builder (BGE-M3 on HardwareManager device) ─► FAISS (atomic file)

Question ─► LangGraph: analyzer ─► planner ─► router ─► {vector | BM25 | graph | measurements} (parallel)
         ─► RRF fusion ─► cross-encoder rerank ─► evidence selection (threshold, per-paper diversity, adaptive k)
         ─► extractive compression (token budget) ─► Gemini (JSON schema) ─► citation validator
         ─► verified / partially verified / bounded retry / "insufficient evidence"
```

## Key decisions
- **Layout resolution by content.** Headers are matched by text, never by index. The three head columns of each row are assigned to identity / samples / phases by scoring every permutation. The shifted layout is detected by whether the last column is populated. Each cell keeps `source_column` (the original header) and gets a `section`. Every row also stores its full original values (`raw_row`).
- **Stable IDs.** paper = sha1(DOI + normalized title); chunk = sha1(paper, column, section, index); sample = sha1(paper, label). Samples are scoped to one paper and never merged across papers. Shared concepts (materials, methods, phases, conditions) merge by normalized name.
- **Provenance on everything.** Every relationship has a `basis`:
  - `stated_in_inventory`, `label_contains` or `same_clause` (sample label and entity in one clause);
  - `paper_level` (mentioned in the paper, no sample-level claim);
  - `measurement_attribution` or `provenance`.

  No similarity-based edges are created.
- **Negation-aware extraction.** Statements like "No seawater, photocatalytic … tests reported" do not create topics, methods or electrolytes.
- **Measurements.** Values are attributed to a sample only when its label appears in the same clause. Relative values ("71 mV lower"), uncertainties ("± 12"), rates ("mV s⁻¹") and AC amplitudes are excluded. Slash series are mapped to current-density series or label series only when the counts match. Conditions record where they came from: `measurement_text`, `paper_conditions_section`, or `ambiguous`.
- **Cost.** Embeddings are local. The router, decomposition decision, extraction and compression are rule-based. Gemini runs once per answer (at most twice on validation failure), plus an optional decomposition call for complex questions. Off-topic questions and empty retrievals never reach Gemini. Gemini extraction is opt-in, runs once per paper, and is cached by input hash.
- **No fabrication path.** If Gemini is unavailable, the response is an error with the retrieved evidence, not an answer. Every number in a claim must appear in the cited evidence block; unverifiable claims are removed and listed. If coverage is below 50%, the fixed insufficient-evidence sentence is returned.
- **Hardware.** `HardwareManager` is the only place device, batch size, FP16, memory fraction and thread count are decided. Models get the device explicitly through constructor arguments, `.to(device)` and `.half()`. A model registry guarantees a single copy of each model. CUDA out-of-memory halves the batch size.
- **Graph availability.** Neo4j is primary. A SQLite mirror of the same payload serves the explorer and graph retrieval when Neo4j is down; responses report the active backend.
- **Idempotency.** Each stage is checkpointed per paper by content hash. FAISS ids are derived from chunk ids, and vectors are replaced or removed by content hash. Neo4j writes use MERGE on `id`, with relationships keyed by `(type, paper_id)`. Paper-owned nodes are rebuilt when a row changes, and orphaned shared nodes are cleaned up.
