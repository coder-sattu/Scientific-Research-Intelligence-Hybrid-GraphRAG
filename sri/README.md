# Scientific Research Intelligence — Hybrid GraphRAG

Evidence-grounded question answering over the nickel-sulfide / OER research dataset
(`DATASET-1_with_DOI.xlsx`, 413 paper records).

**Stack:** FastAPI · React + TypeScript · Gemini (google-genai) · LangGraph · Neo4j · FAISS · BM25 · BGE-M3 · PyTorch with `.env` CPU/GPU switching.

```
backend/   FastAPI app, ingestion pipeline, retrieval, agent, tests, scripts
frontend/  React dashboard (8 pages), Vitest tests
docs/      architecture notes, benchmark report
docker-compose.yml   Neo4j + backend + frontend
```

---

## 1. What was built and how it was verified

| Area | Status | How it was verified |
|---|---|---|
| Excel ingestion (413 records, 15 columns, `Unnamed: 12`, duplicate DOIs) | Done | Real workbook: 414 rows / 413 records / 413 DOIs / 412 unique. Every populated cell is kept (test asserts this). |
| Per-row column-layout resolution | Done | All 413 rows assigned to one of 3 layouts with full confidence (see §8). |
| Chunking, entity, relation and measurement extraction | Done (rule-based) | 5,911 chunks; 8,901 entities; 58,107 relations; 4,733 measurements. Spot-checked against source text. |
| Idempotent, checkpointed, resumable ingestion | Done | Re-run gives 0 changes and identical counts. An interrupted graph write resumes only the missing papers. |
| Neo4j graph (constraints, MERGE, named queries) | Code done, **not run against a live Neo4j** | Neo4j could not be downloaded in the build sandbox. Cypher writes were checked with a fake driver (MERGE-only, whitelisted labels). Run §3 once to load your graph. |
| SQLite graph mirror (same nodes and edges) | Done | Serves graph features when Neo4j is down, always labelled `sqlite_mirror`. |
| BM25 retrieval | Done, live | Benchmarked on the full dataset. |
| FAISS + BGE-M3 embeddings, cross-encoder rerank | Code done, **model weights not downloadable in sandbox** | Exercised end to end with test-only stand-in models. Real BGE-M3 and bge-reranker load on your machine on first use. |
| LangGraph agent + citation validation | Done | Tests cover: grounded answer verified; invented number caught and retried; fake citation rejected; off-topic question answered as unanswerable with no LLM call. |
| Gemini integration | Code done, **no API key / network in sandbox** | Mocked SDK tests: retries, 429 quota handling, timeouts, usage logging. |
| CPU/GPU switching via `.env` | Done | CPU verified live. GPU paths verified with a simulated CUDA runtime. One real-GPU test runs automatically when CUDA is present. |
| React frontend (8 pages) | Done | `tsc` clean, production build OK, 12 Vitest tests, screenshots checked against the live API. |
| Tests | **Backend 67 passed, 1 skipped (needs NVIDIA GPU); frontend 12 passed** | `pytest`, `vitest` |

---

## 2. Quick start (CPU)

Requires Python 3.11–3.13 (developed on 3.13; Docker uses 3.12), Node 20+, and Docker for Neo4j.

```bash
# 1. Neo4j
export NEO4J_PASSWORD=choose-a-password
docker compose up -d neo4j                    # browser: http://localhost:7474

# 2. Backend
cd backend
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
cp .env.example .env      # then set NEO4J_PASSWORD, GEMINI_API_KEY, GEMINI_MODEL (e.g. gemini-3.7-flash)
python -m scripts.check_hardware              # shows the device that will be used
python -m scripts.ingest                      # first run downloads BGE-M3 (~2.3 GB)
uvicorn app.main:app --reload --port 8000     # API docs: http://localhost:8000/docs

# 3. Frontend (new terminal)
cd frontend
npm install
npm run dev                                   # http://localhost:5173  (proxies /api → :8000)
```

On CPU, the first ingestion embeds 5,911 chunks with BGE-M3. Expect roughly 20–60 minutes depending on the CPU; it saves a checkpoint every 512 chunks, so it can be interrupted and resumed. Later runs only embed changed chunks.

Everything in Docker instead: `docker compose up -d --build`, then open http://localhost:8080. Run ingestion with `docker compose exec backend python -m scripts.ingest`.

---

## 3. NVIDIA GPU setup

```bash
nvidia-smi                                       # driver installed?
pip uninstall -y torch
pip install torch --index-url https://download.pytorch.org/whl/cu124   # match your driver's CUDA
```
In `backend/.env` set `USE_GPU=true`, then restart the backend. Check with `python -m scripts.check_hardware` or the **System Hardware** page.

| `USE_GPU` | CUDA available | Result |
|---|---|---|
| false | yes / no | CPU (CUDA is never touched) |
| true | yes | `cuda:<CUDA_DEVICE_INDEX>`, FP16 if `GPU_USE_FP16=true`, GPU batch sizes |
| true | no | CPU with a visible warning (`GPU_FALLBACK_TO_CPU=true`), or startup stops with a clear error (`false`) |

The switch controls local PyTorch models only: BGE-M3 embeddings and the cross-encoder reranker. It does not affect Gemini (cloud), Neo4j, SQLite, FAISS search (CPU) or the frontend. CUDA out-of-memory errors halve the batch size and retry; the FAISS file is written atomically, so an interrupted job cannot corrupt it. **Changing `.env` requires a backend restart.** The dashboard only displays the device and offers no switch.

Docker GPU: `TORCH_INDEX=cu124 docker compose up -d --build` and uncomment the `deploy:` block (requires the NVIDIA Container Toolkit).

---

## 4. Ingestion

```bash
python -m scripts.ingest                     # rule-based extraction (no LLM cost)
python -m scripts.ingest --strategy hybrid   # Gemini only for papers the rules could not parse (cached)
python -m scripts.ingest --skip-embeddings   # SQLite + graph only
python -m scripts.ingest --force             # rebuild everything
```
You can also use the **Ingestion** page: upload and validate a workbook, choose options, start, watch progress and read the report. Each stage (store → extract → graph) is checkpointed per paper by content hash. Re-running is safe and creates no duplicates. A paper is reprocessed only when its row changes, or when the extraction code changes (the extractor version is a hash of its source). Papers missing from a new workbook are removed only with `--prune-missing`.

---

## 5. Tests

```bash
cd backend && pytest                 # 67 passed, 1 skipped without a GPU; no API keys, no network
cd frontend && npm test && npm run build
python -m scripts.run_benchmark      # retrieval benchmark → storage/benchmark_report.md
python -m scripts.run_benchmark --answers   # + answer metrics with Gemini (uses tokens)
```

---

## 6. Example questions

- What is the overpotential of Ni3S2 at 10 mA/cm2?
- Which materials were synthesized using hydrothermal methods?
- Compare nickel sulfide catalysts reported in different papers.
- Which catalysts have better stability under alkaline conditions?
- How are synthesis method, morphology and electrochemical activity related?
- What crystal phase was assigned to NiS in the NiS@CNTs paper, and with which JCPDS card?
- Which papers compare Fe-doped and undoped NiS2 under the same conditions?

---

## 7. Evaluation (full dataset, run in the build sandbox)

77 benchmark questions in 10 categories, generated from the dataset with fixed seeds (`app/evaluation/benchmark_questions.json`). They use **silver** relevance labels taken from the records, not expert judgements. Metrics are at paper level, k = 5.

| Config | Recall@5 | MRR |
|---|---|---|
| A. BM25 only | 0.783 | 0.745 |
| D. Graph only (SQLite mirror) | 0.797 | 0.640 |
| F. BM25 + Graph (extra config) | **0.923** | **0.834** |
| B / C / E (need BGE-M3 + FAISS) | not measured here | — |

Graph retrieval adds the most on multi-hop questions (Recall@5 0.75 against 0.00 for BM25) and synthesis questions (0.875 against 0.625). BM25 is better for title and DOI lookups. Caveats:
1. Multi-hop and synthesis questions were generated from graph relations, which favours graph retrieval.
2. Crystal-phase linking was added after a first benchmark run and evaluated on the same questions.

**Run `python -m scripts.run_benchmark` on your machine to measure B, C and E**, and add `--answers` for faithfulness, citation accuracy and relevancy. Full report: `docs/benchmark_report.md`.

---

## 8. Important data findings

1. **Column headers do not reliably match cell content.** Three row layouts exist:
   - `standard_ISP` (220 rows): article identity sits under the header "Complete sample Inventory", samples under "Material Composition…", and phases under "Article Identity…".
   - `standard_SPI` (95 rows): a different rotation of the same three columns.
   - `shifted_ISP` (98 rows, Sr No. 194–291): an extra study-summary column pushes every later section one column right, so evidence locations land in `Unnamed: 12`.

   Ingestion assigns each cell to its section by content and keeps the original header for provenance. The UI shows both. The researcher may want to fix this at the source.
2. **DOI `10.1039/d3cy01556d`** is used by two different papers (rows 376 and 377). Both are kept separate and flagged; one DOI is probably a data-entry error.
3. Some OER overpotentials in the source text are atypically low (< 120 mV at 10 mA cm⁻²). They are shown as reported, never corrected, with an amber "verify" flag on the Comparison page.

---

## 9. API

`GET /api/health` · `GET /api/system/health` · `GET /api/system/hardware` · `GET /api/dashboard/stats` ·
`POST /api/ingestion/upload` · `POST /api/ingestion/start` · `GET /api/ingestion/status` · `GET /api/ingestion/report` ·
`POST /api/chat` · `POST /api/chat/stream` (SSE) · `GET /api/chat/history` ·
`GET /api/papers` · `GET /api/papers/{paper_id}` · `GET /api/papers/search` · `GET /api/papers/facets` ·
`GET /api/graph/stats` · `POST /api/graph/query` · `GET /api/graph/explore/{entity_id}` · `GET /api/graph/search` ·
`POST /api/search/hybrid` · `GET /api/evaluation/metrics` · `POST /api/evaluation/run` · `GET /api/analytics/comparison` · `GET /api/analytics/overview`

OpenAPI: http://localhost:8000/docs. If `ADMIN_API_TOKEN` is set, mutating endpoints require an `X-Admin-Token` header.

---

## 10. Known limitations

- **Not run in the build sandbox:** live Neo4j, BGE-M3 / bge-reranker weights, the Gemini API and a real NVIDIA GPU. All have tests with fakes, and each degrades with an explicit message rather than a silent fallback.
- **Extraction is rule-based and approximate.** About 63% of overpotential values (1,533 of 2,434) are attributed to a named sample; the rest keep a raw label and lower confidence. Each value carries its source sentence, section, Excel row and column. Answers are generated from the evidence text itself, with machine-extracted values passed only as hints.
- `Author` and `CITES` nodes are in the schema but empty: the workbook has no author or citation data, and none is invented.
- Benchmark labels are silver (see §7). Answer-quality metrics need Gemini.
- Comparison groups require the same measurement type, current density and electrolyte, and flag mixed iR correction. Normalization (geometric vs ECSA) is visible in the source text but not yet a grouping key.
- Bracketed numbers like `[223]` are the dataset's own reference markers into the source PDFs. They are preserved, but PDF pages cannot be opened without the PDFs.

More detail: `docs/ARCHITECTURE.md`.
