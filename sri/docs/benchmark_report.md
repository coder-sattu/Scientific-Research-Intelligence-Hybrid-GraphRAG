# Retrieval benchmark (77 questions, graph backend: sqlite_mirror)

Silver-standard relevance from dataset records; paper-level metrics at k=5.

| Config | Status | Recall@5 | Precision@5 | MRR | Latency (ms) |
|---|---|---|---|---|---|
| A. BM25 only | completed | 0.7831 | 0.1941 | 0.7445 | 16 |
| B. Vector RAG only | unavailable | – | – | – | – |
| C. Vector + BM25 | unavailable | – | – | – | – |
| D. GraphRAG only | completed | 0.7972 | 0.212 | 0.6404 | 23 |
| E. Hybrid GraphRAG (router + rerank) | unavailable | – | – | – | – |
| F. BM25 + Graph (no vectors; extra) | completed | 0.9225 | 0.2169 | 0.8339 | 38 |

## Recall@5 by category

| Category | A | D | F |
|---|---|---|---|
| chemical_composition | 0.75 | 0.75 | 0.875 |
| comparative | 1.0 | 1.0 | 1.0 |
| direct_factual | 1.0 | 0.375 | 1.0 |
| durability | 0.875 | 1.0 | 1.0 |
| experimental_conditions | 1.0 | 1.0 | 1.0 |
| multi_hop | 0.0 | 0.75 | 0.6875 |
| numerical_measurement | 1.0 | 1.0 | 1.0 |
| paper_discovery | 0.8 | 0.3714 | 0.8571 |
| synthesis_methodology | 0.625 | 0.875 | 0.875 |

Unavailable configs: B. Vector RAG only (FAISS index is empty; run ingestion with embeddings); C. Vector + BM25 (FAISS index is empty; run ingestion with embeddings); E. Hybrid GraphRAG (router + rerank) (FAISS index is empty; run ingestion with embeddings)
