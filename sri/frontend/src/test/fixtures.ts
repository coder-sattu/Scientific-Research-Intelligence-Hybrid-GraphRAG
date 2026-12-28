import type { ChatResponse, DashboardStats, HardwareStatus } from "../types";

export const cpuHw: HardwareStatus = {
  requested_mode: "CPU", active_mode: "CPU", use_gpu: false, cuda_available: false, device: "cpu", device_name: "Test CPU",
  device_index: null, device_count: 0, cuda_version: null, torch_version: "2.x", torch_available: true,
  gpu_memory_total_gb: null, gpu_memory_used_gb: null, gpu_memory_available_gb: null, gpu_memory_allocated_gb: null,
  gpu_memory_reserved_gb: null, gpu_memory_fraction: null, embedding_batch_size: 4, rerank_batch_size: 4,
  mixed_precision: false, fallback_active: false, fallback_reason: null, cpu_threads: 8, dataloader_workers: 0,
  models: { embedder: { loaded: false, error: null, load_seconds: null, device: null } }, source_of_truth: ".env",
};
export const gpuHw: HardwareStatus = {
  ...cpuHw, requested_mode: "GPU", active_mode: "GPU", use_gpu: true, cuda_available: true, device: "cuda:0",
  device_name: "NVIDIA RTX Test", device_index: 0, device_count: 1, cuda_version: "12.4", gpu_memory_total_gb: 8,
  gpu_memory_used_gb: 2, gpu_memory_available_gb: 6, embedding_batch_size: 32, rerank_batch_size: 32, mixed_precision: true,
};
export const fallbackHw: HardwareStatus = { ...cpuHw, requested_mode: "GPU", use_gpu: true, fallback_active: true, fallback_reason: "CUDA is not available" };

export const dashboard: DashboardStats = {
  papers: 413, unique_dois: 412, duplicate_doi_records: 2, entities: 8900, relationships: 57885, measurements: 4758,
  chunks: 5911, indexed_vectors: 5911, graph: { backend: "neo4j", total_nodes: 20000, total_relationships: 57885 },
  ingestion: { status: "completed", finished_at: null }, neo4j: { connected: true, uri: "bolt://x", error: null },
  gemini: { configured: true, model: "gemini-test", api_key_set: true },
  recent_queries: [{ question: "What is the overpotential of NiS@CNTs?", query_type: "numerical_measurement", status: "verified", total_ms: 900, created_at: "2026-12-10T00:00:00Z" }],
  retrieval: { queries: 1, avg_retrieval_ms: 120, avg_total_ms: 900, by_status: { verified: 1 } },
};

export const chatResponse: ChatResponse = {
  status: "verified", status_text: "All claims verified.", direct_answer: "NiS@CNTs shows 330 mV at 40 mA cm⁻².",
  answer_markdown: "NiS@CNTs shows 330 mV at 40 mA cm⁻².\n\n**Evidence**\n\n- η = 330 mV at 40 mA cm⁻² [1] — *reported result*",
  claims: [], removed_claims: [], comparison_table: [], conflicts: [], limitations: [],
  citations: [{ n: 1, block: "E1", chunk_id: "C1", paper_id: "P1", title: "Multi-walled carbon nanotubes with embedded nickel sulphide", doi: "10.1016/j.ijhydene.2024.04.131", section: "OER activity", excel_row: 2, source_column: "OER activity and supporting electrochemical descriptors", evidence_refs: ["223"], locations: ["Table 1"], excerpt: "NiS@CNTs, η = 330 mV at 40 mA cm⁻²" }],
  evidence: [], measurements: [], graph: { linked_entities: { Catalyst: ["NiS@CNTs"] }, paths: {}, backend: "neo4j" },
  retrieval: { query_type: "numerical_measurement", secondary_types: [], strategies: ["vector", "keyword", "measurement"], weights: { vector: 1, keyword: 1, measurement: 1.3 }, reasons: [], sub_questions: [], retrieval_query: "", counts: { vector: 20 }, traces: {}, timings_ms: {} },
  validation: { verdict: "verified", coverage: 1, supported_claims: 1, total_claims: 1, issues: [] }, evidence_coverage: 1,
  iterations: 1, tokens: { answer: 1200 }, errors: [], hardware: { active_mode: "CPU", device: "cpu", embedder_loaded: true, reranker_loaded: true },
  elapsed_ms: 1500, question: "q", conversation_id: "conv_1",
};
