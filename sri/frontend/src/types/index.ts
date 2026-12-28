export interface HardwareStatus {
  requested_mode: "CPU" | "GPU";
  active_mode: "CPU" | "GPU";
  use_gpu: boolean;
  cuda_available: boolean;
  device: string;
  device_name: string;
  device_index: number | null;
  device_count: number;
  cuda_version: string | null;
  torch_version: string | null;
  torch_available: boolean;
  gpu_memory_total_gb: number | null;
  gpu_memory_used_gb: number | null;
  gpu_memory_available_gb: number | null;
  gpu_memory_allocated_gb: number | null;
  gpu_memory_reserved_gb: number | null;
  gpu_memory_fraction: number | null;
  embedding_batch_size: number;
  rerank_batch_size: number;
  mixed_precision: boolean;
  fallback_active: boolean;
  fallback_reason: string | null;
  cpu_threads: number;
  dataloader_workers: number;
  models: Record<string, { loaded: boolean; error: string | null; load_seconds: number | null; device: string | null }>;
  source_of_truth: string;
}

export interface DashboardStats {
  papers: number;
  unique_dois: number;
  duplicate_doi_records: number;
  entities: number;
  relationships: number;
  measurements: number;
  chunks: number;
  indexed_vectors: number;
  graph: { backend: string; total_nodes: number | null; total_relationships: number | null };
  ingestion: { run_id?: string; status: string; stage?: string; finished_at?: string | null };
  neo4j: { connected: boolean; uri: string; error: string | null };
  gemini: { configured: boolean; model: string | null; api_key_set: boolean };
  recent_queries: { question: string; query_type: string; status: string; total_ms: number; created_at: string }[];
  retrieval: { queries: number; avg_retrieval_ms: number; avg_total_ms: number; by_status: Record<string, number> };
}

export interface Evidence {
  chunk_id: string;
  paper_id: string;
  title: string;
  doi: string | null;
  section: string;
  section_label: string;
  source_column: string;
  excel_row: number;
  text: string;
  evidence_refs: string[];
  locations: string[];
  sources: string[];
  graph_paths: string[];
  rerank_score: number | null;
  fused_score: number;
}

export interface Citation {
  n: number;
  block: string;
  chunk_id: string;
  paper_id: string;
  title: string;
  doi: string | null;
  section: string;
  excel_row: number;
  source_column: string;
  evidence_refs: string[];
  locations: string[];
  excerpt: string;
}

export interface MeasurementRec {
  measurement_id: string;
  paper_id: string;
  sample: string | null;
  type: string;
  value: number;
  unit: string;
  current_density: number | null;
  current_density_unit: string | null;
  electrolyte: string | null;
  ir_compensation: string | null;
  confidence: number;
  chunk_id: string | null;
  source_text: string;
}

export interface ComparisonRow {
  paper_title: string;
  doi: string | null;
  sample: string;
  measurement: string;
  value: string;
  unit: string;
  current_density: string | null;
  electrolyte: string | null;
  conditions: string | null;
  evidence_id: string;
  citation_number: number | null;
}

export type AnswerStatus = "verified" | "partially_verified" | "insufficient_evidence" | "llm_error" | "retrieval_only";

export interface ChatResponse {
  status: AnswerStatus;
  status_text: string;
  answer_markdown: string;
  direct_answer: string | null;
  claims: { claim: string; statement_type: string; citation_numbers: number[]; verified: boolean }[];
  removed_claims: { claim: string; issue: string | null }[];
  comparison_table: ComparisonRow[];
  conflicts: string[];
  limitations: string[];
  citations: Citation[];
  evidence: Evidence[];
  measurements: MeasurementRec[];
  graph: { linked_entities: Record<string, string[]>; paths: Record<string, string[]>; backend: string | null };
  retrieval: {
    query_type: string;
    secondary_types: string[];
    strategies: string[];
    weights: Record<string, number>;
    reasons: string[];
    sub_questions: string[];
    retrieval_query: string;
    counts: Record<string, number>;
    traces: Record<string, Record<string, unknown>>;
    timings_ms: Record<string, number>;
  };
  validation: { verdict: string; coverage: number | null; supported_claims: number; total_claims: number; issues: string[] };
  evidence_coverage: number | null;
  iterations: number;
  tokens: Record<string, number>;
  errors: string[];
  hardware: { active_mode: string; device: string; embedder_loaded: boolean; reranker_loaded: boolean };
  elapsed_ms: number;
  question: string;
  conversation_id?: string;
}

export interface StageEvent {
  node: string;
  label: string;
  hits?: number;
  selected?: number;
  verdict?: string;
  query_type?: string;
  strategies?: string[];
}

export interface PaperSummary {
  paper_id: string;
  sr_no: string | null;
  excel_row: number;
  title: string;
  doi: string | null;
  duplicate_doi: boolean;
  layout: string;
  year: number | null;
  materials: string[];
  methods: string[];
  topics: string[];
  n_samples: number;
  n_measurements: number;
}

export interface Page<T> { items: T[]; total: number; page: number; page_size: number }

export interface PaperDetail {
  paper_id: string;
  sr_no: string | null;
  excel_row: number;
  title: string;
  doi: string | null;
  doi_url: string | null;
  year: number | null;
  duplicate_doi: boolean;
  duplicates: { paper_id: string; title: string; excel_row: number }[];
  layout: string;
  layout_confidence: number;
  empty_fields: string[];
  sections: { section: string; label: string; source_column: string; text: string; header_mismatch: boolean }[];
  raw_row: Record<string, unknown>;
  entities: Record<string, { id: string; name: string; properties: Record<string, unknown>; section: string | null; method: string; confidence: number; chunk_id: string | null }[]>;
  findings: { id: string; text: string; section: string; statement_type: string; chunk_id: string | null }[];
  measurements: Record<string, unknown>[];
  evidence_locations: { location: string; count: number }[];
}

export interface GraphNode { id: string; label: string; name: string; props: Record<string, unknown> }
export interface GraphEdge { type: string; direction: "in" | "out"; props: Record<string, unknown>; node: GraphNode }
export interface ExploreResult { backend: string; node: GraphNode; edges: GraphEdge[] }

export interface IngestionRun {
  run_id?: string;
  status: string;
  stage?: string;
  source_file?: string;
  progress?: Record<string, number | string | string[]>;
  errors?: string[];
  started_at?: string;
  finished_at?: string | null;
  report?: Record<string, any>;
}
