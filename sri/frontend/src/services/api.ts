import axios from "axios";
import type {
  ChatResponse, DashboardStats, ExploreResult, HardwareStatus, IngestionRun, Page, PaperDetail, PaperSummary, StageEvent,
} from "../types";

export const API_BASE = import.meta.env.VITE_API_URL ?? "";
export const http = axios.create({ baseURL: API_BASE, timeout: 180_000 });

const ADMIN_KEY = "sri-admin-token";
http.interceptors.request.use((cfg) => {
  const t = typeof localStorage !== "undefined" ? localStorage.getItem(ADMIN_KEY) : null;
  if (t) cfg.headers.set("X-Admin-Token", t);
  return cfg;
});

export function errorMessage(e: unknown): string {
  if (axios.isAxiosError(e)) {
    const d = e.response?.data as { error?: string; detail?: unknown } | undefined;
    if (d?.error) return d.error;
    if (typeof d?.detail === "string") return d.detail;
    if (Array.isArray(d?.detail)) return "Invalid request";
    return e.message;
  }
  return e instanceof Error ? e.message : String(e);
}

const get = <T,>(url: string, params?: object) => http.get<T>(url, { params }).then((r) => r.data);
const post = <T,>(url: string, body?: object) => http.post<T>(url, body).then((r) => r.data);

export const api = {
  hardware: () => get<HardwareStatus>("/api/system/hardware"),
  systemHealth: () => get<Record<string, any>>("/api/system/health"),
  dashboard: () => get<DashboardStats>("/api/dashboard/stats"),
  overview: () => get<Record<string, any>>("/api/analytics/overview"),
  comparison: (p: object) => get<Record<string, any>>("/api/analytics/comparison", p),
  papers: (p: object) => get<Page<PaperSummary>>("/api/papers", p),
  paper: (id: string) => get<PaperDetail>(`/api/papers/${id}`),
  paperSearch: (q: string) => get<{ items: any[] }>("/api/papers/search", { q }),
  facets: () => get<Record<string, { name: string; papers: number }[]>>("/api/papers/facets", { limit: 60 }),
  chat: (question: string, conversation_id?: string) => post<ChatResponse>("/api/chat", { question, conversation_id }),
  history: (conversation_id?: string) => get<any>("/api/chat/history", conversation_id ? { conversation_id } : {}),
  deleteConversation: (id: string) => http.delete(`/api/chat/history/${id}`),
  graphStats: () => get<Record<string, any>>("/api/graph/stats"),
  graphSearch: (q: string, labels?: string[]) =>
    http.get<{ backend: string; items: { id: string; label: string; name: string }[] }>("/api/graph/search", {
      params: { q, labels, limit: 15 }, paramsSerializer: { indexes: null },
    }).then((r) => r.data),
  explore: (id: string, limit = 30) => get<ExploreResult>(`/api/graph/explore/${encodeURIComponent(id)}`, { limit }),
  namedQueries: () => get<{ queries: { name: string; params: string[] }[] }>("/api/graph/named-queries"),
  graphQuery: (query_name: string, params: object, limit = 100) =>
    post<{ backend: string; rows: Record<string, any>[] }>("/api/graph/query", { query_name, params, limit }),
  hybrid: (query: string) => post<any>("/api/search/hybrid", { query, top_k: 10 }),
  ingestionStatus: () => get<IngestionRun>("/api/ingestion/status"),
  ingestionReport: () => get<IngestionRun>("/api/ingestion/report"),
  ingestionRuns: () => get<{ items: IngestionRun[] }>("/api/ingestion/runs"),
  upload: (file: File) => {
    const fd = new FormData();
    fd.append("file", file);
    return http.post<any>("/api/ingestion/upload", fd).then((r) => r.data);
  },
  startIngestion: (body: object) => post<{ run_id: string }>("/api/ingestion/start", body),
  evalMetrics: () => get<Record<string, any>>("/api/evaluation/metrics"),
  runEval: (body: object) => post<{ run_id: string }>("/api/evaluation/run", body),
};

export function setAdminToken(t: string) {
  if (t) localStorage.setItem(ADMIN_KEY, t);
  else localStorage.removeItem(ADMIN_KEY);
}

/** POST + read server-sent events (stage updates, then final response). */
export async function chatStream(
  question: string,
  conversationId: string | undefined,
  onStage: (e: StageEvent) => void,
  signal?: AbortSignal,
): Promise<ChatResponse> {
  const res = await fetch(`${API_BASE}/api/chat/stream`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question, conversation_id: conversationId }),
    signal,
  });
  if (!res.ok || !res.body) throw new Error(`Request failed (${res.status})`);
  const reader = res.body.getReader();
  const dec = new TextDecoder();
  let buf = "";
  let final: ChatResponse | null = null;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    buf += dec.decode(value, { stream: true });
    let i;
    while ((i = buf.indexOf("\n\n")) >= 0) {
      const raw = buf.slice(0, i);
      buf = buf.slice(i + 2);
      const ev = /^event: (.*)$/m.exec(raw)?.[1];
      const data = /^data: (.*)$/m.exec(raw)?.[1];
      if (!ev || !data) continue;
      const parsed = JSON.parse(data);
      if (ev === "stage") onStage(parsed);
      else if (ev === "final") final = parsed;
      else if (ev === "error") throw new Error(parsed.error);
    }
  }
  if (!final) throw new Error("Stream ended without a result");
  return final;
}
