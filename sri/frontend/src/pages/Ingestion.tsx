import { useState } from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { CheckCircle2, FileSpreadsheet, Play, Upload } from "lucide-react";
import { api, errorMessage, setAdminToken } from "../services/api";
import { Badge, Empty, ErrorBox, KV, PageHeader, Spinner, Warning, fmt } from "../components/ui";

export default function Ingestion() {
  const qc = useQueryClient();
  const status = useQuery({ queryKey: ["ingStatus"], queryFn: api.ingestionStatus, refetchInterval: (q) => (q.state.data?.status === "running" ? 1500 : 10000) });
  const report = useQuery({ queryKey: ["ingReport", status.data?.status], queryFn: api.ingestionReport, retry: false });
  const runs = useQuery({ queryKey: ["ingRuns", status.data?.status], queryFn: api.ingestionRuns });
  const [upload, setUpload] = useState<any>();
  const [opts, setOpts] = useState({ extraction_strategy: "rule", skip_graph: false, skip_embeddings: false, prune_missing: false, force: false, promote_upload: true });
  const [err, setErr] = useState<string>();
  const [busy, setBusy] = useState(false);
  const [token, setToken] = useState("");

  async function onFile(file?: File) {
    if (!file) return;
    setErr(undefined); setBusy(true);
    try { setUpload(await api.upload(file)); } catch (e) { setErr(errorMessage(e)); } finally { setBusy(false); }
  }
  async function start() {
    setErr(undefined);
    try {
      await api.startIngestion({ ...opts, file_id: upload?.file_id });
      qc.invalidateQueries({ queryKey: ["ingStatus"] });
    } catch (e) { setErr(errorMessage(e)); }
  }
  const s = status.data;
  const running = s?.status === "running";
  const p = (s?.progress ?? {}) as Record<string, any>;
  const rep = report.data?.report;
  return (
    <div className="mx-auto max-w-7xl p-6">
      <PageHeader title="Ingestion Management" subtitle="Validate a workbook, then run the checkpointed pipeline. Re-running is safe: unchanged rows are skipped." />
      {err && <div className="mb-3"><ErrorBox error={err} /></div>}
      <div className="grid gap-4 lg:grid-cols-3">
        <section className="card">
          <div className="card-h">1 · Workbook</div>
          <div className="space-y-3 p-4 text-sm">
            <label className="flex cursor-pointer flex-col items-center gap-2 rounded-lg border-2 border-dashed border-slate-200 p-5 text-slate-500 hover:border-accent-500 dark:border-slate-700">
              <Upload className="h-5 w-5" /> Upload .xlsx to validate
              <input type="file" accept=".xlsx,.xlsm" className="hidden" onChange={(e) => onFile(e.target.files?.[0])} aria-label="Upload workbook" />
            </label>
            {busy && <Spinner label="Validating…" />}
            {upload ? (
              <div className="rounded-lg bg-slate-50 p-3 text-xs dark:bg-slate-800">
                <div className="mb-1 flex items-center gap-1 font-medium"><FileSpreadsheet className="h-4 w-4" />{upload.filename}</div>
                <KV k="Rows detected" v={upload.validation.rows_detected} /><KV k="Valid records" v={upload.validation.valid_records} />
                <KV k="Columns" v={upload.validation.column_count} /><KV k="Unique DOIs" v={upload.validation.unique_doi} />
                {upload.validation.warnings.map((w: string) => <div key={w} className="mt-1 text-amber-700">{w}</div>)}
              </div>
            ) : <p className="text-xs text-slate-500">Without an upload, the configured <code>EXCEL_FILE_PATH</code> is used.</p>}
          </div>
        </section>
        <section className="card">
          <div className="card-h">2 · Options</div>
          <div className="space-y-2 p-4 text-sm">
            <label className="block"><span className="label">Extraction strategy</span>
              <select className="input mt-1" value={opts.extraction_strategy} onChange={(e) => setOpts({ ...opts, extraction_strategy: e.target.value })}>
                <option value="rule">Rule-based (no LLM cost)</option><option value="hybrid">Hybrid (Gemini only where rules found nothing)</option><option value="gemini">Gemini-assisted (all papers)</option>
              </select></label>
            {([["skip_graph", "Skip Neo4j write"], ["skip_embeddings", "Skip embeddings"], ["prune_missing", "Remove papers not in this workbook"], ["force", "Force full rebuild"], ...(upload ? [["promote_upload", "Make uploaded file the configured source"]] : [])] as [keyof typeof opts, string][]).map(([k, l]) => (
              <label key={k} className="flex items-center gap-2"><input type="checkbox" checked={opts[k] as boolean} onChange={(e) => setOpts({ ...opts, [k]: e.target.checked })} />{l}</label>
            ))}
            <input className="input" placeholder="Admin token (if ADMIN_API_TOKEN set)" value={token} onChange={(e) => { setToken(e.target.value); setAdminToken(e.target.value); }} type="password" />
            <button className="btn-primary w-full justify-center" disabled={running} onClick={start}><Play className="h-4 w-4" />{running ? "Running…" : "Start ingestion"}</button>
          </div>
        </section>
        <section className="card">
          <div className="card-h">3 · Progress {s?.status && <Badge tone={s.status === "completed" ? "green" : s.status === "running" ? "teal" : s.status === "failed" ? "red" : "amber"}>{s.status}</Badge>}</div>
          <div className="space-y-3 p-4 text-sm" data-testid="ingestion-progress">
            {!s || s.status === "never_run" ? <Empty>No ingestion run yet.</Empty> : <>
              <div className="text-xs text-slate-500">Stage: <b>{s.stage}</b> · {s.run_id}</div>
              <Bar label="Stored" v={p.stored} t={p.papers_total} />
              <Bar label="Entity extraction" v={p.extracted} t={p.papers_total} />
              <Bar label="Graph import (Neo4j)" v={p.graphed} t={p.papers_total} />
              <Bar label="Embeddings" v={p.embed_done} t={p.embed_total} />
              {p.skipped_unchanged > 0 && <div className="text-xs text-slate-500">{p.skipped_unchanged} unchanged papers skipped</div>}
              {(s.errors ?? []).map((e) => <div key={e} className="text-xs text-rose-600">{e}</div>)}
            </>}
          </div>
        </section>
      </div>

      {rep ? <Report rep={rep} /> : report.isLoading ? <Spinner /> : null}

      <section className="card mt-4">
        <div className="card-h">Run history</div>
        <table className="tbl text-xs"><thead><tr><th>Run</th><th>Status</th><th>Stage</th><th>Started</th><th>Finished</th><th>Errors</th></tr></thead>
          <tbody>{runs.data?.items.map((r) => <tr key={r.run_id}><td className="font-mono">{r.run_id}</td><td>{r.status}</td><td>{r.stage}</td><td>{r.started_at && new Date(r.started_at).toLocaleString()}</td><td>{r.finished_at && new Date(r.finished_at).toLocaleString()}</td><td>{r.errors?.length ?? 0}</td></tr>)}</tbody></table>
      </section>
    </div>
  );
}

function Bar({ label, v, t }: { label: string; v?: number; t?: number }) {
  const pct = t ? Math.min(100, Math.round(((v ?? 0) / t) * 100)) : 0;
  return (
    <div><div className="mb-1 flex justify-between text-xs"><span>{label}</span><span className="num text-slate-500">{fmt(v ?? 0)} / {fmt(t ?? 0)}</span></div>
      <div className="h-1.5 rounded-full bg-slate-100 dark:bg-slate-800"><div className="h-full rounded-full bg-accent-600" style={{ width: `${pct}%` }} /></div></div>
  );
}

function Report({ rep }: { rep: Record<string, any> }) {
  const miss = Object.entries(rep.missing_values_by_column ?? {}) as [string, number][];
  return (
    <section className="card mt-4">
      <div className="card-h">Latest ingestion report <span className="text-xs font-normal text-slate-400">{rep.finished_at && new Date(rep.finished_at).toLocaleString()} · {rep.duration_seconds}s</span></div>
      <div className="grid gap-6 p-4 md:grid-cols-3">
        <div className="divide-y divide-slate-100 dark:divide-slate-800">
          <KV k="Rows (incl. header)" v={rep.total_rows_including_header} /><KV k="Records detected" v={rep.rows_detected} />
          <KV k="Valid records" v={rep.valid_records} /><KV k="Columns" v={rep.column_count} />
          <KV k="Populated DOIs" v={rep.populated_doi} /><KV k="Unique DOIs" v={rep.unique_doi} />
          <KV k="Papers changed" v={rep.papers_changed} /><KV k="Unchanged (skipped)" v={rep.papers_unchanged_skipped} />
          <KV k="Extraction" v={rep.extraction_strategy} />
        </div>
        <div className="divide-y divide-slate-100 dark:divide-slate-800">
          <KV k="Chunks" v={fmt(rep.database?.chunks)} /><KV k="Distinct entities" v={fmt(rep.database?.entities_distinct)} />
          <KV k="Relationships" v={fmt(rep.database?.relationships)} /><KV k="Measurements" v={fmt(rep.database?.measurements)} />
          <KV k="Neo4j written" v={rep.graph?.neo4j_written ? "yes" : "no"} /><KV k="Embeddings" v={`${rep.embeddings?.status}${rep.embeddings?.index_size ? ` (${fmt(rep.embeddings.index_size)} vectors)` : ""}`} />
          <KV k="Embedding device" v={rep.embeddings?.device} />
        </div>
        <div className="space-y-2 text-xs">
          <div className="label">Row layouts detected</div>
          {Object.entries(rep.layouts ?? {}).map(([k, v]) => <div key={k} className="flex justify-between"><span className="font-mono">{k}</span><span className="num">{String(v)}</span></div>)}
          <p className="text-slate-500">Column headers do not always match content; each cell is assigned to its section by content while the original header is kept for provenance.</p>
        </div>
      </div>
      {(rep.warnings?.length > 0 || rep.graph?.neo4j_error || rep.pipeline_errors?.length > 0) && (
        <div className="space-y-2 px-4 pb-4">
          {rep.warnings?.map((w: string) => <Warning key={w}>{w}</Warning>)}
          {rep.graph?.neo4j_error && <Warning title="Graph">{rep.graph.neo4j_error}</Warning>}
          {rep.pipeline_errors?.map((w: string) => <Warning key={w}>{w}</Warning>)}
        </div>
      )}
      <div className="grid gap-4 border-t border-slate-100 p-4 dark:border-slate-800 md:grid-cols-2">
        <div><div className="label mb-2">Missing values by column</div>
          <table className="tbl text-xs"><tbody>{miss.map(([k, v]) => <tr key={k}><td>{k}</td><td className="num text-right">{v}</td></tr>)}</tbody></table></div>
        <div><div className="label mb-2">Duplicate DOI groups</div>
          {Object.entries(rep.duplicate_doi_groups ?? {}).map(([doi, rows]: any) => (
            <div key={doi} className="mb-2 rounded border border-amber-200 p-2 text-xs dark:border-amber-900"><div className="font-mono">{doi}</div>
              {rows.map((r: any) => <div key={r.paper_id} className="flex gap-1"><CheckCircle2 className="h-3 w-3 text-slate-400" />row {r.excel_row}: {r.title}</div>)}</div>))}
        </div>
      </div>
    </section>
  );
}
