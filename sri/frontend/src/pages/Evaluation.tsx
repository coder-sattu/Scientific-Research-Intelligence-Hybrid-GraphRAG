import { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { Play } from "lucide-react";
import { Bar, BarChart, CartesianGrid, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { api, errorMessage } from "../services/api";
import { Badge, Empty, ErrorBox, PageHeader, Spinner, StatCard, Warning, fmt } from "../components/ui";

const ALL = ["A_bm25", "B_vector", "C_vector_bm25", "D_graph", "E_hybrid", "F_bm25_graph"];

export default function Evaluation() {
  const m = useQuery({ queryKey: ["evalMetrics"], queryFn: api.evalMetrics, refetchInterval: (q) => (q.state.data?.runs?.[0]?.status === "running" ? 3000 : false) });
  const [sel, setSel] = useState<string[]>(ALL);
  const [answers, setAnswers] = useState(false);
  const [err, setErr] = useState<string>();
  async function run() {
    setErr(undefined);
    try { await api.runEval({ configs: sel, with_answers: answers }); m.refetch(); } catch (e) { setErr(errorMessage(e)); }
  }
  if (m.isLoading) return <Spinner />;
  if (m.error || !m.data) return <div className="p-6"><ErrorBox error={m.error} /></div>;
  const d = m.data;
  const res = d.latest?.results;
  const configs = res ? Object.entries(res.configs as Record<string, any>) : [];
  const chart = configs.filter(([, v]) => v.status === "completed").map(([k, v]) => ({ name: k.split("_")[0], "Recall@5": v.overall["recall@5"], "Precision@5": v.overall["precision@5"], MRR: v.overall.mrr }));
  const cats = Array.from(new Set(configs.flatMap(([, v]) => Object.keys(v.by_category ?? {}))));
  const tokens = (d.llm_usage ?? []).reduce((a: number, u: any) => a + u.total_tokens, 0);
  const running = d.runs?.[0]?.status === "running";
  return (
    <div className="mx-auto max-w-7xl p-6">
      <PageHeader title="Evaluation" subtitle={`Benchmark of ${d.benchmark_size} questions across 10 categories (silver labels from dataset records).`} />
      {err && <div className="mb-3"><ErrorBox error={err} /></div>}
      <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
        <StatCard label="Gemini tokens (all time)" value={fmt(tokens)} />
        <StatCard label="Gemini API failures" value={fmt(d.api_failures)} />
        <StatCard label="LLM calls" value={fmt((d.llm_usage ?? []).reduce((a: number, u: any) => a + u.calls, 0))} />
        <StatCard label="Avg retrieval latency" value={`${fmt(d.query_latency?.length ? d.query_latency.reduce((a: number, q: any) => a + q.avg_retrieval_ms * q.count, 0) / d.query_latency.reduce((a: number, q: any) => a + q.count, 0) : 0)} ms`} />
      </div>
      <section className="card mt-4">
        <div className="card-h">Run benchmark {running && <Badge tone="teal">running…</Badge>}</div>
        <div className="flex flex-wrap items-center gap-4 p-4 text-sm">
          {ALL.map((c) => <label key={c} className="flex items-center gap-1.5"><input type="checkbox" checked={sel.includes(c)} onChange={(e) => setSel(e.target.checked ? [...sel, c] : sel.filter((x) => x !== c))} />{d.configs?.[c] ?? c}</label>)}
          <label className="flex items-center gap-1.5"><input type="checkbox" checked={answers} onChange={(e) => setAnswers(e.target.checked)} />Also evaluate answers with Gemini (uses tokens)</label>
          <button className="btn-primary ml-auto" onClick={run} disabled={running || !sel.length}><Play className="h-4 w-4" /> Run</button>
        </div>
      </section>
      {!res ? <div className="card mt-4"><Empty>No completed evaluation yet.</Empty></div> : (
        <>
          <div className="mt-4 grid gap-4 lg:grid-cols-2">
            <section className="card">
              <div className="card-h">Retrieval quality by configuration <span className="text-xs font-normal text-slate-400">graph: {res.graph_backend}</span></div>
              <div className="h-72 p-2">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={chart}><CartesianGrid strokeDasharray="3 3" vertical={false} stroke="#e2e8f0" /><XAxis dataKey="name" fontSize={12} /><YAxis domain={[0, 1]} fontSize={11} /><Tooltip /><Legend />
                    <Bar dataKey="Recall@5" fill="#0d9488" /><Bar dataKey="Precision@5" fill="#7c3aed" /><Bar dataKey="MRR" fill="#ea580c" /></BarChart>
                </ResponsiveContainer>
              </div>
            </section>
            <section className="card overflow-x-auto">
              <div className="card-h">Summary</div>
              <table className="tbl text-xs"><thead><tr><th>Config</th><th>Status</th><th>R@5</th><th>P@5</th><th>MRR</th><th>ms</th></tr></thead>
                <tbody>{configs.map(([k, v]) => (
                  <tr key={k}><td>{v.label}</td><td>{v.status === "completed" ? <Badge tone="green">ok</Badge> : <Badge tone="amber" title={v.error}>unavailable</Badge>}</td>
                    <td className="num">{v.overall["recall@5"] ?? "—"}</td><td className="num">{v.overall["precision@5"] ?? "—"}</td><td className="num">{v.overall.mrr ?? "—"}</td><td className="num">{v.overall.latency_ms ? Math.round(v.overall.latency_ms) : "—"}</td></tr>))}</tbody></table>
              {configs.some(([, v]) => v.status !== "completed") && <div className="p-3"><Warning>Some configurations need the local embedding model / FAISS index: {configs.filter(([, v]) => v.status !== "completed").map(([, v]) => v.error).filter((x, i, a) => a.indexOf(x) === i).join("; ")}</Warning></div>}
              <p className="p-3 text-xs text-slate-500">{res.note} Precision@5 is bounded by ~0.2 when only one paper is relevant.</p>
            </section>
          </div>
          <section className="card mt-4 overflow-x-auto">
            <div className="card-h">Recall@5 by question category</div>
            <table className="tbl text-xs"><thead><tr><th>Category</th>{configs.filter(([, v]) => v.status === "completed").map(([k]) => <th key={k}>{k.split("_")[0]}</th>)}</tr></thead>
              <tbody>{cats.map((c) => <tr key={c}><td>{c.replace(/_/g, " ")}</td>{configs.filter(([, v]) => v.status === "completed").map(([k, v]) => <td key={k} className="num">{v.by_category?.[c]?.["recall@5"] ?? "—"}</td>)}</tr>)}</tbody></table>
          </section>
          {res.answers && (
            <section className="card mt-4 p-4 text-sm">
              <div className="mb-2 font-semibold">Answer quality</div>
              {res.answers.status !== "completed" ? <Warning>{res.answers.reason}</Warning> : (
                <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
                  {["faithfulness", "citation_accuracy", "answer_relevancy", "numeric_value_match", "unanswerable_correctly_declined", "avg_latency_ms", "gemini_tokens", "api_failures"].map((k) => (
                    <StatCard key={k} label={k.replace(/_/g, " ")} value={fmt(res.answers[k], 3)} />))}
                </div>
              )}
            </section>
          )}
        </>
      )}
    </div>
  );
}
