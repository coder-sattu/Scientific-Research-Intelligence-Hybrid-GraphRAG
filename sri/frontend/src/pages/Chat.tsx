import { useEffect, useRef, useState } from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { Link } from "react-router-dom";
import { CheckCircle2, Loader2, MessageSquarePlus, Send, ShieldAlert, Trash2 } from "lucide-react";
import { api, chatStream, errorMessage } from "../services/api";
import type { ChatResponse, StageEvent } from "../types";
import { Badge, Empty, ErrorBox, Warning } from "../components/ui";

interface Turn { question: string; response?: ChatResponse; error?: string; stages: StageEvent[] }

const EXAMPLES = [
  "What is the overpotential of Ni3S2 at 10 mA/cm2?",
  "Which materials were synthesized using hydrothermal methods?",
  "Compare nickel sulfide catalysts reported in different papers.",
  "Which catalysts have better stability under alkaline conditions?",
  "How are synthesis method, morphology and electrochemical activity related?",
];

const STATUS: Record<string, { tone: any; label: string }> = {
  verified: { tone: "green", label: "Verified against evidence" },
  partially_verified: { tone: "amber", label: "Partially verified" },
  insufficient_evidence: { tone: "slate", label: "Insufficient evidence" },
  llm_error: { tone: "red", label: "Generation failed" },
  retrieval_only: { tone: "slate", label: "Retrieval only" },
};

export default function Chat() {
  const qc = useQueryClient();
  const [turns, setTurns] = useState<Turn[]>([]);
  const [conv, setConv] = useState<string | undefined>();
  const [input, setInput] = useState("");
  const [busy, setBusy] = useState(false);
  const [selected, setSelected] = useState<{ turn: number; cite?: number } | null>(null);
  const bottom = useRef<HTMLDivElement>(null);
  const convs = useQuery({ queryKey: ["conversations"], queryFn: () => api.history() });

  useEffect(() => { bottom.current?.scrollIntoView({ behavior: "smooth" }); }, [turns]);

  async function ask(q: string) {
    if (!q.trim() || busy) return;
    setBusy(true);
    setInput("");
    const idx = turns.length;
    setTurns((t) => [...t, { question: q, stages: [] }]);
    try {
      const res = await chatStream(q, conv, (st) =>
        setTurns((t) => t.map((x, i) => (i === idx ? { ...x, stages: [...x.stages, st] } : x))));
      setConv(res.conversation_id);
      setTurns((t) => t.map((x, i) => (i === idx ? { ...x, response: res } : x)));
      setSelected({ turn: idx });
      qc.invalidateQueries({ queryKey: ["conversations"] });
    } catch (e) {
      setTurns((t) => t.map((x, i) => (i === idx ? { ...x, error: errorMessage(e) } : x)));
    } finally {
      setBusy(false);
    }
  }

  async function openConversation(id: string) {
    const h = await api.history(id);
    const out: Turn[] = [];
    for (const m of h.messages) {
      if (m.role === "user") out.push({ question: m.content, stages: [] });
      else if (out.length) out[out.length - 1].response = m.payload;
    }
    setTurns(out);
    setConv(id);
    setSelected(out.length ? { turn: out.length - 1 } : null);
  }

  const sel = selected ? turns[selected.turn]?.response : undefined;

  return (
    <div className="flex h-full">
      <aside className="hidden w-60 shrink-0 flex-col border-r border-slate-200 bg-white dark:border-slate-800 dark:bg-slate-900 xl:flex">
        <div className="p-3"><button className="btn-ghost w-full justify-center" onClick={() => { setTurns([]); setConv(undefined); setSelected(null); }}><MessageSquarePlus className="h-4 w-4" /> New conversation</button></div>
        <div className="flex-1 overflow-y-auto px-2 pb-3">
          {(convs.data?.items ?? []).map((c: any) => (
            <div key={c.conversation_id} className={`group flex items-center gap-1 rounded-lg px-2 py-1.5 text-sm ${c.conversation_id === conv ? "bg-slate-100 dark:bg-slate-800" : "hover:bg-slate-50 dark:hover:bg-slate-800/60"}`}>
              <button className="flex-1 truncate text-left" onClick={() => openConversation(c.conversation_id)}>{c.title}</button>
              <button className="invisible text-slate-400 hover:text-rose-600 group-hover:visible" aria-label="Delete conversation"
                onClick={async () => { await api.deleteConversation(c.conversation_id); qc.invalidateQueries({ queryKey: ["conversations"] }); }}>
                <Trash2 className="h-3.5 w-3.5" />
              </button>
            </div>
          ))}
        </div>
      </aside>

      <div className="flex min-w-0 flex-1 flex-col">
        <div className="flex-1 overflow-y-auto px-4 py-6">
          <div className="mx-auto max-w-3xl space-y-6">
            {turns.length === 0 && (
              <div className="py-10 text-center">
                <h1 className="text-lg font-semibold text-slate-900 dark:text-white">Ask the research dataset</h1>
                <p className="mt-1 text-sm text-slate-500">Answers come only from the 413 ingested paper records and are checked against the cited text.</p>
                <div className="mt-6 grid gap-2 sm:grid-cols-2">
                  {EXAMPLES.map((e) => <button key={e} className="card p-3 text-left text-sm hover:border-accent-500" onClick={() => ask(e)}>{e}</button>)}
                </div>
              </div>
            )}
            {turns.map((t, i) => (
              <div key={i} className="space-y-3">
                <div className="flex justify-end"><div className="max-w-[85%] rounded-2xl rounded-br-sm bg-accent-700 px-4 py-2 text-sm text-white">{t.question}</div></div>
                {t.error ? <ErrorBox error={t.error} /> : !t.response ? <StageList stages={t.stages} /> : (
                  <AnswerCard r={t.response} active={selected?.turn === i}
                    onCite={(n) => setSelected({ turn: i, cite: n })} onSelect={() => setSelected({ turn: i })} />
                )}
              </div>
            ))}
            <div ref={bottom} />
          </div>
        </div>
        <form className="border-t border-slate-200 bg-white p-3 dark:border-slate-800 dark:bg-slate-900" onSubmit={(e) => { e.preventDefault(); ask(input); }}>
          <div className="mx-auto flex max-w-3xl gap-2">
            <textarea className="input min-h-[44px] resize-none" rows={1} value={input} placeholder="Ask about catalysts, phases, synthesis or OER measurements…"
              onChange={(e) => setInput(e.target.value)} onKeyDown={(e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); ask(input); } }} aria-label="Question" />
            <button className="btn-primary" disabled={busy || input.trim().length < 3} aria-label="Send">{busy ? <Loader2 className="h-4 w-4 animate-spin" /> : <Send className="h-4 w-4" />}</button>
          </div>
        </form>
      </div>

      <aside className="hidden w-[420px] shrink-0 overflow-y-auto border-l border-slate-200 bg-white dark:border-slate-800 dark:bg-slate-900 lg:block">
        {sel ? <EvidencePanel r={sel} cite={selected?.cite} /> : <Empty>Citations, evidence, graph paths and the retrieval trace appear here.</Empty>}
      </aside>
    </div>
  );
}

function StageList({ stages }: { stages: StageEvent[] }) {
  return (
    <div className="card p-3 text-xs text-slate-500">
      {stages.length === 0 && <div className="flex items-center gap-2"><Loader2 className="h-3 w-3 animate-spin" /> Starting…</div>}
      {stages.map((s, i) => (
        <div key={i} className="flex items-center gap-2 py-0.5">
          {i === stages.length - 1 ? <Loader2 className="h-3 w-3 animate-spin" /> : <CheckCircle2 className="h-3 w-3 text-emerald-500" />}
          {s.label}
          {s.query_type && <Badge>{s.query_type}</Badge>}
          {s.hits !== undefined && <span className="num">{s.hits} hits</span>}
          {s.selected !== undefined && <span className="num">{s.selected} chunks</span>}
          {s.verdict && <Badge>{s.verdict}</Badge>}
        </div>
      ))}
    </div>
  );
}

function withCitationLinks(md: string) {
  return md.replace(/\[(\d+)\]/g, "[\\[$1\\]](#cite-$1)");
}

export function AnswerCard({ r, onCite, onSelect, active }: { r: ChatResponse; onCite: (n: number) => void; onSelect: () => void; active: boolean }) {
  const st = STATUS[r.status] ?? STATUS.insufficient_evidence;
  return (
    <div className={`card p-4 ${active ? "ring-2 ring-accent-100 dark:ring-accent-800" : ""}`} onClick={onSelect}>
      <div className="mb-2 flex flex-wrap items-center gap-2">
        <Badge tone={st.tone}>{r.status === "verified" ? <CheckCircle2 className="h-3 w-3" /> : <ShieldAlert className="h-3 w-3" />}{st.label}</Badge>
        <Badge tone="violet">{r.retrieval.query_type?.replace(/_/g, " ")}</Badge>
        <span className="text-xs text-slate-500">{r.retrieval.strategies?.join(" + ")}</span>
        {r.evidence_coverage !== null && r.evidence_coverage !== undefined && (
          <Badge tone="teal" title="Share of generated claims verified against cited evidence">coverage {Math.round(r.evidence_coverage * 100)}%</Badge>
        )}
        <span className="num ml-auto text-xs text-slate-400">{(r.elapsed_ms / 1000).toFixed(1)} s</span>
      </div>
      {(r.status === "insufficient_evidence" || r.status === "llm_error") && (
        <div className="mb-2"><Warning title={r.status === "llm_error" ? "No answer generated" : "Insufficient evidence"}>{r.status_text}</Warning></div>
      )}
      <div className="prose-sci text-sm">
        <ReactMarkdown remarkPlugins={[remarkGfm]}
          components={{ a: ({ href, children }) => href?.startsWith("#cite-")
            ? <button className="mx-0.5 rounded bg-accent-50 px-1 text-xs font-semibold text-accent-700 hover:bg-accent-100 dark:bg-accent-800/40 dark:text-accent-100" onClick={(e) => { e.stopPropagation(); onCite(Number(href.slice(6))); }}>{children}</button>
            : <a href={href} target="_blank" rel="noreferrer" className="text-accent-700 underline">{children}</a> }}>
          {withCitationLinks(r.status === "llm_error" || r.status === "insufficient_evidence" ? r.answer_markdown.split("\n\n").slice(1).join("\n\n") : r.answer_markdown)}
        </ReactMarkdown>
      </div>
      {r.comparison_table.length > 0 && (
        <div className="mt-3 overflow-x-auto">
          <table className="tbl text-xs">
            <thead><tr><th>Paper</th><th>Sample</th><th>Measurement</th><th>Value</th><th>j</th><th>Electrolyte</th><th>Conditions</th><th>Ref</th></tr></thead>
            <tbody>{r.comparison_table.map((row, i) => (
              <tr key={i}><td className="max-w-[180px] truncate" title={row.paper_title}>{row.paper_title}</td><td>{row.sample}</td><td>{row.measurement}</td>
                <td className="num">{row.value} {row.unit}</td><td className="num">{row.current_density ?? "—"}</td><td>{row.electrolyte ?? "—"}</td><td>{row.conditions ?? "—"}</td>
                <td>{row.citation_number && <button className="text-accent-700" onClick={() => onCite(row.citation_number!)}>[{row.citation_number}]</button>}</td></tr>
            ))}</tbody>
          </table>
        </div>
      )}
    </div>
  );
}

function EvidencePanel({ r, cite }: { r: ChatResponse; cite?: number }) {
  const [tab, setTab] = useState<"citations" | "evidence" | "graph" | "trace" | "measurements">(r.citations.length ? "citations" : "evidence");
  useEffect(() => { setTab(r.citations.length ? "citations" : "evidence"); }, [r]);
  useEffect(() => { if (cite) setTab("citations"); }, [cite]);
  useEffect(() => { if (cite) document.getElementById(`c-${cite}`)?.scrollIntoView({ block: "center" }); }, [cite, tab]);
  const tabs = [["citations", `Citations (${r.citations.length})`], ["evidence", `Evidence (${r.evidence.length})`], ["graph", "Graph"], ["measurements", `Values (${r.measurements.length})`], ["trace", "Trace"]] as const;
  return (
    <div>
      <div className="sticky top-0 z-10 flex gap-1 overflow-x-auto border-b border-slate-200 bg-white px-2 pt-2 dark:border-slate-800 dark:bg-slate-900">
        {tabs.map(([k, l]) => <button key={k} onClick={() => setTab(k)} className={`whitespace-nowrap border-b-2 px-2 pb-2 text-xs font-medium ${tab === k ? "border-accent-600 text-accent-700" : "border-transparent text-slate-500"}`}>{l}</button>)}
      </div>
      <div className="space-y-3 p-3">
        {tab === "citations" && (r.citations.length === 0 ? <Empty>No verified citations for this answer.</Empty> : r.citations.map((c) => (
          <div id={`c-${c.n}`} key={c.n} className={`rounded-lg border p-3 text-xs ${cite === c.n ? "border-accent-500 bg-accent-50/50 dark:bg-accent-800/20" : "border-slate-200 dark:border-slate-800"}`}>
            <div className="mb-1 flex items-start gap-2"><span className="rounded bg-accent-700 px-1.5 font-semibold text-white">{c.n}</span>
              <Link to={`/papers/${c.paper_id}`} className="font-medium text-slate-900 hover:text-accent-700 dark:text-white">{c.title}</Link></div>
            <div className="mb-2 flex flex-wrap gap-1 text-slate-500">
              {c.doi && <a className="text-accent-700 underline" href={`https://doi.org/${c.doi}`} target="_blank" rel="noreferrer">{c.doi}</a>}
              <Badge>{c.section}</Badge><Badge>Excel row {c.excel_row}</Badge>
            </div>
            <p className="whitespace-pre-wrap leading-relaxed text-slate-700 dark:text-slate-300">{c.excerpt}</p>
            <div className="mt-2 text-[11px] text-slate-400">Column: “{c.source_column}”{c.locations.length > 0 && ` · ${c.locations.slice(0, 6).join(", ")}`}</div>
          </div>
        )))}
        {tab === "evidence" && r.evidence.map((e) => (
          <div key={e.chunk_id} className="rounded-lg border border-slate-200 p-3 text-xs dark:border-slate-800">
            <Link to={`/papers/${e.paper_id}`} className="font-medium hover:text-accent-700">{e.title}</Link>
            <div className="my-1 flex flex-wrap gap-1">{e.sources.map((s) => <Badge key={s} tone="teal">{s}</Badge>)}<Badge>{e.section_label}</Badge>
              {e.rerank_score !== null && <span className="num text-slate-400">rerank {e.rerank_score.toFixed(2)}</span>}</div>
            <p className="line-clamp-6 whitespace-pre-wrap text-slate-600 dark:text-slate-400">{e.text}</p>
            {e.graph_paths.length > 0 && <div className="mt-1 text-violet-600">{e.graph_paths[0]}</div>}
          </div>
        ))}
        {tab === "graph" && (
          <div className="space-y-3 text-xs">
            <div className="text-slate-500">Graph backend: <b>{r.graph.backend ?? "not used"}</b></div>
            {Object.entries(r.graph.linked_entities ?? {}).map(([t, v]) => (
              <div key={t}><div className="label mb-1">{t}</div><div className="flex flex-wrap gap-1">{v.map((x) => <Badge key={x} tone="violet">{x}</Badge>)}</div></div>
            ))}
            {Object.entries(r.graph.paths ?? {}).slice(0, 12).map(([cid, ps]) => (
              <div key={cid} className="rounded border border-slate-200 p-2 dark:border-slate-800">{ps.map((p, i) => <div key={i} className="font-mono text-[11px]">{p}</div>)}</div>
            ))}
            {Object.keys(r.graph.linked_entities ?? {}).length === 0 && <Empty>No graph entities linked for this question.</Empty>}
          </div>
        )}
        {tab === "measurements" && (r.measurements.length === 0 ? <Empty>No structured measurements matched.</Empty> : (
          <table className="tbl text-xs"><thead><tr><th>Sample</th><th>Value</th><th>j</th><th>Electrolyte</th></tr></thead>
            <tbody>{r.measurements.map((m) => <tr key={m.measurement_id} title={m.source_text}><td>{m.sample ?? <i className="text-slate-400">unattributed</i>}</td><td className="num">{m.value} {m.unit}</td><td className="num">{m.current_density ?? "—"}</td><td>{m.electrolyte ?? "—"}</td></tr>)}</tbody></table>
        ))}
        {tab === "trace" && (
          <div className="space-y-2 text-xs">
            <div><span className="label">Query type</span> {r.retrieval.query_type} {r.retrieval.secondary_types?.length ? `(also ${r.retrieval.secondary_types.join(", ")})` : ""}</div>
            <div><span className="label">Strategies</span> {r.retrieval.strategies.map((s) => `${s}×${r.retrieval.weights[s]}`).join(", ")}</div>
            <div><span className="label">Hits</span> {Object.entries(r.retrieval.counts).map(([k, v]) => `${k}: ${v}`).join(" · ")}</div>
            {r.retrieval.sub_questions.length > 0 && <div><span className="label">Sub-questions</span><ul className="list-disc pl-4">{r.retrieval.sub_questions.map((q) => <li key={q}>{q}</li>)}</ul></div>}
            <div><span className="label">Validation</span> {r.validation.verdict} · {r.validation.supported_claims}/{r.validation.total_claims} claims · iterations {r.iterations}</div>
            {r.validation.issues?.length > 0 && <ul className="list-disc pl-4 text-amber-700">{r.validation.issues.map((x, i) => <li key={i}>{x}</li>)}</ul>}
            <div><span className="label">Timings (ms)</span> {Object.entries(r.retrieval.timings_ms).map(([k, v]) => `${k} ${v}`).join(" · ")}</div>
            <div><span className="label">Tokens</span> {Object.entries(r.tokens).map(([k, v]) => `${k} ${v}`).join(" · ") || "0"}</div>
            <div><span className="label">Hardware</span> {r.hardware.active_mode} ({r.hardware.device})</div>
            <ul className="list-disc pl-4 text-slate-500">{r.retrieval.reasons?.map((x, i) => <li key={i}>{x}</li>)}</ul>
            {r.errors.length > 0 && <div className="text-rose-600">{r.errors.join(" | ")}</div>}
                      </div>
        )}
      </div>
    </div>
  );
}
