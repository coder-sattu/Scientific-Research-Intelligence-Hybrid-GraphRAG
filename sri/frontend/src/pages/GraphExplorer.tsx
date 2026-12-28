import { useCallback, useEffect, useMemo, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { Link, useSearchParams } from "react-router-dom";
import type { ElementDefinition } from "cytoscape";
import { Play, RotateCcw, Search } from "lucide-react";
import { api, errorMessage } from "../services/api";
import type { GraphNode } from "../types";
import { GraphCanvas, LABEL_COLORS } from "../components/GraphCanvas";
import { Badge, Empty, ErrorBox, Spinner } from "../components/ui";

const DEFAULT_PARAMS: Record<string, string> = { formula: "Ni3S2", method: "hydrothermal", current_density: "10", unit: "mA cm-2", electrolyte: "1 M KOH", crystal_system: "" };

export default function GraphExplorer() {
  const [sp] = useSearchParams();
  const [q, setQ] = useState("");
  const [nodes, setNodes] = useState<Record<string, GraphNode>>({});
  const [edges, setEdges] = useState<{ id: string; source: string; target: string; type: string }[]>([]);
  const [selected, setSelected] = useState<string>();
  const [hidden, setHidden] = useState<Set<string>>(new Set(["Evidence"]));
  const [err, setErr] = useState<string>();
  const [backend, setBackend] = useState<string>();
  const [limit, setLimit] = useState(30);
  const stats = useQuery({ queryKey: ["graphStats"], queryFn: api.graphStats });
  const search = useQuery({ queryKey: ["gsearch", q], queryFn: () => api.graphSearch(q), enabled: q.length >= 2 });

  const expand = useCallback(async (id: string) => {
    try {
      setErr(undefined);
      const r = await api.explore(id, limit);
      setBackend(r.backend);
      setNodes((n) => {
        const out = { ...n, [r.node.id]: r.node };
        r.edges.forEach((e) => { out[e.node.id] ??= e.node; });
        return out;
      });
      setEdges((es) => {
        const have = new Set(es.map((e) => e.id));
        const add = r.edges.map((e) => {
          const [s, t] = e.direction === "out" ? [r.node.id, e.node.id] : [e.node.id, r.node.id];
          return { id: `${s}|${e.type}|${t}`, source: s, target: t, type: e.type };
        }).filter((e) => !have.has(e.id));
        return [...es, ...add];
      });
      setSelected(id);
    } catch (e) { setErr(errorMessage(e)); }
  }, [limit]);

  useEffect(() => { const f = sp.get("focus"); if (f) expand(f); }, [sp]); // eslint-disable-line react-hooks/exhaustive-deps

  const elements: ElementDefinition[] = useMemo(() => {
    const vis = Object.values(nodes).filter((n) => !hidden.has(n.label));
    const ids = new Set(vis.map((n) => n.id));
    return [
      ...vis.map((n) => ({ data: { id: n.id, short: (n.name ?? n.id).slice(0, 40), kind: n.label, color: LABEL_COLORS[n.label] ?? "#64748b" } })),
      ...edges.filter((e) => ids.has(e.source) && ids.has(e.target)).map((e) => ({ data: e })),
    ];
  }, [nodes, edges, hidden]);
  const labels = Array.from(new Set(Object.values(nodes).map((n) => n.label)));
  const sel = selected ? nodes[selected] : undefined;

  return (
    <div className="flex h-full">
      <aside className="w-72 shrink-0 space-y-4 overflow-y-auto border-r border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-slate-900">
        <div>
          <div className="label mb-1">Find entity</div>
          <div className="relative"><Search className="absolute left-2.5 top-2.5 h-4 w-4 text-slate-400" />
            <input className="input pl-8" placeholder="Ni3S2, hydrothermal, NiS@CNTs…" value={q} onChange={(e) => setQ(e.target.value)} aria-label="Search entities" /></div>
          <ul className="mt-2 space-y-1">
            {search.data?.items.map((i) => (
              <li key={i.id}><button className="flex w-full items-center gap-2 rounded px-2 py-1 text-left text-sm hover:bg-slate-50 dark:hover:bg-slate-800" onClick={() => expand(i.id)}>
                <span className="h-2 w-2 rounded-full" style={{ background: LABEL_COLORS[i.label] ?? "#64748b" }} />
                <span className="flex-1 truncate">{i.name}</span><span className="text-[10px] text-slate-400">{i.label}</span></button></li>
            ))}
          </ul>
        </div>
        <div className="flex items-center gap-2 text-xs">
          <span className="label">Expand limit</span>
          <select className="input !w-20 !py-0.5" value={limit} onChange={(e) => setLimit(Number(e.target.value))}>{[15, 30, 60, 100].map((n) => <option key={n}>{n}</option>)}</select>
          <button className="btn-ghost !px-2 !py-1" onClick={() => { setNodes({}); setEdges([]); setSelected(undefined); }} title="Clear graph"><RotateCcw className="h-3.5 w-3.5" /></button>
        </div>
        {labels.length > 0 && (
          <div><div className="label mb-1">Node filter</div>
            <div className="flex flex-wrap gap-1">{labels.map((l) => (
              <button key={l} onClick={() => setHidden((h) => { const n = new Set(h); n.has(l) ? n.delete(l) : n.add(l); return n; })}
                className={`rounded px-1.5 py-0.5 text-[11px] ${hidden.has(l) ? "bg-slate-100 text-slate-400 line-through dark:bg-slate-800" : "text-white"}`} style={hidden.has(l) ? {} : { background: LABEL_COLORS[l] ?? "#64748b" }}>{l}</button>))}</div></div>
        )}
        <NamedQueries onOpen={expand} />
        <div className="text-[11px] text-slate-500">
          {stats.data && <>Backend <b>{stats.data.backend}</b> · {stats.data.total_nodes?.toLocaleString()} nodes · {stats.data.total_relationships?.toLocaleString()} relationships. </>}
          Click a node to inspect, double-click to expand. The server returns at most the selected limit per expansion.
        </div>
      </aside>
      <div className="relative min-w-0 flex-1 bg-slate-50 dark:bg-slate-950">
        {err && <div className="absolute left-4 top-4 z-10 w-96"><ErrorBox error={err} /></div>}
        {Object.keys(nodes).length === 0 && <div className="absolute inset-0 flex items-center justify-center"><Empty>Search for an entity or run a research query to start exploring.</Empty></div>}
        <GraphCanvas elements={elements} onSelect={setSelected} onExpand={expand} selected={selected} />
        {backend && <div className="absolute bottom-3 left-3"><Badge>graph: {backend}</Badge></div>}
      </div>
      <aside className="w-80 shrink-0 overflow-y-auto border-l border-slate-200 bg-white p-4 text-sm dark:border-slate-800 dark:bg-slate-900">
        {!sel ? <Empty>Select a node to inspect its properties and evidence.</Empty> : (
          <div className="space-y-3">
            <div><Badge tone="violet">{sel.label}</Badge><div className="mt-1 font-semibold">{sel.name}</div></div>
            <div className="flex gap-2">
              <button className="btn-primary !py-1 text-xs" onClick={() => expand(sel.id)}>Expand</button>
              {sel.label === "Paper" && <Link className="btn-ghost !py-1 text-xs" to={`/papers/${sel.id}`}>Open paper</Link>}
              {typeof sel.props?.paper_id === "string" && sel.label !== "Paper" && <Link className="btn-ghost !py-1 text-xs" to={`/papers/${sel.props.paper_id}`}>Source paper</Link>}
            </div>
            {typeof (sel.props?.text ?? sel.props?.source_text) === "string" && (
              <div><div className="label mb-1">Evidence text</div><p className="whitespace-pre-wrap rounded bg-slate-50 p-2 text-xs leading-relaxed dark:bg-slate-800">{String(sel.props.text ?? sel.props.source_text)}</p></div>
            )}
            <div><div className="label mb-1">Properties</div>
              <dl className="space-y-1 text-xs">{Object.entries(sel.props ?? {}).filter(([k]) => !["text", "source_text", "id", "name"].includes(k)).slice(0, 30).map(([k, v]) => (
                <div key={k} className="grid grid-cols-3 gap-2"><dt className="text-slate-500">{k}</dt><dd className="col-span-2 break-words font-mono">{typeof v === "object" ? JSON.stringify(v) : String(v)}</dd></div>))}</dl></div>
            <div><div className="label mb-1">Connections</div>
              <ul className="space-y-1 text-xs">{edges.filter((e) => e.source === sel.id || e.target === sel.id).slice(0, 40).map((e) => {
                const other = nodes[e.source === sel.id ? e.target : e.source];
                return <li key={e.id}><button className="text-left hover:text-accent-700" onClick={() => setSelected(other?.id)}><span className="font-mono text-slate-400">{e.type}</span> {e.source === sel.id ? "→" : "←"} {other?.name}</button></li>;
              })}</ul></div>
          </div>
        )}
      </aside>
    </div>
  );
}

function NamedQueries({ onOpen }: { onOpen: (id: string) => void }) {
  const list = useQuery({ queryKey: ["named"], queryFn: api.namedQueries });
  const [name, setName] = useState("papers_reporting_material");
  const [params, setParams] = useState<Record<string, string>>(DEFAULT_PARAMS);
  const [rows, setRows] = useState<Record<string, any>[]>();
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<unknown>();
  const q = list.data?.queries.find((x) => x.name === name);
  async function run() {
    setBusy(true); setErr(undefined);
    try {
      const p: Record<string, any> = {};
      q?.params.forEach((k) => { p[k] = params[k] || null; });
      setRows((await api.graphQuery(name, p, 50)).rows);
    } catch (e) { setErr(e); } finally { setBusy(false); }
  }
  return (
    <div>
      <div className="label mb-1">Research queries</div>
      <select className="input" value={name} onChange={(e) => { setName(e.target.value); setRows(undefined); }} aria-label="Named query">
        {list.data?.queries.map((x) => <option key={x.name} value={x.name}>{x.name.replace(/_/g, " ")}</option>)}
      </select>
      {q?.params.map((k) => <input key={k} className="input mt-1" placeholder={k} value={params[k] ?? ""} onChange={(e) => setParams({ ...params, [k]: e.target.value })} aria-label={k} />)}
      <button className="btn-primary mt-2 w-full justify-center" onClick={run} disabled={busy}><Play className="h-3.5 w-3.5" /> Run</button>
      {busy && <Spinner />}
      {err !== undefined && <div className="mt-2"><ErrorBox error={err} /></div>}
      {rows && <div className="mt-2 text-xs text-slate-500">{rows.length} rows</div>}
      <ul className="mt-1 max-h-72 space-y-1 overflow-y-auto">
        {rows?.map((r, i) => (
          <li key={i} className="rounded border border-slate-100 p-1.5 text-xs dark:border-slate-800">
            {r.paper_id ? <button className="text-left font-medium hover:text-accent-700" onClick={() => onOpen(r.paper_id)}>{r.title ?? r.paper_id}</button>
              : <span className="font-medium">{r.material} · {r.method} ({r.papers} papers)</span>}
            {(r.sample || r.value !== undefined) && <div className="text-slate-500">{r.sample} {r.value !== undefined && `${r.value} ${r.unit ?? ""}`}</div>}
          </li>
        ))}
      </ul>
    </div>
  );
}
