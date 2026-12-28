import { useState } from "react";
import { keepPreviousData, useQuery } from "@tanstack/react-query";
import { Link, useSearchParams } from "react-router-dom";
import { ChevronLeft, ChevronRight, Copy, Search } from "lucide-react";
import { api } from "../services/api";
import { useFacets } from "../hooks/queries";
import { Badge, Empty, ErrorBox, PageHeader, Spinner } from "../components/ui";

export default function Papers() {
  const [sp, setSp] = useSearchParams();
  const [q, setQ] = useState(sp.get("q") ?? "");
  const params = {
    q: sp.get("q") || undefined, doi: sp.get("doi") || undefined, material: sp.get("material") || undefined,
    method: sp.get("method") || undefined, topic: sp.get("topic") || undefined,
    duplicate_only: sp.get("dup") === "1" || undefined, page: Number(sp.get("page") || 1), page_size: 25,
  };
  const { data, error, isLoading, isFetching } = useQuery({ queryKey: ["papers", params], queryFn: () => api.papers(params), placeholderData: keepPreviousData });
  const facets = useFacets();
  const set = (k: string, v?: string) => { const n = new URLSearchParams(sp); if (v) n.set(k, v); else n.delete(k); if (k !== "page") n.delete("page"); setSp(n); };
  const pages = data ? Math.max(1, Math.ceil(data.total / data.page_size)) : 1;
  return (
    <div className="mx-auto max-w-7xl p-6">
      <PageHeader title="Research Papers" subtitle={data ? `${data.total} of 413 records` : "Browse every ingested record"} />
      <div className="card mb-4 grid gap-3 p-3 md:grid-cols-6">
        <form className="relative md:col-span-2" onSubmit={(e) => { e.preventDefault(); set("q", q); }}>
          <Search className="absolute left-2.5 top-2.5 h-4 w-4 text-slate-400" />
          <input className="input pl-8" placeholder="Title, DOI or Sr No." value={q} onChange={(e) => setQ(e.target.value)} aria-label="Search papers" />
        </form>
        <Facet label="Material" value={params.material} options={facets.data?.Material} onChange={(v) => set("material", v)} />
        <Facet label="Synthesis" value={params.method} options={facets.data?.SynthesisMethod} onChange={(v) => set("method", v)} />
        <Facet label="Topic" value={params.topic} options={facets.data?.ResearchTopic} onChange={(v) => set("topic", v)} />
        <label className="flex items-center gap-2 text-sm"><input type="checkbox" checked={params.duplicate_only === true} onChange={(e) => set("dup", e.target.checked ? "1" : undefined)} /> Duplicate DOIs only</label>
      </div>
      {isLoading ? <Spinner /> : error ? <ErrorBox error={error} /> : !data?.items.length ? <Empty>No papers match these filters.</Empty> : (
        <div className={`card overflow-x-auto ${isFetching ? "opacity-70" : ""}`}>
          <table className="tbl">
            <thead><tr><th>#</th><th>Title</th><th>Year</th><th>Materials</th><th>Synthesis</th><th className="text-right">Samples</th><th className="text-right">Values</th></tr></thead>
            <tbody>
              {data.items.map((p) => (
                <tr key={p.paper_id} className="hover:bg-slate-50 dark:hover:bg-slate-800/40">
                  <td className="num text-slate-400">{p.sr_no}</td>
                  <td className="max-w-xl">
                    <Link to={`/papers/${p.paper_id}`} className="font-medium text-slate-900 hover:text-accent-700 dark:text-white">{p.title}</Link>
                    <div className="mt-0.5 flex items-center gap-2 text-xs text-slate-500">{p.doi}{p.duplicate_doi && <Badge tone="amber"><Copy className="h-3 w-3" />shared DOI</Badge>}</div>
                  </td>
                  <td className="num">{p.year ?? "—"}</td>
                  <td><div className="flex max-w-[200px] flex-wrap gap-1">{p.materials.slice(0, 4).map((m) => <Badge key={m} tone="teal">{m}</Badge>)}</div></td>
                  <td className="text-xs">{p.methods.slice(0, 3).join(", ")}</td>
                  <td className="num text-right">{p.n_samples}</td>
                  <td className="num text-right">{p.n_measurements}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <div className="flex items-center justify-between p-3 text-sm">
            <span className="text-slate-500">Page {params.page} of {pages}</span>
            <div className="flex gap-2">
              <button className="btn-ghost" disabled={params.page <= 1} onClick={() => set("page", String(params.page - 1))}><ChevronLeft className="h-4 w-4" /></button>
              <button className="btn-ghost" disabled={params.page >= pages} onClick={() => set("page", String(params.page + 1))}><ChevronRight className="h-4 w-4" /></button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

function Facet({ label, value, options, onChange }: { label: string; value?: string; options?: { name: string; papers: number }[]; onChange: (v?: string) => void }) {
  return (
    <select className="input" value={value ?? ""} onChange={(e) => onChange(e.target.value || undefined)} aria-label={label}>
      <option value="">{label}: any</option>
      {options?.map((o) => <option key={o.name} value={o.name}>{o.name} ({o.papers})</option>)}
    </select>
  );
}
