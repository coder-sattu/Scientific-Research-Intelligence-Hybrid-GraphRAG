import { useQuery } from "@tanstack/react-query";
import { Link, useParams } from "react-router-dom";
import { ArrowLeft, ExternalLink, Network } from "lucide-react";
import { api } from "../services/api";
import { Badge, ErrorBox, Spinner, Warning } from "../components/ui";

const ENTITY_ORDER = ["Sample", "Material", "CrystalPhase", "SynthesisMethod", "Morphology", "DopingStrategy", "Component", "ExperimentalCondition", "ResearchTopic", "ChemicalCompound", "Catalyst"];

export default function PaperDetailPage() {
  const { paperId = "" } = useParams();
  const { data: p, error, isLoading } = useQuery({ queryKey: ["paper", paperId], queryFn: () => api.paper(paperId) });
  if (isLoading) return <Spinner />;
  if (error || !p) return <div className="p-6"><ErrorBox error={error} /></div>;
  return (
    <div className="mx-auto max-w-6xl p-6">
      <Link to="/papers" className="mb-3 inline-flex items-center gap-1 text-sm text-slate-500 hover:text-accent-700"><ArrowLeft className="h-4 w-4" /> Papers</Link>
      <h1 className="text-xl font-semibold leading-snug text-slate-900 dark:text-white">{p.title}</h1>
      <div className="mt-2 flex flex-wrap items-center gap-2 text-sm">
        {p.doi_url && <a href={p.doi_url} target="_blank" rel="noreferrer" className="inline-flex items-center gap-1 text-accent-700 underline">{p.doi} <ExternalLink className="h-3 w-3" /></a>}
        <Badge>Sr No. {p.sr_no}</Badge><Badge>Excel row {p.excel_row}</Badge>{p.year && <Badge>{p.year}</Badge>}
        <Badge tone="violet" title={`layout confidence ${p.layout_confidence}`}>layout {p.layout}</Badge>
        <Link className="btn-ghost !py-0.5 text-xs" to={`/graph?focus=${p.paper_id}`}><Network className="h-3 w-3" /> Open in graph</Link>
      </div>
      {p.duplicate_doi && (
        <div className="mt-3"><Warning title="This DOI is shared with another record">
          Kept as a separate paper. Other record(s): {p.duplicates.map((d) => <Link key={d.paper_id} className="underline" to={`/papers/${d.paper_id}`}>row {d.excel_row}: {d.title}</Link>)}
        </Warning></div>
      )}
      <div className="mt-5 grid gap-5 lg:grid-cols-3">
        <div className="space-y-3 lg:col-span-2">
          {p.sections.map((s) => (
            <section key={s.source_column} className="card">
              <div className="card-h"><span>{s.label}</span>
                <span className="text-xs font-normal text-slate-400" title="Original workbook column">{s.header_mismatch ? "from column " : ""}“{s.source_column}”</span></div>
              <p className="whitespace-pre-wrap p-4 text-sm leading-relaxed">{s.text}</p>
            </section>
          ))}
          {p.measurements.length > 0 && (
            <section className="card overflow-x-auto">
              <div className="card-h">Extracted measurements <span className="text-xs font-normal text-slate-400">machine-extracted · verify against text</span></div>
              <table className="tbl text-xs">
                <thead><tr><th>Type</th><th>Sample</th><th>Value</th><th>j</th><th>Electrolyte</th><th>iR</th><th>Conf.</th></tr></thead>
                <tbody>{p.measurements.map((m: any) => (
                  <tr key={m.measurement_id} title={m.source_text}><td>{m.measurement_type.replace(/_/g, " ")}</td><td>{m.sample_label ?? <i className="text-slate-400">unattributed</i>}</td>
                    <td className="num">{m.value_text} {m.unit}</td><td className="num">{m.current_density ?? "—"}</td><td>{m.electrolyte ?? "—"}</td><td>{m.ir_compensation ?? "—"}</td><td className="num">{m.confidence}</td></tr>
                ))}</tbody>
              </table>
            </section>
          )}
        </div>
        <div className="space-y-3">
          <section className="card">
            <div className="card-h">Extracted entities</div>
            <div className="space-y-3 p-4">
              {ENTITY_ORDER.filter((t) => p.entities[t]?.length).map((t) => (
                <div key={t}><div className="label mb-1">{t}</div>
                  <div className="flex flex-wrap gap-1">{p.entities[t].map((e) => (
                    <Link key={e.id} to={`/graph?focus=${encodeURIComponent(e.id)}`}>
                      <Badge tone={t === "Sample" ? "teal" : "slate"} title={`${e.method}, confidence ${e.confidence}${e.properties?.role ? `, role ${e.properties.role}` : ""}`}>{e.name}</Badge>
                    </Link>))}</div></div>
              ))}
            </div>
          </section>
          <section className="card">
            <div className="card-h">Evidence locations</div>
            <div className="flex flex-wrap gap-1 p-4">{p.evidence_locations.map((l) => <Badge key={l.location}>{l.location}</Badge>)}</div>
          </section>
          {p.findings.length > 0 && (
            <section className="card">
              <div className="card-h">Findings</div>
              <ul className="space-y-2 p-4 text-xs">{p.findings.slice(0, 12).map((f) => (
                <li key={f.id}><Badge tone={f.statement_type === "author_interpretation" ? "amber" : "blue"}>{f.statement_type.replace(/_/g, " ")}</Badge> <span className="text-slate-600 dark:text-slate-400">{f.text}</span></li>))}</ul>
            </section>
          )}
          {p.empty_fields.length > 0 && <div className="text-xs text-slate-500">Empty in workbook: {p.empty_fields.join(", ")}</div>}
        </div>
      </div>
    </div>
  );
}
