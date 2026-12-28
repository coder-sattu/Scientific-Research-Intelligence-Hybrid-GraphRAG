import { useMemo, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { Link } from "react-router-dom";
import { Bar, BarChart, CartesianGrid, Cell, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { api } from "../services/api";
import { Badge, Empty, ErrorBox, PageHeader, Spinner, Warning } from "../components/ui";

const TYPES = [
  ["overpotential", "OER overpotential (mV)"], ["tafel_slope", "Tafel slope (mV dec⁻¹)"], ["stability_duration", "Stability duration"],
  ["double_layer_capacitance", "Cdl"], ["charge_transfer_resistance", "Rct (Ω)"], ["faradaic_efficiency", "Faradaic efficiency (%)"],
] as const;

export default function Comparison() {
  const [f, setF] = useState({ measurement_type: "overpotential", current_density: "10", electrolyte: "1 M KOH", material: "", min_confidence: "0.7" });
  const [applied, setApplied] = useState(f);
  const params = { ...applied, current_density: applied.current_density || undefined, electrolyte: applied.electrolyte || undefined, material: applied.material || undefined, limit: 400 };
  const { data, error, isLoading } = useQuery({ queryKey: ["compare", params], queryFn: () => api.comparison(params) });
  const [group, setGroup] = useState<string>();
  const groups: any[] = data?.groups ?? [];
  const active = group && groups.some((g) => g.group === group) ? group : groups[0]?.group;
  const rows: any[] = useMemo(() => (data?.rows ?? []).filter((r: any) => r.group === active), [data, active]);
  const g = groups.find((x) => x.group === active);
  const chart = rows.slice(0, 40).map((r) => ({ name: `${r.sample} (r${r.excel_row})`, value: r.value, fill: r.flag ? "#f59e0b" : "#0d9488" }));
  const flagged = rows.filter((r) => r.flag).length;
  return (
    <div className="mx-auto max-w-7xl p-6">
      <PageHeader title="Research Comparison" subtitle="Values are only compared inside groups with the same measurement type, current density and electrolyte." />
      <form className="card mb-4 grid gap-3 p-3 md:grid-cols-6" onSubmit={(e) => { e.preventDefault(); setApplied(f); setGroup(undefined); }}>
        <select className="input md:col-span-2" value={f.measurement_type} onChange={(e) => setF({ ...f, measurement_type: e.target.value })} aria-label="Measurement type">
          {TYPES.map(([k, l]) => <option key={k} value={k}>{l}</option>)}
        </select>
        <input className="input" placeholder="Current density (mA cm⁻²)" value={f.current_density} onChange={(e) => setF({ ...f, current_density: e.target.value })} aria-label="Current density" />
        <input className="input" placeholder="Electrolyte e.g. 1 M KOH" value={f.electrolyte} onChange={(e) => setF({ ...f, electrolyte: e.target.value })} aria-label="Electrolyte" />
        <input className="input" placeholder="Material / sample contains" value={f.material} onChange={(e) => setF({ ...f, material: e.target.value })} aria-label="Material" />
        <div className="flex gap-2">
          <select className="input" value={f.min_confidence} onChange={(e) => setF({ ...f, min_confidence: e.target.value })} aria-label="Minimum confidence">
            {["0", "0.5", "0.7"].map((c) => <option key={c} value={c}>conf ≥ {c}</option>)}
          </select>
          <button className="btn-primary">Apply</button>
        </div>
      </form>
      {isLoading ? <Spinner /> : error ? <ErrorBox error={error} /> : !groups.length ? <Empty>No measurements match. Try clearing the current density or electrolyte.</Empty> : (
        <div className="grid gap-4 lg:grid-cols-4">
          <div className="card self-start lg:col-span-1">
            <div className="card-h">Condition groups</div>
            <ul className="max-h-[560px] overflow-y-auto p-2 text-xs">
              {groups.map((x) => (
                <li key={x.group}><button onClick={() => setGroup(x.group)} className={`w-full rounded px-2 py-1.5 text-left ${x.group === active ? "bg-accent-50 dark:bg-accent-800/30" : "hover:bg-slate-50 dark:hover:bg-slate-800"}`}>
                  <div className="font-medium">{x.group.split(" | ").slice(1).join(" · ")}</div>
                  <div className="text-slate-500">{x.count} values {!x.comparable && "· not comparable"}{x.warning && " · iR differs"}</div>
                </button></li>
              ))}
            </ul>
          </div>
          <div className="space-y-4 lg:col-span-3">
            {g && !g.comparable && <Warning title="Not a like-for-like group">Current density or electrolyte is not stated for these values; do not rank them against each other.</Warning>}
            {g?.warning && <Warning title="Mixed iR correction">{Object.entries(g.ir_status).map(([k, v]) => `${k}: ${v}`).join(" · ")}. Values with different iR handling are not strictly equivalent.</Warning>}
            <div className="card">
              <div className="card-h">{active} <Badge>{rows.length} values</Badge></div>
              <div className="h-80 p-2">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={chart} margin={{ bottom: 80 }}>
                    <CartesianGrid strokeDasharray="3 3" vertical={false} stroke="#e2e8f0" />
                    <XAxis dataKey="name" angle={-50} textAnchor="end" interval={0} fontSize={9} height={90} />
                    <YAxis fontSize={11} />
                    <Tooltip />
                    <Bar dataKey="value" radius={[3, 3, 0, 0]}>{chart.map((c, i) => <Cell key={i} fill={c.fill} />)}</Bar>
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>
            <div className="card overflow-x-auto">
              <table className="tbl text-xs">
                <thead><tr><th>Paper</th><th>Sample</th><th>Value</th><th>Electrolyte</th><th>iR</th><th>Source text</th><th>Conf.</th></tr></thead>
                <tbody>{rows.map((r) => (
                  <tr key={r.measurement_id}>
                    <td className="max-w-[220px]"><Link to={`/papers/${r.paper_id}`} className="hover:text-accent-700">{r.title}</Link><div className="text-slate-400">row {r.excel_row} · {r.doi}</div></td>
                    <td className="font-medium">{r.sample}</td>
                    <td className="num whitespace-nowrap">{r.value} {r.unit}{r.flag && <div className="mt-1"><Badge tone="amber" title={r.flag}>verify</Badge></div>}</td>
                    <td>{r.electrolyte}<div className="text-slate-400">{r.condition_source?.electrolyte}</div></td>
                    <td>{r.ir_compensation}</td>
                    <td className="max-w-md text-slate-600 dark:text-slate-400"><details><summary className="cursor-pointer line-clamp-2">{r.source_text}</summary>{r.source_text}<div className="mt-1 text-slate-400">{r.section} · “{r.source_column}”</div></details></td>
                    <td className="num">{r.confidence}</td>
                  </tr>))}</tbody>
              </table>
            </div>
            <p className="text-xs text-slate-500">{data?.note}{flagged > 0 && ` ${flagged} value(s) are marked “verify” (amber): atypical for this measurement; shown as reported, not corrected.`}</p>
          </div>
        </div>
      )}
    </div>
  );
}
