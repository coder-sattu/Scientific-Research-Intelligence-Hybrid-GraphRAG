import { Link } from "react-router-dom";
import { Activity, Boxes, Database, FileText, GitBranch, Layers, Ruler, Search } from "lucide-react";
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { useDashboard, useHardware, useOverview } from "../hooks/queries";
import { HardwareStatusPanel } from "../components/HardwareStatus";
import { Badge, Empty, ErrorBox, PageHeader, Spinner, StatCard, fmt } from "../components/ui";

const statusTone = (s: string) => (s === "verified" ? "green" : s === "partially_verified" ? "amber" : s === "llm_error" ? "red" : "slate");

export default function Dashboard() {
  const { data: d, error, isLoading } = useDashboard();
  const { data: hw } = useHardware(5000);
  const { data: ov } = useOverview();
  if (isLoading) return <Spinner />;
  if (error || !d) return <div className="p-6"><ErrorBox error={error} title="Backend unreachable" /></div>;
  const mt = Object.entries(ov?.measurements_by_type ?? {}).map(([k, v]) => ({ type: k.replace(/_/g, " "), count: v as number }));
  return (
    <div className="mx-auto max-w-7xl p-6">
      <PageHeader title="Dashboard" subtitle="Dataset, knowledge graph, retrieval and hardware status" />
      <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
        <StatCard label="Research papers" value={fmt(d.papers)} icon={<FileText className="h-4 w-4" />} hint={`${d.duplicate_doi_records} records share a DOI`} />
        <StatCard label="Unique DOIs" value={fmt(d.unique_dois)} icon={<Search className="h-4 w-4" />} />
        <StatCard label="Scientific entities" value={fmt(d.entities)} icon={<Boxes className="h-4 w-4" />} />
        <StatCard label="Graph relationships" value={fmt(d.relationships)} icon={<GitBranch className="h-4 w-4" />} hint={`graph: ${d.graph.backend}`} />
        <StatCard label="Extracted measurements" value={fmt(d.measurements)} icon={<Ruler className="h-4 w-4" />} />
        <StatCard label="Indexed chunks" value={fmt(d.chunks)} icon={<Layers className="h-4 w-4" />} hint={`${fmt(d.indexed_vectors)} vectors in FAISS`} />
        <StatCard label="Queries answered" value={fmt(d.retrieval.queries)} icon={<Activity className="h-4 w-4" />} hint={`avg retrieval ${d.retrieval.avg_retrieval_ms} ms`} />
        <StatCard label="Ingestion" value={<span className="text-base">{d.ingestion.status}</span>} icon={<Database className="h-4 w-4" />} hint={d.ingestion.finished_at ? new Date(d.ingestion.finished_at).toLocaleString() : undefined} />
      </div>

      <div className="mt-4 grid gap-4 lg:grid-cols-3">
        <section className="card lg:col-span-2">
          <div className="card-h">System Hardware <Link to="/hardware" className="text-xs font-normal text-accent-700">details →</Link></div>
          <div className="p-4">{hw ? <HardwareStatusPanel hw={hw} compact /> : <Spinner />}</div>
        </section>
        <section className="card">
          <div className="card-h">Connections</div>
          <div className="space-y-3 p-4 text-sm">
            <Conn name="Neo4j" ok={d.neo4j.connected} detail={d.neo4j.connected ? d.neo4j.uri : `${d.neo4j.error ?? "not connected"} — graph served from SQLite mirror`} />
            <Conn name="Gemini" ok={d.gemini.configured} detail={d.gemini.configured ? d.gemini.model ?? "" : "set GEMINI_API_KEY and GEMINI_MODEL"} />
            <Conn name="FAISS" ok={d.indexed_vectors > 0} detail={d.indexed_vectors > 0 ? `${fmt(d.indexed_vectors)} vectors` : "empty — run ingestion with embeddings"} />
            <Conn name="SQLite" ok detail={`${fmt(d.papers)} papers`} />
          </div>
        </section>
      </div>

      <div className="mt-4 grid gap-4 lg:grid-cols-2">
        <section className="card">
          <div className="card-h">Extracted measurements by type</div>
          <div className="h-64 p-2">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={mt} layout="vertical" margin={{ left: 40 }}>
                <CartesianGrid strokeDasharray="3 3" horizontal={false} stroke="#e2e8f0" />
                <XAxis type="number" fontSize={11} />
                <YAxis type="category" dataKey="type" width={150} fontSize={11} />
                <Tooltip />
                <Bar dataKey="count" fill="#0d9488" radius={[0, 4, 4, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </section>
        <section className="card">
          <div className="card-h">Recent queries</div>
          {d.recent_queries.length === 0 ? <Empty>No questions asked yet.</Empty> : (
            <ul className="divide-y divide-slate-100 dark:divide-slate-800">
              {d.recent_queries.map((q, i) => (
                <li key={i} className="flex items-start justify-between gap-3 px-4 py-2.5 text-sm">
                  <span className="line-clamp-2">{q.question}</span>
                  <span className="flex shrink-0 flex-col items-end gap-1">
                    <Badge tone={statusTone(q.status) as any}>{q.status.replace(/_/g, " ")}</Badge>
                    <span className="num text-xs text-slate-400">{q.query_type} · {q.total_ms} ms</span>
                  </span>
                </li>
              ))}
            </ul>
          )}
        </section>
      </div>
    </div>
  );
}

function Conn({ name, ok, detail }: { name: string; ok: boolean; detail: string }) {
  return (
    <div className="flex items-start gap-2">
      <span className={`mt-1.5 h-2 w-2 shrink-0 rounded-full ${ok ? "bg-emerald-500" : "bg-amber-500"}`} />
      <div><div className="font-medium">{name}</div><div className="text-xs text-slate-500">{detail}</div></div>
    </div>
  );
}
