import { useHardware } from "../hooks/queries";
import { HardwareStatusPanel } from "../components/HardwareStatus";
import { ErrorBox, PageHeader, Spinner } from "../components/ui";

export default function Hardware() {
  const { data, error, isLoading, dataUpdatedAt } = useHardware(3000);
  return (
    <div className="mx-auto max-w-4xl p-6">
      <PageHeader title="System Hardware" subtitle={`Live status of local ML inference (embeddings, reranking). Refreshes every 3 s${dataUpdatedAt ? ` · updated ${new Date(dataUpdatedAt).toLocaleTimeString()}` : ""}`} />
      <div className="card p-5">{isLoading ? <Spinner /> : error || !data ? <ErrorBox error={error} /> : <HardwareStatusPanel hw={data} />}</div>
      <div className="card mt-4 p-5 text-sm leading-relaxed text-slate-600 dark:text-slate-300">
        <h2 className="mb-2 font-semibold text-slate-800 dark:text-white">How switching works</h2>
        <ol className="list-decimal space-y-1 pl-5">
          <li>Edit <code className="font-mono">backend/.env</code>: <code className="font-mono">USE_GPU=true</code> (NVIDIA CUDA) or <code className="font-mono">USE_GPU=false</code> (CPU only).</li>
          <li>Restart the backend. The hardware manager detects CUDA at startup and places every local model on the selected device.</li>
          <li>If CUDA is unavailable: <code className="font-mono">GPU_FALLBACK_TO_CPU=true</code> falls back to CPU with a warning; <code className="font-mono">false</code> stops startup with an error.</li>
        </ol>
        <p className="mt-2">Gemini (cloud), Neo4j, SQLite and FAISS search are not affected by this switch.</p>
      </div>
    </div>
  );
}
