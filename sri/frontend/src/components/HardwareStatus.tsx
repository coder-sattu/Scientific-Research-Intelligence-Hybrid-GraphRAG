import { Cpu, Gauge, MemoryStick, Zap } from "lucide-react";
import type { HardwareStatus as HW } from "../types";
import { Badge, KV, Warning, fmt } from "./ui";

export function DeviceIndicator({ hw }: { hw?: HW }) {
  if (!hw) return <Badge>device …</Badge>;
  const gpu = hw.active_mode === "GPU";
  return (
    <span data-testid="device-indicator" className="inline-flex items-center gap-1.5">
      <Badge tone={gpu ? "green" : "blue"} title={hw.device_name}>
        {gpu ? <Zap className="h-3 w-3" /> : <Cpu className="h-3 w-3" />}
        {gpu ? "GPU" : "CPU"} · {hw.device}
      </Badge>
      {hw.fallback_active && <Badge tone="amber">GPU fallback</Badge>}
    </span>
  );
}

export function HardwareStatusPanel({ hw, compact = false }: { hw: HW; compact?: boolean }) {
  const gpu = hw.active_mode === "GPU";
  const total = hw.gpu_memory_total_gb ?? 0;
  const used = hw.gpu_memory_used_gb ?? 0;
  const pct = total ? Math.round((used / total) * 100) : 0;
  return (
    <div className="space-y-3">
      {hw.fallback_active && (
        <Warning title="GPU requested but running on CPU">
          USE_GPU=true in .env, but the GPU could not be used: {hw.fallback_reason}. Local models run on CPU
          (GPU_FALLBACK_TO_CPU=true).
        </Warning>
      )}
      <div className="flex items-center gap-3">
        <div className={`flex h-11 w-11 items-center justify-center rounded-xl ${gpu ? "bg-emerald-600" : "bg-sky-600"} text-white`}>
          {gpu ? <Zap className="h-5 w-5" /> : <Cpu className="h-5 w-5" />}
        </div>
        <div>
          <div className="text-sm font-semibold" data-testid="active-mode">
            Active: {hw.active_mode} <span className="font-normal text-slate-500">(requested {hw.requested_mode})</span>
          </div>
          <div className="text-xs text-slate-500">{hw.device_name}</div>
        </div>
      </div>
      {gpu && (
        <div>
          <div className="mb-1 flex justify-between text-xs text-slate-500">
            <span className="inline-flex items-center gap-1"><MemoryStick className="h-3 w-3" /> GPU memory</span>
            <span className="num">{fmt(used, 2)} / {fmt(total, 2)} GB ({pct}%)</span>
          </div>
          <div className="h-2 overflow-hidden rounded-full bg-slate-100 dark:bg-slate-800">
            <div className="h-full rounded-full bg-emerald-500" style={{ width: `${pct}%` }} />
          </div>
        </div>
      )}
      <div className={`grid ${compact ? "grid-cols-1" : "grid-cols-1 md:grid-cols-2"} gap-x-8 divide-y divide-slate-100 dark:divide-slate-800 md:divide-y-0`}>
        <div className="divide-y divide-slate-100 dark:divide-slate-800">
          <KV k="Device" v={hw.device} />
          <KV k="CUDA available" v={hw.cuda_available ? "yes" : "no"} />
          <KV k="CUDA version" v={hw.cuda_version} />
          <KV k="GPU memory available" v={hw.gpu_memory_available_gb === null ? "—" : `${fmt(hw.gpu_memory_available_gb, 2)} GB`} />
          {!compact && <KV k="PyTorch" v={hw.torch_version} />}
        </div>
        <div className="divide-y divide-slate-100 dark:divide-slate-800">
          <KV k="Embedding batch size" v={hw.embedding_batch_size} />
          <KV k="Rerank batch size" v={hw.rerank_batch_size} />
          <KV k="Mixed precision (FP16)" v={hw.mixed_precision ? "on" : "off"} />
          <KV k="CPU fallback" v={hw.fallback_active ? "active" : "inactive"} />
          {!compact && <KV k="CPU threads" v={hw.cpu_threads} />}
        </div>
      </div>
      {!compact && (
        <div className="grid gap-2 md:grid-cols-2">
          {Object.entries(hw.models ?? {}).map(([name, m]) => (
            <div key={name} className="rounded-lg border border-slate-100 p-2 text-xs dark:border-slate-800">
              <div className="flex items-center justify-between">
                <span className="inline-flex items-center gap-1 font-medium capitalize"><Gauge className="h-3 w-3" />{name}</span>
                <Badge tone={m.loaded ? "green" : m.error ? "red" : "slate"}>{m.loaded ? `loaded on ${m.device}` : m.error ? "failed" : "not loaded yet"}</Badge>
              </div>
              {m.error && <div className="mt-1 text-rose-600">{m.error}</div>}
              {m.load_seconds && <div className="mt-1 text-slate-500">load time {m.load_seconds}s</div>}
            </div>
          ))}
        </div>
      )}
      <p className="text-xs text-slate-500">
        Monitoring only. Switch hardware with <code className="font-mono">USE_GPU</code> in <code className="font-mono">backend/.env</code> and restart the backend.
      </p>
    </div>
  );
}
