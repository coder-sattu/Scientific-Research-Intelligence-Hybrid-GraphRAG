"""Centralized CPU/GPU hardware selection for all local ML models.

The .env file is the single source of truth:
    USE_GPU=false -> CPU only (CUDA never touched)
    USE_GPU=true  -> CUDA if available, else fallback or startup error
Changing .env requires a backend restart.
"""
from __future__ import annotations

import contextlib
import logging
import os
import threading
from dataclasses import asdict, dataclass
from typing import Any, Callable, Iterator, Sequence, TypeVar

from app.core.config import Settings, get_settings

log = logging.getLogger(__name__)
T = TypeVar("T")
R = TypeVar("R")


class HardwareConfigurationError(RuntimeError):
    """GPU requested but unusable, and fallback disabled."""


@dataclass(frozen=True)
class HardwareConfig:
    requested_mode: str
    active_mode: str
    device: str
    device_index: int | None
    use_gpu: bool
    torch_available: bool
    torch_version: str | None
    cuda_available: bool
    cuda_version: str | None
    device_name: str
    device_count: int
    embedding_batch_size: int
    rerank_batch_size: int
    mixed_precision: bool
    fallback_active: bool
    fallback_reason: str | None
    cpu_threads: int
    dataloader_workers: int
    gpu_memory_fraction: float | None


def _import_torch():
    try:
        import torch  # noqa: PLC0415
        return torch
    except Exception as exc:  # pragma: no cover - env specific
        log.warning("PyTorch not importable: %s", exc)
        return None


def _is_oom(exc: BaseException, torch_mod) -> bool:
    if torch_mod is not None:
        oom_cls = getattr(getattr(torch_mod, "cuda", None), "OutOfMemoryError", None)
        if oom_cls is not None and isinstance(exc, oom_cls):
            return True
    return isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower()


class HardwareManager:
    """Detects hardware once and hands a consistent device config to ML code."""

    def __init__(self, settings: Settings | None = None, torch_module: Any = "auto") -> None:
        self.settings = settings or get_settings()
        self._torch = _import_torch() if torch_module == "auto" else torch_module
        self._lock = threading.Lock()
        self.config = self._detect()
        self._apply_runtime_settings()
        self._log_summary()

    # Detection
    def _cuda_available(self) -> bool:
        t = self._torch
        if t is None:
            return False
        try:
            return bool(t.cuda.is_available())
        except Exception as exc:  # broken drivers
            log.warning("CUDA availability check failed: %s", exc)
            return False

    def _detect(self) -> HardwareConfig:
        s = self.settings
        t = self._torch
        torch_ok = t is not None
        cuda_ok = self._cuda_available()
        requested = "GPU" if s.USE_GPU else "CPU"
        fallback = False
        reason: str | None = None
        device_name = "CPU"
        device_index: int | None = None
        device_count = 0
        cuda_version = None

        if cuda_ok:
            try:
                device_count = int(t.cuda.device_count())
                cuda_version = getattr(t.version, "cuda", None)
            except Exception:
                device_count = 0

        use_cuda = False
        if s.USE_GPU:
            if not torch_ok:
                reason = "PyTorch is not installed"
            elif not cuda_ok:
                reason = "CUDA is not available (no NVIDIA GPU, driver, or CUDA-enabled PyTorch)"
            elif s.CUDA_DEVICE_INDEX >= device_count:
                reason = f"CUDA_DEVICE_INDEX={s.CUDA_DEVICE_INDEX} but only {device_count} device(s) found"
            else:
                use_cuda = True
            if not use_cuda:
                if not s.GPU_FALLBACK_TO_CPU:
                    raise HardwareConfigurationError(
                        f"USE_GPU=true but GPU cannot be used: {reason}. "
                        "Set GPU_FALLBACK_TO_CPU=true or USE_GPU=false."
                    )
                fallback = True
                log.warning("GPU requested but unavailable (%s); falling back to CPU", reason)

        if use_cuda:
            device_index = s.CUDA_DEVICE_INDEX
            device = f"cuda:{device_index}"
            try:
                device_name = str(t.cuda.get_device_name(device_index))
            except Exception:
                device_name = "NVIDIA GPU (name unavailable)"
            mixed = bool(s.GPU_USE_FP16 and self._fp16_supported(device_index))
            emb_bs, rr_bs = s.GPU_EMBEDDING_BATCH_SIZE, s.GPU_RERANK_BATCH_SIZE
            mem_frac: float | None = s.GPU_MAX_MEMORY_FRACTION
        else:
            device = "cpu"
            mixed = False
            emb_bs, rr_bs = s.CPU_EMBEDDING_BATCH_SIZE, s.CPU_RERANK_BATCH_SIZE
            mem_frac = None

        return HardwareConfig(
            requested_mode=requested,
            active_mode="GPU" if use_cuda else "CPU",
            device=device,
            device_index=device_index,
            use_gpu=s.USE_GPU,
            torch_available=torch_ok,
            torch_version=getattr(t, "__version__", None) if torch_ok else None,
            cuda_available=cuda_ok,
            cuda_version=cuda_version,
            device_name=device_name,
            device_count=device_count,
            embedding_batch_size=emb_bs,
            rerank_batch_size=rr_bs,
            mixed_precision=mixed,
            fallback_active=fallback,
            fallback_reason=reason if fallback else None,
            cpu_threads=self._effective_threads(),
            dataloader_workers=s.DATALOADER_WORKERS,
            gpu_memory_fraction=mem_frac,
        )

    def _fp16_supported(self, idx: int) -> bool:
        try:
            major, minor = self._torch.cuda.get_device_capability(idx)
            return (major, minor) >= (5, 3)
        except Exception:
            return False

    def _effective_threads(self) -> int:
        n = self.settings.CPU_NUM_THREADS
        if n > 0:
            return n
        if self._torch is not None:
            try:
                return int(self._torch.get_num_threads())
            except Exception:
                pass
        return os.cpu_count() or 1

    def _apply_runtime_settings(self) -> None:
        t = self._torch
        if t is None:
            return
        if self.settings.CPU_NUM_THREADS > 0:
            try:
                t.set_num_threads(self.settings.CPU_NUM_THREADS)
            except Exception as exc:
                log.warning("Could not set torch threads: %s", exc)
        if self.is_gpu and self.config.gpu_memory_fraction:
            try:
                t.cuda.set_per_process_memory_fraction(
                    self.config.gpu_memory_fraction, self.config.device_index
                )
            except Exception as exc:
                log.warning("Could not set GPU memory fraction: %s", exc)

    def _log_summary(self) -> None:
        c = self.config
        log.info(
            "Hardware: requested=%s active=%s device=%s name=%s fp16=%s emb_bs=%s rr_bs=%s fallback=%s",
            c.requested_mode, c.active_mode, c.device, c.device_name, c.mixed_precision,
            c.embedding_batch_size, c.rerank_batch_size, c.fallback_active,
        )

    # Public API
    @property
    def is_gpu(self) -> bool:
        return self.config.active_mode == "GPU"

    @property
    def device(self) -> str:
        return self.config.device

    def torch_device(self):
        if self._torch is None:
            raise RuntimeError("PyTorch is not installed")
        return self._torch.device(self.config.device)

    @contextlib.contextmanager
    def inference(self) -> Iterator[None]:
        """No-grad inference context."""
        t = self._torch
        if t is None:
            yield
            return
        with t.inference_mode():
            yield

    def prepare_model(self, module: Any) -> Any:
        """Move a torch module to the device; FP16 on GPU."""
        if module is None or self._torch is None:
            return module
        module = module.to(self.config.device)
        if self.is_gpu and self.config.mixed_precision and hasattr(module, "half"):
            module = module.half()
        if hasattr(module, "eval"):
            module.eval()
        return module

    def run_batched(
        self,
        fn: Callable[[Sequence[T], int], list[R]],
        items: Sequence[T],
        batch_size: int,
        min_batch_size: int = 1,
    ) -> list[R]:
        """Run fn over batches; halve batch size on CUDA OOM."""
        out: list[R] = []
        i = 0
        bs = max(1, batch_size)
        while i < len(items):
            batch = items[i : i + bs]
            try:
                out.extend(fn(batch, bs))
                i += len(batch)
            except Exception as exc:
                if not _is_oom(exc, self._torch):
                    raise
                self.release_cache()
                if bs <= min_batch_size:
                    raise RuntimeError(
                        f"Out of memory even at batch size {bs} on {self.device}. "
                        "Lower the batch size or use USE_GPU=false."
                    ) from exc
                bs = max(min_batch_size, bs // 2)
                log.warning("CUDA OOM; retrying with batch size %d", bs)
        return out

    def release_cache(self) -> None:
        """Free cached CUDA blocks (after OOM / large jobs)."""
        if self.is_gpu and self._torch is not None:
            try:
                self._torch.cuda.empty_cache()
            except Exception:
                pass

    def memory_stats(self) -> dict[str, float | None]:
        gb = 1024 ** 3
        if not self.is_gpu or self._torch is None:
            return {
                "gpu_memory_total_gb": None,
                "gpu_memory_used_gb": None,
                "gpu_memory_available_gb": None,
                "gpu_memory_allocated_gb": None,
                "gpu_memory_reserved_gb": None,
            }
        t, idx = self._torch, self.config.device_index
        try:
            free, total = t.cuda.mem_get_info(idx)
            return {
                "gpu_memory_total_gb": round(total / gb, 3),
                "gpu_memory_used_gb": round((total - free) / gb, 3),
                "gpu_memory_available_gb": round(free / gb, 3),
                "gpu_memory_allocated_gb": round(t.cuda.memory_allocated(idx) / gb, 3),
                "gpu_memory_reserved_gb": round(t.cuda.memory_reserved(idx) / gb, 3),
            }
        except Exception as exc:
            log.warning("GPU memory query failed: %s", exc)
            return {k: None for k in (
                "gpu_memory_total_gb", "gpu_memory_used_gb", "gpu_memory_available_gb",
                "gpu_memory_allocated_gb", "gpu_memory_reserved_gb")}

    def status(self) -> dict[str, Any]:
        """Live status for /api/system/hardware."""
        c = self.config
        data = asdict(c)
        data.update(self.memory_stats())
        data["device_name"] = c.device_name if self.is_gpu else self._cpu_name()
        return data

    @staticmethod
    def _cpu_name() -> str:
        try:
            with open("/proc/cpuinfo", encoding="utf-8") as f:
                for line in f:
                    if line.startswith("model name"):
                        return line.split(":", 1)[1].strip()
        except OSError:
            pass
        import platform
        return platform.processor() or platform.machine() or "CPU"


_manager: HardwareManager | None = None
_manager_lock = threading.Lock()


def get_hardware_manager() -> HardwareManager:
    global _manager
    with _manager_lock:
        if _manager is None:
            _manager = HardwareManager()
        return _manager


def reset_hardware_manager() -> None:
    """Testing only."""
    global _manager
    with _manager_lock:
        _manager = None
