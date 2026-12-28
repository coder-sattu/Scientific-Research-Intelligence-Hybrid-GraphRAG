"""CPU/GPU switching via .env. Uses a fake torch for GPU paths; real-CUDA tests skip without a GPU."""
from __future__ import annotations

import contextlib
from types import SimpleNamespace

import pytest

from app.core.config import Settings
from app.core.hardware import HardwareConfigurationError, HardwareManager


class FakeCuda:
    def __init__(self, available=True, count=1):
        self._a, self._n = available, count
        self.fraction = None
        self.emptied = 0

    def is_available(self): return self._a
    def device_count(self): return self._n
    def get_device_name(self, i): return "NVIDIA Test GPU"
    def get_device_capability(self, i): return (8, 6)
    def set_per_process_memory_fraction(self, f, i): self.fraction = (f, i)
    def mem_get_info(self, i): return (6 * 1024 ** 3, 8 * 1024 ** 3)
    def memory_allocated(self, i): return 1024 ** 3
    def memory_reserved(self, i): return 2 * 1024 ** 3
    def empty_cache(self): self.emptied += 1
    OutOfMemoryError = type("OutOfMemoryError", (RuntimeError,), {})


def fake_torch(available=True, count=1):
    return SimpleNamespace(cuda=FakeCuda(available, count), version=SimpleNamespace(cuda="12.4"), __version__="2.x-fake",
                           get_num_threads=lambda: 8, set_num_threads=lambda n: None,
                           device=lambda d: d, inference_mode=contextlib.nullcontext)


def S(**kw):
    return Settings(_env_file=None, **kw)


def test_use_gpu_false_forces_cpu_even_with_cuda():
    hw = HardwareManager(S(USE_GPU=False), torch_module=fake_torch(True))
    c = hw.config
    assert c.active_mode == "CPU" and c.device == "cpu" and c.cuda_available is True
    assert c.embedding_batch_size == 4 and c.rerank_batch_size == 4 and c.mixed_precision is False
    assert hw.memory_stats()["gpu_memory_total_gb"] is None


def test_use_gpu_true_selects_cuda():
    t = fake_torch(True, 2)
    hw = HardwareManager(S(USE_GPU=True, CUDA_DEVICE_INDEX=1, GPU_EMBEDDING_BATCH_SIZE=64,
                           GPU_RERANK_BATCH_SIZE=48), torch_module=t)
    c = hw.config
    assert c.active_mode == "GPU" and c.device == "cuda:1" and c.device_name == "NVIDIA Test GPU"
    assert c.embedding_batch_size == 64 and c.rerank_batch_size == 48 and c.mixed_precision is True
    assert t.cuda.fraction == (0.85, 1)
    st = hw.status()
    assert st["gpu_memory_total_gb"] == 8.0 and st["gpu_memory_available_gb"] == 6.0 and st["cuda_version"] == "12.4"


def test_gpu_fp16_can_be_disabled():
    hw = HardwareManager(S(USE_GPU=True, GPU_USE_FP16=False), torch_module=fake_torch(True))
    assert hw.config.mixed_precision is False


def test_fallback_when_cuda_missing():
    hw = HardwareManager(S(USE_GPU=True, GPU_FALLBACK_TO_CPU=True), torch_module=fake_torch(False))
    c = hw.config
    assert c.requested_mode == "GPU" and c.active_mode == "CPU" and c.fallback_active and c.fallback_reason
    assert c.embedding_batch_size == 4


def test_error_when_fallback_disabled():
    with pytest.raises(HardwareConfigurationError):
        HardwareManager(S(USE_GPU=True, GPU_FALLBACK_TO_CPU=False), torch_module=fake_torch(False))
    with pytest.raises(HardwareConfigurationError):
        HardwareManager(S(USE_GPU=True, GPU_FALLBACK_TO_CPU=False, CUDA_DEVICE_INDEX=3), torch_module=fake_torch(True))


def test_no_torch_cpu_mode_works():
    hw = HardwareManager(S(USE_GPU=False), torch_module=None)
    assert hw.config.active_mode == "CPU" and hw.config.torch_available is False


def test_oom_backoff_halves_batch():
    t = fake_torch(True)
    hw = HardwareManager(S(USE_GPU=True), torch_module=t)
    seen = []

    def fn(batch, bs):
        seen.append(bs)
        if bs > 4:
            raise t.cuda.OutOfMemoryError("CUDA out of memory")
        return [x * 2 for x in batch]

    assert hw.run_batched(fn, list(range(10)), 16) == [x * 2 for x in range(10)]
    assert seen[:3] == [16, 8, 4] and t.cuda.emptied == 2


def test_oom_at_min_batch_raises_clear_error():
    t = fake_torch(True)
    hw = HardwareManager(S(USE_GPU=True), torch_module=t)

    def fn(batch, bs):
        raise t.cuda.OutOfMemoryError("CUDA out of memory")

    with pytest.raises(RuntimeError, match="Out of memory"):
        hw.run_batched(fn, [1, 2], 2)


def test_models_receive_selected_device(monkeypatch):
    import sentence_transformers as st
    captured = {}

    class FakeST:
        def __init__(self, name, device=None, **kw):
            captured["st"] = device
            self.max_seq_length = 0
        def to(self, d): captured["st_to"] = d; return self
        def half(self): captured["half"] = True; return self
        def eval(self): return self
        def get_sentence_embedding_dimension(self): return 8

    class FakeCE(FakeST):
        def __init__(self, name, device=None, **kw):
            captured["ce"] = device

    monkeypatch.setattr(st, "SentenceTransformer", FakeST)
    monkeypatch.setattr(st, "CrossEncoder", FakeCE)
    from app.retrieval.embedder import BGEEmbedder
    from app.retrieval.reranker import CrossEncoderReranker
    gpu = HardwareManager(S(USE_GPU=True), torch_module=fake_torch(True))
    e = BGEEmbedder(hw=gpu)
    assert captured["st"] == "cuda:0" and captured["st_to"] == "cuda:0" and captured["half"] and e.batch_size == 32
    CrossEncoderReranker(hw=gpu)
    assert captured["ce"] == "cuda:0"
    captured.clear()
    cpu = HardwareManager(S(USE_GPU=False), torch_module=fake_torch(True))
    e = BGEEmbedder(hw=cpu)
    assert captured["st"] == "cpu" and "half" not in captured and e.batch_size == 4
    CrossEncoderReranker(hw=cpu)
    assert captured["ce"] == "cpu"


def test_cpu_mode_real_torch_allocates_no_cuda():
    torch = pytest.importorskip("torch")
    hw = HardwareManager(S(USE_GPU=False))
    m = hw.prepare_model(torch.nn.Linear(4, 2))
    with hw.inference():
        y = m(torch.ones(1, 4))
    assert y.device.type == "cpu" and next(m.parameters()).device.type == "cpu"
    if torch.cuda.is_available():
        assert torch.cuda.memory_allocated() == 0
    else:
        assert not torch.cuda.is_initialized()


def test_status_reflects_real_runtime():
    torch = pytest.importorskip("torch")
    hw = HardwareManager(S(USE_GPU=True, GPU_FALLBACK_TO_CPU=True))
    st = hw.status()
    assert st["cuda_available"] == torch.cuda.is_available()
    assert st["active_mode"] == ("GPU" if torch.cuda.is_available() else "CPU")
    assert st["fallback_active"] == (not torch.cuda.is_available())


cuda_only = pytest.mark.skipif(not __import__("torch").cuda.is_available(), reason="needs NVIDIA GPU + CUDA")


@cuda_only
def test_real_gpu_inference():
    import torch
    hw = HardwareManager(S(USE_GPU=True, GPU_FALLBACK_TO_CPU=False))
    m = hw.prepare_model(torch.nn.Linear(4, 2))
    with hw.inference():
        y = m(torch.ones(1, 4, device=hw.device, dtype=next(m.parameters()).dtype))
    assert y.device.type == "cuda"
    assert hw.status()["gpu_memory_total_gb"] > 0
