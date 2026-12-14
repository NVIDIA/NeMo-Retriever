# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import sys
from types import ModuleType

import pytest

torch = pytest.importorskip("torch")

from retrieval_bench.singletons import colembed_retriever as colembed_mod  # noqa: E402
from retrieval_bench.singletons import nemotron_colembed_vl_v2_retriever as colembed_vl_mod  # noqa: E402
from retrieval_bench.singletons import nemotron_embed_vl_dense_retriever as vl_dense_mod  # noqa: E402


class _FakeModel:
    def __init__(self) -> None:
        self.to_calls: list[str] = []
        self.eval_called = False

    def to(self, device: str):
        self.to_calls.append(str(device))
        return self

    def eval(self):
        self.eval_called = True
        return self


def _install_fake_transformers(monkeypatch, calls: list[tuple[str, dict]]) -> None:
    transformers = ModuleType("transformers")

    class AutoModel:
        @staticmethod
        def from_pretrained(model_id: str, **kwargs):
            calls.append((str(model_id), dict(kwargs)))
            return _FakeModel()

    transformers.AutoModel = AutoModel
    monkeypatch.setitem(sys.modules, "transformers", transformers)


def test_text_colembed_load_model_uses_configured_cuda_device_map(monkeypatch):
    calls: list[tuple[str, dict]] = []
    _install_fake_transformers(monkeypatch, calls)
    monkeypatch.setattr(colembed_mod.torch.cuda, "is_available", lambda: True)

    state = colembed_mod._ColEmbedState.__new__(colembed_mod._ColEmbedState)
    state.model_id = "fake/text-colembed"
    state.device = "cuda:1"

    model = state._load_model()

    assert calls[0][1]["device_map"] == "cuda:1"
    assert state.device == "cuda:1"
    assert model.eval_called


def test_vl_colembed_load_model_moves_to_configured_cuda_device(monkeypatch):
    calls: list[tuple[str, dict]] = []
    _install_fake_transformers(monkeypatch, calls)
    monkeypatch.setattr(colembed_vl_mod.torch.cuda, "is_available", lambda: True)

    state = colembed_vl_mod._NemotronColEmbedVLV2State.__new__(colembed_vl_mod._NemotronColEmbedVLV2State)
    state.model_id = "fake/vl-colembed"
    state.device = "cuda:1"

    model = state._load_model()

    assert calls[0][0] == "fake/vl-colembed"
    assert model.to_calls == ["cuda:1"]
    assert state.device == "cuda:1"
    assert model.eval_called


def test_vl_dense_load_model_moves_to_configured_cuda_device(monkeypatch):
    calls: list[tuple[str, dict]] = []
    _install_fake_transformers(monkeypatch, calls)
    monkeypatch.setattr(vl_dense_mod.torch.cuda, "is_available", lambda: True)

    state = vl_dense_mod._NemotronVLDenseState.__new__(vl_dense_mod._NemotronVLDenseState)
    state.model_id = "fake/vl-dense"
    state.device = "cuda:1"

    model = state._load_model()

    assert calls[0][0] == "fake/vl-dense"
    assert model.to_calls == ["cuda:1"]
    assert state.device == "cuda:1"
    assert model.eval_called


def test_resolve_local_rank_cuda_device_for_sharded_workers(monkeypatch):
    from retrieval_bench.pipelines.backends import resolve_local_rank_cuda_device

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 4)
    monkeypatch.setenv("LOCAL_RANK", "1")

    # Multi-rank HF worker using default "cuda" resolves to its local GPU.
    assert resolve_local_rank_cuda_device("cuda", embedding_world_size=4, backend_adapter="hf") == "cuda:1"
    # Multi-rank vLLM worker with tp=1 also resolves to its single local GPU.
    assert (
        resolve_local_rank_cuda_device(
            "cuda",
            embedding_world_size=4,
            backend_adapter="vllm",
            tensor_parallel_size=1,
        )
        == "cuda:1"
    )
    # Explicit overrides are preserved unchanged regardless of adapter or TP.
    assert resolve_local_rank_cuda_device("cuda:2", embedding_world_size=4, backend_adapter="hf") == "cuda:2"
    assert (
        resolve_local_rank_cuda_device(
            "cuda:0,1",
            embedding_world_size=4,
            backend_adapter="vllm",
            tensor_parallel_size=2,
        )
        == "cuda:0,1"
    )
    assert (
        resolve_local_rank_cuda_device(
            "cuda:2",
            embedding_world_size=4,
            backend_adapter="vllm",
            tensor_parallel_size=2,
        )
        == "cuda:2"
    )
    assert resolve_local_rank_cuda_device("cpu", embedding_world_size=4, backend_adapter="hf") == "cpu"
    # Single-rank runs keep unqualified "cuda".
    assert resolve_local_rank_cuda_device("cuda", embedding_world_size=1, backend_adapter="hf") == "cuda"

    # Out-of-range LOCAL_RANK is rejected loudly.
    monkeypatch.setenv("LOCAL_RANK", "4")
    with pytest.raises(ValueError, match="out of range"):
        resolve_local_rank_cuda_device("cuda", embedding_world_size=8, backend_adapter="hf")


def test_resolve_local_rank_cuda_device_for_sharded_vllm_tp_gt_1(monkeypatch):
    from retrieval_bench.pipelines.backends import resolve_local_rank_cuda_device

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 4)

    # 4-GPU node with tp=2 slices disjoint 2-GPU groups per local rank.
    monkeypatch.setenv("LOCAL_RANK", "0")
    assert (
        resolve_local_rank_cuda_device(
            "cuda",
            embedding_world_size=2,
            backend_adapter="vllm",
            tensor_parallel_size=2,
        )
        == "cuda:0,1"
    )
    monkeypatch.setenv("LOCAL_RANK", "1")
    assert (
        resolve_local_rank_cuda_device(
            "cuda",
            embedding_world_size=2,
            backend_adapter="vllm",
            tensor_parallel_size=2,
        )
        == "cuda:2,3"
    )

    # Out-of-range rank slice on a 4-GPU node raises ValueError.
    monkeypatch.setenv("LOCAL_RANK", "2")
    with pytest.raises(ValueError, match="out of range"):
        resolve_local_rank_cuda_device(
            "cuda",
            embedding_world_size=3,
            backend_adapter="vllm",
            tensor_parallel_size=2,
        )

    # Unset LOCAL_RANK preserves unqualified "cuda".
    monkeypatch.delenv("LOCAL_RANK", raising=False)
    assert (
        resolve_local_rank_cuda_device(
            "cuda",
            embedding_world_size=2,
            backend_adapter="vllm",
            tensor_parallel_size=2,
        )
        == "cuda"
    )

    # Shared-mask torchrun launch (2 visible GPUs for tp=2, LOCAL_RANK=1) fails loudly
    # rather than silently placing two local workers on the same GPUs.
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setenv("LOCAL_RANK", "1")
    with pytest.raises(ValueError, match="requires at least 4 visible CUDA device"):
        resolve_local_rank_cuda_device(
            "cuda",
            embedding_world_size=2,
            backend_adapter="vllm",
            tensor_parallel_size=2,
        )

    # Scheduler-isolated single local worker (2 visible GPUs for tp=2, LOCAL_RANK=0) preserves "cuda".
    monkeypatch.setenv("LOCAL_RANK", "0")
    assert (
        resolve_local_rank_cuda_device(
            "cuda",
            embedding_world_size=2,
            backend_adapter="vllm",
            tensor_parallel_size=2,
        )
        == "cuda"
    )

    # tp exceeding visible device count fails loudly.
    with pytest.raises(ValueError, match="requires at least 4 visible CUDA device"):
        resolve_local_rank_cuda_device(
            "cuda",
            embedding_world_size=2,
            backend_adapter="vllm",
            tensor_parallel_size=4,
        )


def test_init_backend_resolves_sharded_device_after_reading_vllm_kwargs(monkeypatch):
    from retrieval_bench.pipelines import backends as backends_mod

    class _FakeRetriever:
        def __init__(self) -> None:
            self.init_kwargs = None

        def init(self, **kwargs):
            self.init_kwargs = kwargs

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 4)
    monkeypatch.setenv("LOCAL_RANK", "1")

    # vLLM tp=2 on 4 visible GPUs passes "cuda:2,3" to retriever.init.
    fake_vllm = _FakeRetriever()
    monkeypatch.setattr(backends_mod, "_import_retriever", lambda _b, *_a, **_k: fake_vllm)
    backends_mod.init_backend(
        "qwen3-embedding-0.6b",
        dataset_name="bright/biology",
        corpus_ids=["doc-1"],
        corpus=[{"image": None, "markdown": "body"}],
        overrides={
            "backend_adapter": "vllm",
            "vllm_kwargs": {"tensor_parallel_size": 2},
            "embedding_rank": 1,
            "embedding_world_size": 2,
        },
        device="cuda",
    )
    assert fake_vllm.init_kwargs["device"] == "cuda:2,3"

    # Shared-mask 2-GPU launch with tp=2 and LOCAL_RANK=1 fails loudly.
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setenv("LOCAL_RANK", "1")
    fake_vllm_overlap = _FakeRetriever()
    monkeypatch.setattr(backends_mod, "_import_retriever", lambda _b, *_a, **_k: fake_vllm_overlap)
    with pytest.raises(ValueError, match="requires at least 4 visible CUDA device"):
        backends_mod.init_backend(
            "qwen3-embedding-0.6b",
            dataset_name="bright/biology",
            corpus_ids=["doc-1"],
            corpus=[{"image": None, "markdown": "body"}],
            overrides={
                "backend_adapter": "vllm",
                "vllm_kwargs": {"tensor_parallel_size": 2},
                "embedding_rank": 1,
                "embedding_world_size": 2,
            },
            device="cuda",
        )
    assert fake_vllm_overlap.init_kwargs is None

    # Scheduler-isolated single local worker (2 visible GPUs for tp=2, LOCAL_RANK=0,
    # global embedding_rank=1/2) preserves unqualified "cuda".
    monkeypatch.setenv("LOCAL_RANK", "0")
    fake_vllm_isolated = _FakeRetriever()
    monkeypatch.setattr(backends_mod, "_import_retriever", lambda _b, *_a, **_k: fake_vllm_isolated)
    backends_mod.init_backend(
        "qwen3-embedding-0.6b",
        dataset_name="bright/biology",
        corpus_ids=["doc-1"],
        corpus=[{"image": None, "markdown": "body"}],
        overrides={
            "backend_adapter": "vllm",
            "vllm_kwargs": {"tensor_parallel_size": 2},
            "embedding_rank": 1,
            "embedding_world_size": 2,
        },
        device="cuda",
    )
    assert fake_vllm_isolated.init_kwargs["device"] == "cuda"

    # HF adapter resolves to single local GPU "cuda:1".
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 4)
    monkeypatch.setenv("LOCAL_RANK", "1")
    fake_hf = _FakeRetriever()
    monkeypatch.setattr(backends_mod, "_import_retriever", lambda _b, *_a, **_k: fake_hf)
    backends_mod.init_backend(
        "qwen3-embedding-0.6b",
        dataset_name="bright/biology",
        corpus_ids=["doc-1"],
        corpus=[{"image": None, "markdown": "body"}],
        overrides={
            "backend_adapter": "hf",
            "embedding_rank": 1,
            "embedding_world_size": 2,
        },
        device="cuda",
    )
    assert fake_hf.init_kwargs["device"] == "cuda:1"


@pytest.mark.parametrize(
    "backend",
    [
        "llama-nemoretriever-colembed-3b-v1",
        "nemotron-colembed-vl-8b-v2",
    ],
)
def test_init_backend_resolves_colembed_local_rank_cuda_device(monkeypatch, backend):
    from retrieval_bench.pipelines import backends as backends_mod

    class _FakeRetriever:
        def __init__(self) -> None:
            self.init_kwargs = None

        def init(self, **kwargs):
            self.init_kwargs = kwargs

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 4)
    monkeypatch.setenv("LOCAL_RANK", "1")
    monkeypatch.setenv("WORLD_SIZE", "2")

    # Default unqualified "cuda" resolves to rank-local "cuda:1".
    fake_default = _FakeRetriever()
    monkeypatch.setattr(backends_mod, "_import_retriever", lambda _b, *_a, **_k: fake_default)
    backends_mod.init_backend(
        backend,
        dataset_name="bright/biology",
        corpus_ids=["doc-1"],
        corpus=[{"image": None, "markdown": "body"}],
        device="cuda",
    )
    assert fake_default.init_kwargs["device"] == "cuda:1"

    # Explicit device override ("cuda:0") is preserved unchanged.
    fake_explicit = _FakeRetriever()
    monkeypatch.setattr(backends_mod, "_import_retriever", lambda _b, *_a, **_k: fake_explicit)
    backends_mod.init_backend(
        backend,
        dataset_name="bright/biology",
        corpus_ids=["doc-1"],
        corpus=[{"image": None, "markdown": "body"}],
        device="cuda:0",
    )
    assert fake_explicit.init_kwargs["device"] == "cuda:0"

    # Single-rank launch (WORLD_SIZE unset) preserves unqualified "cuda".
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    fake_single = _FakeRetriever()
    monkeypatch.setattr(backends_mod, "_import_retriever", lambda _b, *_a, **_k: fake_single)
    backends_mod.init_backend(
        backend,
        dataset_name="bright/biology",
        corpus_ids=["doc-1"],
        corpus=[{"image": None, "markdown": "body"}],
        device="cuda",
    )
    assert fake_single.init_kwargs["device"] == "cuda"

    # With one GPU assigned to each Slurm task, CUDA renumbers it to zero.
    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setenv("SLURM_GPUS_PER_TASK", "1")
    monkeypatch.setenv("SLURM_LOCALID", "1")
    kwargs = dict(dataset_name="test", corpus_ids=["doc"], corpus=[{"markdown": "body"}], device="cuda")
    backends_mod.init_backend(backend, **kwargs)
    assert fake_single.init_kwargs["device"] == "cuda:0"

    # Multiple workers launched inside one task cannot infer separate masks.
    monkeypatch.setenv("SLURM_LOCALID", "0")
    with pytest.raises(ValueError, match="out of range"):
        backends_mod.init_backend(backend, **kwargs)
    monkeypatch.delenv("SLURM_GPUS_PER_TASK")
    monkeypatch.delenv("SLURM_LOCALID")
    with pytest.raises(ValueError, match="out of range"):
        backends_mod.init_backend(backend, **kwargs)
