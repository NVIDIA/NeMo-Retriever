# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Tests for pipeline modules in retrieval_bench.
"""

import pytest

from retrieval_bench.nemo_agentic.context import (
    RetrieverContextConfig,
    RetrieverContextMode,
    default_instruction,
)
from retrieval_bench.pipeline_evaluation.tracing import default_trace_run_name
from retrieval_bench.pipelines import backends as backends_mod
from retrieval_bench.pipelines.backends import (
    VALID_BACKENDS,
    backend_requires_cuda,
    get_backend_defaults,
    infer_task_key,
    init_backend,
)
from retrieval_bench.prompts.task_instructions import get_task_description, get_task_query_prefix_nemo


def test_valid_backends_is_non_empty_set():
    assert isinstance(VALID_BACKENDS, set)
    assert VALID_BACKENDS


@pytest.mark.parametrize("backend", sorted(VALID_BACKENDS))
def test_get_backend_defaults_returns_copy(backend):
    if backend == "nemotron-3-embed-1b":
        with pytest.raises(ValueError, match="nim-openai"):
            get_backend_defaults(backend)
        return

    cfg1 = get_backend_defaults(backend)
    cfg2 = get_backend_defaults(backend)

    assert isinstance(cfg1, dict)
    assert isinstance(cfg2, dict)
    assert cfg1 == cfg2

    cfg1["_sentinel"] = 1
    assert "_sentinel" not in cfg2


def test_get_backend_defaults_rejects_unknown_backend():
    with pytest.raises(ValueError, match="Unknown backend"):
        get_backend_defaults("does-not-exist")


def test_task_instructions_cover_browsecomp_plus_and_trqa():
    assert infer_task_key("browsecomp_plus") == "browsecomp_plus"
    assert infer_task_key("browsecomp_plus/all") == "browsecomp_plus"
    assert infer_task_key("browsecomp_plus/gold") == "browsecomp_plus__gold"
    assert infer_task_key("browsecomp_plus/evidence") == "browsecomp_plus__evidence"
    assert infer_task_key("trqa/wiki1") == "trqa__wiki1"

    assert (
        get_task_description(task_key="browsecomp_plus", fallback="")
        == "Given a complex web research question, retrieve relevant web documents that help answer the question"
    )
    assert (
        get_task_description(task_key="trqa__wiki1", fallback="")
        == "Given a question, retrieve relevant Wikipedia passages that help answer the question"
    )
    assert get_task_query_prefix_nemo(task_key="trqa__wiki1", fallback="").endswith("Query: ")
    assert "help answer the question" in get_task_query_prefix_nemo(task_key="trqa__wiki1", fallback="")


def test_init_backend_rejects_unknown_backend():
    with pytest.raises(ValueError, match="Unknown backend"):
        init_backend(
            "does-not-exist",
            dataset_name="vidore/test",
            corpus_ids=[],
            corpus=[],
        )


class _FakeRetriever:
    def __init__(self):
        self.init_kwargs = None

    def init(self, **kwargs):
        self.init_kwargs = kwargs


@pytest.mark.parametrize(
    ("backend", "overrides", "expected_info"),
    [
        (
            "llama-nv-embed-reasoning-3b",
            {
                "pooling": "cls",
                "max_length": 123,
                "score_scale": 2.5,
                "corpus_batch_size": 2,
                "max_scoring_batch_size": 17,
            },
            {
                "pooling": "cls",
                "max_length": 123,
                "score_scale": 2.5,
                "corpus_batch_size": 2,
                "max_scoring_batch_size": 17,
            },
        ),
        (
            "llama-nemotron-embed-1b-v2",
            {
                "pooling": "cls",
                "max_length": 456,
                "score_scale": 3.5,
                "quantization": "tanh_int8",
                "embedding_dim": 128,
                "corpus_batch_size": 3,
                "max_scoring_batch_size": 19,
            },
            {
                "pooling": "cls",
                "max_length": 456,
                "score_scale": 3.5,
                "quantization": "tanh_int8",
                "embedding_dim": 128,
                "corpus_batch_size": 3,
                "max_scoring_batch_size": 19,
            },
        ),
        (
            "ministral-embed",
            {
                "model_id": "/tmp/ministral-checkpoint",
                "pooling": "avg",
                "max_length": 8192,
                "score_scale": 1.0,
                "quantization": "none",
                "embedding_dim": None,
                "corpus_batch_size": 4,
                "max_scoring_batch_size": 4096,
            },
            {
                "pooling": "avg",
                "max_length": 8192,
                "score_scale": 1.0,
                "quantization": "none",
                "embedding_dim": None,
                "corpus_batch_size": 4,
                "max_scoring_batch_size": 4096,
            },
        ),
        (
            "llama-nemoretriever-colembed-3b-v1",
            {
                "batch_size": 4,
                "corpus_batch_size": 5,
                "max_scoring_batch_size": 23,
            },
            {
                "batch_size": 4,
                "corpus_batch_size": 5,
                "max_scoring_batch_size": 23,
            },
        ),
        (
            "llama-nemotron-embed-vl-1b-v2",
            {
                "device": "cuda",
                "doc_modality": "text",
                "doc_max_length": 321,
                "query_max_length": 654,
                "corpus_batch_size": 6,
                "max_scoring_batch_size": 29,
                "max_input_tiles": 7,
                "use_thumbnail": False,
            },
            {
                "doc_modality": "text",
                "doc_max_length": 321,
                "query_max_length": 654,
                "corpus_batch_size": 6,
                "max_scoring_batch_size": 29,
                "max_input_tiles": 7,
                "use_thumbnail": False,
            },
        ),
        (
            "nemotron-colembed-vl-8b-v2",
            {
                "corpus_batch_size": 8,
                "max_scoring_batch_size": 31,
                "scoring_chunk_size": 37,
                "cache_dir": "cache/custom-colembed-vl",
                "max_input_tiles": 9,
                "use_thumbnail": False,
            },
            {
                "corpus_batch_size": 8,
                "max_scoring_batch_size": 31,
                "scoring_chunk_size": 37,
                "max_input_tiles": 9,
                "use_thumbnail": False,
            },
        ),
    ],
)
def test_init_backend_records_consumed_backend_config_in_init_info(monkeypatch, backend, overrides, expected_info):
    fake = _FakeRetriever()
    monkeypatch.setattr(backends_mod, "_import_retriever", lambda _backend, *_args, **_kwargs: fake)

    _active, _model_id, init_info = backends_mod.init_backend(
        backend,
        dataset_name="bright/biology",
        corpus_ids=["doc-1"],
        corpus=[{"image": None, "markdown": "body"}],
        top_k=7,
        task_key="biology",
        overrides=overrides,
    )

    assert fake.init_kwargs is not None
    for key, value in expected_info.items():
        assert init_info[key] == value
    assert "cache_dir" not in init_info
    assert "device" not in init_info
    assert "embedding_rank" not in init_info
    assert "embedding_world_size" not in init_info


def test_ministral_embed_requires_model_id(monkeypatch):
    fake = _FakeRetriever()
    monkeypatch.setattr(backends_mod, "_import_retriever", lambda _backend, *_args, **_kwargs: fake)

    with pytest.raises(ValueError, match="requires a non-empty model_id"):
        backends_mod.init_backend(
            "ministral-embed",
            dataset_name="bright/biology",
            corpus_ids=["doc-1"],
            corpus=[{"image": None, "markdown": "body"}],
            top_k=7,
        )


def test_pooled_dense_backend_records_ann_backend_in_init_info(monkeypatch):
    fake = _FakeRetriever()
    monkeypatch.setattr(backends_mod, "_import_retriever", lambda _backend, *_args, **_kwargs: fake)

    _active, _model_id, init_info = backends_mod.init_backend(
        "llama-nemotron-embed-1b-v2",
        dataset_name="bright/biology",
        corpus_ids=["doc-1"],
        corpus=[{"image": None, "markdown": "body"}],
        top_k=7,
        task_key="biology",
        overrides={
            "ann_backend": "faiss",
            "ann_cache_dir": "cache/custom-ann",
        },
    )

    assert fake.init_kwargs is not None
    assert fake.init_kwargs["ann_backend"] == "faiss"
    assert fake.init_kwargs["ann_cache_dir"] == "cache/custom-ann"
    assert init_info["ann_backend"] == "faiss"
    assert init_info["ann_index"] == "Flat"
    assert "ann_cache_dir" not in init_info


def test_text_dense_backend_defaults_to_hf_adapter(monkeypatch):
    fake = _FakeRetriever()
    seen = {}

    def fake_import(backend, backend_adapter="hf"):
        seen["backend"] = backend
        seen["backend_adapter"] = backend_adapter
        return fake

    monkeypatch.setattr(backends_mod, "_import_retriever", fake_import)

    _active, _model_id, init_info = backends_mod.init_backend(
        "qwen3-embedding-0.6b",
        dataset_name="bright/biology",
        corpus_ids=["doc-1"],
        corpus=[{"image": None, "markdown": "body"}],
        top_k=7,
        task_key="biology",
    )

    assert seen == {"backend": "qwen3-embedding-0.6b", "backend_adapter": "hf"}
    assert fake.init_kwargs is not None
    assert "vllm_kwargs" not in fake.init_kwargs
    assert "backend_adapter" not in init_info
    assert "vllm_kwargs" not in init_info


def test_text_dense_backend_routes_vllm_adapter_and_records_kwargs(monkeypatch):
    fake = _FakeRetriever()
    seen = {}

    def fake_import(backend, backend_adapter="hf"):
        seen["backend"] = backend
        seen["backend_adapter"] = backend_adapter
        return fake

    monkeypatch.setattr(backends_mod, "_import_retriever", fake_import)
    vllm_kwargs = {"tensor_parallel_size": 2, "dtype": "float16"}

    _active, _model_id, init_info = backends_mod.init_backend(
        "qwen3-embedding-0.6b",
        dataset_name="bright/biology",
        corpus_ids=["doc-1"],
        corpus=[{"image": None, "markdown": "body"}],
        top_k=7,
        task_key="biology",
        overrides={"backend_adapter": "vllm", "vllm_kwargs": vllm_kwargs},
    )

    assert seen == {"backend": "qwen3-embedding-0.6b", "backend_adapter": "vllm"}
    assert fake.init_kwargs is not None
    assert fake.init_kwargs["vllm_kwargs"] == vllm_kwargs
    assert init_info["backend_adapter"] == "vllm"
    assert init_info["vllm_kwargs"] == vllm_kwargs


def test_qwen_retriever_context_reasoning_preserves_baseline_task_description(monkeypatch):
    fake = _FakeRetriever()
    monkeypatch.setattr(backends_mod, "_import_retriever", lambda _backend, *_args, **_kwargs: fake)

    _active, _model_id, init_info = backends_mod.init_backend(
        "qwen3-embedding-0.6b",
        dataset_name="bright/biology",
        corpus_ids=["doc-1"],
        corpus=[{"image": None, "markdown": "body"}],
        top_k=7,
        task_key="biology",
        overrides={"context_config": {"mode": "reasoning"}},
    )

    assert fake.init_kwargs is not None
    assert fake.init_kwargs["task_description"] == get_task_description(task_key="biology", fallback="")
    assert init_info["task_description"] == default_instruction(RetrieverContextMode.REASONING)


@pytest.mark.parametrize("mode", ["global_query", "both"])
def test_qwen_retriever_context_rejects_reranker_only_modes(monkeypatch, mode):
    fake = _FakeRetriever()
    monkeypatch.setattr(backends_mod, "_import_retriever", lambda _backend, *_args, **_kwargs: fake)

    with pytest.raises(ValueError, match="Unsupported retriever context mode"):
        backends_mod.init_backend(
            "qwen3-embedding-0.6b",
            dataset_name="bright/biology",
            corpus_ids=["doc-1"],
            corpus=[{"image": None, "markdown": "body"}],
            top_k=7,
            task_key="biology",
            overrides={"context_config": {"mode": mode, "instruction": "custom"}},
        )


def test_qwen_retriever_context_rejects_global_query_body_template(monkeypatch):
    fake = _FakeRetriever()
    monkeypatch.setattr(backends_mod, "_import_retriever", lambda _backend, *_args, **_kwargs: fake)

    with pytest.raises(ValueError, match="Unsupported retriever context placeholder"):
        backends_mod.init_backend(
            "qwen3-embedding-0.6b",
            dataset_name="bright/biology",
            corpus_ids=["doc-1"],
            corpus=[{"image": None, "markdown": "body"}],
            top_k=7,
            task_key="biology",
            overrides={
                "context_config": RetrieverContextConfig(
                    mode=RetrieverContextMode.REASONING,
                    body_template="Original: {global_query}\n\nQuery: {query}",
                )
            },
        )


def test_vllm_backend_adapter_rejected_for_unsupported_backend(monkeypatch):
    fake = _FakeRetriever()
    monkeypatch.setattr(backends_mod, "_import_retriever", lambda _backend, *_args, **_kwargs: fake)

    with pytest.raises(ValueError, match="not supported with backend_adapter"):
        backends_mod.init_backend(
            "llama-nemotron-embed-vl-1b-v2",
            dataset_name="vidore/test",
            corpus_ids=["doc-1"],
            corpus=[{"image": None, "markdown": "body"}],
            overrides={"backend_adapter": "vllm"},
        )


def test_vllm_kwargs_require_vllm_backend_adapter(monkeypatch):
    fake = _FakeRetriever()
    monkeypatch.setattr(backends_mod, "_import_retriever", lambda _backend, *_args, **_kwargs: fake)

    with pytest.raises(ValueError, match="requires backend_adapter='vllm'"):
        backends_mod.init_backend(
            "qwen3-embedding-0.6b",
            dataset_name="bright/biology",
            corpus_ids=["doc-1"],
            corpus=[{"image": None, "markdown": "body"}],
            overrides={"vllm_kwargs": {"dtype": "float16"}},
        )


class DenseRetrievalPipeline:
    def __init__(self, init_info):
        self._init_info = init_info
        self.model_id = "fallback/model"
        self.backend = "qwen3-embedding-0.6b"


def test_default_trace_run_name_includes_ann_backend_suffix():
    pipeline = DenseRetrievalPipeline(
        {
            "model_id": "Qwen/Qwen3-Embedding-0.6B",
            "ann_backend": "faiss",
            "ann_index": "Flat",
        }
    )

    assert default_trace_run_name(pipeline) == "oneshot_retrieval__Qwen3-Embedding-0.6B__ann_faiss_flat"


def test_default_trace_run_name_omits_ann_suffix_when_disabled():
    pipeline = DenseRetrievalPipeline(
        {
            "model_id": "Qwen/Qwen3-Embedding-0.6B",
            "ann_backend": "none",
            "ann_index": None,
        }
    )

    assert default_trace_run_name(pipeline) == "oneshot_retrieval__Qwen3-Embedding-0.6B"


def test_default_trace_run_name_uses_nested_hybrid_ann_suffix():
    pipeline = DenseRetrievalPipeline(
        {
            "model_id": "hybrid__bm25__qwen3-embedding-0.6b",
            "dense_init_info": {
                "ann_backend": "faiss",
                "ann_index": "Flat",
            },
        }
    )

    assert default_trace_run_name(pipeline) == "oneshot_retrieval__hybrid__bm25__qwen3-embedding-0.6b__ann_faiss_flat"


# ---------------------------------------------------------------------------
# Backend adapters (backend_adapter override / --backend-adapter)
# ---------------------------------------------------------------------------


def test_init_backend_rejects_unknown_adapter():
    with pytest.raises(ValueError, match="Unknown backend_adapter"):
        init_backend(
            "llama-nemotron-embed-1b-v2",
            dataset_name="bright/biology",
            corpus_ids=[],
            corpus=[],
            overrides={"backend_adapter": "bogus"},
        )


def test_init_backend_rejects_unsupported_backend_adapter_pair():
    with pytest.raises(ValueError, match="not supported with backend_adapter"):
        init_backend(
            "bm25",
            dataset_name="bright/biology",
            corpus_ids=[],
            corpus=[],
            overrides={"backend_adapter": "nim-openai"},
        )


def test_api_adapter_rejects_hf_only_knobs(monkeypatch):
    fake = _FakeRetriever()
    monkeypatch.setattr(backends_mod, "_import_api_retriever", lambda _adapter: fake)

    with pytest.raises(ValueError, match="Unknown pipeline arg"):
        init_backend(
            "llama-nemotron-embed-1b-v2",
            dataset_name="bright/biology",
            corpus_ids=["doc-1"],
            corpus=[{"image": None, "markdown": "body"}],
            overrides={"backend_adapter": "nim-openai", "quantization": "tanh_int8"},
        )


def test_api_adapter_init_info_echoes_profile_and_omits_secrets(monkeypatch):
    fake = _FakeRetriever()
    monkeypatch.setattr(backends_mod, "_import_api_retriever", lambda _adapter: fake)

    active, model_id, init_info = init_backend(
        "llama-nemotron-embed-1b-v2",
        dataset_name="bright/biology",
        corpus_ids=["doc-1"],
        corpus=[{"image": None, "markdown": "body"}],
        top_k=7,
        overrides={"backend_adapter": "nim-openai"},
    )

    assert active is fake
    assert model_id == "nvidia/llama-nemotron-embed-1b-v2"
    assert fake.init_kwargs is not None
    assert fake.init_kwargs["adapter"] == "nim-openai"
    assert fake.init_kwargs["query_extra_body"] == {"input_type": "query", "truncate": "END"}
    assert fake.init_kwargs["doc_extra_body"] == {"input_type": "passage", "truncate": "END"}

    assert init_info["backend"] == "llama-nemotron-embed-1b-v2"
    assert init_info["backend_adapter"] == "nim-openai"
    assert init_info["model_id"] == "nvidia/llama-nemotron-embed-1b-v2"
    assert init_info["normalize"] is True
    for volatile_key in ("base_url", "api_key", "cache_dir", "device"):
        assert volatile_key not in init_info
    # the endpoint URL/key are resolved from env inside the singleton, never
    # plumbed through init_backend
    assert "base_url" not in fake.init_kwargs
    assert "api_key" not in fake.init_kwargs


def test_api_adapter_new_model_uses_canonical_model_id():
    profile = backends_mod._API_ADAPTER_DEFAULTS["nim-openai"]["nemotron-3-embed-1b"]
    assert profile["model_id"] == "nvidia/nemotron-3-embed-1b"


def test_hf_init_info_omits_default_adapter_and_empty_namespace(monkeypatch):
    # Trace-hash stability guard: init_info feeds stable_config_hash, so the
    # default hf path must never grow new empty/default keys (they would
    # invalidate every existing trace on disk).
    fake = _FakeRetriever()
    monkeypatch.setattr(backends_mod, "_import_retriever", lambda _backend: fake)

    _active, _model_id, init_info = init_backend(
        "llama-nemotron-embed-1b-v2",
        dataset_name="bright/biology",
        corpus_ids=["doc-1"],
        corpus=[{"image": None, "markdown": "body"}],
        top_k=7,
        task_key="biology",
        overrides={"backend_adapter": "hf"},
    )

    assert fake.init_kwargs is not None
    assert fake.init_kwargs["cache_namespace"] == ""
    assert "backend_adapter" not in init_info
    assert "cache_namespace" not in init_info


def test_hf_init_info_records_non_empty_cache_namespace(monkeypatch):
    fake = _FakeRetriever()
    monkeypatch.setattr(backends_mod, "_import_retriever", lambda _backend: fake)

    _active, _model_id, init_info = init_backend(
        "llama-nemotron-embed-1b-v2",
        dataset_name="bright/biology",
        corpus_ids=["doc-1"],
        corpus=[{"image": None, "markdown": "body"}],
        top_k=7,
        task_key="biology",
        overrides={"cache_namespace": "namespace-a"},
    )

    assert fake.init_kwargs is not None
    assert fake.init_kwargs["cache_namespace"] == "namespace-a"
    assert init_info["cache_namespace"] == "namespace-a"


def test_default_trace_run_name_includes_adapter_suffix():
    pipeline = DenseRetrievalPipeline(
        {
            "model_id": "nvidia/llama-nemotron-embed-1b-v2",
            "backend_adapter": "nim-openai",
        }
    )

    assert default_trace_run_name(pipeline) == "oneshot_retrieval__llama-nemotron-embed-1b-v2__via_nim-openai"


def test_default_trace_run_name_includes_vllm_adapter_suffix():
    pipeline = DenseRetrievalPipeline(
        {
            "model_id": "Qwen/Qwen3-Embedding-0.6B",
            "backend_adapter": "vllm",
        }
    )

    assert default_trace_run_name(pipeline) == "oneshot_retrieval__Qwen3-Embedding-0.6B__via_vllm"


def test_default_trace_run_name_uses_nested_hybrid_adapter_suffix():
    pipeline = DenseRetrievalPipeline(
        {
            "model_id": "hybrid__bm25__llama-nemotron-embed-1b-v2",
            "dense_init_info": {
                "backend_adapter": "nim-openai",
            },
        }
    )

    assert (
        default_trace_run_name(pipeline)
        == "oneshot_retrieval__hybrid__bm25__llama-nemotron-embed-1b-v2__via_nim-openai"
    )


def test_backend_requires_cuda_truth_table():
    assert backend_requires_cuda("bm25", None) is False
    assert backend_requires_cuda("bm25", {"backend_adapter": "hf"}) is False
    assert backend_requires_cuda("llama-nemotron-embed-1b-v2", None) is True
    assert backend_requires_cuda("llama-nemotron-embed-1b-v2", {}) is True
    assert backend_requires_cuda("llama-nemotron-embed-1b-v2", {"backend_adapter": "hf"}) is True
    assert backend_requires_cuda("llama-nemotron-embed-1b-v2", {"backend_adapter": "nim-openai"}) is False
    assert backend_requires_cuda("llama-nemotron-embed-1b-v2", {"backend_adapter": "vllm"}) is True
    assert backend_requires_cuda("hybrid", {"dense_backend": "qwen3-embedding-4b"}) is True


def test_apply_adapter_overrides_injects_only_non_hf():
    from retrieval_bench.cli.evaluate import _apply_adapter_overrides

    out, effective = _apply_adapter_overrides(
        {"corpus_batch_size": 8}, backend="llama-nemotron-embed-1b-v2", backend_adapter="hf"
    )
    assert effective == "hf"
    assert "backend_adapter" not in out

    out, effective = _apply_adapter_overrides(
        {"corpus_batch_size": 8}, backend="llama-nemotron-embed-1b-v2", backend_adapter="nim-openai"
    )
    assert effective == "nim-openai"
    assert out["backend_adapter"] == "nim-openai"

    out, effective = _apply_adapter_overrides(
        {"corpus_batch_size": 8}, backend="qwen3-embedding-0.6b", backend_adapter="vllm"
    )
    assert effective == "vllm"
    assert out["backend_adapter"] == "vllm"


def test_apply_adapter_overrides_rejections():
    from retrieval_bench.cli.evaluate import _apply_adapter_overrides

    # the dedicated flag is the only user-facing channel; a backend_adapter
    # key in --pipeline-args is rejected regardless of its value
    with pytest.raises(ValueError, match="not a valid --pipeline-args key"):
        _apply_adapter_overrides(
            {"backend_adapter": "nim-openai"}, backend="llama-nemotron-embed-1b-v2", backend_adapter="hf"
        )
    with pytest.raises(ValueError, match="not a valid --pipeline-args key"):
        _apply_adapter_overrides({"backend_adapter": "hf"}, backend="llama-nemotron-embed-1b-v2", backend_adapter="hf")
    with pytest.raises(ValueError, match="Invalid --backend-adapter"):
        _apply_adapter_overrides({}, backend="llama-nemotron-embed-1b-v2", backend_adapter="bogus")

    with pytest.raises(ValueError, match="ann"):
        _apply_adapter_overrides(
            {"ann_backend": "faiss"}, backend="llama-nemotron-embed-1b-v2", backend_adapter="nim-openai"
        )
    out, effective = _apply_adapter_overrides(
        {"ann_backend": "faiss"}, backend="llama-nemotron-embed-1b-v2", backend_adapter="vllm"
    )
    assert effective == "vllm"
    assert out["backend_adapter"] == "vllm"
    assert out["ann_backend"] == "faiss"

    # unsupported (backend, adapter) pairs fail at the CLI layer, before the
    # dataset loads
    with pytest.raises(ValueError, match="not supported with backend_adapter"):
        _apply_adapter_overrides({}, backend="qwen3-embedding-4b", backend_adapter="nim-openai")
    with pytest.raises(ValueError, match="not supported with backend_adapter"):
        _apply_adapter_overrides({}, backend="llama-nemotron-embed-vl-1b-v2", backend_adapter="vllm")


def test_api_adapter_rejects_connection_override_keys(monkeypatch):
    # Endpoint configuration is env-var-only (EMBEDDING_OPENAI_BASE_URL /
    # EMBEDDING_OPENAI_API_KEY); base_url/api_key are not pipeline args.
    fake = _FakeRetriever()
    monkeypatch.setattr(backends_mod, "_import_api_retriever", lambda _adapter: fake)

    for key, value in (("base_url", "http://host:8000/v1"), ("api_key", "nvapi-secret")):
        with pytest.raises(ValueError, match="Unknown pipeline arg"):
            init_backend(
                "llama-nemotron-embed-1b-v2",
                dataset_name="bright/biology",
                corpus_ids=["doc-1"],
                corpus=[{"image": None, "markdown": "body"}],
                overrides={"backend_adapter": "nim-openai", key: value},
            )


def test_hybrid_rejects_dense_arm_backend_adapter():
    with pytest.raises(ValueError, match="Hybrid dense arms do not support backend_adapter"):
        init_backend(
            "hybrid",
            dataset_name="bright/biology",
            corpus_ids=["doc-1"],
            corpus=[{"image": None, "markdown": "body"}],
            overrides={
                "dense_backend": "llama-nemotron-embed-1b-v2",
                "dense_args": {"backend_adapter": "nim-openai"},
            },
        )


def test_beir_edit_invalidates_backend_and_trace_identity(monkeypatch):
    from retrieval_bench.pipelines.dense import DenseRetrievalPipeline

    fake = _FakeRetriever()
    monkeypatch.setattr(backends_mod, "_import_retriever", lambda backend: fake)
    pipeline = DenseRetrievalPipeline(backend="bm25")

    def index(text):
        pipeline.index(["doc"], [None], [text], dataset_name="beir:local")
        assert pipeline.dataset_name == "beir:local"
        assert pipeline._init_info["corpus_cache_key"] == fake.init_kwargs["dataset_name"]
        return fake.init_kwargs["dataset_name"]

    original = index("first")
    assert index("first") == original
    assert index("edited") != original


def test_trace_identity_tracks_system_prompt_contents(tmp_path):
    from types import SimpleNamespace

    from retrieval_bench.pipeline_evaluation.tracing import build_trace_output_config_base

    prompt = tmp_path / "system.j2"
    pipeline = SimpleNamespace(_agent_config={"system_prompt": str(prompt)})

    def config(text):
        prompt.write_text(text)
        return build_trace_output_config_base(
            pipeline=pipeline, dataset="test", dataset_dir="test", split="test", language=None
        )

    assert config("use retrieve") != config("use keyword_search")
    assert pipeline._agent_config == {"system_prompt": str(prompt)}
