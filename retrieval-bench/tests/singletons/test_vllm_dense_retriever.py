# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import sys
import types

from retrieval_bench.singletons import vllm_dense_retriever as mod


def test_vllm_kwargs_fingerprint_is_stable_and_empty_by_default():
    assert mod._vllm_kwargs_fingerprint({}) == ""
    a = mod._vllm_kwargs_fingerprint({"tensor_parallel_size": 2, "dtype": "float16"})
    b = mod._vllm_kwargs_fingerprint({"dtype": "float16", "tensor_parallel_size": 2})
    c = mod._vllm_kwargs_fingerprint({"dtype": "bfloat16", "tensor_parallel_size": 2})

    assert a
    assert a == b
    assert a != c


def test_vllm_dense_retriever_uses_vllm_tokenizer_and_pooling_activation_flag(monkeypatch):
    class FakeTokenizer:
        def encode(self, text, **_kwargs):
            return [1, 2, 3]

    class FakePoolerConfig:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    class FakePoolingParams:
        calls = []

        def __init__(self, **kwargs):
            type(self).calls.append(kwargs)
            self.kwargs = kwargs

    class FakeEmbeddingOutput:
        embedding = [3.0, 4.0]

    class FakeRequestOutput:
        outputs = FakeEmbeddingOutput()

    class FakeLLM:
        kwargs = None

        def __init__(self, **kwargs):
            type(self).kwargs = kwargs

        def get_tokenizer(self):
            return FakeTokenizer()

        def embed(self, prompts, *, use_tqdm, pooling_params):
            self.prompts = prompts
            self.use_tqdm = use_tqdm
            self.pooling_params = pooling_params
            return [FakeRequestOutput()]

    monkeypatch.setattr(mod.torch.cuda, "is_available", lambda: True)
    monkeypatch.setitem(sys.modules, "vllm", types.SimpleNamespace(LLM=FakeLLM, PoolingParams=FakePoolingParams))
    monkeypatch.setitem(sys.modules, "vllm.config", types.SimpleNamespace(PoolerConfig=FakePoolerConfig))

    state = mod._VllmDenseState.__new__(mod._VllmDenseState)
    state.model_id = "fake/model"
    state.max_length = 123
    state.pooling = "mean"
    state.corpus_batch_size = 7
    state.vllm_kwargs = {}
    state.device = "cuda"
    state.embedding_dim = None
    state.quantization = "none"

    tokenizer, llm = state._load_model_and_tokenizer()
    assert isinstance(tokenizer, FakeTokenizer)
    assert isinstance(llm, FakeLLM)
    assert "skip_tokenizer_init" not in FakeLLM.kwargs
    assert FakeLLM.kwargs["max_model_len"] == 123
    assert FakeLLM.kwargs["max_num_seqs"] == 7
    assert FakeLLM.kwargs["pooler_config"].kwargs == {"pooling_type": "MEAN", "use_activation": True}

    state.tokenizer = tokenizer
    state.model = llm
    emb = state._embed_prompts(["hello"])

    assert emb.shape == (1, 2)
    assert FakePoolingParams.calls == [{"use_activation": True}]
    assert llm.prompts == [{"prompt_token_ids": [1, 2, 3]}]
    assert llm.use_tqdm is False


def test_vllm_dense_retriever_empty_query_prefix_embeds_raw_query(monkeypatch):
    class FakeTokenizer:
        calls = []

        def encode(self, text, **_kwargs):
            type(self).calls.append(text)
            return [1, 2, 3]

    class FakePoolingParams:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    class FakeEmbeddingOutput:
        embedding = [1.0, 0.0]

    class FakeRequestOutput:
        outputs = FakeEmbeddingOutput()

    class FakeLLM:
        def embed(self, prompts, *, use_tqdm, pooling_params):
            return [FakeRequestOutput()]

    monkeypatch.setitem(sys.modules, "vllm", types.SimpleNamespace(PoolingParams=FakePoolingParams))

    state = mod._VllmDenseState.__new__(mod._VllmDenseState)
    state.model_id = "fake/model"
    state.device = "cpu"
    state.max_length = 123
    state.pooling = "mean"
    state.embedding_dim = None
    state.quantization = "none"
    state.tokenizer = FakeTokenizer()
    state.model = FakeLLM()
    state.query_prefix = ""
    state.task_description = "should not be wrapped"

    state.embed_query("raw question")

    assert FakeTokenizer.calls == ["raw question"]


def test_vllm_kwargs_fingerprint_ignores_hf_token():
    assert mod._vllm_kwargs_fingerprint({"hf_token": "hf_secret"}) == ""
    a = mod._vllm_kwargs_fingerprint({"dtype": "float16", "hf_token": "hf_secret_1"})
    b = mod._vllm_kwargs_fingerprint({"dtype": "float16", "hf_token": "hf_secret_2"})
    c = mod._vllm_kwargs_fingerprint({"dtype": "float16"})
    assert a == b == c


def test_cuda_visible_devices_resolves_through_existing_mapping():
    import pytest

    assert mod._cuda_visible_devices_for_vllm("cuda:0", current_visible_devices=None) == "0"
    assert mod._cuda_visible_devices_for_vllm("cuda:0,1", current_visible_devices=None) == "0,1"
    assert mod._cuda_visible_devices_for_vllm("cuda:0", current_visible_devices="2,3") == "2"
    assert mod._cuda_visible_devices_for_vllm("cuda:1", current_visible_devices="2,3") == "3"
    assert mod._cuda_visible_devices_for_vllm("cuda:0,1", current_visible_devices="2,3") == "2,3"
    assert mod._cuda_visible_devices_for_vllm("cuda", current_visible_devices="2,3") is None

    with pytest.raises(RuntimeError, match="out of range"):
        mod._cuda_visible_devices_for_vllm("cuda:2", current_visible_devices="2,3")


def test_vllm_multi_gpu_device_uses_single_scoring_device_and_cpu_for_faiss(monkeypatch):
    class FakeTokenizer:
        def encode(self, text, **_kwargs):
            return [1, 2, 3]

    class FakePoolingParams:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    class FakeEmbeddingOutput:
        embedding = [3.0, 4.0]

    class FakeRequestOutput:
        outputs = FakeEmbeddingOutput()

    class FakeLLM:
        def embed(self, prompts, *, use_tqdm, pooling_params):
            return [FakeRequestOutput()]

    monkeypatch.setitem(sys.modules, "vllm", types.SimpleNamespace(PoolingParams=FakePoolingParams))

    state = mod._VllmDenseState.__new__(mod._VllmDenseState)
    state.model_id = "fake/model"
    state.device = "cuda:0,1"
    state.max_length = 123
    state.pooling = "mean"
    state.embedding_dim = None
    state.quantization = "none"
    state.tokenizer = FakeTokenizer()
    state.model = FakeLLM()
    state.query_prefix = ""
    state.task_description = ""

    assert state._scoring_device() == "cuda:0"

    # FAISS keeps query embedding on CPU without touching CUDA.
    state.ann_backend = "faiss"
    emb_faiss = state.embed_query("hello")
    assert emb_faiss.device.type == "cpu"

    # Exact mode routes to the single scoring device ("cuda:0"), never "cuda:0,1".
    state.ann_backend = "none"
    seen_targets = []
    orig_embed_prompts = state._embed_prompts

    class _FakeVec:
        def to(self, target):
            seen_targets.append(target)
            return target

    monkeypatch.setattr(state, "_embed_prompts", lambda texts: [_FakeVec()])
    assert state.embed_query("hello") == "cuda:0"
    assert seen_targets == ["cuda:0"]
    assert orig_embed_prompts(["hello"]).shape == (1, 2)
