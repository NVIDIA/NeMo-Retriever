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
