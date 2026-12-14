# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Tests for the OpenAI-compatible API embed retriever's env resolution.
"""

from pathlib import Path

import pytest

from retrieval_bench.singletons.openai_embed_retriever import _OpenAIEmbedState, _resolve_env_indirection


def test_resolver_passes_literals_through():
    assert _resolve_env_indirection("http://host:8000/v1") == "http://host:8000/v1"
    assert _resolve_env_indirection(None) is None
    assert _resolve_env_indirection("") == ""


def test_resolver_single_var(monkeypatch):
    monkeypatch.setenv("RB_TEST_EMBED_URL", "http://a:8000/v1")
    assert _resolve_env_indirection("os.environ/RB_TEST_EMBED_URL") == "http://a:8000/v1"

    monkeypatch.delenv("RB_TEST_EMBED_URL")
    assert _resolve_env_indirection("os.environ/RB_TEST_EMBED_URL") is None


def _state_kwargs(**overrides):
    kwargs = dict(
        adapter="nim-openai",
        model_id="nvidia/llama-nemotron-embed-1b-v2",
        device="cpu",
        score_scale=1.0,
        corpus_batch_size=2,
        max_scoring_batch_size=64,
        top_k=5,
        cache_dir=Path("cache/api_embeddings"),
        query_prefix="",
        doc_prefix="",
        query_extra_body={"input_type": "query", "truncate": "END"},
        doc_extra_body={"input_type": "passage", "truncate": "END"},
        empty_text_placeholder="[BLANK]",
        normalize=True,
        base_url="os.environ/RB_TEST_EMBED_BASE_URL",
        api_key="os.environ/RB_TEST_EMBED_API_KEY",
        request_timeout_s=120.0,
        max_retries=5,
    )
    kwargs.update(overrides)
    return kwargs


def test_state_requires_base_url(monkeypatch):
    monkeypatch.delenv("RB_TEST_EMBED_BASE_URL", raising=False)
    monkeypatch.setenv("RB_TEST_EMBED_API_KEY", "some-key")

    with pytest.raises(RuntimeError, match="base_url resolved empty"):
        _OpenAIEmbedState(**_state_kwargs())


def test_state_requires_api_key(monkeypatch):
    # No fallback to the agentic LLM's OPENAI_* vars and no placeholder
    # token: a missing key is a hard error, even for local deployments.
    monkeypatch.setenv("RB_TEST_EMBED_BASE_URL", "http://host:8000/v1")
    monkeypatch.delenv("RB_TEST_EMBED_API_KEY", raising=False)

    with pytest.raises(RuntimeError, match="api_key resolved empty"):
        _OpenAIEmbedState(**_state_kwargs())


def test_state_treats_empty_env_value_as_missing(monkeypatch):
    monkeypatch.setenv("RB_TEST_EMBED_BASE_URL", "")
    monkeypatch.setenv("RB_TEST_EMBED_API_KEY", "some-key")

    with pytest.raises(RuntimeError, match="base_url resolved empty"):
        _OpenAIEmbedState(**_state_kwargs())


def test_deployment_isolates_memory_disk_and_trace_identity(monkeypatch, tmp_path):
    import json

    import torch

    from retrieval_bench.pipelines import backends
    from retrieval_bench.singletons.openai_embed_retriever import OpenAIEmbedSingletonRetriever

    retriever = OpenAIEmbedSingletonRetriever()
    monkeypatch.setattr(backends, "_import_api_retriever", lambda adapter: retriever)
    monkeypatch.setenv("EMBEDDING_OPENAI_API_KEY", "secret-key")
    encoded = []

    def embed(self, texts, *, role, **kwargs):
        if role == "doc":
            encoded.append(self.deployment_fingerprint)
        return torch.ones(len(texts), 2)

    monkeypatch.setattr(_OpenAIEmbedState, "_embed_texts", embed)

    def initialize(url, revision=""):
        monkeypatch.setenv("EMBEDDING_OPENAI_BASE_URL", url)
        _, _, info = backends.init_backend(
            "llama-nemotron-embed-1b-v2",
            dataset_name="test",
            corpus_ids=["doc"],
            corpus=[{"markdown": "text"}],
            top_k=1,
            device="cpu",
            overrides={"backend_adapter": "nim-openai", "deployment_revision": revision, "cache_dir": str(tmp_path)},
        )
        assert "secret" not in json.dumps(info)
        return info["deployment_fingerprint"]

    first = initialize("https://user:secret@a.example/v1?token=secret#secret")
    assert initialize("https://a.example/v1/") == first
    second = initialize("https://b.example/v1")
    upgraded = initialize("https://b.example/v1", "v2")
    retriever.unload()
    assert initialize("https://a.example/v1") == first
    assert len({first, second, upgraded}) == 3
    assert encoded == [first, second, upgraded]
    for path in tmp_path.rglob("meta.json"):
        assert "secret" not in path.read_text()
        assert "base_url" not in json.loads(path.read_text())
