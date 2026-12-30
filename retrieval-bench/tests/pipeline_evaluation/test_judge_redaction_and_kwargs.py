# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for LLM judge kwargs handling and CLI secret redaction."""

from __future__ import annotations

import pytest

from retrieval_bench.cli.evaluate import _redact_sensitive_data
from retrieval_bench.pipeline_evaluation import llm_judge


def test_redact_sensitive_data_handles_nested_and_case_insensitive_keys() -> None:
    payload = {
        "temperature": 0.1,
        "api_key": "sk-top-level",
        "API_KEY": "sk-upper",
        "headers": {"Authorization": "Bearer top"},
        "extra_headers": {"X-Api-Key": "secret"},
        "Authorization": "Bearer direct",
        "request_kwargs": {
            "timeout": 30,
            "api_key": "sk-nested",
            "Headers": {"X-Secret": "nested-hdr"},
            "nested_list": [{"extra_headers": {"k": "v"}, "safe": 1}],
        },
    }

    redacted = _redact_sensitive_data(payload)

    assert redacted == {
        "temperature": 0.1,
        "api_key": "<redacted>",
        "API_KEY": "<redacted>",
        "headers": "<redacted>",
        "extra_headers": "<redacted>",
        "Authorization": "<redacted>",
        "request_kwargs": {
            "timeout": 30,
            "api_key": "<redacted>",
            "Headers": "<redacted>",
            "nested_list": [{"extra_headers": "<redacted>", "safe": 1}],
        },
    }
    # Original input is not mutated.
    assert payload["api_key"] == "sk-top-level"
    assert payload["request_kwargs"]["api_key"] == "sk-nested"
    assert _redact_sensitive_data(None) is None


def test_build_litellm_call_kwargs_prefers_caller_api_key_and_base_url(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_BASE_URL", "http://env.invalid/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "env-key")

    kw = llm_judge._build_litellm_call_kwargs(
        prompt="Rate this answer",
        model="nvidia_nim/mistralai/mixtral-8x22b-instruct-v01",
        temperature=0.1,
        request_kwargs={
            "api_key": "caller-key",
            "base_url": "http://caller.invalid/v1",
            "timeout": 42,
        },
    )

    assert kw["api_key"] == "caller-key"
    assert kw["base_url"] == "http://caller.invalid/v1"
    assert kw["timeout"] == 42
    assert kw["model"] == "nvidia_nim/mistralai/mixtral-8x22b-instruct-v01"


def test_build_litellm_call_kwargs_raises_value_error_when_credentials_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for var in ("JUDGE_BASE_URL", "OPENAI_BASE_URL", "JUDGE_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(var, raising=False)

    with pytest.raises(ValueError, match="base URL"):
        llm_judge._build_litellm_call_kwargs(
            prompt="p",
            model="m",
            temperature=0.1,
            request_kwargs={"api_key": "k"},
        )

    with pytest.raises(ValueError, match="API key"):
        llm_judge._build_litellm_call_kwargs(
            prompt="p",
            model="m",
            temperature=0.1,
            request_kwargs={"base_url": "http://example.invalid/v1"},
        )


def test_redact_sensitive_data_covers_hf_token_and_init_info() -> None:
    from retrieval_bench.pipeline_evaluation.tracing import build_trace_output_config_base
    from retrieval_bench.pipelines.backends import _local_adapter_init_info

    redacted = _redact_sensitive_data({"hf_token": "hf_secret_123", "nested": {"HF_TOKEN": "hf_upper"}})
    assert redacted == {"hf_token": "<redacted>", "nested": {"HF_TOKEN": "<redacted>"}}

    adapter_info = _local_adapter_init_info("vllm", {"dtype": "bfloat16", "hf_token": "hf_secret_456"})
    assert adapter_info["vllm_kwargs"]["dtype"] == "bfloat16"
    assert adapter_info["vllm_kwargs"]["hf_token"] == "<redacted>"

    class _FakePipeline:
        model_id = "m"
        backend = "ministral-embed"
        top_k = 10
        _init_info = {"vllm_kwargs": {"hf_token": "hf_raw"}}
        _reranker_init_info = {"vllm_kwargs": {"hf_token": "hf_rerank_raw"}}

    trace_cfg = build_trace_output_config_base(
        pipeline=_FakePipeline(),
        dataset="bright/pony",
        dataset_dir="bright_pony",
        split="test",
        language="english",
    )
    assert trace_cfg["pipeline"]["init_info"]["vllm_kwargs"]["hf_token"] == "<redacted>"
    assert trace_cfg["reranker"]["init_info"]["vllm_kwargs"]["hf_token"] == "<redacted>"


def test_process_score_requires_unambiguous_valid_rating() -> None:
    assert llm_judge._process_score("0") == 0.0
    assert llm_judge._process_score("2") == 0.5
    assert llm_judge._process_score("4") == 1.0
    assert llm_judge._process_score("Rating: 4.") == 1.0
    assert llm_judge._process_score("**2**\n") == 0.5

    for ambiguous in ("4 out of 10", "2/4", "Rating: 4 (based on 2 facts)", "1", "3", "10", "-2", "2.5", "", None):
        assert llm_judge._process_score(ambiguous) is None


def test_build_judge_config_includes_env_base_url(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("JUDGE_BASE_URL", raising=False)
    monkeypatch.setenv("OPENAI_BASE_URL", "http://server-a.invalid/v1")
    cfg_a = llm_judge.build_judge_config(judge_model="m")

    monkeypatch.setenv("OPENAI_BASE_URL", "http://server-b.invalid/v1")
    cfg_b = llm_judge.build_judge_config(judge_model="m")

    monkeypatch.setenv("JUDGE_BASE_URL", "http://server-c.invalid/v1")
    cfg_c = llm_judge.build_judge_config(judge_model="m")

    assert cfg_a["request_kwargs_fingerprint"] != cfg_b["request_kwargs_fingerprint"]
    assert cfg_b["request_kwargs_fingerprint"] != cfg_c["request_kwargs_fingerprint"]
    assert "server-c.invalid" not in str(cfg_c)
