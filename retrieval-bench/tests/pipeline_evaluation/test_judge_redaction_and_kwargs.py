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
