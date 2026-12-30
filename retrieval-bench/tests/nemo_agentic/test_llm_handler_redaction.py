# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Regression tests ensuring secrets are never persisted in LLM prompt logs."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any, Dict

import pytest

from retrieval_bench.nemo_agentic import llm_handler as llm_handler_mod
from retrieval_bench.nemo_agentic.configs import LLMConfig
from retrieval_bench.nemo_agentic.llm_handler import LLM


class _DummyResponse:
    _hidden_params: Dict[str, Any] = {}

    def model_dump(self) -> Dict[str, Any]:
        return {"id": "resp-1", "choices": []}


def test_completion_kwargs_never_stores_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RB_TEST_LLM_SECRET", "sk-env-secret-123")

    llm_env = LLM(LLMConfig(model="openai/gpt-4o", api_key="os.environ/RB_TEST_LLM_SECRET"))
    assert "api_key" not in llm_env.completion_kwargs
    assert llm_env._api_key == "sk-env-secret-123"

    llm_literal = LLM(LLMConfig(model="openai/gpt-4o", api_key="sk-literal-secret-456"))
    assert "api_key" not in llm_literal.completion_kwargs
    assert llm_literal._api_key == "sk-literal-secret-456"


def test_pre_completion_strips_sensitive_keys_from_logged_obj(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("RB_TEST_LLM_SECRET", "sk-env-secret-123")
    llm = LLM(
        LLMConfig(
            model="openai/gpt-4o",
            api_key="os.environ/RB_TEST_LLM_SECRET",
            raw_log_pardir=str(tmp_path),
        )
    )

    request_kwargs, _ctx, io_log_kwargs = llm.pre_completion(
        messages=[{"role": "user", "content": "hello"}],
        api_key="sk-call-override",
        headers={"Authorization": "Bearer secret-header"},
        extra_headers={"X-Api-Key": "secret-extra"},
        Authorization="Bearer secret-auth",
        logging_kwargs={"step": 0, "subdir": "run"},
    )

    logged_obj = io_log_kwargs["input_json"]["obj"]
    assert logged_obj is not request_kwargs
    for sensitive_key in ("api_key", "headers", "extra_headers", "authorization", "Authorization"):
        assert sensitive_key not in logged_obj
    assert logged_obj["model"] == "openai/gpt-4o"
    assert logged_obj["messages"] == [{"role": "user", "content": "hello"}]


@pytest.mark.parametrize("instant_log", [False, True])
def test_acompletion_never_leaks_secrets_into_prompt_logs(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, instant_log: bool
) -> None:
    secret = "sk-super-secret-token"
    monkeypatch.setenv("RB_TEST_LLM_SECRET", secret)

    captured_call_kwargs: Dict[str, Any] = {}

    async def fake_acall(*_args: Any, **kwargs: Any) -> _DummyResponse:
        captured_call_kwargs.clear()
        captured_call_kwargs.update(kwargs)
        return _DummyResponse()

    monkeypatch.setattr(llm_handler_mod, "make_acall_with_ratelimit_pause", fake_acall)

    llm = LLM(
        LLMConfig(
            model="openai/gpt-4o",
            api_key="os.environ/RB_TEST_LLM_SECRET",
            raw_log_pardir=str(tmp_path),
            instant_log=instant_log,
        )
    )

    async def _run() -> Dict[str, Any]:
        result = await llm.acompletion(
            messages=[{"role": "user", "content": "ping"}],
            headers={"Authorization": "Bearer hdr-secret"},
            extra_headers={"X-Token": "extra-secret"},
            authorization="Bearer auth-secret",
            logging_kwargs={"step": 1, "subdir": "sub"},
            return_metadata=True,
        )
        if not instant_log:
            # Mirror Agent._run_for_input_impl deferred logging after acompletion returns.
            await llm_handler_mod.awrite_json(**result["io_log_kwargs"]["input_json"])
        return result

    result = asyncio.run(_run())

    # The outbound API call still receives the resolved API key.
    assert captured_call_kwargs.get("api_key") == secret

    # Returned io_log_kwargs must not carry any secrets or auth headers.
    logged_obj = result["io_log_kwargs"]["input_json"]["obj"]
    for key in ("api_key", "headers", "extra_headers", "authorization"):
        assert key not in logged_obj
    assert secret not in json.dumps(logged_obj)

    # Written *_prompt.json file on disk must not contain any secret or auth headers.
    prompt_file = tmp_path / "sub" / "1_prompt.json"
    assert prompt_file.exists()
    raw_text = prompt_file.read_text(encoding="utf-8")
    assert secret not in raw_text
    assert "hdr-secret" not in raw_text
    assert "extra-secret" not in raw_text
    assert "auth-secret" not in raw_text
    parsed = json.loads(raw_text)
    for key in ("api_key", "headers", "extra_headers", "authorization"):
        assert key not in parsed
