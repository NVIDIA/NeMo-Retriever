# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
import types
from datetime import datetime
from typing import Any, Dict, List

from retrieval_bench.nemo_agentic import agent as agent_mod
from retrieval_bench.nemo_agentic.selection_agent.selection_agent import SelectionAgent
from retrieval_bench.pipelines.agentic import (
    _CURRENT_QUERY_ID,
    _wrap_llm_for_usage_tracking,
    extract_agent_error,
    extract_final_doc_ids,
)
from retrieval_bench.usage_utils import bind_usage_agent


def _usage(*, prompt: int, completion: int, cached: int, cache_create: int) -> Dict[str, Any]:
    return {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": prompt + completion,
        "prompt_tokens_details": {
            "cached_tokens": cached,
            "cache_creation_tokens": cache_create,
            "audio_tokens": None,
        },
    }


def _stop_response(usage: Dict[str, Any]) -> Any:
    msg = types.SimpleNamespace(content="done", reasoning_content=None, thinking_blocks=None)
    choice = types.SimpleNamespace(message=msg, finish_reason="stop")
    return types.SimpleNamespace(choices=[choice], usage=usage, id="response-id")


class _UsageLLM:
    def __init__(self, usages: List[Dict[str, Any]], *, model: str = "test-model") -> None:
        self.usages = list(usages)
        self.calls = 0
        self.call_kwargs: List[Dict[str, Any]] = []
        self.log_calls: List[Dict[str, Any]] = []
        self._cache_control_message_marker = None
        self.config = types.SimpleNamespace(
            model=model,
            raw_log_pardir=None,
            instant_log=False,
            strict_error_handling=True,
        )

    async def log_extra_data_log_dir(self, *args: Any, **kwargs: Any) -> None:
        self.log_calls.append({"args": args, "kwargs": kwargs})
        return None

    async def acompletion(self, **kwargs: Any) -> Dict[str, Any]:
        self.call_kwargs.append(dict(kwargs))
        usage = self.usages[min(self.calls, len(self.usages) - 1)]
        self.calls += 1
        return {
            "response": _stop_response(usage),
            "metadata_kv": {},
            "io_log_kwargs": {
                "input_json": {"obj": {}, "log_dir": None, "filename": "request.json"},
                "output_json": {"obj": {}, "log_dir": None, "filename": "response.json"},
            },
            "api_response_extras": {"usage": usage},
        }


def test_llm_wrapper_aggregates_per_query_per_agent_breakdown() -> None:
    llm = _wrap_llm_for_usage_tracking(
        _UsageLLM(
            [
                _usage(prompt=10, completion=2, cached=3, cache_create=4),
                _usage(prompt=20, completion=5, cached=7, cache_create=0),
                _usage(prompt=11, completion=3, cached=1, cache_create=2),
            ]
        )
    )

    async def run() -> None:
        token = _CURRENT_QUERY_ID.set("q1")
        try:
            with bind_usage_agent("main_agent"):
                await llm.acompletion(messages=[], return_metadata=True)
            with bind_usage_agent("top5_agent"):
                await llm.acompletion(messages=[], return_metadata=True)
            with bind_usage_agent("main_agent"):
                await llm.acompletion(messages=[], return_metadata=True)
        finally:
            _CURRENT_QUERY_ID.reset(token)

    asyncio.run(run())

    by_query = llm._per_query_usage_breakdown["q1"]
    assert sorted(by_query) == ["main_agent", "top5_agent"]
    assert by_query["main_agent"]["prompt_tokens"] == 21
    assert by_query["main_agent"]["completion_tokens"] == 5
    assert by_query["main_agent"]["prompt_tokens_details"]["cached_tokens"] == 4
    assert by_query["main_agent"]["prompt_tokens_details"]["cache_creation_tokens"] == 6
    assert by_query["top5_agent"]["prompt_tokens"] == 20
    assert by_query["top5_agent"]["completion_tokens"] == 5

    accumulated = llm._accumulated_usage_breakdown
    assert accumulated["main_agent"]["total_tokens"] == 26
    assert accumulated["top5_agent"]["total_tokens"] == 25


def test_llm_wrapper_normalizes_anthropic_messages() -> None:
    llm = _wrap_llm_for_usage_tracking(
        _UsageLLM(
            [_usage(prompt=10, completion=2, cached=3, cache_create=4)],
            model="bedrock/anthropic/claude-opus-4-6",
        )
    )

    async def run() -> None:
        await llm.acompletion(
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "alpha"},
                        {"type": "text", "text": "beta", "cache_control": {"type": "ephemeral"}},
                    ],
                }
            ],
            return_metadata=True,
        )

    asyncio.run(run())

    assert llm.call_kwargs[0]["messages"][0]["content"] == "alpha\nbeta"


def test_selection_agent_logs_under_run_dataset_steps_tree() -> None:
    llm = _UsageLLM([_usage(prompt=11, completion=3, cached=5, cache_create=6)])
    agent = SelectionAgent(
        llm=llm,
        prompt_name="01_v0.j2",
        max_steps=1,
        extended_relevance=False,
        disable_think=True,
    )

    asyncio.run(
        agent.select_topk(
            query="question",
            documents=[{"id": "doc-1", "text": "text"}],
            top_k=1,
            session_id="qid",
            log_run_name="run",
            log_dataset_dir="dataset",
        )
    )

    assert llm.log_calls
    first_subdir = llm.log_calls[0]["kwargs"]["subdir"]
    assert first_subdir.startswith("run/dataset/steps/top1_agent/qid_")


class _SelectionStub:
    async def select_topk(self, **kwargs: Any) -> Any:
        return (
            [{"role": "assistant", "content": [{"type": "text", "text": "selected"}]}],
            {"doc_ids": ["doc-1"]},
        )


class _ExplodingSelectionStub:
    async def select_topk(self, **kwargs: Any) -> Any:
        raise AssertionError("selection agent should not run")


def test_conclude_task_exposes_selection_result_without_usage_return_plumbing() -> None:
    agent = agent_mod.Agent.__new__(agent_mod.Agent)
    agent.message_history = [{"role": "assistant", "content": [{"type": "text", "text": "done"}]}]
    agent.retrieval_log = [{"output": [{"id": "doc-1", "text": "text"}]}]
    agent.extra_data = {}
    agent.selection_agent = _SelectionStub()
    agent.session_id = "qid"
    agent.dataset_tag = "dataset"
    agent.log_run_name = "run"
    agent.log_dataset_dir = "dataset"
    agent.config = types.SimpleNamespace(
        main_agent_only=False,
        calculate_rrf=False,
        selection_topk_list=[1],
        target_top_k=1,
        only_warn_on_error=True,
    )

    output = asyncio.run(agent.conclude_task(query="question"))

    assert "token_usage" not in output
    assert output["top1_selection_result"] == {"doc_ids": ["doc-1"]}


def test_conclude_task_skips_selection_agent_when_not_configured_and_no_error() -> None:
    agent = agent_mod.Agent.__new__(agent_mod.Agent)
    agent.message_history = [{"role": "assistant", "content": [{"type": "text", "text": "done"}]}]
    agent.retrieval_log = [
        {
            "output": [
                {"id": "doc-1", "score": 2.0, "text": "text 1"},
                {"id": "doc-2", "score": 1.0, "text": "text 2"},
            ]
        }
    ]
    agent.extra_data = {}
    agent.selection_agent = _ExplodingSelectionStub()
    agent.session_id = "qid"
    agent.dataset_tag = "dataset"
    agent.log_run_name = "run"
    agent.log_dataset_dir = "dataset"
    agent.config = types.SimpleNamespace(
        main_agent_only=False,
        calculate_rrf=True,
        selection_topk_list=None,
        target_top_k=1,
        only_warn_on_error=True,
    )

    output = asyncio.run(agent.conclude_task(query="question"))

    assert "top1_selection_result" not in output
    assert "top1_agent_trajectories" not in output
    assert output["rrf_scores"]


def test_agent_raw_io_log_subdir_uses_run_dataset_steps_tree() -> None:
    agent = agent_mod.Agent.__new__(agent_mod.Agent)
    agent._curr_time = datetime(2026, 1, 2, 3, 4, 5, 6000)
    agent._uuid = "abcdef0123456789"
    agent.session_id = "qid"
    agent.log_run_name = "run"
    agent.log_dataset_dir = "dataset"
    agent.dataset_tag = None

    assert agent.get_llm_raw_io_subdir() == "run/dataset/steps/main_agent/qid_02-01-26_03-04-05-006000_abcdef01"


def test_extract_final_doc_ids_prefers_selection_agent_before_rrf() -> None:
    output = {
        "agent_trajectories": [],
        "top2_selection_result": {"doc_ids": ["sel-a", "sel-b"]},
        "rrf_scores": {"rrf-a": 100.0, "sel-a": 1.0},
    }

    doc_ids, source = extract_final_doc_ids(output, final_top_k=2)

    assert doc_ids == ["sel-a", "sel-b"]
    assert source == "selection_agent"


def test_extract_final_doc_ids_falls_back_to_rrf_when_selection_missing() -> None:
    output = {
        "agent_trajectories": [],
        "top2_selection_result": {"doc_ids": []},
        "rrf_scores": {"rrf-a": 100.0, "rrf-b": 50.0},
    }

    doc_ids, source = extract_final_doc_ids(output, final_top_k=2)

    assert doc_ids == ["rrf-a", "rrf-b"]
    assert source == "rrf"


def test_extract_agent_error_returns_terminal_agent_error() -> None:
    output = {
        "agent_trajectories": [
            {"role": "assistant", "tool_calls": []},
            {"role": "agent_error", "content": "LLMError: context window exceeded"},
        ],
        "top2_selection_result": {"doc_ids": ["sel-a", "sel-b"]},
    }

    assert extract_agent_error(output) == "LLMError: context window exceeded"


def test_extract_agent_error_ignores_non_error_terminal_message() -> None:
    output = {
        "agent_trajectories": [
            {"role": "agent_error", "content": "LLMError: earlier recovered error"},
            {"role": "assistant", "tool_calls": []},
        ],
        "top2_selection_result": {"doc_ids": ["sel-a", "sel-b"]},
    }

    assert extract_agent_error(output) is None
