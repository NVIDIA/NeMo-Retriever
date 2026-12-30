# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Tests for the agent-mode knobs on ``AgenticRetrievalPipeline`` (reachable via
``--pipeline-args``) and the AnswerAgent answer-extraction contract.

``backend="bm25"`` keeps construction CPU-only (no GPU/creds needed).
"""

import pytest

from retrieval_bench.nemo_agentic.agent import AnswerAgent
from retrieval_bench.nemo_agentic.configs import AgentConfig
from retrieval_bench.nemo_agentic.context import RerankerContextMode
from retrieval_bench.nemo_agentic.tool_helpers import FinalResults, LogAnswer
from retrieval_bench.pipelines import agentic as agentic_mod
from retrieval_bench.pipelines.agentic import AgenticRetrievalPipeline

_LLM_MODEL = "openai/test-llm"


def _make_pipeline(**kwargs) -> AgenticRetrievalPipeline:
    return AgenticRetrievalPipeline(backend="bm25", llm_model=_LLM_MODEL, **kwargs)


def test_defaults_match_agent_config_defaults():
    """Leaving the new knobs unset must reproduce the previous hard-coded behavior."""
    pipe = _make_pipeline()
    cfg = pipe._agent_config

    assert cfg.system_prompt == AgentConfig().system_prompt == "02_v1.j2"
    assert cfg.agent_mode == AgentConfig().agent_mode == "select"
    assert cfg.end_tool == AgentConfig().end_tool == "final_results"
    assert cfg.user_msg_type == AgentConfig().user_msg_type == "with_results"
    assert cfg.end_tool_with_msg is AgentConfig().end_tool_with_msg is True
    assert pipe._llm_config.max_completion_tokens is None


def test_max_completion_tokens_passes_through_to_llm_config():
    pipe = _make_pipeline(max_completion_tokens=16384)

    assert pipe._llm_config.max_completion_tokens == 16384


def test_answer_mode_resolves_prompt_and_end_tool():
    """agent_mode='answer' selects the answer prompt + log_answer end tool by default."""
    pipe = _make_pipeline(agent_mode="answer")
    cfg = pipe._agent_config
    assert pipe.agent_mode == "answer"
    assert cfg.agent_mode == "answer"
    assert cfg.system_prompt == "05_answer_lean_v1.j2"
    assert cfg.end_tool == "log_answer"


def test_answer_mode_prompt_and_end_tool_overridable():
    """Both the prompt and the end tool stay overridable in answer mode (no hardcoding)."""
    cfg = _make_pipeline(agent_mode="answer", system_prompt="99_custom.j2", end_tool="submit")._agent_config
    assert cfg.system_prompt == "99_custom.j2"
    assert cfg.end_tool == "submit"


def test_user_msg_type_default_and_override():
    """user_msg_type defaults to the legacy 'with_results' and is overridable to 'simple'."""
    assert _make_pipeline()._agent_config.user_msg_type == "with_results"
    assert _make_pipeline(agent_mode="answer")._agent_config.user_msg_type == "with_results"
    assert _make_pipeline(agent_mode="answer", user_msg_type="simple")._agent_config.user_msg_type == "simple"


def test_end_tool_with_msg_passes_through():
    assert _make_pipeline()._agent_config.end_tool_with_msg is True
    assert _make_pipeline(end_tool_with_msg=False)._agent_config.end_tool_with_msg is False


def test_unknown_agent_mode_raises():
    with pytest.raises(ValueError, match="Unknown agent_mode"):
        _make_pipeline(agent_mode="bogus")


@pytest.mark.parametrize("mode", ["global_query", "both"])
def test_retriever_context_mode_rejects_reranker_only_modes(mode):
    with pytest.raises(ValueError, match="Unsupported retriever context mode"):
        _make_pipeline(retriever_context_mode=mode)


def test_retriever_context_body_template_rejects_global_query_placeholder():
    with pytest.raises(ValueError, match="Unsupported retriever context placeholder"):
        _make_pipeline(
            retriever_context_mode="reasoning",
            retriever_context_body_template="Original: {global_query}\n\nQuery: {query}",
        )


def test_reranker_context_mode_keeps_global_and_both_modes(monkeypatch):
    monkeypatch.setattr(agentic_mod.torch.cuda, "is_available", lambda: True)
    pipe = _make_pipeline(reranker_backend="qwen3-reranker-4b", reranker_context_mode="both")

    assert pipe._reranker_context_config is not None
    assert pipe._reranker_context_config.mode is RerankerContextMode.BOTH


@pytest.mark.parametrize(
    "context_kwargs",
    [
        {"reranker_context_mode": "reasoning"},
        {"reranker_context_instruction": "custom instruction"},
        {"reranker_context_body_template": "just {query}"},
        {"reranker_empty_reasoning_policy": "skip"},
        {"reranker_empty_reasoning_placeholder": "N/A"},
        {"reranker_empty_global_query_placeholder": "N/A"},
    ],
)
@pytest.mark.parametrize("reranker_backend", [None, "llama-nemotron-rerank-1b-v2"])
def test_reranker_context_requires_qwen_backend(reranker_backend, context_kwargs):
    with pytest.raises(ValueError, match="qwen3-reranker"):
        _make_pipeline(reranker_backend=reranker_backend, **context_kwargs)


def test_reranker_context_body_template_rejects_placeholders_outside_mode():
    with pytest.raises(ValueError, match="Unsupported reranker context placeholder"):
        _make_pipeline(
            reranker_backend="qwen3-reranker-4b",
            reranker_context_mode="none",
            reranker_context_body_template="#Reasoning: {reasoning}\n#Query: {query}",
        )


def test_end_tools_drop_message_when_include_msg_false():
    """include_msg=False removes the required `message` arg from both end tools."""
    with_msg = LogAnswer()
    without_msg = LogAnswer(include_msg=False)
    assert "message" in with_msg.spec["function"]["parameters"]["required"]
    assert "message" not in without_msg.spec["function"]["parameters"]["required"]
    assert "message" not in without_msg.spec["function"]["parameters"]["properties"]

    fr_without_msg = FinalResults(include_msg=False)
    assert "message" not in fr_without_msg.spec["function"]["parameters"]["required"]
    assert "message" not in fr_without_msg.spec["function"]["parameters"]["properties"]

    # A message-less call succeeds only when include_msg=False.
    assert without_msg._call(answer="a") == without_msg.correct_call_return_value
    with pytest.raises(TypeError, match="`message` argument is required"):
        with_msg._call(answer="a")


def test_extract_answer_pulls_from_end_tool_call():
    """AnswerAgent.extract_answer reads the final answer from the end tool's args."""
    history = [
        {"role": "system", "content": [{"type": "text", "text": "sys"}]},
        {"role": "user", "content": [{"type": "text", "text": "q"}]},
        {
            "role": "assistant",
            "content": [],
            "tool_calls": [
                {
                    "id": "c1",
                    "function": {"name": "log_answer", "arguments": '{"answer": "the answer", "message": "ctx"}'},
                }
            ],
        },
    ]
    assert AnswerAgent.extract_answer(history, end_tool="log_answer") == {"answer": "the answer", "message": "ctx"}


def test_extract_answer_returns_last_call_and_handles_missing():
    """Picks the most recent end-tool call; returns None when there is none/empty."""
    # No end-tool call at all.
    no_call = [{"role": "assistant", "content": [{"type": "text", "text": "hi"}]}]
    assert AnswerAgent.extract_answer(no_call, end_tool="log_answer") is None

    # Two calls -> the most recent (reverse-scan) wins.
    def _call(ans):
        return {
            "role": "assistant",
            "content": [],
            "tool_calls": [{"id": "x", "function": {"name": "log_answer", "arguments": f'{{"answer": "{ans}"}}'}}],
        }

    two = [_call("first"), {"role": "tool", "content": "ok"}, _call("second")]
    assert AnswerAgent.extract_answer(two, end_tool="log_answer") == {"answer": "second"}

    # Empty answer string is treated as absent.
    empty = [
        {
            "role": "assistant",
            "content": [],
            "tool_calls": [{"id": "x", "function": {"name": "log_answer", "arguments": '{"answer": "   "}'}}],
        }
    ]
    assert AnswerAgent.extract_answer(empty, end_tool="log_answer") is None


def test_extract_answer_ignores_non_string_message():
    """A non-string `message` argument must not crash extraction."""
    history = [
        {
            "role": "assistant",
            "content": [],
            "tool_calls": [
                {"id": "x", "function": {"name": "log_answer", "arguments": '{"answer": "a", "message": 7}'}}
            ],
        }
    ]
    assert AnswerAgent.extract_answer(history, end_tool="log_answer") == {"answer": "a"}
