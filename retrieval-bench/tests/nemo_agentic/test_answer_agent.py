# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
End-to-end tests of the AnswerAgent loop with a scripted mock LLM.

These exercise the runtime chain of answer mode: the agent researches with
``retrieve``, ends the loop by calling ``log_answer``, and its artifacts feed
the pipeline's ``generated_answer`` capture and rrf-based doc-id extraction.
"""

import asyncio
import json
from types import SimpleNamespace
from typing import Optional

from retrieval_bench.nemo_agentic import tool_helpers
from retrieval_bench.nemo_agentic.agent import AnswerAgent
from retrieval_bench.nemo_agentic.configs import AgentConfig
from retrieval_bench.pipelines.agentic import extract_final_doc_ids


class _ToolCall:
    def __init__(self, call_id: str, name: str, arguments: str):
        self.id = call_id
        self.function = SimpleNamespace(name=name, arguments=arguments)

    def model_dump(self):
        return {
            "id": self.id,
            "type": "function",
            "function": {"name": self.function.name, "arguments": self.function.arguments},
        }


def _resp(tool_calls=None, content: Optional[str] = None):
    message = SimpleNamespace(tool_calls=tool_calls, content=content)
    choice = SimpleNamespace(finish_reason="tool_calls" if tool_calls else "stop", message=message)
    return SimpleNamespace(choices=[choice])


class _MockLLM:
    """Replays a scripted list of responses through the agent's acompletion contract."""

    def __init__(self, scripted):
        self.scripted = list(scripted)
        self.config = SimpleNamespace(instant_log=True)

    async def acompletion(self, **kwargs):
        response = self.scripted.pop(0)
        return {
            "response": response,
            "metadata_kv": {"mock": "1"},
            "io_log_kwargs": {"input_json": {}, "output_json": {}},
        }

    async def log_extra_data_log_dir(self, **kwargs):
        return None


class _MockRetrieveTool(tool_helpers.RetrieveToolBase):
    _default_top_k = 3

    def _spec(self):
        return {
            "type": "function",
            "function": {
                "name": "retrieve",
                "description": "mock",
                "parameters": {
                    "type": "object",
                    "properties": {"query": {"type": "string"}, "top_k": {"type": "integer"}},
                    "required": ["query"],
                },
            },
        }

    async def _acall(self, query, top_k=None, **kwargs):
        return [
            {"id": "doc_a", "score": 0.9, "text": "alpha content"},
            {"id": "doc_b", "score": 0.8, "text": "beta content"},
        ]


def _make_answer_agent(scripted, **config_kw):
    config_kw.setdefault("max_steps", 5)
    config = AgentConfig(
        agent_mode="answer",
        system_prompt="04_answer_v1.j2",
        end_tool="log_answer",
        user_msg_type="simple",
        **config_kw,
    )
    log_answer = tool_helpers.LogAnswer()
    tool_map = {"retrieve": _MockRetrieveTool(), log_answer.name: log_answer}
    llm = _MockLLM(scripted)
    return AnswerAgent(config=config, llm=llm, tool_map=tool_map, session_id="test"), llm


def test_answer_agent_ends_loop_via_log_answer_and_emits_answer_artifacts():
    scripted = [
        _resp(tool_calls=[_ToolCall("c1", "retrieve", json.dumps({"query": "sub question"}))]),
        _resp(
            tool_calls=[
                _ToolCall(
                    "c2",
                    "log_answer",
                    json.dumps({"answer": "The answer is alpha [doc_a].", "message": "grounded in doc_a"}),
                )
            ]
        ),
    ]
    agent, llm = _make_answer_agent(scripted)

    out = asyncio.run(agent.run_for_input(query="What is alpha?"))

    # The loop must have ended exactly after the successful log_answer call.
    assert not llm.scripted

    assert out["generation_agent_result"] == {
        "answer": "The answer is alpha [doc_a].",
        "message": "grounded in doc_a",
    }
    assert set(out["rrf_scores"].keys()) == {"doc_a", "doc_b"}
    assert len(out["retrieval_log"]) == 1
    # No selection sub-agent artifacts in answer mode.
    assert not any(k.endswith("_selection_result") for k in out)

    # The pipeline's doc-id extraction falls back to rrf in answer mode.
    doc_ids, source = extract_final_doc_ids(out, final_top_k=10)
    assert source == "rrf"
    assert doc_ids[0] == "doc_a"


def test_answer_agent_auto_user_msg_references_end_tool():
    agent, _ = _make_answer_agent([])
    assert "log_answer" in agent.auto_user_msg
    assert "final_results" not in agent.auto_user_msg


def test_answer_agent_without_log_answer_call_yields_no_answer_artifact():
    # Agent hits max_steps without ever calling log_answer: no
    # generation_agent_result, but rrf_scores still emit for retrieval metrics.
    scripted = [
        _resp(tool_calls=[_ToolCall("c1", "retrieve", json.dumps({"query": "sub question"}))]),
        _resp(content="I could not find the answer."),  # finish_reason=stop -> auto user msg
        _resp(tool_calls=[_ToolCall("c2", "retrieve", json.dumps({"query": "another angle"}))]),
    ]
    agent, _ = _make_answer_agent(scripted, max_steps=3, only_warn_on_error=True)

    out = asyncio.run(agent.run_for_input(query="What is alpha?"))

    assert "generation_agent_result" not in out
    assert set(out["rrf_scores"].keys()) == {"doc_a", "doc_b"}


def test_answer_lean_prompt_uses_registered_primary_retrieval_tool():
    from retrieval_bench.nemo_agentic.agent import Agent

    log_answer = tool_helpers.LogAnswer()
    bm25_agent = Agent(
        config=AgentConfig(agent_mode="answer", system_prompt="05_answer_lean_v1.j2", end_tool="log_answer"),
        llm=_MockLLM([]),
        tool_map={"keyword_search": _MockRetrieveTool(), log_answer.name: log_answer},
        session_id="test",
    )
    bm25_prompt = bm25_agent._system_msg["content"][0]["text"]
    assert "`keyword_search`" in bm25_prompt
    assert "`retrieve`" not in bm25_prompt

    dense_agent = Agent(
        config=AgentConfig(agent_mode="answer", system_prompt="05_answer_lean_v1.j2", end_tool="log_answer"),
        llm=_MockLLM([]),
        tool_map={"retrieve": _MockRetrieveTool(), log_answer.name: log_answer},
        session_id="test",
    )
    dense_prompt = dense_agent._system_msg["content"][0]["text"]
    assert "`retrieve`" in dense_prompt
    assert "`keyword_search`" not in dense_prompt
