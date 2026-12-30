# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Tests for reasoning capture + global-query binding in
:class:`retrieval_bench.nemo_agentic.agent.Agent`.

The Agent should:

1. Bind the per-query ``query`` argument into the ambient ``global_query``
   ContextVar for the entire duration of ``run_for_input`` (so the
   RetrieveTool wrapper can read it without any agent->tool wiring).
2. Publish the LLM's per-turn reasoning into the ambient ``reasoning``
   ContextVar at the end of every ``next_step`` call -- including writing
   ``None`` when no reasoning is exposed, so stale reasoning from a prior
   turn never leaks into the next retrieve.
"""

from __future__ import annotations

import asyncio
import types
from typing import Any, Dict, List, Optional, Tuple

from retrieval_bench.nemo_agentic import agent as agent_mod
from retrieval_bench.nemo_agentic.context import (
    get_current_global_query,
    get_current_reasoning,
)

# ---------------------------------------------------------------------------
# Reasoning publication via next_step
# ---------------------------------------------------------------------------


def _build_response(content: str, reasoning_content: Optional[str] = None) -> Any:
    """Build a minimal LiteLLM-shaped response with a single ``stop`` choice."""

    msg = types.SimpleNamespace(
        content=content,
        reasoning_content=reasoning_content,
        thinking_blocks=None,
    )
    choice = types.SimpleNamespace(message=msg, finish_reason="stop")
    return types.SimpleNamespace(choices=[choice])


class _StubLLM:
    """Capture-and-replay LLM stub for next_step exercise."""

    def __init__(self, response: Any) -> None:
        self.response = response

    async def acompletion(self, **kwargs: Any) -> Dict[str, Any]:
        return {
            "response": self.response,
            "metadata_kv": {},
            "io_log_kwargs": {"input_json": {}, "output_json": {}},
        }


def _build_agent_for_next_step(response: Any) -> agent_mod.Agent:
    """Construct an Agent via ``__new__`` so we can exercise ``next_step`` only."""

    a = agent_mod.Agent.__new__(agent_mod.Agent)
    a.message_history = []
    a.llm = _StubLLM(response)
    a.tool_map = {}
    a.steps = 0
    a.api_response_extras = []
    a.verbose_progress_logs = False
    a.session_id = "test"
    a._curr_time = __import__("datetime").datetime.now()
    a._uuid = "deadbeefcafebabe"
    a.log_run_name = None
    a.log_dataset_dir = None
    a.dataset_tag = None
    a.last_reasoning = None
    # Disabled pacer (target_s=0) is a no-op; ``step()`` reads it.
    a._main_agent_pacer = agent_mod.PropagationPacer(target_s=0.0)
    return a


def test_next_step_publishes_reasoning_when_exposed():
    # ``ContextVar`` values are scoped per asyncio task (this is why concurrent
    # agent runs don't bleed reasoning into each other), so we must observe the
    # value from inside the same task that called ``step``.
    a = _build_agent_for_next_step(_build_response("answer", reasoning_content="why"))

    async def run() -> Optional[str]:
        await a.step()
        return get_current_reasoning()

    observed = asyncio.run(run())

    assert a.last_reasoning == "why"
    assert observed == "why"
    # ``__reasoning__`` should also be tagged on the assistant turn so trace
    # consumers can see what was captured for that step.
    assert a.message_history[-1].get("__reasoning__") == "why"


def test_next_step_publishes_none_when_no_reasoning_exposed():
    # Pre-seed an ambient value inside the asyncio task and verify next_step
    # CLEARS it. Without this, stale reasoning from a prior turn could leak
    # into the next retrieve -- exactly the bug we want the agent to be immune
    # to. (We can't pre-seed before ``asyncio.run`` because ContextVars are
    # per-task; the pre-seed must happen inside the task whose step we're
    # about to drive.)
    a = _build_agent_for_next_step(_build_response("answer", reasoning_content=None))

    from retrieval_bench.nemo_agentic.context import set_current_reasoning

    async def run() -> Optional[str]:
        set_current_reasoning("stale from a prior turn")
        await a.step()
        return get_current_reasoning()

    observed = asyncio.run(run())

    assert a.last_reasoning is None
    assert observed is None
    assert "__reasoning__" not in a.message_history[-1]


# ---------------------------------------------------------------------------
# Global query binding via run_for_input
# ---------------------------------------------------------------------------


class _MinimalAgent:
    """Adapter that lets us call run_for_input without the full Agent init."""

    def __init__(self, captured: List[Tuple[Optional[str], Optional[str]]]) -> None:
        self._captured = captured

    async def _run_for_input_impl(
        self,
        query: str,
        task_instruction: Optional[str] = None,
        task_info: Optional[Any] = None,
        exclude_docids: Optional[Any] = None,
    ) -> Dict[str, Any]:
        # Snapshot what the ambient ContextVars look like INSIDE the run.
        self._captured.append((get_current_global_query(), get_current_reasoning()))
        return {}


def test_run_for_input_binds_global_query_for_the_run_duration():
    # We can't easily construct a full Agent without its config plumbing, so
    # we delegate to the inner ``_run_for_input_impl`` via a stand-in that
    # uses the same bind_global_query context manager.
    captured: List[Tuple[Optional[str], Optional[str]]] = []
    stub = _MinimalAgent(captured=captured)

    # Manually reproduce what ``run_for_input`` does -- bind the global
    # query and delegate.
    from retrieval_bench.nemo_agentic.context import bind_global_query

    async def run() -> None:
        with bind_global_query("the original question"):
            await stub._run_for_input_impl(query="the original question")

    asyncio.run(run())

    assert captured == [("the original question", None)]
    # Outer scope must be unaffected after the run completes.
    assert get_current_global_query() is None


def test_real_agent_run_for_input_wraps_impl_with_bind_global_query():
    """Smoke check on the real ``Agent.run_for_input`` body.

    We monkeypatch ``_run_for_input_impl`` to a probe so we don't have to
    stand up the full agent state machine. We only care that the wrapper
    method binds the global query for the duration of the inner call.
    """

    a = agent_mod.Agent.__new__(agent_mod.Agent)

    captured: List[Optional[str]] = []

    async def probe(*args: Any, **kwargs: Any) -> Dict[str, Any]:
        captured.append(get_current_global_query())
        return {"agent_trajectories": []}

    a._run_for_input_impl = probe  # type: ignore[method-assign]

    asyncio.run(a.run_for_input(query="What is X?"))

    assert captured == ["What is X?"]
    assert get_current_global_query() is None
