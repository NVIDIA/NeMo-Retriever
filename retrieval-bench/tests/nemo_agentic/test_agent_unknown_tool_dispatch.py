# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Tests for defensive tool dispatch in
:class:`retrieval_bench.nemo_agentic.agent.Agent`.

When the LLM emits a tool call whose ``function.name`` is not registered in
``Agent.tool_map`` (e.g. gpt-oss-120b abbreviating ``keyword_search`` to
``search``), the agent must NOT crash with ``KeyError``. Instead it must:

1. Return a tool-message ``content`` describing the error and listing the
   available tool names, so the LLM can see its mistake and self-correct on
   the next turn.
2. Record the event in ``Agent.extra_data["unknown_tool_calls"]`` so the
   pipeline trace can count occurrences per query.

This file pins both invariants. The corresponding production behavior lives
in ``Agent.call_one_tool`` (the single chokepoint for tool dispatch) and is
surfaced into the pipeline trace by
``AgenticRetrievalPipeline._a_run_for_query`` as
``trace_entry["unknown_tool_calls"]``.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any, Dict, List

from retrieval_bench.nemo_agentic import agent as agent_mod


def _build_agent_with_tool_map(tool_map: Dict[str, Any]) -> agent_mod.Agent:
    """Construct a bare Agent via ``__new__`` and seed only what the
    unknown-tool path of ``call_one_tool`` / ``process_tool_calls`` reads.

    We deliberately avoid the real ``__init__`` because it requires a full
    LLM, prompt, and config stack. The unknown-tool path only touches
    ``self.tool_map`` and ``self.extra_data``, so seeding those is enough.
    """

    a = agent_mod.Agent.__new__(agent_mod.Agent)
    a.tool_map = tool_map
    a.extra_data = {}
    # ``process_tool_calls`` reads ``self.message_history[-1]["tool_calls"]``;
    # we'll set the seed message per-test.
    a.message_history = []
    return a


def test_call_one_tool_returns_error_message_for_unknown_tool_name():
    a = _build_agent_with_tool_map({"retrieve": object(), "keyword_search": object()})

    content = asyncio.run(
        a.call_one_tool(
            fn_name="search",
            fn_kwargs={"query": "foo"},
            store_state=False,
            include_in_retrieval_logs=False,
        )
    )

    # Shape matches the non-retrieve branch of ``call_one_tool`` (a list of
    # typed parts), so ``process_tool_calls`` can stick it straight into a
    # tool message without special-casing.
    assert isinstance(content, list)
    assert len(content) == 1
    part = content[0]
    assert part["type"] == "text"
    text = part["text"]
    # The message must surface BOTH the offending name and the list of
    # valid alternatives so the LLM has enough info to self-correct.
    assert "search" in text
    assert "retrieve" in text
    assert "keyword_search" in text


def test_call_one_tool_records_unknown_tool_calls_in_extra_data():
    a = _build_agent_with_tool_map({"retrieve": object()})

    asyncio.run(
        a.call_one_tool(
            fn_name="search",
            fn_kwargs={"query": "foo"},
            store_state=False,
            include_in_retrieval_logs=False,
        )
    )
    asyncio.run(
        a.call_one_tool(
            fn_name="finish",
            fn_kwargs={},
            store_state=False,
            include_in_retrieval_logs=False,
        )
    )

    unknown = a.extra_data.get("unknown_tool_calls")
    assert isinstance(unknown, list)
    assert len(unknown) == 2
    assert unknown[0]["requested"] == "search"
    assert unknown[0]["available"] == ["retrieve"]
    assert unknown[1]["requested"] == "finish"


def test_call_one_tool_does_not_raise_when_tool_map_is_none():
    """Robustness: the guard should also handle ``tool_map is None``.

    ``_run_for_input_impl`` raises before reaching ``call_one_tool`` in this
    case, but we don't want a subclass or test fixture to discover that the
    guard is only half-implemented when it skips that check.
    """

    a = agent_mod.Agent.__new__(agent_mod.Agent)
    a.tool_map = None  # type: ignore[assignment]
    a.extra_data = {}
    a.message_history = []

    content = asyncio.run(
        a.call_one_tool(
            fn_name="search",
            fn_kwargs={},
            store_state=False,
            include_in_retrieval_logs=False,
        )
    )
    assert isinstance(content, list)
    assert content[0]["type"] == "text"
    assert "search" in content[0]["text"]
    # ``available`` is the empty list when tool_map is None, but the bug
    # report still gets recorded so callers see *something* went wrong.
    assert a.extra_data["unknown_tool_calls"] == [{"requested": "search", "available": []}]


def test_process_tool_calls_recovers_from_hallucinated_tool_name():
    """End-to-end check: an LLM-style ``tool_calls`` payload with a bogus
    function name must produce a sensible tool message instead of raising.

    This is the exact failure mode we observed in the BRIGHT rerank+kw+ctx
    smoke runs (KeyError: 'search' on the kw_on arms).
    """

    a = _build_agent_with_tool_map({"retrieve": object(), "keyword_search": object(), "finish": object()})
    # Seed the last assistant message with one good and one hallucinated
    # tool call so we also verify that the good call is still attempted
    # (here it'll crash through a different path because we stubbed
    # objects rather than real RetrieveToolBase instances, so we narrow
    # the test to a single bad call).
    a.message_history = [
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": "call_0",
                    "function": {
                        "name": "search",
                        "arguments": json.dumps({"query": "foo"}),
                    },
                }
            ],
        }
    ]

    tool_messages: List[Dict[str, Any]] = asyncio.run(a.process_tool_calls())

    assert len(tool_messages) == 1
    msg = tool_messages[0]
    assert msg["role"] == "tool"
    assert msg["tool_call_id"] == "call_0"
    assert msg["name"] == "search"
    content = msg["content"]
    assert isinstance(content, list)
    assert content[0]["type"] == "text"
    text = content[0]["text"]
    assert "search" in text
    assert "Available tools" in text
    # Both tool-map keys must appear so the LLM gets the full menu.
    assert "retrieve" in text
    assert "keyword_search" in text
    assert "finish" in text

    # Bookkeeping invariant: the event was recorded once.
    assert len(a.extra_data["unknown_tool_calls"]) == 1


def test_process_tool_calls_handles_bad_json_arguments_independently():
    """Sanity check that the existing JSON-parse-error branch is unaffected
    by the new unknown-tool guard. The two errors should be reported
    separately even when they hit the same tool call.

    Specifically: ``process_tool_calls`` catches the JSON parse error
    BEFORE calling ``call_one_tool``, so a malformed-args call with an
    UNKNOWN tool name should report the parse error (not the unknown
    name).
    """

    a = _build_agent_with_tool_map({"retrieve": object()})
    a.message_history = [
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": "call_0",
                    "function": {
                        "name": "search",  # unknown tool
                        "arguments": "{not valid json",  # also bad args
                    },
                }
            ],
        }
    ]

    tool_messages = asyncio.run(a.process_tool_calls())

    assert len(tool_messages) == 1
    # The parse-error branch wins (it runs first) and returns a plain
    # string. That's the existing contract; we don't want the new guard
    # to mask malformed JSON.
    assert isinstance(tool_messages[0]["content"], str)
    assert "Error parsing tool arguments" in tool_messages[0]["content"]
    # And because we never reached the dict lookup, no unknown-tool event
    # was recorded.
    assert "unknown_tool_calls" not in a.extra_data
