# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Regression tests for ``_with_last_message_cache_control_marker`` dedup.

When a caller pre-places a ``cache_control`` marker on a content block,
``pre_completion`` must not overlay an additional marker on the same message's
trailing block. The explicit marker represents caller intent and adding a
second breakpoint to the same message can change which prefix the provider
caches.
"""

from __future__ import annotations

from retrieval_bench.nemo_agentic.llm_handler import LLM


def _msg(role: str, blocks: list[dict]) -> dict:
    return {"role": role, "content": blocks}


def test_marker_added_when_no_preexisting_markers() -> None:
    msgs = [
        _msg("system", [{"type": "text", "text": "sys"}]),
        _msg("user", [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]),
    ]
    cc = {"type": "ephemeral"}
    out = LLM._with_last_message_cache_control_marker(messages=msgs, cache_control=cc)
    # last block of last message gets the marker
    assert out[-1]["content"][-1].get("cache_control") == cc
    # other blocks untouched
    assert "cache_control" not in out[-1]["content"][0]


def test_marker_skipped_when_existing_marker_in_last_message() -> None:
    """If the caller already placed a marker, leave the message alone."""
    msgs = [
        _msg("system", [{"type": "text", "text": "sys"}]),
        _msg(
            "user",
            [
                {"type": "text", "text": "candidate1"},
                {"type": "text", "text": "candidate2", "cache_control": {"type": "ephemeral"}},
                {"type": "text", "text": "tail"},
            ],
        ),
    ]
    cc = {"type": "ephemeral"}
    out = LLM._with_last_message_cache_control_marker(messages=msgs, cache_control=cc)
    user_blocks = out[-1]["content"]
    # Pre-existing marker stays exactly where it was placed.
    assert user_blocks[0].get("cache_control") is None
    assert user_blocks[1].get("cache_control") == {"type": "ephemeral"}
    # Trailing block is NOT given a marker (the dedup).
    assert user_blocks[2].get("cache_control") is None


def test_marker_falls_back_to_earlier_message_when_last_message_is_empty() -> None:
    """The existing fallback behaviour must still work for empty
    assistant-tool-call turns; the dedup only triggers when the considered
    target message has an existing marker."""
    msgs = [
        _msg("system", [{"type": "text", "text": "sys"}]),
        _msg("user", [{"type": "text", "text": "hello"}, {"type": "text", "text": "world"}]),
        {"role": "assistant", "content": ""},  # empty assistant turn
    ]
    cc = {"type": "ephemeral"}
    out = LLM._with_last_message_cache_control_marker(messages=msgs, cache_control=cc)
    # Skipped empty assistant turn and marked the user message instead.
    assert out[1]["content"][-1].get("cache_control") == cc


def test_marker_skipped_when_existing_marker_anywhere_in_target_content() -> None:
    """Marker on the very first block of the target message also counts as
    pre-existing -- caller intent is honored regardless of position."""
    msgs = [
        _msg(
            "user",
            [
                {"type": "text", "text": "header", "cache_control": {"type": "ephemeral"}},
                {"type": "text", "text": "body"},
            ],
        )
    ]
    out = LLM._with_last_message_cache_control_marker(messages=msgs, cache_control={"type": "ephemeral"})
    # Only the original marker survives.
    assert sum(1 for b in out[0]["content"] if isinstance(b, dict) and b.get("cache_control")) == 1
    assert out[0]["content"][0].get("cache_control") == {"type": "ephemeral"}
    assert "cache_control" not in out[0]["content"][1]


def test_string_content_target_still_marked() -> None:
    """If content is a plain string (no blocks can carry markers), wrap it.
    No pre-existing marker is possible by definition, so always add."""
    msgs = [{"role": "user", "content": "just a string"}]
    out = LLM._with_last_message_cache_control_marker(messages=msgs, cache_control={"type": "ephemeral"})
    assert isinstance(out[0]["content"], list)
    assert out[0]["content"][0].get("cache_control") == {"type": "ephemeral"}


def test_main_agent_pattern_still_marks_last_message() -> None:
    """Multi-turn pattern (no pre-existing markers) is unaffected: the
    LAST taggable block of the LAST non-empty message gets the marker.
    """
    msgs = [
        _msg("system", [{"type": "text", "text": "sys"}]),
        _msg("user", [{"type": "text", "text": "q1"}]),
        {"role": "assistant", "content": "", "tool_calls": [{"id": "1"}]},  # empty
        {"role": "tool", "content": "result", "tool_call_id": "1"},
        _msg("user", [{"type": "text", "text": "follow up"}]),
    ]
    out = LLM._with_last_message_cache_control_marker(messages=msgs, cache_control={"type": "ephemeral"})
    # Last user message (follow up) gets the marker on its single block.
    assert out[-1]["content"][-1].get("cache_control") == {"type": "ephemeral"}
