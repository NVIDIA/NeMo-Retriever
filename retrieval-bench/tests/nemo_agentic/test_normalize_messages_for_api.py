# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for :func:`normalize_messages_for_api`."""

from __future__ import annotations

from retrieval_bench.nemo_agentic.llm_handler import normalize_messages_for_api


def test_all_text_list_is_joined_into_string() -> None:
    """Default behaviour: all-text list becomes a single string."""
    msgs = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "alpha"},
                {"type": "text", "text": "beta"},
                {"type": "text", "text": "gamma"},
            ],
        }
    ]
    out = normalize_messages_for_api(msgs)
    assert len(out) == 1
    assert out[0]["content"] == "alpha\nbeta\ngamma"


def test_single_text_block_is_unwrapped() -> None:
    msgs = [{"role": "user", "content": [{"type": "text", "text": "only"}]}]
    out = normalize_messages_for_api(msgs)
    assert out[0]["content"] == "only"


def test_empty_list_becomes_none() -> None:
    msgs = [{"role": "assistant", "content": []}]
    out = normalize_messages_for_api(msgs)
    assert out[0]["content"] is None


def test_non_text_block_preserves_list() -> None:
    msgs = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "describe"},
                {"type": "image_url", "image_url": {"url": "data:..."}},
            ],
        }
    ]
    out = normalize_messages_for_api(msgs)
    assert isinstance(out[0]["content"], list)
    assert len(out[0]["content"]) == 2


def test_cache_control_marker_on_text_block_is_not_special_cased() -> None:
    """Text-only block lists are normalized even if block metadata is present."""
    msgs = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "alpha"},
                {"type": "text", "text": "beta", "cache_control": {"type": "ephemeral"}},
                {"type": "text", "text": "gamma"},
            ],
        }
    ]
    out = normalize_messages_for_api(msgs)
    assert len(out) == 1
    assert out[0]["content"] == "alpha\nbeta\ngamma"


def test_cache_control_marker_anywhere_text_only_list_is_normalized() -> None:
    msgs = [
        {
            "role": "system",
            "content": [
                {"type": "text", "text": "rules ...", "cache_control": {"type": "ephemeral"}},
            ],
        },
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "alpha"},
                {"type": "text", "text": "beta"},
            ],
        },
    ]
    out = normalize_messages_for_api(msgs)
    assert out[0]["content"] == "rules ..."
    assert out[1]["content"] == "alpha\nbeta"


def test_string_content_unchanged() -> None:
    msgs = [{"role": "user", "content": "plain string"}]
    out = normalize_messages_for_api(msgs)
    assert out[0]["content"] == "plain string"


def test_all_messages_are_normalized_independently() -> None:
    msgs = [
        {
            "role": "system",
            "content": [{"type": "text", "text": "sys", "cache_control": {"type": "ephemeral"}}],
        },
        {"role": "user", "content": [{"type": "text", "text": "x"}, {"type": "text", "text": "y"}]},
        {"role": "assistant", "content": [{"type": "text", "text": "ack"}]},
    ]
    out = normalize_messages_for_api(msgs)
    assert out[0]["content"] == "sys"
    assert out[1]["content"] == "x\ny"
    assert out[2]["content"] == "ack"
