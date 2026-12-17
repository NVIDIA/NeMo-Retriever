# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Tests for the LLM-facing ``RetrieveTool`` wrapper in
:mod:`retrieval_bench.pipelines.agentic`.

The tool MUST NOT change its signature: its LLM-visible ``_spec`` advertises
only ``query`` and ``top_k``. The reasoning / global-query context flows
ambiently through ContextVars set by the agent loop, and the wrapper reads
them via the helper accessors and forwards them as ``**kwargs`` to the
retriever's ``retrieve`` method. Backends that don't accept those kwargs
must still work via a ``TypeError`` fallback.
"""

from __future__ import annotations

import asyncio
from typing import Any, Dict, List, Optional, Tuple

import pytest

from retrieval_bench.nemo_agentic.context import (
    bind_global_query,
    bind_reasoning,
)
from retrieval_bench.pipelines import agentic as agentic_mod
from retrieval_bench.pipelines.agentic import AgenticRetrievalPipeline, RetrieveTool, _truncate_passage_text

# ---------------------------------------------------------------------------
# Fake retrievers
# ---------------------------------------------------------------------------


class _ContextAwareRetriever:
    """Accepts both legacy and context kwargs; records every call."""

    def __init__(self) -> None:
        self.calls: List[Dict[str, Any]] = []

    def retrieve(
        self,
        query: str,
        *,
        return_markdown: bool = False,
        excluded_ids: Optional[List[str]] = None,
        **context_kwargs: Any,
    ) -> Tuple[Dict[str, float], Dict[str, str]]:
        self.calls.append(
            {
                "query": query,
                "return_markdown": return_markdown,
                "excluded_ids": list(excluded_ids or []),
                **context_kwargs,
            }
        )
        return {"doc-1": 1.0, "doc-2": 0.5}, {"doc-1": "m1", "doc-2": "m2"}


class _LegacyRetrieverWithExcluded:
    """Legacy contract: accepts ``excluded_ids`` but no context kwargs."""

    def __init__(self) -> None:
        self.calls: List[Dict[str, Any]] = []

    def retrieve(
        self,
        query: str,
        *,
        return_markdown: bool = False,
        excluded_ids: Optional[List[str]] = None,
    ) -> Tuple[Dict[str, float], Dict[str, str]]:
        self.calls.append(
            {
                "query": query,
                "return_markdown": return_markdown,
                "excluded_ids": list(excluded_ids or []),
            }
        )
        return {"doc-1": 1.0}, {"doc-1": "m1"}


class _OldestRetriever:
    """Even older contract: ``retrieve(query, return_markdown=...)`` only."""

    def __init__(self) -> None:
        self.calls: List[Dict[str, Any]] = []

    def retrieve(
        self,
        query: str,
        *,
        return_markdown: bool = False,
    ) -> Tuple[Dict[str, float], Dict[str, str]]:
        self.calls.append({"query": query, "return_markdown": return_markdown})
        return {"doc-1": 1.0}, {"doc-1": "m1"}


class _LongTextRetriever:
    """Retriever returning long markdown payloads for passage truncation tests."""

    def retrieve(
        self,
        query: str,
        *,
        return_markdown: bool = False,
        excluded_ids: Optional[List[str]] = None,
        **context_kwargs: Any,
    ) -> Tuple[Dict[str, float], Dict[str, str]]:
        return {
            "doc-1": 2.0,
            "doc-2": 1.0,
        }, {
            "doc-1": "one two three four five",
            "doc-2": "short text",
        }


class _RecordingReranker:
    def __init__(self) -> None:
        self.calls: List[Dict[str, Any]] = []

    async def arerank(
        self,
        query: str,
        candidates: List[Dict[str, Any]],
        *,
        depth: int,
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        self.calls.append(
            {
                "query": query,
                "candidate_ids": [c["id"] for c in candidates],
                "candidate_texts": [c["text"] for c in candidates],
                "depth": depth,
            }
        )
        return candidates, {"pairs_scored": len(candidates), "token_usage": None}


def _patch_whitespace_tokenizer(monkeypatch) -> None:
    monkeypatch.setattr(agentic_mod, "_encode_passage_tokens", lambda model, text: str(text).split())
    monkeypatch.setattr(agentic_mod, "_decode_passage_tokens", lambda model, tokens: " ".join(tokens))


# ---------------------------------------------------------------------------
# Spec: LLM-facing signature is unchanged
# ---------------------------------------------------------------------------


def test_spec_advertises_only_query_and_top_k():
    tool = RetrieveTool(retriever=_ContextAwareRetriever(), top_k=3)
    spec = tool.spec  # ``BaseTool`` exposes ``spec`` via a property
    fn = spec["function"]
    props = fn["parameters"]["properties"]
    assert set(props.keys()) == {"query", "top_k"}
    # ``reasoning`` / ``global_query`` must NEVER appear in the tool schema;
    # they are ambient context, not LLM-controllable arguments.
    assert "reasoning" not in props
    assert "global_query" not in props


def test_removed_direct_openai_sdk_flag_is_rejected():
    with pytest.raises(ValueError, match="use_direct_openai_sdk"):
        AgenticRetrievalPipeline(
            backend="bm25",
            llm_model="test-llm",
            use_direct_openai_sdk=True,
        )


# ---------------------------------------------------------------------------
# Context-aware retriever: receives ambient kwargs
# ---------------------------------------------------------------------------


def test_acall_forwards_ambient_reasoning_and_global_query():
    fake = _ContextAwareRetriever()
    tool = RetrieveTool(retriever=fake, top_k=2)

    async def run() -> None:
        with bind_global_query("the original question"):
            with bind_reasoning("the per-turn trace"):
                await tool._acall(query="sub-q")

    asyncio.run(run())

    assert len(fake.calls) == 1
    call = fake.calls[0]
    assert call["query"] == "sub-q"
    assert call["reasoning"] == "the per-turn trace"
    assert call["global_query"] == "the original question"


def test_acall_forwards_none_when_no_ambient_context_set():
    fake = _ContextAwareRetriever()
    tool = RetrieveTool(retriever=fake, top_k=2)

    asyncio.run(tool._acall(query="q"))

    call = fake.calls[0]
    # The wrapper always forwards both kwargs (as ``None`` when unset) so the
    # retriever singleton's formatter can apply its empty-reasoning policy.
    assert call["reasoning"] is None
    assert call["global_query"] is None


# ---------------------------------------------------------------------------
# Legacy retrievers: TypeError fallback
# ---------------------------------------------------------------------------


def test_acall_falls_back_to_legacy_signature_without_context_kwargs():
    fake = _LegacyRetrieverWithExcluded()
    tool = RetrieveTool(retriever=fake, top_k=1, excluded_ids=["x"])

    async def run() -> None:
        with bind_reasoning("ignored"):
            await tool._acall(query="q")

    asyncio.run(run())

    assert len(fake.calls) == 1
    # Legacy backend still got the query and excluded_ids; context kwargs
    # were silently dropped via the TypeError branch.
    assert fake.calls[0]["query"] == "q"
    assert fake.calls[0]["excluded_ids"] == ["x"]


def test_acall_falls_back_to_oldest_signature_when_no_effective_exclusions():
    fake = _OldestRetriever()
    tool = RetrieveTool(retriever=fake, top_k=1, excluded_ids=["N/A"])

    asyncio.run(tool._acall(query="q"))

    assert len(fake.calls) == 1
    assert fake.calls[0] == {"query": "q", "return_markdown": True}


def test_acall_errors_when_exclusions_would_be_ignored():
    fake = _OldestRetriever()
    tool = RetrieveTool(retriever=fake, top_k=1, excluded_ids=["x"])

    with pytest.raises(RuntimeError, match="excluded_ids"):
        asyncio.run(tool._acall(query="q"))

    assert fake.calls == []


# ---------------------------------------------------------------------------
# Result shaping unchanged
# ---------------------------------------------------------------------------


def test_acall_returns_sorted_results_with_id_score_text_keys():
    fake = _ContextAwareRetriever()
    tool = RetrieveTool(retriever=fake, top_k=5)

    out = asyncio.run(tool._acall(query="q"))

    assert isinstance(out, list)
    assert len(out) == 2
    assert {entry["id"] for entry in out} == {"doc-1", "doc-2"}
    # Sorted by score descending.
    assert [entry["id"] for entry in out] == ["doc-1", "doc-2"]
    for entry in out:
        assert set(entry.keys()) == {"id", "score", "text"}


def test_acall_truncates_to_effective_top_k():
    fake = _ContextAwareRetriever()
    tool = RetrieveTool(retriever=fake, top_k=1)

    out = asyncio.run(tool._acall(query="q"))

    assert len(out) == 1
    assert out[0]["id"] == "doc-1"


def test_truncate_passage_text_token_caps_and_marks_clipped_content(monkeypatch):
    monkeypatch.setattr(agentic_mod, "_encode_passage_tokens", lambda model, text: list(str(text)))
    monkeypatch.setattr(agentic_mod, "_decode_passage_tokens", lambda model, tokens: "".join(tokens))

    assert _truncate_passage_text("abcd", 4, "fake-llm") == "abcd"
    assert _truncate_passage_text("abcd", 3, "fake-llm") == "abc …[truncated]"
    assert _truncate_passage_text("abcd", 0, "fake-llm") == "abcd"


def test_acall_truncates_returned_text_without_reranker(monkeypatch):
    _patch_whitespace_tokenizer(monkeypatch)
    tool = RetrieveTool(
        retriever=_LongTextRetriever(),
        top_k=2,
        max_passage_tokens=3,
        passage_tokenizer_model="fake-llm",
    )

    out = asyncio.run(tool._acall(query="q"))

    assert out[0]["text"] == "one two three …[truncated]"
    assert out[1]["text"] == "short text"


def test_acall_truncates_candidates_before_reranker(monkeypatch):
    _patch_whitespace_tokenizer(monkeypatch)
    reranker = _RecordingReranker()
    tool = RetrieveTool(
        retriever=_LongTextRetriever(),
        top_k=2,
        reranker=reranker,
        rerank_depth=2,
        max_passage_tokens=3,
        passage_tokenizer_model="fake-llm",
    )

    out = asyncio.run(tool._acall(query="q"))

    assert reranker.calls[0]["candidate_texts"] == ["one two three …[truncated]", "short text"]
    assert out[0]["text"] == "one two three …[truncated]"
