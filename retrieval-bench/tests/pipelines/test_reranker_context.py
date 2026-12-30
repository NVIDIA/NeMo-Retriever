# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Tests for the reranker-side AgentIR context plumbing in
:mod:`retrieval_bench.pipelines.agentic`.

The reranker reads two surfaces from a :class:`RerankerContextConfig`:

  1. Init-time: the ``<Instruct>:`` line of the prompt template (forwarded
     to the singleton via ``init_reranker(overrides={"instruction": ...})``).
     This is covered in :mod:`tests.rerankers.test_init_reranker_instruction`.

  2. Per-call: the ``<Query>:`` body of the prompt template, materialized
     by a :class:`RerankerContextFormatter` from the LLM-issued sub-query plus the
     ambient reasoning / global-query trace.

This file covers (2). It exercises ``RetrieveTool`` and ``KeywordSearchTool``
with a fake reranker that records exactly what ``arerank`` was called with,
asserting:

  - ``reranker_formatter=None`` (or default mode=NONE formatting) -> raw
    sub-query is forwarded with no per-field cap calls.
  - ``reranker_formatter`` with mode=REASONING/GLOBAL_QUERY/BOTH -> the
    formatted body is forwarded.
  - ``KeywordSearchTool``: BM25's own query stays RAW even when the
    reranker formatter is set (we never rewrite BM25 inputs); the reranker
    leg of the same call still sees the augmented body.
"""

from __future__ import annotations

import asyncio
from typing import Any, Dict, List, Optional, Tuple

from retrieval_bench.nemo_agentic.context import (
    RerankerContextConfig,
    RerankerContextFormatter,
    RerankerContextMode,
    bind_global_query,
    bind_reasoning,
    default_rerank_instruction,
)
from retrieval_bench.pipelines import agentic as agentic_mod
from retrieval_bench.pipelines.agentic import KeywordSearchTool, RetrieveTool

# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------


class _ContextAwareRetriever:
    """Retriever that accepts (and ignores) the AgentIR context kwargs."""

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
        return {"d1": 0.9, "d2": 0.5}, {"d1": "m1", "d2": "m2"}


class _Bm25LikeRetriever:
    """BM25-style retriever: no context kwargs."""

    def __init__(self) -> None:
        self.calls: List[Dict[str, Any]] = []

    def retrieve(
        self,
        query: str,
        *,
        return_markdown: bool = False,
        excluded_ids: Optional[List[str]] = None,
    ) -> Tuple[Dict[str, float], Dict[str, str]]:
        self.calls.append({"query": query, "excluded_ids": list(excluded_ids or [])})
        return {"d1": 5.0, "d2": 3.0}, {"d1": "m1", "d2": "m2"}


class _RecordingReranker:
    """Reranker stub: records every ``arerank`` invocation.

    Crucially, ``arerank`` here advertises only the canonical signature
    ``(query, candidates, *, depth)``. The pipeline must call it with
    exactly those args; any extra kwargs would TypeError and surface the
    regression.
    """

    def __init__(self) -> None:
        self.calls: List[Dict[str, Any]] = []
        self.field_calls: List[Tuple[str, str]] = []
        self.field_rewrites: Dict[str, str] = {}

    def truncate_query_field(self, field: str, text: str) -> str:
        self.field_calls.append((field, text))
        return self.field_rewrites.get(field, text)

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
                "depth": int(depth),
            }
        )
        return list(candidates), {"pairs_scored": len(candidates), "token_usage": None}


class _OverlappingStatsReranker:
    """Shared reranker fake that forces two calls to overlap before returning."""

    def __init__(self) -> None:
        self._started = 0
        self._lock = asyncio.Lock()
        self._both_started = asyncio.Event()

    async def arerank(
        self,
        query: str,
        candidates: List[Dict[str, Any]],
        *,
        depth: int,
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        async with self._lock:
            self._started += 1
            if self._started == 2:
                self._both_started.set()

        await self._both_started.wait()
        await asyncio.sleep(0)

        pairs_scored = 11 if query == "q1" else 22
        return list(candidates), {
            "pairs_scored": pairs_scored,
            "elapsed_ms": 1.0,
            "token_usage": {
                "prompt_tokens": pairs_scored,
                "completion_tokens": 0,
                "total_tokens": pairs_scored,
                "pairs_scored": pairs_scored,
                "truncated_pairs": 0,
            },
        }


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _formatter(mode: RerankerContextMode) -> RerankerContextFormatter:
    return RerankerContextFormatter(RerankerContextConfig(mode=mode))


def _patch_pipeline_index_dependencies(monkeypatch, captured_reranker_overrides: List[Dict[str, Any]]) -> None:
    def fake_init_backend(*args: Any, **kwargs: Any) -> Tuple[_ContextAwareRetriever, str, Dict[str, Any]]:
        return _ContextAwareRetriever(), "fake-retriever", {}

    def fake_init_reranker(
        backend: str,
        *,
        overrides: Optional[Dict[str, Any]] = None,
        device: str = "cuda",
    ) -> Tuple[_RecordingReranker, str, Dict[str, Any]]:
        captured_reranker_overrides.append(dict(overrides or {}))
        return _RecordingReranker(), "fake-reranker", {"backend": backend, **dict(overrides or {})}

    monkeypatch.setattr(agentic_mod, "init_backend", fake_init_backend)
    monkeypatch.setattr(agentic_mod, "init_reranker", fake_init_reranker)
    monkeypatch.setattr(agentic_mod.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(agentic_mod.torch.cuda, "synchronize", lambda: None)


def test_pipeline_forwards_base_qwen_reranker_instruction(monkeypatch) -> None:
    captured: List[Dict[str, Any]] = []
    _patch_pipeline_index_dependencies(monkeypatch, captured)

    pipeline = agentic_mod.AgenticRetrievalPipeline(
        backend="bm25",
        llm_model="test-llm",
        reranker_backend="qwen3-reranker-4b",
    )
    pipeline.index(
        corpus_ids=["doc-1"],
        corpus_images=[None],
        corpus_texts=["document text"],
        dataset_name="bright/biology",
    )

    assert captured[0]["instruction"] == default_rerank_instruction(RerankerContextMode.NONE)


def test_pipeline_forwards_contextual_qwen_reranker_instruction(monkeypatch) -> None:
    captured: List[Dict[str, Any]] = []
    _patch_pipeline_index_dependencies(monkeypatch, captured)

    pipeline = agentic_mod.AgenticRetrievalPipeline(
        backend="bm25",
        llm_model="test-llm",
        reranker_backend="qwen3-reranker-4b",
        reranker_context_mode=RerankerContextMode.BOTH,
    )
    pipeline.index(
        corpus_ids=["doc-1"],
        corpus_images=[None],
        corpus_texts=["document text"],
        dataset_name="bright/biology",
    )

    assert captured[0]["instruction"] == default_rerank_instruction(RerankerContextMode.BOTH)


# ---------------------------------------------------------------------------
# RetrieveTool: reranker sees augmented body when formatter is set
# ---------------------------------------------------------------------------


class TestRetrieveToolRerankerBody:
    def test_overlapping_rerank_calls_keep_in_band_stats(self) -> None:
        async def run():
            retr = _ContextAwareRetriever()
            rerk = _OverlappingStatsReranker()
            tool1 = RetrieveTool(retriever=retr, top_k=5, reranker=rerk, rerank_depth=10)
            tool2 = RetrieveTool(retriever=retr, top_k=5, reranker=rerk, rerank_depth=10)

            await asyncio.gather(tool1._acall(query="q1"), tool2._acall(query="q2"))
            return tool1, tool2

        tool1, tool2 = asyncio.run(run())

        assert tool1.rerank_calls == 1
        assert tool2.rerank_calls == 1
        assert tool1.rerank_total_pairs_scored == 11
        assert tool2.rerank_total_pairs_scored == 22
        assert tool1.rerank_token_usage is not None
        assert tool2.rerank_token_usage is not None
        assert tool1.rerank_token_usage["prompt_tokens"] == 11
        assert tool2.rerank_token_usage["prompt_tokens"] == 22

    def test_no_formatter_means_raw_query(self) -> None:
        """``reranker_formatter=None`` -> reranker sees the raw sub-query."""
        retr = _ContextAwareRetriever()
        rerk = _RecordingReranker()
        tool = RetrieveTool(
            retriever=retr,
            top_k=5,
            reranker=rerk,
            rerank_depth=10,
            reranker_formatter=None,
        )

        async def run() -> None:
            with bind_reasoning("the trace"), bind_global_query("the question"):
                await tool._acall(query="sub-q")

        asyncio.run(run())

        assert len(rerk.calls) == 1
        assert rerk.calls[0]["query"] == "sub-q"
        assert rerk.field_calls == []

    def test_mode_none_formatter_means_raw_query(self) -> None:
        """The default mode=NONE template keeps behavior unchanged."""
        retr = _ContextAwareRetriever()
        rerk = _RecordingReranker()
        tool = RetrieveTool(
            retriever=retr,
            top_k=5,
            reranker=rerk,
            rerank_depth=10,
            reranker_formatter=_formatter(RerankerContextMode.NONE),
        )

        async def run() -> None:
            with bind_reasoning("ignored"):
                await tool._acall(query="sub-q")

        asyncio.run(run())

        assert rerk.calls[0]["query"] == "sub-q"
        assert rerk.field_calls == []

    def test_mode_reasoning_splices_reasoning_into_body(self) -> None:
        retr = _ContextAwareRetriever()
        rerk = _RecordingReranker()
        tool = RetrieveTool(
            retriever=retr,
            top_k=5,
            reranker=rerk,
            rerank_depth=10,
            reranker_formatter=_formatter(RerankerContextMode.REASONING),
        )

        async def run() -> None:
            with bind_reasoning("because X implies Y"):
                await tool._acall(query="sub-q")

        asyncio.run(run())

        sent = rerk.calls[0]["query"]
        assert sent == "#Reasoning Trace: because X implies Y\n#Query: sub-q"
        assert rerk.field_calls == [("query", "sub-q"), ("reasoning", "because X implies Y")]

    def test_mode_global_query_splices_global_question(self) -> None:
        retr = _ContextAwareRetriever()
        rerk = _RecordingReranker()
        tool = RetrieveTool(
            retriever=retr,
            top_k=5,
            reranker=rerk,
            rerank_depth=10,
            reranker_formatter=_formatter(RerankerContextMode.GLOBAL_QUERY),
        )

        async def run() -> None:
            with bind_global_query("how does X work?"):
                await tool._acall(query="sub-q")

        asyncio.run(run())

        sent = rerk.calls[0]["query"]
        assert sent == "#Original Question (global query): how does X work?\n#Query: sub-q"
        assert rerk.field_calls == [("query", "sub-q"), ("global_query", "how does X work?")]

    def test_mode_both_splices_both(self) -> None:
        retr = _ContextAwareRetriever()
        rerk = _RecordingReranker()
        tool = RetrieveTool(
            retriever=retr,
            top_k=5,
            reranker=rerk,
            rerank_depth=10,
            reranker_formatter=_formatter(RerankerContextMode.BOTH),
        )

        async def run() -> None:
            with bind_global_query("Q"), bind_reasoning("R"):
                await tool._acall(query="sub-q")

        asyncio.run(run())

        sent = rerk.calls[0]["query"]
        assert sent == "#Original Question (global query): Q\n#Reasoning Trace: R\n#Query: sub-q"
        assert rerk.field_calls == [("query", "sub-q"), ("reasoning", "R"), ("global_query", "Q")]

    def test_empty_reasoning_substitute_policy(self) -> None:
        """mode=REASONING with no ambient trace -> ``Empty`` placeholder.

        Default empty_reasoning_policy is 'substitute' with placeholder
        'Empty', which is what the contextual Qwen reranker prompts expect.
        """
        retr = _ContextAwareRetriever()
        rerk = _RecordingReranker()
        tool = RetrieveTool(
            retriever=retr,
            top_k=5,
            reranker=rerk,
            rerank_depth=10,
            reranker_formatter=_formatter(RerankerContextMode.REASONING),
        )

        asyncio.run(tool._acall(query="sub-q"))

        assert rerk.calls[0]["query"] == "#Reasoning Trace: Empty\n#Query: sub-q"
        assert rerk.field_calls == [("query", "sub-q"), ("reasoning", "Empty")]

    def test_empty_reasoning_skip_policy_degrades_to_raw(self) -> None:
        """policy='skip' returns the raw query verbatim for this call."""
        retr = _ContextAwareRetriever()
        rerk = _RecordingReranker()
        tool = RetrieveTool(
            retriever=retr,
            top_k=5,
            reranker=rerk,
            rerank_depth=10,
            reranker_formatter=RerankerContextFormatter(
                RerankerContextConfig(mode=RerankerContextMode.REASONING, empty_reasoning_policy="skip")
            ),
        )

        asyncio.run(tool._acall(query="sub-q"))

        assert rerk.calls[0]["query"] == "sub-q"
        assert rerk.field_calls == []

    def test_field_rewriter_changes_contextual_values_before_formatting(self) -> None:
        retr = _ContextAwareRetriever()
        rerk = _RecordingReranker()
        rerk.field_rewrites = {"query": "Q2", "reasoning": "R2", "global_query": "G2"}
        tool = RetrieveTool(
            retriever=retr,
            top_k=5,
            reranker=rerk,
            rerank_depth=10,
            reranker_formatter=_formatter(RerankerContextMode.BOTH),
        )

        async def run() -> None:
            with bind_global_query("Q"), bind_reasoning("R"):
                await tool._acall(query="sub-q")

        asyncio.run(run())

        assert rerk.calls[0]["query"] == ("#Original Question (global query): G2\n#Reasoning Trace: R2\n#Query: Q2")


# ---------------------------------------------------------------------------
# KeywordSearchTool: BM25 query stays RAW, reranker body is augmented
# ---------------------------------------------------------------------------


class TestKeywordSearchToolRerankerBody:
    def test_bm25_query_stays_raw_even_with_formatter(self) -> None:
        """BM25's own query must never be augmented by the context formatter.

        Rewriting lexical inputs would defeat the exact-token-match purpose
        of the tool. Only the cross-encoder reranker stage of the same call
        gets the augmented ``<Query>:`` body.
        """
        retr = _Bm25LikeRetriever()
        rerk = _RecordingReranker()
        tool = KeywordSearchTool(
            retriever=retr,
            top_k=5,
            reranker=rerk,
            rerank_depth=10,
            reranker_formatter=_formatter(RerankerContextMode.BOTH),
        )

        async def run() -> None:
            with bind_global_query("Q"), bind_reasoning("R"):
                await tool._acall(query="leetcode 42 binary tree")

        asyncio.run(run())

        # BM25 retrieves with the raw sub-query.
        assert retr.calls[0]["query"] == "leetcode 42 binary tree"
        # Reranker, however, gets the augmented body.
        assert rerk.calls[0]["query"] == (
            "#Original Question (global query): Q\n#Reasoning Trace: R\n#Query: leetcode 42 binary tree"
        )
        assert rerk.field_calls == [
            ("query", "leetcode 42 binary tree"),
            ("reasoning", "R"),
            ("global_query", "Q"),
        ]

    def test_no_formatter_means_raw_for_both_stages(self) -> None:
        retr = _Bm25LikeRetriever()
        rerk = _RecordingReranker()
        tool = KeywordSearchTool(
            retriever=retr,
            top_k=5,
            reranker=rerk,
            rerank_depth=10,
            reranker_formatter=None,
        )

        async def run() -> None:
            with bind_reasoning("ignored"):
                await tool._acall(query="raw")

        asyncio.run(run())

        assert retr.calls[0]["query"] == "raw"
        assert rerk.calls[0]["query"] == "raw"
        assert rerk.field_calls == []
