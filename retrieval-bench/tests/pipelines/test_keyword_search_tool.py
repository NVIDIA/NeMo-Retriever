# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Tests for the LLM-facing ``KeywordSearchTool`` (BM25 lexical search exposed
alongside the primary ``retrieve`` dense tool) in
:mod:`retrieval_bench.pipelines.agentic`.

Coverage:
  * Tool spec is a valid OpenAI function schema with exactly the same LLM-
    visible parameters as ``RetrieveTool`` (``query``, ``top_k``).
  * Result shaping matches ``RetrieveTool`` (id/score/text, sorted desc,
    truncated to ``top_k``).
  * The TypeError fallback works for retrievers that don't accept extra
    kwargs (the BM25 singleton today).
  * Reranker is OPT-IN: no reranker passed -> raw BM25 scores; reranker
    passed -> reranker invoked once per call, candidates truncated to
    ``rerank_depth`` first, output sorted by reranker scores, rerank
    counters bumped.
  * ``Agent.call_one_tool`` applies dedup/over-fetch/doc-tracking to
    ``keyword_search`` calls the same way it does for ``retrieve`` (since
    we relaxed the gating from ``fn_name == "retrieve"`` to
    ``isinstance(..., RetrieveToolBase)``).
  * CLI treats BM25 as a primary keyword_search backend with or without
    --enable-keyword-search, folds keyword-search args into that primary
    BM25 backend, keeps dense + keyword search as a two-tool setup, and
    rejects hybrid + keyword search because hybrid already contains a BM25
    arm.
"""

from __future__ import annotations

import asyncio
from typing import Any, Dict, List, Optional, Tuple

import pytest
from typer.testing import CliRunner

from retrieval_bench.cli import evaluate as evaluate_cli_mod
from retrieval_bench.cli.evaluate import app as evaluate_app
from retrieval_bench.nemo_agentic.agent import Agent
from retrieval_bench.nemo_agentic.configs import AgentConfig
from retrieval_bench.nemo_agentic.context import (
    RerankerContextConfig,
    RerankerContextFormatter,
    RerankerContextMode,
    default_rerank_instruction,
)
from retrieval_bench.nemo_agentic.tool_helpers import BaseTool
from retrieval_bench.pipeline_evaluation.tracing import build_trace_output_config_base
from retrieval_bench.pipelines import agentic as agentic_mod
from retrieval_bench.pipelines.agentic import AgenticRetrievalPipeline, FinalResults, KeywordSearchTool, RetrieveTool

# ---------------------------------------------------------------------------
# Fake retrievers
# ---------------------------------------------------------------------------


class _Bm25LikeRetriever:
    """Mirrors the bm25s singleton contract: query + return_markdown + excluded_ids."""

    def __init__(self, scores: Dict[str, float], texts: Optional[Dict[str, str]] = None) -> None:
        self._scores = dict(scores)
        self._texts = dict(texts or {qid: f"text-{qid}" for qid in scores})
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
        return dict(self._scores), dict(self._texts)


class _OldestBm25:
    """Older contract: ``retrieve(query, return_markdown=...)`` only."""

    def __init__(self) -> None:
        self.calls: List[Dict[str, Any]] = []

    def retrieve(self, query: str, *, return_markdown: bool = False) -> Tuple[Dict[str, float], Dict[str, str]]:
        self.calls.append({"query": query, "return_markdown": return_markdown})
        return {"doc-1": 1.0}, {"doc-1": "m1"}


def _patch_whitespace_tokenizer(monkeypatch) -> None:
    monkeypatch.setattr(agentic_mod, "_encode_passage_tokens", lambda model, text: str(text).split())
    monkeypatch.setattr(agentic_mod, "_decode_passage_tokens", lambda model, tokens: " ".join(tokens))


# ---------------------------------------------------------------------------
# Spec sanity
# ---------------------------------------------------------------------------


class TestKeywordSearchToolSpec:
    def test_function_name_is_keyword_search(self):
        tool = KeywordSearchTool(retriever=_Bm25LikeRetriever({"d1": 1.0}), top_k=5)
        assert tool.spec["function"]["name"] == "keyword_search"
        # ``BaseTool.name`` should agree with the spec name.
        assert tool.name == "keyword_search"

    def test_spec_exposes_only_query_and_top_k(self):
        tool = KeywordSearchTool(retriever=_Bm25LikeRetriever({"d1": 1.0}), top_k=5)
        props = tool.spec["function"]["parameters"]["properties"]
        assert set(props.keys()) == {"query", "top_k"}
        # The LLM must NOT see internal ambient context kwargs.
        assert "reasoning" not in props
        assert "global_query" not in props

    def test_description_mentions_bm25_and_lexical(self):
        """Spec description should clearly cue the LLM on when to pick this tool."""
        tool = KeywordSearchTool(retriever=_Bm25LikeRetriever({"d1": 1.0}), top_k=5)
        desc = tool.spec["function"]["description"].lower()
        assert "bm25" in desc
        # At least one of these lexical-search cue words must appear.
        assert any(token in desc for token in ("lexical", "keyword", "exact"))

    def test_description_does_not_reference_retrieve_tool(self):
        tool = KeywordSearchTool(retriever=_Bm25LikeRetriever({"d1": 1.0}), top_k=5)
        spec_text = str(tool.spec["function"]).lower()
        assert "retrieve" not in spec_text

    def test_default_top_k_round_trips_to_spec(self):
        tool = KeywordSearchTool(retriever=_Bm25LikeRetriever({"d1": 1.0}), top_k=17)
        assert tool.spec["function"]["parameters"]["properties"]["top_k"]["default"] == 17


# ---------------------------------------------------------------------------
# Result shaping
# ---------------------------------------------------------------------------


class TestKeywordSearchToolResults:
    def test_sorted_desc_with_id_score_text_keys(self):
        fake = _Bm25LikeRetriever({"a": 0.5, "b": 1.0, "c": 0.8})
        tool = KeywordSearchTool(retriever=fake, top_k=5)

        out = asyncio.run(tool._acall(query="q"))

        assert isinstance(out, list)
        assert [entry["id"] for entry in out] == ["b", "c", "a"]
        for entry in out:
            assert set(entry.keys()) == {"id", "score", "text"}

    def test_truncates_to_effective_top_k(self):
        fake = _Bm25LikeRetriever({"a": 0.5, "b": 1.0, "c": 0.8})
        tool = KeywordSearchTool(retriever=fake, top_k=1)

        out = asyncio.run(tool._acall(query="q"))
        assert len(out) == 1
        assert out[0]["id"] == "b"

    def test_truncates_returned_text_without_reranker(self, monkeypatch):
        _patch_whitespace_tokenizer(monkeypatch)
        fake = _Bm25LikeRetriever(
            {"a": 0.5, "b": 1.0},
            texts={"a": "short text", "b": "one two three four five"},
        )
        tool = KeywordSearchTool(
            retriever=fake,
            top_k=2,
            max_passage_tokens=3,
            passage_tokenizer_model="fake-llm",
        )

        out = asyncio.run(tool._acall(query="q"))

        assert out[0]["id"] == "b"
        assert out[0]["text"] == "one two three …[truncated]"
        assert out[1]["text"] == "short text"

    def test_excluded_ids_are_forwarded(self):
        fake = _Bm25LikeRetriever({"d1": 1.0})
        tool = KeywordSearchTool(retriever=fake, top_k=5, excluded_ids=["x", "y"])

        asyncio.run(tool._acall(query="q"))

        assert fake.calls[0]["excluded_ids"] == ["x", "y"]

    def test_falls_back_when_retriever_doesnt_accept_excluded_ids_and_none_are_effective(self):
        fake = _OldestBm25()
        tool = KeywordSearchTool(retriever=fake, top_k=5, excluded_ids=["N/A"])

        out = asyncio.run(tool._acall(query="q"))

        assert len(fake.calls) == 1
        assert fake.calls[0] == {"query": "q", "return_markdown": True}
        assert [entry["id"] for entry in out] == ["doc-1"]

    def test_errors_when_exclusions_would_be_ignored(self):
        fake = _OldestBm25()
        tool = KeywordSearchTool(retriever=fake, top_k=5, excluded_ids=["x"])

        with pytest.raises(RuntimeError, match="excluded_ids"):
            asyncio.run(tool._acall(query="q"))

        assert fake.calls == []


# ---------------------------------------------------------------------------
# Reranker integration (opt-in: only fires when a reranker is configured)
# ---------------------------------------------------------------------------


class _FakeReranker:
    """Reranker stub: reverses the input order so we can prove it ran."""

    def __init__(self) -> None:
        self.calls: List[Dict[str, Any]] = []

    async def arerank(
        self,
        query: str,
        candidates: List[Dict[str, Any]],
        *,
        depth: int,
        **context_kwargs: Any,
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        self.calls.append(
            {
                "query": query,
                "candidate_ids": [c["id"] for c in candidates],
                "candidate_texts": [c["text"] for c in candidates],
                "depth": depth,
                **context_kwargs,
            }
        )
        # Reverse and assign fresh sigmoid-shaped scores so the reranked
        # output is clearly distinguishable from the raw BM25 ordering.
        reranked = list(reversed(candidates))
        for i, item in enumerate(reranked):
            item["score"] = 1.0 - (i / max(len(reranked), 1)) * 0.1
        return reranked, {"pairs_scored": len(candidates), "token_usage": None}


class _LegacyReranker:
    """Reranker stub without context kwargs; exercises the TypeError fallback."""

    def __init__(self) -> None:
        self.calls: List[Dict[str, Any]] = []

    async def arerank(
        self, query: str, candidates: List[Dict[str, Any]], *, depth: int
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        self.calls.append({"query": query, "candidate_ids": [c["id"] for c in candidates], "depth": depth})
        return list(candidates), {"pairs_scored": len(candidates), "token_usage": None}


class TestKeywordSearchToolReranker:
    def test_no_reranker_returns_raw_bm25_order(self):
        """Default ctor (no reranker) keeps the raw BM25 ranking and bumps no counters."""
        fake = _Bm25LikeRetriever({"a": 0.5, "b": 1.0, "c": 0.8})
        tool = KeywordSearchTool(retriever=fake, top_k=5)

        out = asyncio.run(tool._acall(query="q"))

        assert [entry["id"] for entry in out] == ["b", "c", "a"]
        assert tool.rerank_calls == 0
        assert tool.rerank_total_pairs_scored == 0
        assert tool.rerank_ms == 0.0

    def test_with_reranker_rescores_and_resorts(self):
        """With reranker, the output order reflects the reranker's scores, not BM25's."""
        fake = _Bm25LikeRetriever({"a": 0.5, "b": 1.0, "c": 0.8})
        reranker = _FakeReranker()
        tool = KeywordSearchTool(retriever=fake, top_k=5, reranker=reranker, rerank_depth=10)

        out = asyncio.run(tool._acall(query="q"))

        # ``_FakeReranker`` reverses input order: BM25 gave [b, c, a],
        # so the reranked output should be [a, c, b].
        assert [entry["id"] for entry in out] == ["a", "c", "b"]
        assert len(reranker.calls) == 1
        assert reranker.calls[0]["query"] == "q"
        assert reranker.calls[0]["depth"] == 10
        # Counters bumped.
        assert tool.rerank_calls == 1
        assert tool.rerank_total_pairs_scored == 3
        assert tool.rerank_ms > 0.0

    def test_reranker_sees_truncated_candidates_at_rerank_depth(self):
        """Candidates must be truncated to ``rerank_depth`` BEFORE the reranker fires."""
        fake = _Bm25LikeRetriever({f"doc-{i}": float(100 - i) for i in range(20)})
        reranker = _FakeReranker()
        tool = KeywordSearchTool(retriever=fake, top_k=20, reranker=reranker, rerank_depth=5)

        asyncio.run(tool._acall(query="q"))

        # Reranker should have been invoked once, with exactly 5 candidates
        # (the top-5 by raw BM25 score), not all 20.
        assert len(reranker.calls) == 1
        assert reranker.calls[0]["candidate_ids"] == [
            "doc-0",
            "doc-1",
            "doc-2",
            "doc-3",
            "doc-4",
        ]
        assert reranker.calls[0]["depth"] == 5

    def test_reranker_sees_token_truncated_candidate_text(self, monkeypatch):
        _patch_whitespace_tokenizer(monkeypatch)
        fake = _Bm25LikeRetriever(
            {"a": 1.0, "b": 0.5},
            texts={"a": "one two three four five", "b": "short text"},
        )
        reranker = _FakeReranker()
        tool = KeywordSearchTool(
            retriever=fake,
            top_k=2,
            reranker=reranker,
            rerank_depth=2,
            max_passage_tokens=3,
            passage_tokenizer_model="fake-llm",
        )

        out = asyncio.run(tool._acall(query="q"))

        assert reranker.calls[0]["candidate_texts"] == ["one two three …[truncated]", "short text"]
        assert any(entry["text"] == "one two three …[truncated]" for entry in out)

    def test_reranker_typeerror_fallback_for_legacy_signature(self):
        """Rerankers that don't accept context kwargs still work via the fallback path."""
        fake = _Bm25LikeRetriever({"a": 1.0, "b": 0.5})
        reranker = _LegacyReranker()
        tool = KeywordSearchTool(retriever=fake, top_k=5, reranker=reranker, rerank_depth=10)

        asyncio.run(tool._acall(query="q"))

        assert len(reranker.calls) == 1
        # The fallback ``arerank`` call passes only ``depth`` (no context kwargs).
        assert set(reranker.calls[0].keys()) == {"query", "candidate_ids", "depth"}
        assert tool.rerank_calls == 1

    def test_reranker_not_called_when_bm25_returns_no_candidates(self):
        """Empty BM25 result -> no reranker invocation, no counter bump."""
        fake = _Bm25LikeRetriever({})
        reranker = _FakeReranker()
        tool = KeywordSearchTool(retriever=fake, top_k=5, reranker=reranker, rerank_depth=10)

        out = asyncio.run(tool._acall(query="q"))

        assert out == []
        assert reranker.calls == []
        assert tool.rerank_calls == 0


# ---------------------------------------------------------------------------
# Agent broaden: keyword_search calls participate in dedup / retrieval_log
# ---------------------------------------------------------------------------


@pytest.fixture
def _minimal_agent():
    """Build an Agent with stubbed deps and a tool_map containing both tools.

    We bypass Agent.__init__ to skip system prompt loading / selection agent
    construction — neither is relevant for ``call_one_tool``.
    """
    from retrieval_bench.nemo_agentic.agent import Agent
    from retrieval_bench.nemo_agentic.configs import AgentConfig

    cfg = AgentConfig(
        system_prompt="02_v1.j2",
        target_top_k=5,
        max_steps=10,
        main_agent_only=True,
        selection_topk_list=[],
        disable_think=True,
        use_query_rewriting=False,  # rewrite path should stay quiet
        use_image_explainer=False,
        ensure_new_docs=True,
    )

    agent = Agent.__new__(Agent)
    agent.config = cfg
    agent.tool_map = {}
    agent.tool_wrapper = None
    agent.doc_transform_fn = None
    agent.retrieved_docs = set()
    agent.exclude_docs = set()
    agent.extra_data = {}
    agent.retrieval_log = []
    agent.current_user_msg = "main user query"
    return agent


def test_agent_applies_dedup_to_keyword_search(_minimal_agent):
    """Second keyword_search call should mark the previously retrieved doc as ``note``-d."""
    agent = _minimal_agent
    fake = _Bm25LikeRetriever({"doc-A": 1.0, "doc-B": 0.5})
    tool = KeywordSearchTool(retriever=fake, top_k=2)
    agent.tool_map = {"keyword_search": tool}

    # First call populates retrieved_docs.
    asyncio.run(agent.call_one_tool(fn_name="keyword_search", fn_kwargs={"query": "q1"}))
    assert agent.retrieved_docs == {"doc-A", "doc-B"}

    # Second call: dedup machinery should kick in and add a ``note`` to the
    # already-seen docs (since ``ensure_new_docs=True``).
    asyncio.run(agent.call_one_tool(fn_name="keyword_search", fn_kwargs={"query": "q2"}))

    # Both calls should be in the retrieval_log, tagged with the tool name.
    assert len(agent.retrieval_log) == 2
    assert all(entry["tool_name"] == "keyword_search" for entry in agent.retrieval_log)


def test_agent_records_tool_name_for_dense_retrieve_too(_minimal_agent):
    """Backwards-compatible: dense retrieve entries also carry ``tool_name``."""
    agent = _minimal_agent

    class _CtxRetriever:
        def __init__(self) -> None:
            self.calls: List[Dict[str, Any]] = []

        def retrieve(
            self,
            query: str,
            *,
            return_markdown: bool = False,
            excluded_ids: Optional[List[str]] = None,
            **_: Any,
        ):
            self.calls.append({"query": query})
            return {"d1": 1.0}, {"d1": "m1"}

    retrieve_tool = RetrieveTool(retriever=_CtxRetriever(), top_k=2)
    agent.tool_map = {"retrieve": retrieve_tool}

    asyncio.run(agent.call_one_tool(fn_name="retrieve", fn_kwargs={"query": "q1"}))
    assert agent.retrieval_log[-1]["tool_name"] == "retrieve"


def _render_system_prompt(tool_map: Dict[str, Any], prompt: str = "02_v1.j2") -> str:
    agent = Agent(
        config=AgentConfig(system_prompt=prompt),
        llm=object(),  # type: ignore[arg-type]
        tool_map=tool_map,  # type: ignore[arg-type]
    )
    return agent._system_msg["content"][0]["text"]


def test_dense_prompt_keeps_existing_retrieve_guidance():
    text = _render_system_prompt({"retrieve": object()})

    assert (
        "Your task is to write new queries and use the given search tool to find *ALL* the related "
        "and somewhat related documents"
    ) in text
    assert (
        "- You are given a retrieval tool, powered by a dense embedding model, that takes a text query "
        "and returns the most similar documents."
    ) in text
    assert "keyword_search" not in text


def test_bm25_prompt_uses_keyword_search_and_lexical_guidance():
    text = _render_system_prompt({"keyword_search": object()})

    assert "write keyword-style queries and use the given keyword_search tool" in text
    assert 'the "keyword_search" tool, powered by BM25 lexical matching' in text
    assert "keeping exact terms, names, identifiers, acronyms, and quoted phrases verbatim" in text


def test_default_prompt_uses_registered_primary_retrieval_tool():
    text = _render_system_prompt({"keyword_search": object()}, prompt="00_default.j2")

    assert 'Use the "keyword_search" tool' in text
    assert 'Use the "retrieve" tool' not in text


class _NoopLLM:
    def __init__(self) -> None:
        self.config = type("Config", (), {"instant_log": True})()

    async def log_extra_data_log_dir(self, **_: Any) -> None:
        return None


def test_bm25_with_results_initial_call_uses_keyword_search():
    fake = _Bm25LikeRetriever({"doc-A": 1.0})
    agent = Agent(
        config=AgentConfig(
            user_msg_type="with_results",
            max_steps=0,
            main_agent_only=True,
            disable_think=True,
        ),
        llm=_NoopLLM(),  # type: ignore[arg-type]
        tool_map={
            "keyword_search": KeywordSearchTool(retriever=fake, top_k=5),
            "final_results": FinalResults(top_k=1),
        },
    )

    asyncio.run(agent.run_for_input(query="needle query"))

    assert fake.calls == [
        {
            "query": "needle query",
            "return_markdown": True,
            "excluded_ids": [],
        }
    ]
    user_text = "\n".join(
        block["text"]
        for block in agent.message_history[0]["content"]
        if isinstance(block, dict) and block.get("type") == "text"
    )
    assert "tool 'retrieve' is not available" not in user_text


def test_with_results_oneshot_call_explicitly_disables_both_context_modes():
    class _InstructionOverrideReranker(_FakeReranker):
        supports_instruction_override = True

    class _CapturingDenseRetriever:
        def __init__(self) -> None:
            self.calls: List[Dict[str, Any]] = []

        def retrieve(self, query: str, **kwargs: Any):
            self.calls.append({"query": query, **kwargs})
            return {"doc-A": 1.0}, {"doc-A": "text"}

    retriever = _CapturingDenseRetriever()
    reranker = _InstructionOverrideReranker()
    tool = RetrieveTool(
        retriever=retriever,
        top_k=5,
        reranker=reranker,
        rerank_depth=5,
        reranker_formatter=RerankerContextFormatter(RerankerContextConfig(mode=RerankerContextMode.BOTH)),
    )
    agent = Agent(
        config=AgentConfig(
            user_msg_type="with_results",
            max_steps=0,
            main_agent_only=True,
            disable_think=True,
        ),
        llm=_NoopLLM(),  # type: ignore[arg-type]
        tool_map={
            "retrieve": tool,
            "final_results": FinalResults(top_k=1),
        },
    )

    asyncio.run(agent.run_for_input(query="original question"))

    assert retriever.calls[0]["query"] == "original question"
    assert retriever.calls[0]["_force_context_none"] is True
    assert reranker.calls[0]["query"] == "original question"
    assert reranker.calls[0]["instruction_override"] == default_rerank_instruction(RerankerContextMode.NONE)


def test_with_results_oneshot_preserves_explicit_none_reranker_prompt():
    class _InstructionOverrideReranker(_FakeReranker):
        supports_instruction_override = True

    reranker = _InstructionOverrideReranker()
    tool = RetrieveTool(
        retriever=_Bm25LikeRetriever({"doc-A": 1.0}),
        top_k=5,
        reranker=reranker,
        rerank_depth=5,
        reranker_formatter=RerankerContextFormatter(
            RerankerContextConfig(
                mode=RerankerContextMode.NONE,
                instruction="custom none instruction",
                body_template="custom query: {query}",
            )
        ),
    )
    agent = Agent(
        config=AgentConfig(
            user_msg_type="with_results",
            max_steps=0,
            main_agent_only=True,
            disable_think=True,
        ),
        llm=_NoopLLM(),  # type: ignore[arg-type]
        tool_map={
            "retrieve": tool,
            "final_results": FinalResults(top_k=1),
        },
    )

    asyncio.run(agent.run_for_input(query="original question"))

    assert reranker.calls[0]["query"] == "custom query: original question"
    assert "instruction_override" not in reranker.calls[0]


def test_with_results_does_not_pass_context_control_to_custom_primary_tool():
    class _CustomRetrieveTool(BaseTool):
        def __init__(self) -> None:
            self.queries: List[str] = []

        def _spec(self) -> Dict[str, Any]:
            return {
                "type": "function",
                "function": {
                    "name": "retrieve",
                    "description": "Custom retrieval tool.",
                    "parameters": {
                        "type": "object",
                        "properties": {"query": {"type": "string"}},
                        "required": ["query"],
                    },
                },
            }

        async def _acall(self, query: str) -> List[Dict[str, str]]:
            self.queries.append(query)
            return [{"type": "text", "text": "custom retrieval result"}]

    custom_tool = _CustomRetrieveTool()
    agent = Agent(
        config=AgentConfig(
            user_msg_type="with_results",
            max_steps=0,
            main_agent_only=True,
            disable_think=True,
        ),
        llm=_NoopLLM(),  # type: ignore[arg-type]
        tool_map={
            "retrieve": custom_tool,
            "final_results": FinalResults(top_k=1),
        },
    )

    asyncio.run(agent.run_for_input(query="original question"))

    assert custom_tool.queries == ["original question"]


class _CapturingAgent:
    captured_tool_maps: List[Dict[str, Any]] = []

    def __init__(self, *, tool_map: Dict[str, Any], **_: Any) -> None:
        self.tool_map = tool_map
        self.captured_tool_maps.append(tool_map)

    async def run_for_input(self, **_: Any) -> Dict[str, Any]:
        retrieval_tool_name = "keyword_search" if "retrieve" not in self.tool_map else "retrieve"
        return {
            "agent_trajectories": [
                {
                    "role": "assistant",
                    "tool_calls": [
                        {"function": {"name": retrieval_tool_name, "arguments": {"query": "q"}}},
                        {"function": {"name": "final_results", "arguments": {"doc_ids": ["doc-A"]}}},
                    ],
                }
            ],
            "retrieval_log": [{"tool_name": retrieval_tool_name}],
        }


@pytest.mark.parametrize(
    ("backend", "expected_tool", "unexpected_tool"),
    [
        ("bm25", "keyword_search", "retrieve"),
        ("qwen3-embedding-0.6b", "retrieve", "keyword_search"),
    ],
)
def test_agentic_pipeline_registers_primary_tool_for_backend(monkeypatch, backend, expected_tool, unexpected_tool):
    monkeypatch.setenv("RETRIEVAL_BENCH_DISABLE_PREEMPT_HANDLERS", "1")
    monkeypatch.setattr(agentic_mod.Agent, "captured_tool_maps", [], raising=False)
    monkeypatch.setattr(agentic_mod, "Agent", _CapturingAgent)
    monkeypatch.setattr(agentic_mod.torch.cuda, "is_available", lambda: True)

    _CapturingAgent.captured_tool_maps = []
    pipeline = AgenticRetrievalPipeline(
        backend=backend,
        llm_model="dummy/model",
        target_top_k=1,
        disable_think=True,
        enable_keyword_search=(backend == "bm25"),
    )
    pipeline.dataset_name = "bright/biology"
    pipeline._active_retriever = _Bm25LikeRetriever({"doc-A": 1.0})
    pipeline._init_info = {"model_id": backend}
    pipeline._retriever_init_ms = 0.0

    results, traces, _ = asyncio.run(
        pipeline._run_all_queries(
            query_ids=["q1"],
            queries=["query text"],
            llm=object(),  # type: ignore[arg-type]
            excluded_ids_by_query={},
            tracing_context=None,
        )
    )

    assert results == {"q1": {"doc-A": 1.0}}
    assert len(_CapturingAgent.captured_tool_maps) == 1
    tool_map = _CapturingAgent.captured_tool_maps[0]
    assert expected_tool in tool_map
    assert unexpected_tool not in tool_map
    assert traces["q1"][f"{expected_tool}_calls" if expected_tool == "keyword_search" else "retrieval_calls"] == 1


def test_agentic_pipeline_registers_dense_and_keyword_tool_when_enabled(monkeypatch):
    monkeypatch.setenv("RETRIEVAL_BENCH_DISABLE_PREEMPT_HANDLERS", "1")
    monkeypatch.setattr(agentic_mod, "Agent", _CapturingAgent)
    monkeypatch.setattr(agentic_mod.torch.cuda, "is_available", lambda: True)

    _CapturingAgent.captured_tool_maps = []
    pipeline = AgenticRetrievalPipeline(
        backend="qwen3-embedding-0.6b",
        llm_model="dummy/model",
        target_top_k=1,
        disable_think=True,
        enable_keyword_search=True,
        keyword_search_args={"k1": 0.9, "b": 0.4},
    )
    pipeline.dataset_name = "bright/biology"
    pipeline._active_retriever = _Bm25LikeRetriever({"doc-A": 1.0})
    pipeline._keyword_retriever = _Bm25LikeRetriever({"doc-B": 1.0})
    pipeline._init_info = {"model_id": "qwen3-embedding-0.6b"}
    pipeline._retriever_init_ms = 0.0

    results, traces, _ = asyncio.run(
        pipeline._run_all_queries(
            query_ids=["q1"],
            queries=["query text"],
            llm=object(),  # type: ignore[arg-type]
            excluded_ids_by_query={},
            tracing_context=None,
        )
    )

    assert results == {"q1": {"doc-A": 1.0}}
    assert len(_CapturingAgent.captured_tool_maps) == 1
    tool_map = _CapturingAgent.captured_tool_maps[0]
    assert set(tool_map) >= {"retrieve", "keyword_search", "final_results"}
    assert pipeline.backend == "qwen3-embedding-0.6b"
    assert pipeline.enable_keyword_search is True
    assert pipeline._keyword_search_overrides == {"k1": 0.9, "b": 0.4}
    assert traces["q1"]["retrieval_calls"] == 1
    assert traces["q1"]["keyword_search_calls"] == 0


@pytest.mark.parametrize(
    ("backend", "expect_marker"),
    [
        ("bm25", True),
        ("qwen3-embedding-0.6b", False),
    ],
)
def test_agent_primary_tool_trace_marker_only_for_bm25(monkeypatch, backend, expect_marker):
    monkeypatch.setattr(agentic_mod.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(agentic_mod.torch.cuda, "synchronize", lambda: None)

    def fake_init_backend(backend_name: str, **_: Any):
        return _Bm25LikeRetriever({"doc-A": 1.0}), f"{backend_name}-model", {"model_id": f"{backend_name}-model"}

    monkeypatch.setattr(agentic_mod, "init_backend", fake_init_backend)

    pipeline = AgenticRetrievalPipeline(
        backend=backend,
        llm_model="dummy/model",
        target_top_k=1,
        disable_think=True,
        enable_keyword_search=(backend == "bm25"),
    )
    pipeline.index(["doc-A"], [None], ["body"], "bright/biology")

    if expect_marker:
        assert pipeline._init_info["agent_primary_retrieval_tool"] == "keyword_search"
    else:
        assert "agent_primary_retrieval_tool" not in pipeline._init_info


def test_trace_config_marks_bm25_primary_keyword_search_enabled():
    pipeline = AgenticRetrievalPipeline(
        backend="bm25",
        llm_model="dummy/model",
        target_top_k=1,
        disable_think=True,
        enable_keyword_search=True,
    )
    pipeline._init_info = {"agent_primary_retrieval_tool": "keyword_search"}

    config = build_trace_output_config_base(
        pipeline=pipeline,
        dataset="bright/biology",
        dataset_dir="bright__biology",
        split="test",
        language=None,
    )

    assert pipeline.enable_keyword_search is False
    assert config["agent"]["keyword_search_enabled"] is True


# ---------------------------------------------------------------------------
# CLI / constructor validation for keyword-search combinations
# ---------------------------------------------------------------------------


class TestKeywordSearchBackendValidation:
    """Keyword-search setup must avoid duplicate BM25 tools.

    BM25 primary backends use ``keyword_search`` directly regardless of the
    flag; dense backends may add a BM25 side tool; hybrid backends already
    include BM25 as one RRF arm and must not expose a second BM25 keyword
    tool.
    """

    def _invoke(self, *args: str):
        return CliRunner().invoke(
            evaluate_app,
            [
                "agentic-retrieval",
                "--dataset-name",
                "bright/biology",
                "--llm-model",
                "dummy/model",
                "--enable-keyword-search",
                "--query-ids",
                "0-0",
                *args,
            ],
        )

    def test_cli_accepts_bm25_backend_without_keyword_search_flag(self, monkeypatch):
        captured: Dict[str, Any] = {}

        def fake_run_evaluation(**kwargs: Any) -> None:
            captured.update(kwargs)

        monkeypatch.setattr(evaluate_cli_mod, "_run_evaluation", fake_run_evaluation)

        result = CliRunner().invoke(
            evaluate_app,
            [
                "agentic-retrieval",
                "--dataset-name",
                "bright/biology",
                "--llm-model",
                "dummy/model",
                "--backend",
                "bm25",
                "--query-ids",
                "0-0",
            ],
        )

        assert result.exit_code == 0, result.output
        pipeline = captured["pipeline"]
        assert pipeline.backend == "bm25"
        assert pipeline.enable_keyword_search is False
        assert captured["pipeline_args_for_output"]["backend"] == "bm25"
        assert captured["pipeline_args_for_output"]["enable_keyword_search"] is True

    def test_cli_accepts_bm25_backend_and_folds_keyword_args(self, monkeypatch):
        captured: Dict[str, Any] = {}

        def fake_run_evaluation(**kwargs: Any) -> None:
            captured.update(kwargs)

        monkeypatch.setattr(evaluate_cli_mod, "_run_evaluation", fake_run_evaluation)

        result = self._invoke("--backend", "bm25", "--keyword-search-args", '{"k1": 16, "b": 1}')

        assert result.exit_code == 0, result.output
        pipeline = captured["pipeline"]
        assert pipeline.backend == "bm25"
        assert pipeline.enable_keyword_search is False
        assert pipeline._backend_kwargs["k1"] == 16
        assert pipeline._backend_kwargs["b"] == 1
        assert captured["pipeline_args_for_output"]["backend"] == "bm25"
        assert captured["pipeline_args_for_output"]["enable_keyword_search"] is True
        assert captured["pipeline_args_for_output"]["keyword_search_args"] is None
        assert captured["pipeline_args_for_output"]["k1"] == 16
        assert captured["pipeline_args_for_output"]["b"] == 1

    def test_errors_for_hybrid_backend(self):
        result = self._invoke("--backend", "hybrid")
        assert result.exit_code == 1
        combined = (result.stdout or "") + (result.stderr or "")
        assert "ERROR: --enable-keyword-search is incompatible" in combined
        assert "cannot use BM25 both inside hybrid" in combined

    def test_cli_keeps_dense_backend_and_enables_side_keyword_tool(self, monkeypatch):
        captured: Dict[str, Any] = {}

        def fake_run_evaluation(**kwargs: Any) -> None:
            captured.update(kwargs)

        monkeypatch.setattr(agentic_mod.torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(evaluate_cli_mod, "_run_evaluation", fake_run_evaluation)

        result = self._invoke(
            "--backend",
            "qwen3-embedding-0.6b",
            "--keyword-search-args",
            '{"k1": 0.9, "b": 0.4}',
        )

        assert result.exit_code == 0, result.output
        pipeline = captured["pipeline"]
        assert pipeline.backend == "qwen3-embedding-0.6b"
        assert pipeline.enable_keyword_search is True
        assert pipeline._keyword_search_overrides == {"k1": 0.9, "b": 0.4}
        assert captured["pipeline_args_for_output"]["backend"] == "qwen3-embedding-0.6b"
        assert captured["pipeline_args_for_output"]["enable_keyword_search"] is True

    def test_constructor_accepts_bm25_without_keyword_search_flag(self):
        pipeline = AgenticRetrievalPipeline(
            backend="bm25",
            llm_model="dummy/model",
            keyword_search_args={"k1": 16, "b": 1},
        )

        assert pipeline.backend == "bm25"
        assert pipeline.enable_keyword_search is False
        assert pipeline._backend_kwargs["k1"] == 16
        assert pipeline._backend_kwargs["b"] == 1
        assert pipeline._keyword_search_overrides == {}

    def test_constructor_folds_bm25_keyword_args_when_keyword_search_enabled(self):
        pipeline = AgenticRetrievalPipeline(
            backend="bm25",
            llm_model="dummy/model",
            enable_keyword_search=True,
            keyword_search_args={"k1": 16, "b": 1},
        )

        assert pipeline.backend == "bm25"
        assert pipeline.enable_keyword_search is False
        assert pipeline._backend_kwargs["k1"] == 16
        assert pipeline._backend_kwargs["b"] == 1
        assert pipeline._keyword_search_overrides == {}

    def test_constructor_rejects_conflicting_bm25_keyword_args(self):
        with pytest.raises(ValueError, match="keyword_search_args.k1 conflicts"):
            AgenticRetrievalPipeline(
                backend="bm25",
                llm_model="dummy/model",
                keyword_search_args={"k1": 16},
                k1=0.9,
            )

    def test_constructor_rejects_hybrid_side_keyword_tool(self):
        with pytest.raises(ValueError, match="hybrid already includes BM25"):
            AgenticRetrievalPipeline(
                backend="hybrid",
                llm_model="dummy/model",
                enable_keyword_search=True,
            )
