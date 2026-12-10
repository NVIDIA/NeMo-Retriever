# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Agentic retrieval pipeline: dense retrieval augmented with an LLM agent.

The agent iteratively refines results using tool calls (retrieve, think,
final_results).  The dense backend is selected via the ``backend`` parameter
and initialised through the shared :func:`init_backend` helper.
"""

from __future__ import annotations

import asyncio
import contextvars
import json
import os
import re
import sys
import time
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import torch
from dotenv import load_dotenv
from tqdm import tqdm
from vidore_benchmark.pipeline_evaluation.base_pipeline import BasePipeline

from retrieval_bench.nemo_agentic.agent import Agent, AnswerAgent
from retrieval_bench.nemo_agentic.configs import AgentConfig, LLMConfig
from retrieval_bench.nemo_agentic.context import (
    RerankerContextConfig,
    RerankerContextFormatter,
    RerankerContextMode,
    RetrieverContextConfig,
    RetrieverContextMode,
    default_rerank_instruction,
    get_current_global_query,
    get_current_reasoning,
    parse_retriever_context_mode,
    validate_reranker_context_config,
    validate_retriever_context_config,
)
from retrieval_bench.nemo_agentic.llm_handler import LLM, create_llm_client, is_error, normalize_messages_for_api
from retrieval_bench.nemo_agentic.tool_helpers import BaseTool, FinalResults, LogAnswer, RetrieveToolBase, ThinkTool
from retrieval_bench.pipeline_evaluation._preempt import (
    flush_streams,
    install_preempt_handlers,
    last_signal_name,
    preempt_requested,
)
from retrieval_bench.pipeline_evaluation.tracing import (
    _slugify,
    dataset_trace_dir,
    default_trace_run_name,
    write_query_trace,
    write_trace_file,
)
from retrieval_bench.pipelines.backends import (
    VALID_BACKENDS,
    _context_config_to_dict,
    backend_requires_cuda,
    infer_bright_task_key,
    init_backend,
)
from retrieval_bench.rerankers import VALID_RERANKERS, init_reranker
from retrieval_bench.usage_utils import (
    coerce_usage_to_dict,
    deep_merge_usage,
    deep_merge_usage_breakdown,
    get_current_usage_agent,
    merge_reranker_token_usage,
)

_CURRENT_QUERY_ID: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar(
    "nemo_agentic_current_query_id", default=None
)

# Mode-specific defaults for the main agent (resolved when the pipeline arg is left
# unset, so each mode gets a sensible prompt / end tool without hardcoding them).
_DEFAULT_PROMPT_BY_MODE = {"select": "02_v1.j2", "answer": "05_answer_lean_v1.j2"}
_DEFAULT_END_TOOL_BY_MODE = {"select": "final_results", "answer": "log_answer"}


def _format_rerank_query(
    formatter: Optional[RerankerContextFormatter],
    *,
    query: str,
    reasoning: Optional[str],
    global_query: Optional[str],
    reranker: Optional[Any] = None,
) -> str:
    """Compute the ``<Query>:`` body the reranker sees for one call.

    Returns the raw sub-query unchanged when ``formatter`` is ``None``. When
    a formatter is configured, let it materialize the body using the nested
    reranker prompt shape.
    """
    if formatter is None:
        return str(query)
    field_transformer = None
    if formatter.mode is not RerankerContextMode.NONE:
        maybe_transformer = getattr(reranker, "truncate_query_field", None)
        if callable(maybe_transformer):
            field_transformer = maybe_transformer
    return formatter.format_rerank_body(
        query=str(query),
        reasoning=reasoning,
        global_query=global_query,
        field_transformer=field_transformer,
    )


async def _arerank_without_context(
    reranker: Any,
    query: str,
    candidates: List[Dict[str, Any]],
    *,
    depth: int,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    kwargs = {}
    if bool(getattr(reranker, "supports_instruction_override", False)):
        kwargs["instruction_override"] = default_rerank_instruction(RerankerContextMode.NONE)
    return await reranker.arerank(query, candidates, depth=depth, **kwargs)


_PASSAGE_TRUNC_SUFFIX = " …[truncated]"
_QWEN_RERANKER_BACKEND_PREFIX = "qwen3-reranker-"


def _has_effective_exclusions(excluded_ids: Optional[Sequence[str]]) -> bool:
    return any(str(did) and str(did) != "N/A" for did in (excluded_ids or []))


def _is_qwen_reranker_backend(backend: Optional[str]) -> bool:
    return bool(backend) and str(backend).startswith(_QWEN_RERANKER_BACKEND_PREFIX)


def _encode_passage_tokens(model: str, text: str) -> List[int]:
    """Encode passage text with the agent LLM tokenizer."""
    import litellm

    return list(litellm.encode(model=str(model or ""), text=str(text)))


def _decode_passage_tokens(model: str, tokens: Sequence[int]) -> str:
    """Decode passage tokens with the agent LLM tokenizer."""
    import litellm

    return str(litellm.decode(model=str(model or ""), tokens=list(tokens), skip_special_tokens=True))


def _truncate_passage_text(text: str, max_passage_tokens: Optional[int], tokenizer_model: str) -> str:
    """Token-truncate ``text`` to at most ``max_passage_tokens`` agent-LLM tokens."""
    if not max_passage_tokens or max_passage_tokens <= 0:
        return text
    if not isinstance(text, str):
        return text
    token_ids = _encode_passage_tokens(tokenizer_model, text)
    if len(token_ids) <= int(max_passage_tokens):
        return text
    clipped = _decode_passage_tokens(tokenizer_model, token_ids[: int(max_passage_tokens)]).rstrip()
    return clipped + _PASSAGE_TRUNC_SUFFIX


class RetrieveTool(RetrieveToolBase):
    """
    Adapter tool wrapping a vidore-benchmark retriever singleton for the agent.

    Expects ``retriever.retrieve(query, return_markdown=True, excluded_ids=...)``
    to return ``(scores_dict, markdown_dict)``.

    If a ``reranker`` is provided, the tool rescores the top ``rerank_depth``
    retriever candidates before returning the truncated top-``effective_top_k``
    to the agent. This happens *inside every* tool call, before the
    ``retrieve_with_guarantees`` dedup logic, per design.

    ``max_passage_tokens`` is a separate pre-truncation cap for passage text
    before the reranker and agent LLM see it. Reranker prompt-length
    truncation still matches ``DenseRetrievalPipeline`` and is handled inside
    the reranker backend using that backend's tokenizer and ``max_length``.
    """

    def __init__(
        self,
        retriever: Any,
        excluded_ids: Optional[List[str]] = None,
        top_k: int = 20,
        *,
        reranker: Optional[Any] = None,
        rerank_depth: int = 100,
        reranker_formatter: Optional[RerankerContextFormatter] = None,
        max_passage_tokens: Optional[int] = None,
        passage_tokenizer_model: Optional[str] = None,
    ):
        self.retriever = retriever
        self.excluded_ids = excluded_ids or []
        self._default_top_k = int(top_k)
        self._reranker = reranker
        self._rerank_depth = int(rerank_depth)
        self._max_passage_tokens = int(max_passage_tokens) if max_passage_tokens else None
        self._passage_tokenizer_model = str(passage_tokenizer_model or "")
        # Optional per-call ``<Query>:`` body formatter for the reranker.
        # When set (and ``mode != NONE``), the reranker's query argument is
        # built from the LLM-issued sub-query + ambient reasoning/global-query
        # before invocation; otherwise the raw sub-query is forwarded
        # unchanged (the historical behavior).
        self._reranker_formatter = reranker_formatter
        # Per-tool-instance counters; consumed by the per-query trace.
        self.rerank_calls: int = 0
        self.rerank_total_pairs_scored: int = 0
        self.rerank_ms: float = 0.0
        # Per-tool-instance reranker token-usage accumulator. ``None``
        # means "no usable count yet"; the first non-None per-call
        # snapshot allocates a zero dict (see
        # ``merge_reranker_token_usage``). Rerankers that never report
        # counts leave this at ``None`` for the full query, which the
        # trace-builder forwards verbatim.
        self.rerank_token_usage: Optional[Dict[str, int]] = None

    def _spec(self) -> Dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": "retrieve",
                "description": "Search for documents related to a query using dense retrieval.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "The search query.",
                        },
                        "top_k": {
                            "type": "integer",
                            "description": "Number of documents to retrieve.",
                            "default": self._default_top_k,
                        },
                    },
                    "required": ["query"],
                },
            },
        }

    async def _acall(self, query: str, top_k: Optional[int] = None, **kwargs: Any) -> List[Dict[str, Any]]:
        force_context_none = bool(kwargs.pop("_force_context_none", False))
        effective_top_k = int(kwargs.pop("__art_top_k", top_k or self._default_top_k))

        # The LLM-facing tool exposes only ``query`` and ``top_k``; the
        # per-turn reasoning trace and the per-query global research question
        # travel ambiently via ContextVars set by ``Agent.next_step`` and
        # ``Agent.run_for_input``. Fetch them via the helper accessors and
        # forward them as ``**kwargs`` to the actual retriever function.
        # Retrievers that don't accept the extra kwargs (BM25, ColEmbed, ...)
        # fall through the ``TypeError`` branch below and continue to receive the
        # raw query unchanged. If exclusions are active, do not fall all the way
        # back to a signature that would ignore them.
        current_reasoning = get_current_reasoning()
        current_global_query = get_current_global_query()
        context_kwargs: Dict[str, Any] = {
            "reasoning": current_reasoning,
            "global_query": current_global_query,
        }
        if force_context_none:
            context_kwargs["_force_context_none"] = True

        try:
            scores, markdowns = self.retriever.retrieve(
                str(query),
                return_markdown=True,
                excluded_ids=self.excluded_ids,
                **context_kwargs,
            )
        except TypeError:
            try:
                scores, markdowns = self.retriever.retrieve(
                    str(query),
                    return_markdown=True,
                    excluded_ids=self.excluded_ids,
                )
            except TypeError as exc:
                if _has_effective_exclusions(self.excluded_ids):
                    raise RuntimeError(
                        "RetrieveTool retriever does not support excluded_ids; refusing to ignore exclusions."
                    ) from exc
                scores, markdowns = self.retriever.retrieve(str(query), return_markdown=True)

        results: List[Dict[str, Any]] = []
        for doc_id, score in scores.items():
            results.append(
                {
                    "id": str(doc_id),
                    "score": float(score),
                    "text": str(markdowns.get(doc_id, "")),
                }
            )
        results.sort(key=lambda x: x["score"], reverse=True)

        if self._reranker is not None and results:
            # Truncate to ``rerank_depth`` BEFORE invoking the reranker.
            # The reranker singletons return ``head + tail`` (reranked
            # top-``depth`` + unranked remainder with original retriever
            # scores). The subsequent ``results.sort(...)`` below would
            # pull any tail item whose retriever score exceeds the
            # reranker scores back into the top of the list -- silently
            # corrupting the agent's view of the top-K (see oneshot dense
            # pipeline for the same fix).
            results = results[: int(self._rerank_depth)]
            if self._max_passage_tokens:
                for r in results:
                    r["text"] = _truncate_passage_text(
                        r.get("text", ""), self._max_passage_tokens, self._passage_tokenizer_model
                    )
            # Build the reranker's ``<Query>:`` body. With no formatter this
            # is the raw LLM sub-query. A NONE formatter may apply a custom
            # query-only template; non-NONE formatters splice in reasoning /
            # global-query trace exactly the way the retriever does
            # internally (see ``HfDenseSingletonRetriever.retrieve``), so
            # the two stages see consistent query bodies.
            force_reranker_context_none = (
                force_context_none
                and self._reranker_formatter is not None
                and self._reranker_formatter.mode is not RerankerContextMode.NONE
            )
            rerank_query = _format_rerank_query(
                None if force_reranker_context_none else self._reranker_formatter,
                query=str(query),
                reasoning=current_reasoning,
                global_query=current_global_query,
                reranker=self._reranker,
            )
            t_rr0 = time.perf_counter()
            if force_reranker_context_none:
                results, stats = await _arerank_without_context(
                    self._reranker, rerank_query, results, depth=int(self._rerank_depth)
                )
            else:
                results, stats = await self._reranker.arerank(rerank_query, results, depth=int(self._rerank_depth))
            t_rr1 = time.perf_counter()
            self.rerank_calls += 1
            self.rerank_ms += (t_rr1 - t_rr0) * 1000.0
            self.rerank_total_pairs_scored += int(stats.get("pairs_scored", 0))
            # Per-call token-usage snapshot. ``None`` snapshots are no-ops
            # in ``merge_reranker_token_usage``, so this branch is safe for
            # every reranker backend.
            self.rerank_token_usage = merge_reranker_token_usage(
                self.rerank_token_usage, stats.get("token_usage", None)
            )
            # ``arerank`` is contract-bound to return sorted desc; sort again
            # defensively in case a backend skips the reorder when depth==0.
            results.sort(key=lambda x: x["score"], reverse=True)
        elif self._max_passage_tokens and results:
            for r in results[:effective_top_k]:
                r["text"] = _truncate_passage_text(
                    r.get("text", ""), self._max_passage_tokens, self._passage_tokenizer_model
                )
        return results[:effective_top_k]


class KeywordSearchTool(RetrieveToolBase):
    """
    BM25 lexical/keyword search tool exposed to the LLM alongside ``retrieve``.

    Behaves like ``RetrieveTool`` from the agent's perspective (it's a
    :class:`RetrieveToolBase`, so ``Agent.call_one_tool`` applies the same
    over-fetch / dedup / doc-tracking logic), but routes to the BM25 singleton
    instead of the configured dense retriever.

    When a ``reranker`` is provided (i.e. the user passed
    ``--reranker-backend``), BM25 candidates are re-scored by the same
    cross-encoder used for the dense ``retrieve`` tool, so both tools
    produce comparably-shaped score distributions. When no reranker is
    configured, raw BM25 scores are returned.

    Rationale: the LLM gets to choose between dense semantic search and pure
    lexical matching, which is empirically helpful for queries dominated by
    exact strings (named entities, identifiers, code symbols, error messages,
    long quoted phrases) that dense encoders blur away.
    """

    def __init__(
        self,
        retriever: Any,
        excluded_ids: Optional[List[str]] = None,
        top_k: int = 20,
        *,
        reranker: Optional[Any] = None,
        rerank_depth: int = 100,
        reranker_formatter: Optional[RerankerContextFormatter] = None,
        max_passage_tokens: Optional[int] = None,
        passage_tokenizer_model: Optional[str] = None,
    ):
        self.retriever = retriever
        self.excluded_ids = excluded_ids or []
        self._default_top_k = int(top_k)
        self._reranker = reranker
        self._rerank_depth = int(rerank_depth)
        self._max_passage_tokens = int(max_passage_tokens) if max_passage_tokens else None
        self._passage_tokenizer_model = str(passage_tokenizer_model or "")
        # Mirrors ``RetrieveTool``: optional ``<Query>:`` body formatter for
        # the reranker stage only. The BM25 query itself stays raw (rewriting
        # the lexical query with reasoning prose would defeat the
        # exact-token-match purpose of the tool); we only augment the body
        # the cross-encoder reranker sees on the second pass.
        self._reranker_formatter = reranker_formatter
        # Per-tool-instance counters; ``AgenticRetrievalPipeline`` reads
        # these into the per-query trace alongside the dense tool's counters.
        self.rerank_calls: int = 0
        self.rerank_total_pairs_scored: int = 0
        self.rerank_ms: float = 0.0
        # Same per-tool accumulator as ``RetrieveTool``. ``None`` until a
        # reranker emits a non-None ``token_usage`` snapshot.
        self.rerank_token_usage: Optional[Dict[str, int]] = None

    def _spec(self) -> Dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": "keyword_search",
                "description": (
                    "Lexical / keyword search powered by BM25. Use keyword-style "
                    "queries when exact strings matter: named entities, proper "
                    "nouns, product/version names, code identifiers, function "
                    "names, error messages, long quoted phrases, rare technical "
                    "terms, and acronyms. Keep important exact terms verbatim and "
                    "try multiple lexical angles to maximize recall."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": (
                                "Keyword-style search query. Keep important "
                                "exact terms verbatim; avoid rephrasing them."
                            ),
                        },
                        "top_k": {
                            "type": "integer",
                            "description": "Number of documents to return.",
                            "default": self._default_top_k,
                        },
                    },
                    "required": ["query"],
                },
            },
        }

    async def _acall(self, query: str, top_k: Optional[int] = None, **kwargs: Any) -> List[Dict[str, Any]]:
        force_context_none = bool(kwargs.pop("_force_context_none", False))
        effective_top_k = int(kwargs.pop("__art_top_k", top_k or self._default_top_k))

        # BM25 singleton doesn't accept ``reasoning`` / ``global_query`` kwargs;
        # the ``TypeError`` fallback keeps older retrievers usable only when no
        # effective exclusions would be dropped.
        try:
            scores, markdowns = self.retriever.retrieve(
                str(query),
                return_markdown=True,
                excluded_ids=self.excluded_ids,
            )
        except TypeError as exc:
            if _has_effective_exclusions(self.excluded_ids):
                raise RuntimeError(
                    "KeywordSearchTool retriever does not support excluded_ids; refusing to ignore exclusions."
                ) from exc
            scores, markdowns = self.retriever.retrieve(str(query), return_markdown=True)

        results: List[Dict[str, Any]] = []
        for doc_id, score in scores.items():
            results.append(
                {
                    "id": str(doc_id),
                    "score": float(score),
                    "text": str(markdowns.get(doc_id, "")),
                }
            )
        results.sort(key=lambda x: x["score"], reverse=True)

        if self._reranker is not None and results:
            # Truncate to ``rerank_depth`` BEFORE invoking the reranker, for
            # the same reason ``RetrieveTool._acall`` does: reranker
            # singletons return ``head + tail`` (reranked top-``depth`` +
            # unranked remainder still carrying the original BM25 scores).
            # BM25's raw score range (often 5-30) dwarfs cross-encoder
            # sigmoid scores in [0, 1], so any tail leaked through would
            # outsort the entire reranked head when trec_eval sorts by
            # score, silently corrupting recall@k.
            results = results[: int(self._rerank_depth)]
            if self._max_passage_tokens:
                for r in results:
                    r["text"] = _truncate_passage_text(
                        r.get("text", ""), self._max_passage_tokens, self._passage_tokenizer_model
                    )
            t_rr0 = time.perf_counter()
            # BM25's keyword query above was kept raw on purpose (rewriting
            # BM25 inputs would defeat the lexical-match purpose of the
            # tool). The reranker stage, however, IS a semantic cross-encoder,
            # so we apply the same ``<Query>:`` body augmentation as the dense
            # ``RetrieveTool`` when a non-NONE reranker context formatter is
            # configured.
            force_reranker_context_none = (
                force_context_none
                and self._reranker_formatter is not None
                and self._reranker_formatter.mode is not RerankerContextMode.NONE
            )
            rerank_query = _format_rerank_query(
                None if force_reranker_context_none else self._reranker_formatter,
                query=str(query),
                reasoning=get_current_reasoning(),
                global_query=get_current_global_query(),
                reranker=self._reranker,
            )
            if force_reranker_context_none:
                results, stats = await _arerank_without_context(
                    self._reranker, rerank_query, results, depth=int(self._rerank_depth)
                )
            else:
                results, stats = await self._reranker.arerank(rerank_query, results, depth=int(self._rerank_depth))
            t_rr1 = time.perf_counter()
            self.rerank_calls += 1
            self.rerank_ms += (t_rr1 - t_rr0) * 1000.0
            self.rerank_total_pairs_scored += int(stats.get("pairs_scored", 0))
            # Mirror ``RetrieveTool``: per-call token-usage snapshot
            # folded into the tool-local accumulator. ``None`` snapshots
            # are no-ops, so this is safe for every backend.
            self.rerank_token_usage = merge_reranker_token_usage(
                self.rerank_token_usage, stats.get("token_usage", None)
            )
            results.sort(key=lambda x: x["score"], reverse=True)
        elif self._max_passage_tokens and results:
            for r in results[:effective_top_k]:
                r["text"] = _truncate_passage_text(
                    r.get("text", ""), self._max_passage_tokens, self._passage_tokenizer_model
                )

        return results[:effective_top_k]


# ---------------------------------------------------------------------------
# Result extraction helpers
# ---------------------------------------------------------------------------


def extract_final_doc_ids(output_artifacts: Dict[str, Any], *, final_top_k: int = 10) -> Tuple[List[str], str]:
    """
    Extract the agent's final ranked doc ids with structured fallbacks.

    Fallback order:
      1) ``final_results`` tool-call args  (primary)
      2) ``top{final_top_k}_selection_result``  (secondary)
      3) ``rrf_scores``                    (tertiary)
    """
    traj = output_artifacts.get("agent_trajectories", []) or []
    for msg in reversed(traj):
        for tc in msg.get("tool_calls", []) or []:
            fn = tc.get("function", {}) or {}
            if fn.get("name") != "final_results":
                continue
            args = fn.get("arguments")
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except Exception:
                    args = None
            if isinstance(args, dict):
                doc_ids = args.get("doc_ids")
                if isinstance(doc_ids, list) and all(isinstance(i, str) for i in doc_ids):
                    return list(doc_ids), "final_results"

    sel = output_artifacts.get(f"top{int(final_top_k)}_selection_result", None)
    if isinstance(sel, dict):
        doc_ids = sel.get("doc_ids")
        if isinstance(doc_ids, list) and doc_ids and all(isinstance(i, str) for i in doc_ids):
            return list(doc_ids)[: int(final_top_k)], "selection_agent"
    if isinstance(sel, list) and sel and all(isinstance(i, str) for i in sel):
        return list(sel)[: int(final_top_k)], "selection_agent"

    rrf_scores = output_artifacts.get("rrf_scores", None)
    if isinstance(rrf_scores, dict) and rrf_scores:
        try:
            sorted_ids = sorted(rrf_scores, key=rrf_scores.get, reverse=True)
            return [str(i) for i in sorted_ids[: int(final_top_k)]], "rrf"
        except Exception:
            pass

    return [], "none"


def extract_agent_error(output_artifacts: Dict[str, Any]) -> Optional[str]:
    """Return the terminal agent error, if the main agent ended in one."""
    traj = output_artifacts.get("agent_trajectories", []) or []
    if not isinstance(traj, list) or not traj:
        return None

    last = traj[-1]
    if not isinstance(last, dict) or last.get("role") != "agent_error":
        return None

    content = last.get("content", None)
    if isinstance(content, str) and content.strip():
        return content.strip()
    return None


# ---------------------------------------------------------------------------
# LLM usage-tracking wrapper
# ---------------------------------------------------------------------------


def _wrap_llm_for_usage_tracking(llm: LLM) -> LLM:
    """Install a wrapper around ``llm.acompletion`` that aggregates ``usage``.

    ``llm._per_query_usage_breakdown[qid][agent_name]`` and
    ``llm._accumulated_usage_breakdown[agent_name]`` are deep-merged with
    :func:`retrieval_bench.usage_utils.deep_merge_usage`, which preserves the
    full nested LiteLLM ``usage`` schema (including
    ``cache_creation_input_tokens``, ``cache_read_input_tokens`` and nested
    ``*_tokens_details`` dicts). A separate total can be derived by summing the
    agent buckets; persisted traces/results use the agent-keyed breakdown as
    the canonical schema.
    """
    llm._accumulated_usage_breakdown = {}  # type: ignore[attr-defined]
    llm._per_query_usage_breakdown = {}  # type: ignore[attr-defined]
    _original_acompletion = llm.acompletion

    async def _tracked_acompletion(*args: Any, **kwargs: Any) -> Any:
        if "messages" in kwargs:
            kwargs["messages"] = normalize_messages_for_api(kwargs["messages"])
        elif args:
            args_list = list(args)
            if isinstance(args_list[0], list):
                args_list[0] = normalize_messages_for_api(args_list[0])
            args = tuple(args_list)

        resp = await _original_acompletion(*args, **kwargs)

        model_resp = resp
        if isinstance(resp, dict) and "response" in resp:
            model_resp = resp.get("response")

        usage_dict = coerce_usage_to_dict(getattr(model_resp, "usage", None))
        if usage_dict is not None:
            agent_name = get_current_usage_agent() or "unknown_agent"
            accumulated_breakdown = llm._accumulated_usage_breakdown  # type: ignore[attr-defined]
            agent_acc = accumulated_breakdown.get(agent_name)
            if not isinstance(agent_acc, dict):
                agent_acc = {}
                accumulated_breakdown[agent_name] = agent_acc
            deep_merge_usage(agent_acc, usage_dict)

            qid = _CURRENT_QUERY_ID.get()
            if qid:
                per_q = llm._per_query_usage_breakdown.get(qid)  # type: ignore[attr-defined]
                if not isinstance(per_q, dict):
                    per_q = {}
                    llm._per_query_usage_breakdown[qid] = per_q  # type: ignore[attr-defined]
                deep_merge_usage_breakdown(per_q, {agent_name: usage_dict})
        return resp

    llm.acompletion = _tracked_acompletion  # type: ignore[assignment]
    return llm


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------


class AgenticRetrievalPipeline(BasePipeline):
    """
    Retrieval augmented with an LLM agent that iteratively refines results.

    The ``backend`` parameter selects which retriever runs underneath.
    Additional backend-specific overrides can be passed via ``**backend_kwargs``.
    """

    def __init__(
        self,
        *,
        backend: Optional[str],
        retriever_top_k: int = 500,
        # Optional reranker
        reranker_backend: Optional[str] = None,
        rerank_depth: int = 100,
        reranker_args: Optional[Dict[str, Any]] = None,
        # Shared per-passage token budget for retrieved text. Applied before
        # reranking so the reranker and agent LLM see the same passage prefix.
        # Requires a tokenizer from the reranker/retriever stack; no
        # whitespace-token approximation is used.
        max_passage_tokens: Optional[int] = None,
        # Agent / LLM knobs
        num_concurrent: int = 1,
        llm_model: str,
        api_key: str = "os.environ/OPENAI_API_KEY",
        base_url: Optional[str] = "os.environ/OPENAI_BASE_URL",
        api_version: Optional[str] = None,
        reasoning_effort: str = "high",
        thinking: Optional[Dict[str, Any]] = None,
        max_completion_tokens: Optional[int] = None,
        cache_control: Optional[Dict[str, Any]] = None,
        prompt_cache_key: Optional[str] = None,
        prompt_cache_retention: Optional[str] = None,
        drop_params: bool = True,
        allowed_openai_params: Optional[List[str]] = None,
        # New default: agentic per-step JSON logs land under the unified
        # ``logs/<run>/<dataset>/steps/`` tree (see
        # :func:`retrieval_bench.nemo_agentic.agent.Agent.get_llm_raw_io_subdir`).
        raw_log_pardir: str = "logs",
        verbose_log_pardir: Optional[str] = None,
        instant_log: bool = False,
        strict_error_handling: bool = False,
        target_top_k: int = 10,
        max_steps: int = 200,
        main_agent_only: bool = False,
        selection_topk_list: Optional[List[int]] = None,
        # Objective of the main agent: "select" (default, legacy) researches and then
        # selects the top-k docs via `final_results`; "answer" researches and then
        # writes the final answer inline via `log_answer` (see `AnswerAgent`). The
        # mode picks default `system_prompt` / `end_tool` values below; both stay
        # overridable via --pipeline-args.
        agent_mode: str = "select",
        system_prompt: Optional[str] = None,
        end_tool: Optional[str] = None,
        # `with_results` (legacy default) seeds the first turn with an initial
        # retrieve; `simple` starts blind so the agent must retrieve itself (useful
        # in answer mode to force active retrieval).
        user_msg_type: Optional[str] = None,
        # When False, the end tool (`final_results` / `log_answer`) drops its
        # required `message` argument. None keeps the AgentConfig default (True).
        end_tool_with_msg: Optional[bool] = None,
        retriever_device: str = "cuda",
        reranker_device: str = "cuda",
        # When True, removes the ``ThinkTool`` from BOTH the main retrieve
        # agent's tool map and the ``SelectionAgent``'s tool map. The tool
        # produces no new information (it just logs a thought) and is
        # entirely redundant with native reasoning paths -- Anthropic's
        # ``thinking_blocks`` and OpenAI/NVIDIA's ``reasoning_effort`` /
        # ``reasoning_content`` already give the model a private scratchpad.
        # Reduces prompt token bloat (~200 tokens of tool spec per turn) and
        # eliminates the redundant ~1-5 extra LLM round-trips per query that
        # Anthropic models otherwise spend invoking ``think`` in addition to
        # their native extended-thinking pass.
        disable_think: bool = False,
        # ------------------------------------------------------------------
        # AgentIR-style retrieval context. Retriever context intentionally
        # supports only NONE and REASONING. The GLOBAL_QUERY/BOTH surfaces are
        # reranker-only so retrieval baselines do not gain new prompt modes.
        retriever_context_mode: Union[RetrieverContextMode, str] = RetrieverContextMode.NONE,
        retriever_context_instruction: Optional[str] = None,
        retriever_context_body_template: Optional[str] = None,
        retriever_empty_reasoning_policy: str = "substitute",
        retriever_empty_reasoning_placeholder: str = "Empty",
        # Reranker-side AgentIR context. Symmetric with the retriever flags:
        # ``reranker_context_mode`` selects how the reranker's ``<Query>:``
        # body is built (NONE = query-only, REASONING/GLOBAL_QUERY/BOTH =
        # splice in the ambient reasoning trace and/or global research
        # question). ``reranker_context_instruction`` overrides the
        # ``<Instruct>:`` line of the reranker prompt (Qwen3-Reranker only;
        # other backends don't expose an Instruct surface). Non-NONE modes
        # use reranker-specific defaults that match the contextual Qwen
        # reranker training prompts.
        reranker_context_mode: Union[RerankerContextMode, str] = RerankerContextMode.NONE,
        reranker_context_instruction: Optional[str] = None,
        reranker_context_body_template: Optional[str] = None,
        reranker_empty_reasoning_policy: str = "substitute",
        reranker_empty_reasoning_placeholder: str = "Empty",
        reranker_empty_global_query_placeholder: str = "",
        # Expose a BM25 lexical search tool to the LLM. With dense backends,
        # this is a second side tool alongside the primary ``retrieve`` tool.
        # With ``backend="bm25"``, BM25 is already the primary
        # ``keyword_search`` tool, so ``keyword_search_args`` are folded into
        # the primary backend kwargs instead of creating a duplicate side tool.
        # ``backend="hybrid"`` already contains a BM25 arm and cannot also
        # expose that BM25 arm as a separate keyword tool.
        enable_keyword_search: bool = False,
        keyword_search_args: Optional[Dict[str, Any]] = None,
        # All remaining kwargs are forwarded as backend overrides.
        **backend_kwargs: Any,
    ) -> None:
        load_dotenv()

        backend = str(backend or "").strip()
        if not backend and enable_keyword_search:
            backend = "bm25"
        if backend not in VALID_BACKENDS:
            raise ValueError(f"Unknown backend {backend!r}. Must be one of: {', '.join(sorted(VALID_BACKENDS))}")
        if enable_keyword_search and backend == "hybrid":
            raise ValueError(
                "enable_keyword_search is incompatible with backend='hybrid': hybrid already includes BM25 in the "
                "primary retrieve tool, so BM25 cannot also be exposed as a separate keyword_search tool."
            )
        if reranker_backend is not None and reranker_backend not in VALID_RERANKERS:
            raise ValueError(
                f"Unknown reranker backend {reranker_backend!r}. Must be one of: {', '.join(sorted(VALID_RERANKERS))}"
            )
        if "use_direct_openai_sdk" in backend_kwargs:
            raise ValueError("use_direct_openai_sdk was removed; LiteLLM is the only supported LLM client.")
        self.backend = backend
        self.model_id = backend
        self.retriever_top_k = int(retriever_top_k)
        self.num_concurrent = max(1, int(num_concurrent))
        self._backend_kwargs = dict(backend_kwargs)
        if backend == "bm25":
            for key, value in dict(keyword_search_args or {}).items():
                if key in self._backend_kwargs and self._backend_kwargs[key] != value:
                    raise ValueError(
                        f"keyword_search_args.{key} conflicts with backend override {key} for BM25 primary backend."
                    )
                self._backend_kwargs[key] = value
            keyword_search_args = None
            enable_keyword_search = False
        self._dataset_name = None
        self.verbose_log_pardir = verbose_log_pardir

        # Build a ``RetrieverContextConfig`` from the retriever_context_* kwargs and
        # surface it through ``_backend_kwargs["context_config"]`` so the
        # standard ``init_backend(..., overrides=...)`` pipeline picks it up
        # at retriever-init time without any new wiring. If the user already
        # threaded ``context_config`` through ``--pipeline-args`` (e.g. for
        # backends that we plumb in later) we leave that intact.
        retriever_context_mode_norm = parse_retriever_context_mode(retriever_context_mode)
        if (
            retriever_context_mode_norm is not RetrieverContextMode.NONE
            or retriever_context_instruction is not None
            or retriever_context_body_template is not None
        ):
            if "context_config" in self._backend_kwargs and (self._backend_kwargs["context_config"] is not None):
                raise ValueError(
                    "Conflicting retriever context configuration: pass either "
                    "the dedicated --retriever-context-* kwargs OR "
                    "--pipeline-args context_config=..., not both."
                )
            self._backend_kwargs["context_config"] = validate_retriever_context_config(
                RetrieverContextConfig(
                    mode=retriever_context_mode_norm,
                    instruction=retriever_context_instruction,
                    body_template=retriever_context_body_template,
                    empty_reasoning_policy=retriever_empty_reasoning_policy,
                    empty_reasoning_placeholder=retriever_empty_reasoning_placeholder,
                )
            )
        self._retriever_context_mode = retriever_context_mode_norm

        # Reranker-side context plumbing. Build a ``RerankerContextConfig`` whenever
        # the user opted into any non-default knob (mode, instruction, or
        # body template). This context surface is Qwen-only: the contextual
        # body templates and ``<Instruct>:`` overrides are part of the Qwen
        # reranker prompt contract, not Nemotron reranker behavior.
        # At ``index()`` time we materialize a paired
        # ``RerankerContextFormatter`` for per-call ``<Query>:`` body augmentation
        # and forward the formatter's ``resolved_rerank_instruction()`` to the
        # reranker singleton via ``--reranker-args instruction=...`` so the
        # ``<Instruct>:`` line of the prompt template matches the body.
        reranker_context_mode_norm = RerankerContextMode.parse(reranker_context_mode)
        reranker_context_requested = (
            reranker_context_mode_norm is not RerankerContextMode.NONE
            or reranker_context_instruction is not None
            or reranker_context_body_template is not None
            or reranker_empty_reasoning_policy != "substitute"
            or reranker_empty_reasoning_placeholder != "Empty"
            or reranker_empty_global_query_placeholder != ""
        )
        if reranker_context_requested:
            if not _is_qwen_reranker_backend(reranker_backend):
                raise ValueError(
                    "reranker_context_* options are only supported for qwen3-reranker-* backends; "
                    f"got reranker_backend={reranker_backend!r}."
                )
            self._reranker_context_config: Optional[RerankerContextConfig] = validate_reranker_context_config(
                RerankerContextConfig(
                    mode=reranker_context_mode_norm,
                    instruction=reranker_context_instruction,
                    body_template=reranker_context_body_template,
                    empty_reasoning_policy=reranker_empty_reasoning_policy,
                    empty_reasoning_placeholder=reranker_empty_reasoning_placeholder,
                    empty_global_query_placeholder=reranker_empty_global_query_placeholder,
                )
            )
        else:
            self._reranker_context_config = None
        # Built lazily in ``index()`` once we know which reranker backend
        # accepts an Instruct override. ``None`` => historical raw-query
        # behavior, matching ``RerankerContextMode.NONE``.
        self._reranker_formatter: Optional[RerankerContextFormatter] = None

        self.reranker_backend: Optional[str] = reranker_backend
        self.rerank_depth = int(rerank_depth)
        self._reranker_overrides = dict(reranker_args or {})
        self._max_passage_tokens: Optional[int] = int(max_passage_tokens) if max_passage_tokens else None
        # Reject conflicting reranker-instruction sources up-front. Same
        # rule the retriever uses for ``context_config`` vs. ``--pipeline-args``.
        if (
            self._reranker_context_config is not None
            and self._reranker_context_config.instruction is not None
            and "instruction" in self._reranker_overrides
            and self._reranker_overrides["instruction"] is not None
        ):
            raise ValueError(
                "Conflicting reranker instruction sources: pass either "
                "--reranker-context-instruction OR --reranker-args "
                "'{\"instruction\": ...}', not both."
            )
        # Devices for the two stages. Pass distinct values (e.g. ``cuda:0``
        # / ``cuda:1``) to fan the retriever and reranker out onto separate
        # GPUs; both default to ``"cuda"`` for legacy colocated behavior.
        self._retriever_device = str(retriever_device)
        self._reranker_device = str(reranker_device)
        # Populated in ``index()`` when a reranker is configured. ``None``
        # signals "no rerank" to the tracing layer and CLI.
        self.reranker_model_id: Optional[str] = None
        self._reranker: Optional[Any] = None
        self._reranker_init_info: Optional[Dict[str, Any]] = None

        # Optional BM25 keyword-search side-tool. ``_keyword_retriever`` is
        # the bm25s singleton reference returned by ``init_backend("bm25",
        # ...)`` in :meth:`index`; ``_keyword_search_init_info`` carries its
        # effective model_id and (k1, b) hyperparams for the trace layer.
        # ``None`` when disabled.
        self.enable_keyword_search = bool(enable_keyword_search)
        self._keyword_search_overrides: Dict[str, Any] = dict(keyword_search_args or {})
        self._keyword_retriever: Optional[Any] = None
        self._keyword_search_init_info: Optional[Dict[str, Any]] = None
        self.keyword_search_model_id: Optional[str] = None

        # Resolve os.environ/... convention for base_url.
        if base_url and str(base_url).strip().startswith("os.environ/"):
            env_var = str(base_url).strip().removeprefix("os.environ/")
            base_url = os.environ.get(env_var, None)

        if selection_topk_list is not None:
            selection_topk_list = list(selection_topk_list)

        agent_mode = str(agent_mode)
        if agent_mode not in _DEFAULT_PROMPT_BY_MODE:
            raise ValueError(
                f"Unknown agent_mode {agent_mode!r}. Must be one of: {', '.join(sorted(_DEFAULT_PROMPT_BY_MODE))}"
            )
        self.agent_mode = agent_mode
        # Resolve mode-specific defaults only when the caller left them unset, so both
        # the prompt and the end tool stay overridable via --pipeline-args.
        if system_prompt is None:
            system_prompt = _DEFAULT_PROMPT_BY_MODE[agent_mode]
        if end_tool is None:
            end_tool = _DEFAULT_END_TOOL_BY_MODE[agent_mode]
        if user_msg_type is None:
            user_msg_type = AgentConfig.model_fields["user_msg_type"].default

        _agent_config_kw: Dict[str, Any] = {}
        if end_tool_with_msg is not None:
            _agent_config_kw["end_tool_with_msg"] = bool(end_tool_with_msg)

        self._agent_config = AgentConfig(
            system_prompt=str(system_prompt),
            agent_mode=agent_mode,
            end_tool=str(end_tool),
            user_msg_type=str(user_msg_type),
            target_top_k=int(target_top_k),
            max_steps=int(max_steps),
            main_agent_only=bool(main_agent_only),
            selection_topk_list=selection_topk_list,
            disable_think=bool(disable_think),
            **_agent_config_kw,
        )
        self._llm_config = LLMConfig(
            model=str(llm_model),
            api_key=str(api_key),
            base_url=str(base_url) if base_url else None,
            api_version=str(api_version) if api_version else None,
            reasoning_effort=str(reasoning_effort),
            thinking=dict(thinking) if isinstance(thinking, dict) else None,
            max_completion_tokens=max_completion_tokens,
            cache_control=dict(cache_control) if isinstance(cache_control, dict) else None,
            prompt_cache_key=str(prompt_cache_key) if prompt_cache_key else None,
            prompt_cache_retention=str(prompt_cache_retention) if prompt_cache_retention else None,
            raw_log_pardir=str(raw_log_pardir),
            instant_log=bool(instant_log),
            strict_error_handling=bool(strict_error_handling),
            drop_params=bool(drop_params),
            allowed_openai_params=list(allowed_openai_params) if allowed_openai_params else None,
        )

        self.llm_model = self._llm_config.model

        needs_gpu = backend_requires_cuda(backend, self._backend_kwargs) or reranker_backend is not None
        if needs_gpu and not torch.cuda.is_available():
            print("Error: CUDA is not available. This pipeline requires a GPU.")
            sys.exit(1)

    @property
    def dataset_name(self):
        return self._dataset_name

    @dataset_name.setter
    def dataset_name(self, value: str):
        self._dataset_name = value

    # -----------------------------------------------------------------------
    # Async query loop
    # -----------------------------------------------------------------------

    @staticmethod
    def _summarize_preflight_error(error: Exception, model: str, base_url: Optional[str]) -> str:
        raw = re.sub(r"\s+", " ", str(error)).strip()
        hint_parts: List[str] = []

        low = raw.lower()
        if "notfound" in low or "404" in low:
            hint_parts.append("model not found for this endpoint/provider")
        elif "unauthorized" in low or "401" in low or "invalid api key" in low:
            hint_parts.append("authentication failed (check API key)")
        elif "forbidden" in low or "403" in low:
            hint_parts.append("access denied for this model/key")

        if str(model).startswith("unknown/"):
            hint_parts.append("model id starts with 'unknown/' (provider prefix likely incorrect)")

        hint = ""
        if hint_parts:
            hint = " Hint: " + "; ".join(hint_parts) + "."

        return (
            f"LLM preflight check failed before evaluation. model={model!r}, base_url={base_url!r}.{hint} Error: {raw}"
        )

    async def _validate_llm_preflight(self, llm: LLM) -> None:
        """
        Run a lightweight LLM call before processing the full dataset.

        This prevents confusing per-query fallback behavior when the endpoint/model
        is misconfigured (e.g. model not found, invalid base URL, bad API key).
        """
        probe_messages = [
            {
                "role": "user",
                "content": "Health check: reply with OK.",
            }
        ]

        probe_max_completion_tokens = 8
        thinking_cfg = getattr(self._llm_config, "thinking", None)
        if isinstance(thinking_cfg, dict):
            budget_tokens = thinking_cfg.get("budget_tokens", None)
            if isinstance(budget_tokens, int) and budget_tokens > 0:
                # Some providers require max tokens >= thinking budget.
                probe_max_completion_tokens = max(probe_max_completion_tokens, int(budget_tokens) + 32)

        try:
            response = await llm.acompletion(
                messages=probe_messages,
                tools=None,
                max_completion_tokens=probe_max_completion_tokens,
                num_retries=0,
            )
        except Exception as e:
            raise RuntimeError(
                self._summarize_preflight_error(
                    e, model=str(self._llm_config.model), base_url=self._llm_config.base_url
                )
            ) from e

        if is_error(response):
            # llm_handler returns string errors in non-strict mode.
            err = str(response).replace("LLMError:", "", 1).strip()
            raise RuntimeError(
                self._summarize_preflight_error(
                    RuntimeError(err), model=str(self._llm_config.model), base_url=self._llm_config.base_url
                )
            )

    async def _run_all_queries(
        self,
        *,
        query_ids: Sequence[str],
        queries: Sequence[str],
        llm: LLM,
        excluded_ids_by_query: Dict[str, List[str]],
        tracing_context: Optional[Dict[str, Any]],
    ) -> Tuple[Dict[str, Dict[str, float]], Dict[str, Dict[str, Any]], Dict[str, float]]:
        agent_config = self._agent_config
        final_top_k = int(agent_config.target_top_k or 10)

        results: Dict[str, Dict[str, float]] = {}
        per_query_trace: Dict[str, Dict[str, Any]] = {}
        per_query_ms: Dict[str, float] = {}
        total_queries = len(query_ids)
        completed = 0
        start_time = time.time()
        completed_lock = asyncio.Lock()
        sem = asyncio.Semaphore(max(1, int(getattr(self, "num_concurrent", 1) or 1)))

        # Cooperate with Slurm SIGUSR1 preemption: install preemption handlers
        # once so tasks not yet started can short-circuit if a preempt
        # arrives mid-gather. Already-running tasks finish their atomic
        # ``write_query_trace`` and then their replicas are skipped on the
        # next restart via the evaluator's trace cache.
        install_preempt_handlers()

        async def _process_query(q_idx: int, qid: str, query_text: Any) -> None:
            nonlocal completed
            # Cheap bail-out for tasks queued behind the semaphore when the
            # node is being yielded. Avoids burning an LLM round-trip we'll
            # have to redo on the next part anyway.
            if preempt_requested():
                return
            async with sem:
                if preempt_requested():
                    return
                excluded = excluded_ids_by_query.get(qid, []) or []

                t0 = time.perf_counter()

                trace_entry: Dict[str, Any] = {}
                trace_entry["query_text"] = str(query_text)
                trace_entry["llm_model"] = str(
                    getattr(self, "_llm_config", None).model if hasattr(self, "_llm_config") else ""
                )
                trace_entry["passage_max_tokens"] = self._max_passage_tokens

                keyword_tool: Optional[KeywordSearchTool] = None
                primary_retrieval_tool: RetrieveToolBase
                primary_tool_kwargs = {
                    "retriever": self._active_retriever,
                    "excluded_ids": list(excluded),
                    "top_k": int(agent_config.target_top_k or 20),
                    "reranker": self._reranker,
                    "rerank_depth": int(self.rerank_depth),
                    "reranker_formatter": self._reranker_formatter,
                    "max_passage_tokens": self._max_passage_tokens,
                    "passage_tokenizer_model": str(self._llm_config.model),
                }
                if self.backend == "bm25":
                    primary_retrieval_tool = KeywordSearchTool(**primary_tool_kwargs)
                    tool_map: Dict[str, BaseTool] = {primary_retrieval_tool.name: primary_retrieval_tool}
                else:
                    primary_retrieval_tool = RetrieveTool(**primary_tool_kwargs)
                    tool_map = {"retrieve": primary_retrieval_tool}

                if self._keyword_retriever is not None and self.backend != "bm25":
                    keyword_tool = KeywordSearchTool(
                        retriever=self._keyword_retriever,
                        excluded_ids=list(excluded),
                        top_k=int(agent_config.target_top_k or 20),
                        # Share the dense tool's reranker stack: when
                        # ``--reranker-backend`` is set, BM25 candidates get
                        # re-scored by the same cross-encoder so the LLM sees
                        # comparably-shaped score distributions from both
                        # tools. When no reranker was configured, ``None``
                        # disables the rerank step and raw BM25 scores are
                        # returned.
                        reranker=self._reranker,
                        rerank_depth=int(self.rerank_depth),
                        reranker_formatter=self._reranker_formatter,
                        max_passage_tokens=self._max_passage_tokens,
                        passage_tokenizer_model=str(self._llm_config.model),
                    )
                    tool_map[keyword_tool.name] = keyword_tool

                _endtool_kw: Dict[str, Any] = {}
                if not agent_config.end_tool_with_msg:
                    _endtool_kw["include_msg"] = False

                if agent_config.agent_mode == "answer":
                    # Answer mode: the agent ends by writing the answer itself (no top-k
                    # selection). `LogAnswer` is the end tool; discovered docs are reported
                    # via RRF in AnswerAgent.conclude_task.
                    log_answer_tool = LogAnswer(**_endtool_kw)
                    tool_map[log_answer_tool.name] = log_answer_tool
                    assert agent_config.end_tool == log_answer_tool.name
                else:
                    tk = (
                        int(agent_config.target_top_k)
                        if agent_config.enforce_top_k and agent_config.target_top_k
                        else None
                    )
                    tool_map["final_results"] = FinalResults(top_k=tk, **_endtool_kw)
                    assert agent_config.end_tool == tool_map["final_results"].name

                if not agent_config.disable_think:
                    think = ThinkTool(extended_relevance=agent_config.extended_relevance)
                    tool_map[think.name] = think

                log_run_name: Optional[str] = None
                log_dataset_dir: Optional[str] = None
                if isinstance(tracing_context, dict):
                    trn = tracing_context.get("trace_run_name", None)
                    if isinstance(trn, str) and trn.strip():
                        log_run_name = trn
                    ds_dir = tracing_context.get("dataset_dir", None)
                    if isinstance(ds_dir, str) and ds_dir.strip():
                        log_dataset_dir = ds_dir
                if log_run_name is None:
                    log_run_name = default_trace_run_name(self)
                if log_dataset_dir is None:
                    log_dataset_dir = dataset_trace_dir(str(self.dataset_name or "unknown_dataset"))
                dataset_tag = log_dataset_dir

                if self.verbose_log_pardir is not None and isinstance(tracing_context, dict):
                    _kw = dict(dataset_tag=None, log_run_name=None, log_dataset_dir=None)
                else:
                    _kw = dict(dataset_tag=dataset_tag, log_run_name=log_run_name, log_dataset_dir=log_dataset_dir)

                agent_cls = AnswerAgent if agent_config.agent_mode == "answer" else Agent
                agent = agent_cls(config=agent_config, llm=llm, tool_map=tool_map, session_id=qid, **_kw)

                doc_ids: List[str] = []
                output: Dict[str, Any] = {}
                source = "none"
                output: Dict[str, Any] = {}
                try:
                    if hasattr(llm, "_per_query_usage_breakdown"):
                        llm._per_query_usage_breakdown[str(qid)] = {}  # type: ignore[attr-defined]

                    token = _CURRENT_QUERY_ID.set(str(qid))
                    try:
                        output = await agent.run_for_input(
                            query=str(query_text),
                            exclude_docids=set(excluded),
                            task_info={"qid": str(qid)},
                        )
                    finally:
                        _CURRENT_QUERY_ID.reset(token)

                    doc_ids, source = extract_final_doc_ids(output, final_top_k=final_top_k)

                    if (
                        isinstance(output, dict)
                        and "generation_agent_result" in output
                        and isinstance(output["generation_agent_result"], dict)
                        and "answer" in output["generation_agent_result"]
                    ):
                        trace_entry["generated_answer"] = output["generation_agent_result"]["answer"]

                    trajectories = output.get("agent_trajectories", []) or []
                    trace_entry["trajectory_steps"] = len(trajectories)
                    trace_entry["llm_turns"] = sum(1 for m in trajectories if m.get("role") == "assistant")
                    trace_entry["retrieval_calls"] = sum(
                        1
                        for m in trajectories
                        for tc in (m.get("tool_calls") or [])
                        if (tc.get("function") or {}).get("name") == "retrieve"
                    )
                    trace_entry["keyword_search_calls"] = sum(
                        1
                        for m in trajectories
                        for tc in (m.get("tool_calls") or [])
                        if (tc.get("function") or {}).get("name") == "keyword_search"
                    )
                    trace_entry["result_source"] = source
                    trace_entry["rrf_used"] = source == "rrf"
                    trace_entry["selection_agent_ran"] = any(
                        isinstance(k, str) and k.startswith("top") and k.endswith("_selection_result")
                        for k in output.keys()
                    )
                    trace_entry["doc_ids"] = list(doc_ids)
                    retrieval_log = output.get("retrieval_log", []) if isinstance(output, dict) else []
                    trace_entry["num_retrieval_and_keyword_search_calls"] = (
                        int(len(retrieval_log)) if isinstance(retrieval_log, list) else 0
                    )
                    agent_extra = output.get("agent_extra_data", None) if isinstance(output, dict) else None
                    # Gate specifically on the ``query_rewriting`` key. The
                    # previous ``len(agent_extra) > 0`` check was a false
                    # positive whenever the agent recorded any other extra
                    # data (e.g. ``unknown_tool_calls``), wrongly flipping
                    # this flag to True for runs that did no rewriting.
                    trace_entry["query_rewriting_used"] = bool(
                        isinstance(agent_extra, dict)
                        and "query_rewriting" in agent_extra
                        and len(agent_extra["query_rewriting"]) > 0
                    )
                    # Surface the count of hallucinated tool names the agent
                    # tried to call so we can spot LLMs that struggle with
                    # the tool schema. 0 for well-behaved agents.
                    trace_entry["unknown_tool_calls"] = (
                        len(agent_extra.get("unknown_tool_calls", []) or []) if isinstance(agent_extra, dict) else 0
                    )
                    rrf_scores = output.get("rrf_scores", None) if isinstance(output, dict) else None
                    if isinstance(rrf_scores, dict) and rrf_scores:
                        try:
                            top_rrf_ids = sorted(rrf_scores, key=rrf_scores.get, reverse=True)[:final_top_k]
                            trace_entry["rrf_scores_summary"] = [str(i) for i in top_rrf_ids]
                        except Exception:
                            trace_entry["rrf_scores_summary"] = []
                    agent_error = extract_agent_error(output)
                    if agent_error is not None:
                        trace_entry["llm_error"] = agent_error
                    trace_entry["fallback_used"] = False
                except Exception as e:
                    try:
                        scores = self._active_retriever.retrieve(str(query_text), excluded_ids=list(excluded))
                    except TypeError:
                        scores = self._active_retriever.retrieve(str(query_text))
                    doc_ids = [str(i) for i in sorted(scores, key=scores.get, reverse=True)[:final_top_k]]
                    trace_entry["llm_error"] = f"{type(e).__name__}: {e}"
                    trace_entry["result_source"] = "retriever_fallback"
                    trace_entry["doc_ids"] = list(doc_ids)
                    trace_entry["fallback_used"] = True

                t1 = time.perf_counter()
                elapsed_ms = (t1 - t0) * 1000.0
                per_query_ms[qid] = float(elapsed_ms)

                # Canonical LLM usage shape: agent-keyed, full nested LiteLLM
                # ``response.usage`` buckets for this query. A total can be
                # derived by summing the buckets.
                per_q_usage_breakdown = (
                    getattr(llm, "_per_query_usage_breakdown", {}).get(str(qid), {}) or {}  # type: ignore[attr-defined]
                )
                trace_entry["token_usage"] = deepcopy(per_q_usage_breakdown or {})
                trace_entry["elapsed_ms"] = float(elapsed_ms)

                if self._reranker is not None:
                    # Aggregate rerank cost across both tools when both are
                    # active. ``keyword_tool`` reuses ``self._reranker``
                    # (cf. the ``KeywordSearchTool(...)`` construction
                    # above), so its counters are accounted for in the same
                    # ``rerank_*`` trace fields the dense tool populates.
                    kw_rr_calls = int(keyword_tool.rerank_calls) if keyword_tool is not None else 0
                    kw_rr_pairs = int(keyword_tool.rerank_total_pairs_scored) if keyword_tool is not None else 0
                    kw_rr_ms = float(keyword_tool.rerank_ms) if keyword_tool is not None else 0.0
                    trace_entry["rerank_calls"] = int(primary_retrieval_tool.rerank_calls) + kw_rr_calls
                    trace_entry["rerank_total_pairs_scored"] = (
                        int(primary_retrieval_tool.rerank_total_pairs_scored) + kw_rr_pairs
                    )
                    trace_entry["rerank_ms"] = float(primary_retrieval_tool.rerank_ms) + kw_rr_ms

                    # Combined reranker token-usage for this query.
                    # ``merge_reranker_token_usage`` no-ops on ``None``
                    # inputs, so we can safely fold whichever tool ran
                    # rerank. The result is:
                    #   - ``None`` -- reranker never reported counts
                    #     (or no rerank actually triggered);
                    #   - a flat dict per ``usage_utils`` -- otherwise.
                    combined_token_usage: Optional[Dict[str, int]] = None
                    combined_token_usage = merge_reranker_token_usage(
                        combined_token_usage, primary_retrieval_tool.rerank_token_usage
                    )
                    if keyword_tool is not None:
                        combined_token_usage = merge_reranker_token_usage(
                            combined_token_usage, keyword_tool.rerank_token_usage
                        )
                    trace_entry["reranker_token_usage"] = combined_token_usage

                run_for_q = {did: float(len(doc_ids) - rank) for rank, did in enumerate(doc_ids)}
                results[qid] = run_for_q
                per_query_trace[qid] = trace_entry

                if isinstance(tracing_context, dict):
                    try:
                        reranker_payload = dict(self._reranker_init_info) if self._reranker_init_info else None
                        trace_qid = str(qid)
                        trace_configs = tracing_context.get("trace_output_config_by_query", {})
                        trace_hashes = tracing_context.get("trace_output_config_hash_by_query", {})
                        write_query_trace(
                            traces_dir=str(tracing_context.get("traces_dir", "traces")),
                            trace_run_name=str(tracing_context.get("trace_run_name", "unnamed")),
                            dataset=str(tracing_context.get("dataset", self.dataset_name)),
                            dataset_dir=str(tracing_context.get("dataset_dir", str(self.dataset_name).split("/")[-1])),
                            query_id=str(qid),
                            pipeline_class=str(tracing_context.get("pipeline_class", self.__class__.__name__)),
                            model_id=str(tracing_context.get("model_id", "")),
                            retrieval_time_milliseconds=float(elapsed_ms),
                            run=dict(run_for_q),
                            split=str(tracing_context.get("split", "test")),
                            language=tracing_context.get("language", None),
                            query_ids_selector=tracing_context.get("query_ids_selector", None),
                            pipeline_trace=dict(trace_entry),
                            generated_answer=trace_entry.get("generated_answer", None),
                            reranker=reranker_payload,
                            trace_output_config=(
                                trace_configs.get(trace_qid) if isinstance(trace_configs, dict) else None
                            ),
                            trace_output_config_hash=(
                                trace_hashes.get(trace_qid) if isinstance(trace_hashes, dict) else None
                            ),
                        )
                        if self.verbose_log_pardir and isinstance(output, dict):
                            for k, v in output.items():
                                p = (
                                    Path(self.verbose_log_pardir)
                                    / _slugify(str(tracing_context.get("trace_run_name", "unnamed")))
                                    / _slugify(
                                        str(tracing_context.get("dataset_dir", str(self.dataset_name).split("/")[-1]))
                                    )
                                    / _slugify(k)
                                    / f"{_slugify(str(qid))}.json"
                                )
                                write_trace_file(path=p, payload={} if v is None else v)

                    except Exception as e:
                        print(f"WARNING: failed to write per-query trace for query_id={qid}: {type(e).__name__}: {e}")

                async with completed_lock:
                    completed += 1
                    if completed == 1 or completed % 10 == 0 or completed == total_queries:
                        print(
                            f"  Agent queries completed: {completed}/{total_queries}"
                            f" (concurrency={self.num_concurrent})"
                        )
                        print(
                            tqdm.format_meter(
                                n=completed,
                                total=total_queries,
                                elapsed=time.time() - start_time,
                                prefix="Agent Loop",
                            )
                        )
                        flush_streams()
                    if preempt_requested():
                        print(
                            f"  Preempt ({last_signal_name()}) requested; "
                            f"stopping agent queue. Completed={completed}/{total_queries}. "
                            f"In-flight tasks will finish; queued tasks will short-circuit."
                        )
                        flush_streams()

        tasks = [
            asyncio.create_task(_process_query(q_idx=i, qid=str(qid), query_text=query_text))
            for i, (qid, query_text) in enumerate(zip(query_ids, queries))
        ]
        await asyncio.gather(*tasks)

        return results, per_query_trace, per_query_ms

    # -----------------------------------------------------------------------
    # Main entry point
    # -----------------------------------------------------------------------

    def index(
        self, corpus_ids: List[str], corpus_images: List[Any], corpus_texts: List[str], dataset_name: str
    ) -> None:
        super().index(corpus_ids=corpus_ids, corpus_images=corpus_images, corpus_texts=corpus_texts)
        dataset_name = str(dataset_name)
        if not dataset_name:
            raise ValueError("dataset_name must be a non-empty string.")
        self.dataset_name = dataset_name
        task_key = infer_bright_task_key(dataset_name)

        corpus = [{"image": img, "markdown": md} for img, md in zip(corpus_images, corpus_texts)]

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t_init0 = time.perf_counter()

        active_retriever, effective_model_id, init_info = init_backend(
            self.backend,
            dataset_name=dataset_name,
            corpus_ids=corpus_ids,
            corpus=corpus,
            top_k=self.retriever_top_k,
            task_key=task_key,
            overrides=self._backend_kwargs or None,
            device=self._retriever_device,
        )

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        retriever_init_ms = (time.perf_counter() - t_init0) * 1000.0

        print(f"Using backend {self.backend} ({effective_model_id})")
        print(f"Retriever init: {retriever_init_ms / 1000.0:.2f}s")

        self._active_retriever = active_retriever
        self._init_info = init_info
        if self.backend == "bm25":
            self._init_info["agent_primary_retrieval_tool"] = "keyword_search"
        self._retriever_init_ms = retriever_init_ms

        # See ``DenseRetrievalPipeline.index`` for rationale: BM25 surfaces
        # an effective model_id with k1/b baked in via this back-channel so
        # the trace_run_name reflects the parameters actually used.
        pipeline_model_id_override = init_info.get("pipeline_model_id", None)
        if isinstance(pipeline_model_id_override, str) and pipeline_model_id_override:
            self.model_id = pipeline_model_id_override

        if self.reranker_backend is not None:
            t_rrk0 = time.perf_counter()
            # Build the per-call ``<Query>:`` body formatter and (for the
            # Qwen3-Reranker family) the ``<Instruct>:`` line. Qwen rerankers
            # always have an Instruct surface, so pass the effective
            # instruction explicitly instead of relying on hidden singleton
            # defaults; this keeps prompt identity visible in init_info.
            reranker_overrides = dict(self._reranker_overrides or {})
            if self._reranker_context_config is not None:
                self._reranker_formatter = RerankerContextFormatter(self._reranker_context_config)
                if "instruction" not in reranker_overrides:
                    reranker_overrides["instruction"] = self._reranker_formatter.resolved_rerank_instruction()
            elif _is_qwen_reranker_backend(self.reranker_backend):
                if "instruction" not in reranker_overrides:
                    reranker_overrides["instruction"] = default_rerank_instruction(RerankerContextMode.NONE)
            reranker, rerank_model_id, rerank_init_info = init_reranker(
                self.reranker_backend,
                overrides=reranker_overrides or None,
                device=self._reranker_device,
            )
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            reranker_init_ms = (time.perf_counter() - t_rrk0) * 1000.0
            print(
                f"Using reranker {self.reranker_backend} ({rerank_model_id});"
                f" depth={self.rerank_depth}; init={reranker_init_ms / 1000.0:.2f}s"
            )
            self._reranker = reranker
            self.reranker_model_id = rerank_model_id
            rerank_init_info["depth"] = int(self.rerank_depth)
            rerank_init_info["init_ms"] = float(reranker_init_ms)
            # Record what the formatter ended up applying so the trace
            # captures the effective Instruct: + body-template + empty-policy.
            # ``None`` here means "no formatter / raw query body" -- the
            # historical reranker behavior.
            rerank_init_info["context_config"] = _context_config_to_dict(self._reranker_context_config)
            self._reranker_init_info = rerank_init_info
            self._init_info["reranker"] = dict(rerank_init_info)
        else:
            self._reranker = None
            self.reranker_model_id = None
            self._reranker_init_info = None
            self._init_info["reranker"] = None
            self._reranker_formatter = None

        # Optional BM25 lexical-search side-tool. Built via the shared
        # ``init_backend("bm25", ...)`` path so the on-disk index cache is
        # shared with standalone BM25 runs at the same (k1, b). This block
        # only runs for non-BM25, non-hybrid primary backends: BM25 folds
        # ``keyword_search_args`` into the primary keyword tool, and hybrid
        # rejects a duplicate side keyword tool up front.
        if self.enable_keyword_search:
            t_kw0 = time.perf_counter()
            keyword_retriever, keyword_model_id, keyword_init_info = init_backend(
                "bm25",
                dataset_name=dataset_name,
                corpus_ids=corpus_ids,
                corpus=corpus,
                top_k=self.retriever_top_k,
                task_key=task_key,
                overrides=self._keyword_search_overrides or None,
            )
            keyword_init_ms = (time.perf_counter() - t_kw0) * 1000.0
            print(f"Using keyword-search tool: BM25 ({keyword_model_id}); init={keyword_init_ms / 1000.0:.2f}s")
            self._keyword_retriever = keyword_retriever
            self.keyword_search_model_id = keyword_model_id
            keyword_init_info["init_ms"] = float(keyword_init_ms)
            self._keyword_search_init_info = keyword_init_info
            self._init_info["keyword_search"] = dict(keyword_init_info)
        else:
            self._keyword_retriever = None
            self.keyword_search_model_id = None
            self._keyword_search_init_info = None
            self._init_info["keyword_search"] = None

    def search(
        self,
        query_ids: List[str],
        queries: List[str],
    ) -> Tuple[Dict[str, Dict[str, float]], Dict[str, Any]]:
        tracing_context = getattr(self, "tracing_context", None)
        excluded_ids_by_query = getattr(self, "excluded_ids_by_query", None) or {}

        if self.verbose_log_pardir is not None and isinstance(tracing_context, dict):
            p = (
                Path(self.verbose_log_pardir)
                / _slugify(str(tracing_context.get("trace_run_name", "unnamed")))
                / _slugify(str(tracing_context.get("dataset_dir", str(self.dataset_name).split("/")[-1])))
                / "raw_io_logs"
            )
            self._llm_config.raw_log_pardir = p.as_posix()

        llm = _wrap_llm_for_usage_tracking(create_llm_client(self._llm_config))

        try:
            # Fail fast once if the LLM endpoint/model is invalid.
            asyncio.run(self._validate_llm_preflight(llm))

            results, per_query_trace, per_query_ms = asyncio.run(
                self._run_all_queries(
                    query_ids=query_ids,
                    queries=queries,
                    llm=llm,
                    excluded_ids_by_query=excluded_ids_by_query,
                    tracing_context=tracing_context,
                )
            )
        finally:
            self._active_retriever.unload()
            if self._reranker is not None:
                try:
                    self._reranker.unload()
                except Exception as e:
                    print(f"WARNING: failed to unload reranker: {type(e).__name__}: {e}")
            # Avoid a double-unload when ``--backend bm25`` (or hybrid's
            # internal bm25 arm) shares the module-level singleton with
            # the keyword-search side-tool. Identity check keeps this
            # robust to future singleton swaps.
            if self._keyword_retriever is not None and self._keyword_retriever is not self._active_retriever:
                try:
                    self._keyword_retriever.unload()
                except Exception as e:
                    print(f"WARNING: failed to unload keyword-search retriever: {type(e).__name__}: {e}")

        infos: Dict[str, Any] = {
            **self._init_info,
            "retriever_top_k": self.retriever_top_k,
            "retriever_init_ms": float(self._retriever_init_ms),
            "per_query_retrieval_time_milliseconds": per_query_ms,
            "per_query_trace": per_query_trace,
        }
        return results, infos
