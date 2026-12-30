# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Unified dense retrieval pipeline supporting multiple backends.

Replaces the four standalone example pipelines:
- nemo_reasoning_dense_pipeline.py
- llama_nemotron_embed_vl_1b_v2_dense_pipeline.py
- nemotron_colembed_vl_8b_v2_pipeline.py
- colembed_pipeline.py
"""

from __future__ import annotations

import asyncio
import logging
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

try:
    import torch
except ImportError:
    print("Error: Required GPU dependencies not installed.")
    print("Please install: pip install torch")
    sys.exit(1)

from vidore_benchmark.pipeline_evaluation.base_pipeline import BasePipeline

from retrieval_bench.pipeline_evaluation._preempt import (
    flush_streams,
    install_preempt_handlers,
    last_signal_name,
    preempt_requested,
)
from retrieval_bench.pipeline_evaluation.corpus_source import corpus_cache_key
from retrieval_bench.pipeline_evaluation.tracing import write_query_trace
from retrieval_bench.pipelines.backends import (
    VALID_BACKENDS,
    backend_requires_cuda,
    infer_task_key,
    init_backend,
)
from retrieval_bench.rerankers import VALID_RERANKERS, init_reranker
from retrieval_bench.usage_utils import merge_reranker_token_usage

logger = logging.getLogger(__name__)


class DenseRetrievalPipeline(BasePipeline):
    """
    Dense retrieval pipeline with pluggable backend.

    Backends:
      - bm25                                 (lexical, BM25 over bm25s)
      - llama-nv-embed-reasoning-3b          (text-only dense, BRIGHT-style prefixes)
      - llama-nemotron-embed-1b-v2           (text-only dense, query/passage prefixes)
      - qwen3-embedding-0.6b                 (text-only dense, Qwen3 embedding)
      - qwen3-embedding-4b                   (text-only dense, Qwen3 embedding)
      - qwen3-embedding-8b                   (text-only dense, Qwen3 embedding)
      - agent-ir-4b                          (text-only dense, AgentIR/Qwen3 style)
      - llama-nemoretriever-colembed-3b-v1   (text-only late-interaction ColBERT)
      - llama-nemotron-embed-vl-1b-v2        (multimodal dense, image+text)
      - nemotron-colembed-vl-8b-v2           (multimodal late-interaction ColBERT)
      - hybrid                               (BM25 + one dense arm, fused with RRF)

    Optionally re-scores the top ``rerank_depth`` retriever candidates per
    query with a cross-encoder reranker selected via ``reranker_backend``.
    """

    def __init__(
        self,
        *,
        backend: str,
        top_k: int = 100,
        reranker_backend: Optional[str] = None,
        rerank_depth: int = 100,
        reranker_args: Optional[Dict[str, Any]] = None,
        retriever_device: str = "cuda",
        reranker_device: str = "cuda",
        **kwargs: Any,
    ) -> None:
        if backend not in VALID_BACKENDS:
            raise ValueError(f"Unknown backend {backend!r}. Must be one of: {', '.join(sorted(VALID_BACKENDS))}")
        if reranker_backend is not None and reranker_backend not in VALID_RERANKERS:
            raise ValueError(
                f"Unknown reranker backend {reranker_backend!r}. Must be one of: {', '.join(sorted(VALID_RERANKERS))}"
            )
        self.backend = backend
        self.model_id = backend
        self.top_k = int(top_k)
        self._backend_overrides = dict(kwargs)
        self._retriever_device = str(retriever_device)
        self._reranker_device = str(reranker_device)
        self.reranker_backend = reranker_backend
        self.rerank_depth = int(rerank_depth)
        self._reranker_overrides = dict(reranker_args or {})
        self.reranker_model_id: Optional[str] = None
        self._reranker: Optional[Any] = None
        self._reranker_init_info: Optional[Dict[str, Any]] = None

        needs_gpu = backend_requires_cuda(backend, self._backend_overrides) or reranker_backend is not None
        if needs_gpu and not torch.cuda.is_available():
            print("Error: CUDA is not available. This pipeline requires a GPU.")
            sys.exit(1)

    @property
    def dataset_name(self):
        return self._dataset_name

    @dataset_name.setter
    def dataset_name(self, value: str):
        self._dataset_name = value

    def index(
        self, corpus_ids: List[str], corpus_images: List[Any], corpus_texts: List[str], dataset_name: str = None
    ) -> None:
        super().index(corpus_ids=corpus_ids, corpus_images=corpus_images, corpus_texts=corpus_texts)

        if dataset_name is not None:
            self.dataset_name = dataset_name
        task_key = infer_task_key(dataset_name)

        corpus = [{"image": img, "markdown": md} for img, md in zip(corpus_images, corpus_texts)]

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t_init0 = time.perf_counter()

        cache_key = corpus_cache_key(dataset_name, corpus_ids, corpus_texts)
        active_retriever, effective_model_id, init_info = init_backend(
            self.backend,
            dataset_name=cache_key,
            corpus_ids=corpus_ids,
            corpus=corpus,
            top_k=self.top_k,
            task_key=task_key,
            overrides=self._backend_overrides or None,
            device=self._retriever_device,
        )

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        retriever_init_ms = (time.perf_counter() - t_init0) * 1000.0

        print(f"Using backend {self.backend} ({effective_model_id})")
        print(f"Retriever init: {retriever_init_ms / 1000.0:.2f}s")

        self._active_retriever = active_retriever
        if cache_key != dataset_name:
            init_info["corpus_cache_key"] = cache_key
        self._init_info = init_info
        self._retriever_init_ms = retriever_init_ms
        pipeline_model_id_override = init_info.get("pipeline_model_id", None)
        if isinstance(pipeline_model_id_override, str) and pipeline_model_id_override:
            self.model_id = pipeline_model_id_override

        if self.reranker_backend is not None:
            t_rrk0 = time.perf_counter()
            reranker, rerank_model_id, rerank_init_info = init_reranker(
                self.reranker_backend,
                overrides=self._reranker_overrides or None,
                device=self._reranker_device,
            )
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            reranker_init_ms = (time.perf_counter() - t_rrk0) * 1000.0
            print(
                f"Using reranker {self.reranker_backend} ({rerank_model_id}); "
                f"depth={self.rerank_depth}; init={reranker_init_ms / 1000.0:.2f}s"
            )
            self._reranker = reranker
            self.reranker_model_id = rerank_model_id
            rerank_init_info["depth"] = int(self.rerank_depth)
            rerank_init_info["init_ms"] = float(reranker_init_ms)
            self._reranker_init_info = rerank_init_info
            self._init_info["reranker"] = dict(rerank_init_info)
        else:
            self._reranker = None
            self.reranker_model_id = None
            self._reranker_init_info = None
            self._init_info["reranker"] = None

    async def asearch(
        self,
        query_ids: List[str],
        queries: List[str],
    ) -> Tuple[Dict[str, Dict[str, float]], Dict[str, Any]]:
        results: Dict[str, Dict[str, float]] = {}
        per_query_ms: Dict[str, float] = {}
        per_query_rerank_ms: Dict[str, float] = {}
        per_query_rerank_pairs: Dict[str, int] = {}
        per_query_reranker_token_usage: Dict[str, Optional[Dict[str, int]]] = {}

        excluded_ids_by_query = getattr(self, "excluded_ids_by_query", None) or {}
        use_rerank = self._reranker is not None
        tracing_context = getattr(self, "tracing_context", None)

        install_preempt_handlers()

        try:
            for q_idx, (query_id, query_text) in enumerate(zip(query_ids, queries)):
                if preempt_requested():
                    print(
                        f"  Preempt ({last_signal_name()}) requested; "
                        f"stopping search loop at query {q_idx}/{len(query_ids)}. "
                        "Completed queries are durable in traces/."
                    )
                    flush_streams()
                    break

                if q_idx % 25 == 0:
                    print(f"  Retrieving for query {q_idx + 1}/{len(query_ids)}...")

                excluded_ids: Optional[List[str]] = None
                if isinstance(excluded_ids_by_query, dict):
                    ex = excluded_ids_by_query.get(str(query_id))
                    if isinstance(ex, list):
                        excluded_ids = [str(d) for d in ex if str(d) != "N/A"]

                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                t0 = time.perf_counter()

                if use_rerank:
                    try:
                        scores, markdowns = self._active_retriever.retrieve(
                            str(query_text),
                            return_markdown=True,
                            excluded_ids=excluded_ids,
                        )
                    except TypeError:
                        scores, markdowns = self._active_retriever.retrieve(str(query_text), return_markdown=True)
                else:
                    try:
                        scores = self._active_retriever.retrieve(str(query_text), excluded_ids=excluded_ids)
                    except TypeError:
                        scores = self._active_retriever.retrieve(str(query_text))
                    markdowns = None

                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                t1 = time.perf_counter()
                per_query_ms[str(query_id)] = (t1 - t0) * 1000.0

                if use_rerank and isinstance(scores, dict) and scores:
                    candidates = [
                        {
                            "id": str(did),
                            "score": float(score),
                            "text": str((markdowns or {}).get(did, "")),
                        }
                        for did, score in scores.items()
                    ]
                    candidates.sort(key=lambda item: item["score"], reverse=True)
                    candidates = candidates[: int(self.rerank_depth)]

                    t_rr0 = time.perf_counter()
                    if hasattr(self._reranker, "arerank"):
                        reranked, stats = await self._reranker.arerank(
                            str(query_text),
                            candidates,
                            depth=int(self.rerank_depth),
                        )
                    else:
                        reranked, stats = await asyncio.to_thread(
                            self._reranker.rerank,
                            str(query_text),
                            candidates,
                            depth=int(self.rerank_depth),
                        )
                    t_rr1 = time.perf_counter()

                    per_query_rerank_ms[str(query_id)] = (t_rr1 - t_rr0) * 1000.0
                    per_query_rerank_pairs[str(query_id)] = int(stats.get("pairs_scored", 0))
                    per_query_reranker_token_usage[str(query_id)] = stats.get("token_usage", None)
                    results[str(query_id)] = {item["id"]: float(item["score"]) for item in reranked}
                else:
                    results[str(query_id)] = scores if isinstance(scores, dict) else {}

                if isinstance(tracing_context, dict):
                    try:
                        qid = str(query_id)
                        pipeline_trace: Dict[str, Any] = {
                            "retrieval_time_milliseconds": float(per_query_ms[qid]),
                        }
                        if use_rerank:
                            pipeline_trace["rerank_time_milliseconds"] = float(per_query_rerank_ms.get(qid, 0.0))
                            pipeline_trace["rerank_pairs_scored"] = int(per_query_rerank_pairs.get(qid, 0))
                            pipeline_trace["reranker_token_usage"] = per_query_reranker_token_usage.get(qid, None)

                        trace_configs = tracing_context.get("trace_output_config_by_query", {})
                        trace_hashes = tracing_context.get("trace_output_config_hash_by_query", {})
                        write_query_trace(
                            traces_dir=str(tracing_context.get("traces_dir", "traces")),
                            trace_run_name=str(tracing_context.get("trace_run_name", "unnamed")),
                            dataset=str(tracing_context.get("dataset", getattr(self, "dataset_name", ""))),
                            dataset_dir=str(
                                tracing_context.get(
                                    "dataset_dir",
                                    str(getattr(self, "dataset_name", "")).split("/")[-1],
                                )
                            ),
                            query_id=qid,
                            pipeline_class=str(tracing_context.get("pipeline_class", self.__class__.__name__)),
                            model_id=getattr(self, "model_id", None),
                            retrieval_time_milliseconds=float(per_query_ms[qid]),
                            run=dict(results[qid]),
                            split=str(tracing_context.get("split", "test")),
                            language=tracing_context.get("language", None),
                            query_ids_selector=tracing_context.get("query_ids_selector", None),
                            pipeline_trace=pipeline_trace,
                            reranker=dict(self._reranker_init_info) if self._reranker_init_info else None,
                            trace_output_config=trace_configs.get(qid) if isinstance(trace_configs, dict) else None,
                            trace_output_config_hash=trace_hashes.get(qid) if isinstance(trace_hashes, dict) else None,
                        )
                    except Exception as e:
                        print(
                            f"WARNING: failed to write per-query trace for query_id={query_id}: {type(e).__name__}: {e}"
                        )

                if q_idx % 5 == 4:
                    flush_streams()
        finally:
            self._active_retriever.unload()
            if self._reranker is not None:
                try:
                    self._reranker.unload()
                except Exception as e:
                    logger.warning("Failed to unload reranker: %s", e)

        total_ms = sum(per_query_ms.values())
        print(f"\nRetrieval complete in {total_ms / 1000.0:.2f} seconds (sum of per-query times)")
        if query_ids:
            print(f"Average time per query: {total_ms / len(query_ids):.2f} ms")
        if use_rerank:
            total_rrk_ms = sum(per_query_rerank_ms.values())
            print(f"Rerank total {total_rrk_ms / 1000.0:.2f}s across {len(per_query_rerank_ms)} queries")

        infos: Dict[str, Any] = {
            **self._init_info,
            "retriever_init_ms": float(self._retriever_init_ms),
            "per_query_retrieval_time_milliseconds": per_query_ms,
        }
        if use_rerank:
            infos["per_query_rerank_time_milliseconds"] = per_query_rerank_ms
            infos["per_query_rerank_pairs_scored"] = per_query_rerank_pairs
            infos["per_query_reranker_token_usage"] = per_query_reranker_token_usage
            agg_token_usage: Optional[Dict[str, int]] = None
            for query_usage in per_query_reranker_token_usage.values():
                agg_token_usage = merge_reranker_token_usage(agg_token_usage, query_usage)
            infos["reranker_total_token_usage"] = agg_token_usage
        return results, infos

    def search(
        self,
        query_ids: List[str],
        queries: List[str],
    ) -> Tuple[Dict[str, Dict[str, float]], Dict[str, Any]]:
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(self.asearch(query_ids=query_ids, queries=queries))
        raise RuntimeError(
            "DenseRetrievalPipeline.search() cannot be called from a running event loop; await asearch() instead."
        )
