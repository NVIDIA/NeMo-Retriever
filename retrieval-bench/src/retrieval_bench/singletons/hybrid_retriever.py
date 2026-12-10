# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Hybrid (BM25 + dense) singleton retriever.

This singleton is a thin in-memory adapter over two already-initialized arms:

  - the BM25 singleton from :mod:`retrieval_bench.singletons.bm25s_retriever`
  - any one of the dense singletons (text or VL)

It owns no on-disk state. Both arms keep their own caches: BM25 reuses
``cache/bm25s/.../stemmer_<lang>__k1_<k1>__b_<b>__<hash10>/`` and the dense
arm reuses ``cache/embeddings/...``. Different (BM25 params, dense backend,
RRF k) combinations get different ``hybrid_model_id(...)`` slugs, which the
pipeline propagates to ``traces/`` / ``results/`` / ``logs/`` -- so changing
hyperparameters never silently aliases over a stale run.

The adapter implements the standard retriever contract used by
:class:`retrieval_bench.pipelines.dense.DenseRetrievalPipeline` and
:class:`retrieval_bench.pipelines.agentic.AgenticRetrievalPipeline`:

    retrieve(query, *, return_markdown=False, excluded_ids=None) -> dict
    retrieve(query, *, return_markdown=True,  excluded_ids=...)   -> (dict, dict)
    unload() -> None
"""

from __future__ import annotations

import logging
import threading
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from retrieval_bench.nemo_agentic.utils import rrf as _rrf
from retrieval_bench.singletons.bm25s_retriever import bm25_model_id

logger = logging.getLogger(__name__)


def hybrid_model_id(
    *,
    stemmer_language: str,
    k1: float,
    b: float,
    dense_backend: str,
    rrf_k: int = 60,
    base: str = "hybrid",
) -> str:
    """
    Canonical effective model id for hybrid (BM25 + dense) runs.

    The slug encodes everything that can change retrieval output so all four
    artifact trees -- ``traces/``, ``results/``, ``logs/``, and (transitively
    via the BM25 sub-slug) the BM25 index cache -- stay aligned with the
    actual configuration. The slug format is::

        hybrid__bm25__stemmer_<lang>__k1_<k1>__b_<b>__<dense_backend>__rrf_k_<k>

    Example::

        >>> hybrid_model_id(stemmer_language="english", k1=0.9, b=0.4,
        ...                 dense_backend="qwen3-embedding-8b", rrf_k=60)
        'hybrid__bm25__stemmer_english__k1_0.9__b_0.4__qwen3-embedding-8b__rrf_k_60'
    """
    bm25_slug = bm25_model_id(stemmer_language=stemmer_language, k1=k1, b=b, base="bm25")
    return f"{base}__{bm25_slug}__{dense_backend}__rrf_k_{int(rrf_k)}"


def _scores_to_sorted_ids(scores: Dict[str, float]) -> List[str]:
    """
    Turn a {doc_id: score} dict into a rank-ordered list of doc ids
    (highest score first). Stable on score ties (Python sort is stable).
    """
    if not scores:
        return []
    return [str(did) for did, _ in sorted(scores.items(), key=lambda kv: kv[1], reverse=True)]


def _has_effective_exclusions(excluded_ids: Optional[Sequence[str]]) -> bool:
    return any(str(did) and str(did) != "N/A" for did in (excluded_ids or []))


class _HybridState:
    """Per-init state. Holds references to both arms; owns nothing on disk."""

    def __init__(
        self,
        *,
        dataset_name: str,
        top_k: int,
        bm25_arm: Any,
        dense_arm: Any,
        rrf_k: int,
    ) -> None:
        self.dataset_name = str(dataset_name)
        self.top_k = int(top_k)
        self.bm25_arm = bm25_arm
        self.dense_arm = dense_arm
        self.rrf_k = int(rrf_k)

    def _retrieve_arm(
        self,
        arm: Any,
        query: str,
        *,
        return_markdown: bool,
        excluded_ids: Optional[Sequence[str]],
    ) -> Tuple[Dict[str, float], Optional[Dict[str, str]]]:
        """
        Call ``arm.retrieve(...)`` with a ``TypeError`` fallback for
        retrievers that don't accept ``excluded_ids`` (matches the same
        defensive pattern in dense.py / agentic.py).
        """
        try:
            out = arm.retrieve(
                str(query),
                return_markdown=return_markdown,
                excluded_ids=excluded_ids,
            )
        except TypeError as exc:
            if _has_effective_exclusions(excluded_ids):
                raise RuntimeError(
                    "Hybrid retriever arm does not support excluded_ids; refusing to ignore exclusions."
                ) from exc
            out = arm.retrieve(str(query), return_markdown=return_markdown)

        if return_markdown:
            if not (isinstance(out, tuple) and len(out) == 2):
                raise RuntimeError(
                    "Hybrid arm returned a non-(scores, markdowns) tuple "
                    "even though return_markdown=True was requested."
                )
            scores, markdowns = out
            scores = dict(scores) if isinstance(scores, dict) else {}
            markdowns = dict(markdowns) if isinstance(markdowns, dict) else {}
            return scores, markdowns

        scores = dict(out) if isinstance(out, dict) else {}
        return scores, None

    def retrieve_one(
        self,
        query: str,
        *,
        return_markdown: bool = False,
        excluded_ids: Optional[Sequence[str]] = None,
    ) -> Union[Dict[str, float], Tuple[Dict[str, float], Dict[str, str]]]:
        scores_b, md_b = self._retrieve_arm(
            self.bm25_arm,
            query,
            return_markdown=return_markdown,
            excluded_ids=excluded_ids,
        )
        scores_d, md_d = self._retrieve_arm(
            self.dense_arm,
            query,
            return_markdown=return_markdown,
            excluded_ids=excluded_ids,
        )

        ids_b = _scores_to_sorted_ids(scores_b)
        ids_d = _scores_to_sorted_ids(scores_d)
        fused: Dict[str, float] = _rrf([ids_b, ids_d], k=self.rrf_k)

        # Truncate to top_k while preserving fused-score order. Stable
        # ordering matters for the downstream rerank head-cut and for
        # reproducibility of trace files.
        ranked = sorted(fused.items(), key=lambda kv: kv[1], reverse=True)
        if self.top_k > 0:
            ranked = ranked[: self.top_k]
        run: Dict[str, float] = {str(did): float(s) for did, s in ranked}

        if not return_markdown:
            return run

        # Merge markdowns. Both arms read the same corpus, so where they
        # overlap they agree; we keep the dense markdown on conflict simply
        # because it's typically the more recent dict (BM25's is built once
        # at indexing time). Filter to the fused id set.
        merged_md: Dict[str, str] = {}
        if md_b:
            merged_md.update(md_b)
        if md_d:
            merged_md.update(md_d)
        markdowns = {did: merged_md[did] for did in run if did in merged_md}
        return run, markdowns


class HybridSingletonRetriever:
    """
    Module-level singleton facade for hybrid (BM25 + dense) retrieval.

    The two arms are passed in pre-initialized by ``init_backend("hybrid", ...)``
    in :mod:`retrieval_bench.pipelines.backends`. Each arm is itself a
    module-level singleton (``bm25s_retriever.retriever`` and one of the
    dense retrievers), so this class doesn't own them -- it just holds
    references and mediates the per-query fusion.
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._state: Optional[_HybridState] = None

    def init(
        self,
        *,
        dataset_name: str,
        corpus_ids: Sequence[str],
        corpus: Sequence[Dict[str, Any]],
        top_k: int = 100,
        bm25_arm: Any,
        dense_arm: Any,
        rrf_k: int = 60,
    ) -> None:
        # ``corpus_ids`` and ``corpus`` are accepted to match the shared
        # singleton ``init`` signature even though the hybrid adapter
        # doesn't index anything itself -- both arms have already been
        # init'd against the same corpus by the time we get here.
        del corpus_ids, corpus

        with self._lock:
            self._state = _HybridState(
                dataset_name=str(dataset_name),
                top_k=int(top_k),
                bm25_arm=bm25_arm,
                dense_arm=dense_arm,
                rrf_k=int(rrf_k),
            )

    def retrieve(
        self,
        query: str,
        *,
        return_markdown: bool = False,
        excluded_ids: Optional[Sequence[str]] = None,
    ) -> Union[Dict[str, float], Tuple[Dict[str, float], Dict[str, str]]]:
        with self._lock:
            if self._state is None:
                raise RuntimeError("Hybrid retriever not initialized. Call retriever.init(...) first.")
            return self._state.retrieve_one(
                query,
                return_markdown=return_markdown,
                excluded_ids=excluded_ids,
            )

    def unload(self) -> None:
        with self._lock:
            state = self._state
            self._state = None
        # Best-effort: unload both arms. Wrap each in its own try so a
        # failure on one doesn't strand the other.
        if state is not None:
            for arm in (state.bm25_arm, state.dense_arm):
                if arm is None:
                    continue
                try:
                    arm.unload()
                except Exception:
                    logger.warning("Failed to unload hybrid retriever arm %r", arm, exc_info=True)


# ---------------------------------------------------------------------------
# Module-level singleton instance
# ---------------------------------------------------------------------------
retriever = HybridSingletonRetriever()
