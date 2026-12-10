# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
BM25S singleton retriever (keyword / lexical search).

This module encapsulates BM25 retrieval via `bm25s` behind a small interface:

- init(...): build/load a cached BM25 index once per dataset/corpus
- retrieve(query): run BM25 retrieval for a single query string
- unload(): free memory

Important: BM25S returns positional doc indices; we always map indices back to
the provided `corpus_ids` so the pipeline returns evaluator-compatible ids.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from retrieval_bench.pipeline_evaluation.corpus_source import corpus_name_for_dataset
from retrieval_bench.singletons._shared import hash_corpus_ids10 as _hash_corpus_ids10
from retrieval_bench.utils.corpus_language import corpus_language


def _stemmer_language(dataset_name: str) -> str:
    # Workflow rule: stemmer is keyed off corpus language, which depends on dataset.
    # (Delegated to shared helper so other components can reuse this decision.)
    return corpus_language(dataset_name)


def _stopwords_language(stemmer_language: str) -> str:
    # bm25s uses short language codes for built-in stopwords.
    return "fr" if stemmer_language == "french" else "en"


def _format_param(value: float) -> str:
    """
    Render a BM25 hyperparameter as a stable, filesystem-friendly token.

    Uses ``repr(float(value))`` so that 0.9 -> ``'0.9'`` rather than
    ``'0.90000000000003'``. Critically, this format is also reproducible from
    bash via ``printf '%g'`` for typical BRIGHT-style values, which keeps the
    shell-side run-tag in sync with the python-side trace_run_name.
    """
    return repr(float(value))


def bm25_model_id(*, stemmer_language: str, k1: float, b: float, base: str = "bm25") -> str:
    """
    Canonical effective model id for BM25 runs.

    Encodes the stemmer language and BM25 hyperparameters into the model id
    so they show up consistently in:
      * ``init_info["model_id"]`` (and downstream ``results.json``),
      * the pipeline's ``self.model_id`` attribute, which feeds into the
        evaluator's per-query trace path
        (``traces/<trace_run_name>/<dataset_dir>/<qid>.json``),
      * the on-disk BM25 index cache directory (``_index_dir``).

    Callers naming logs/results directories externally can mirror this slug
    format so all artifact trees stay aligned. The slug order matches
    ``_index_dir``'s ``stemmer_<lang>__k1_<k1>__b_<b>`` layout.
    """
    return f"{base}__stemmer_{stemmer_language}__k1_{_format_param(k1)}__b_{_format_param(b)}"


@dataclass(frozen=True, slots=True)
class _CacheMeta:
    # ``corpus_name`` collapses dataset_name aliases that share a corpus
    # (e.g. trqa/wiki1 + trqa/wiki2 both key under ``trqa__wiki_partial``); see
    # ``corpus_name_for_dataset``. For every dataset without an alias,
    # ``corpus_name == dataset_name``.
    corpus_name: str
    stemmer_language: str
    num_docs: int
    corpus_ids_hash10: str
    k1: float
    b: float

    def to_json(self) -> Dict[str, Any]:
        return {
            "corpus_name": self.corpus_name,
            # Legacy field name (pre-corpus_name refactor); written so that
            # tooling and older readers continue to find a recognizable
            # field. ``_load_meta`` reads either name with a fallback.
            "dataset_name": self.corpus_name,
            "stemmer_language": self.stemmer_language,
            "num_docs": int(self.num_docs),
            "corpus_ids_hash10": self.corpus_ids_hash10,
            "k1": float(self.k1),
            "b": float(self.b),
        }


class _Bm25sState:
    def __init__(
        self,
        *,
        dataset_name: str,
        corpus_ids: Sequence[str],
        corpus_markdown: Sequence[str],
        top_k: int,
        cache_dir: Path,
        k1: float,
        b: float,
    ) -> None:
        self.dataset_name = str(dataset_name)
        # corpus_name is the cache-key identifier; for non-aliased datasets
        # it equals dataset_name. trqa/wiki1 + trqa/wiki2 collapse to
        # trqa__wiki_partial so the on-disk BM25 index is built once and shared.
        self.corpus_name = corpus_name_for_dataset(self.dataset_name)
        self.top_k = int(top_k)
        self.cache_dir = cache_dir
        self.k1 = float(k1)
        self.b = float(b)

        self.corpus_ids: List[str] = [str(x) for x in corpus_ids]
        self.corpus_markdown: List[str] = [str(x) for x in corpus_markdown]
        # Stemmer language is a property of the corpus, so key it off
        # corpus_name. trqa__wiki_partial resolves the same as the wiki1/wiki2
        # aliases (both english).
        self.stemmer_language = _stemmer_language(self.corpus_name)
        self.stopwords_language = _stopwords_language(self.stemmer_language)
        self.corpus_ids_hash10 = self._corpus_ids_hash10()

        self._bm25 = None
        self._stemmer = None

        self._load_or_build_index()

    def _cache_key_hash10(self) -> str:
        # Include k1/b in the cache key so different hyperparameters don't
        # collide on the same on-disk index.
        key = f"{self.corpus_name}::{self.stemmer_language}::bm25s::k1={self.k1}::b={self.b}"
        return hashlib.sha256(key.encode("utf-8")).hexdigest()[:10]

    def _corpus_ids_hash10(self) -> str:
        return _hash_corpus_ids10(self.corpus_ids)

    def _index_dir(self) -> Path:
        # Layout: <cache_dir>/<corpus_slug>/<run_key>/ (no model dimension
        # for BM25 since the algorithm itself is the "model"; we surface the
        # stemmer language and BM25 hyperparameters explicitly so different
        # settings get independent indexes).
        corpus_slug = self.corpus_name.replace("/", "__")
        key_hash = self._cache_key_hash10()
        run_key = f"stemmer_{self.stemmer_language}__k1_{self.k1}__b_{self.b}__{key_hash}"
        return self.cache_dir / corpus_slug / run_key

    def _meta_path(self) -> Path:
        return self._index_dir() / "meta.json"

    def _build_meta(self) -> _CacheMeta:
        return _CacheMeta(
            corpus_name=self.corpus_name,
            stemmer_language=self.stemmer_language,
            num_docs=len(self.corpus_ids),
            corpus_ids_hash10=self.corpus_ids_hash10,
            k1=self.k1,
            b=self.b,
        )

    def _load_meta(self) -> Optional[_CacheMeta]:
        p = self._meta_path()
        if not p.exists():
            return None
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                return None
            # Backwards-compat: pre-corpus_name caches stored the cache-key
            # identifier under "dataset_name".
            cn_raw = data.get("corpus_name") or data.get("dataset_name", "")
            # Older meta files may not have k1/b; treat as mismatch by
            # using sentinel NaN values so _meta_matches returns False and
            # we trigger a rebuild with the current hyperparameters.
            return _CacheMeta(
                corpus_name=str(cn_raw),
                stemmer_language=str(data.get("stemmer_language", "")),
                num_docs=int(data.get("num_docs", -1)),
                corpus_ids_hash10=str(data.get("corpus_ids_hash10", "")),
                k1=float(data.get("k1", float("nan"))),
                b=float(data.get("b", float("nan"))),
            )
        except Exception:
            return None

    def _write_meta_atomic(self, meta: _CacheMeta) -> None:
        p = self._meta_path()
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(meta.to_json(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, p)

    def _meta_matches(self, meta: _CacheMeta) -> bool:
        try:
            if meta.corpus_name != self.corpus_name:
                return False
            if meta.stemmer_language != self.stemmer_language:
                return False
            if int(meta.num_docs) != len(self.corpus_ids):
                return False
            if meta.corpus_ids_hash10 != self.corpus_ids_hash10:
                return False
            # NaN-safe comparison: any NaN (e.g. legacy meta missing k1/b)
            # forces a rebuild.
            if not (meta.k1 == self.k1):
                return False
            if not (meta.b == self.b):
                return False
            return True
        except Exception:
            return False

    def _load_or_build_index(self) -> None:
        try:
            import bm25s  # type: ignore
            import Stemmer  # type: ignore
        except ImportError as e:  # pragma: no cover
            raise ImportError(
                "Missing dependencies for BM25S singleton. Install with `pip install bm25s PyStemmer` "
                "(or ensure they are in project dependencies)."
            ) from e

        self._stemmer = Stemmer.Stemmer(self.stemmer_language)
        index_dir = self._index_dir()
        meta = self._load_meta()

        if meta is not None and self._meta_matches(meta):
            try:
                self._bm25 = bm25s.BM25.load(str(index_dir))
                return
            except Exception:
                # Fall through to rebuild.
                self._bm25 = None

        # Build from scratch and persist. BM25 hyperparameters are surfaced
        # so that callers (e.g. BRIGHT, which uses k1=0.9, b=0.4) can match
        # the reference implementation rather than the bm25s defaults
        # (k1=1.5, b=0.75).
        corpus_tokens = bm25s.tokenize(
            self.corpus_markdown,
            stopwords=self.stopwords_language,
            stemmer=self._stemmer,
        )
        bm25 = bm25s.BM25(k1=self.k1, b=self.b)
        bm25.index(corpus_tokens)

        index_dir.mkdir(parents=True, exist_ok=True)
        bm25.save(str(index_dir))
        self._write_meta_atomic(self._build_meta())
        self._bm25 = bm25

    def retrieve_one(
        self,
        query: str,
        *,
        return_markdown: bool = False,
        excluded_ids: Optional[Sequence[str]] = None,
    ) -> Union[Dict[str, float], Tuple[Dict[str, float], Dict[str, str]]]:
        if self._bm25 is None or self._stemmer is None:
            raise RuntimeError("BM25S retriever not initialized. Call retriever.init(...) first.")

        import bm25s  # type: ignore

        query_tokens = bm25s.tokenize(
            [str(query)],
            stopwords=self.stopwords_language,
            stemmer=self._stemmer,
        )

        # Normalize excluded_ids -> set[str], honoring the "N/A" sentinel used
        # elsewhere in the pipeline.
        excluded_set: set = set()
        if excluded_ids:
            for did in excluded_ids:
                s = str(did)
                if s and s != "N/A":
                    excluded_set.add(s)

        k = min(int(self.top_k), len(self.corpus_ids))
        # Over-fetch by len(excluded_set) so we can drop excluded hits and
        # still return up to `k` non-excluded results.
        fetch_k = min(k + len(excluded_set), len(self.corpus_ids))
        if fetch_k <= 0:
            return ({}, {}) if return_markdown else {}

        results_idx, scores = self._bm25.retrieve(query_tokens, k=fetch_k)

        # bm25s returns arrays of shape (n_queries, k); we pass a single query.
        idxs = results_idx[0]
        scs = scores[0]

        run: Dict[str, float] = {}
        markdown_by_id: Dict[str, str] = {}

        for doc_pos, score in zip(list(idxs), list(scs)):
            pos = int(doc_pos)
            if pos < 0 or pos >= len(self.corpus_ids):
                continue
            doc_id = self.corpus_ids[pos]
            if doc_id in excluded_set:
                continue
            run[doc_id] = float(score)
            if return_markdown:
                markdown_by_id[doc_id] = self.corpus_markdown[pos]
            if len(run) >= k:
                break

        if not return_markdown:
            return run
        return run, markdown_by_id


class Bm25sSingletonRetriever:
    """
    A module-level singleton facade for bm25s retrieval.

    This wrapper provides explicit lifecycle calls (init/unload) while still
    maintaining a single global instance and hiding indexing/caching complexity.
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._state: Optional[_Bm25sState] = None

    def init(
        self,
        *,
        dataset_name: str,
        corpus_ids: Sequence[str],
        corpus: Sequence[Dict[str, Any]],
        top_k: int = 100,
        cache_dir: str | Path = "cache/bm25s",
        k1: float = 0.9,
        b: float = 0.4,
    ) -> None:
        with self._lock:
            cache_dir = Path(cache_dir)
            k1_f = float(k1)
            b_f = float(b)

            corpus_markdown = [str(doc.get("markdown", "")) for doc in corpus]

            # If already initialized for the same corpus, same corpus ids,
            # and same BM25 hyperparameters, keep as-is (fast path). Matching
            # is keyed on corpus_name (NOT dataset_name) so dataset aliases
            # that share a corpus reuse the loaded BM25 state.
            requested_corpus_name = corpus_name_for_dataset(dataset_name)
            if (
                self._state is not None
                and getattr(self._state, "corpus_name", None) == requested_corpus_name
                and self._state.corpus_ids_hash10 == _hash_corpus_ids10(corpus_ids)
                and self._state.k1 == k1_f
                and self._state.b == b_f
            ):
                self._state.top_k = int(top_k)
                self._state.cache_dir = cache_dir
                return

            self._state = _Bm25sState(
                dataset_name=str(dataset_name),
                corpus_ids=corpus_ids,
                corpus_markdown=corpus_markdown,
                top_k=int(top_k),
                cache_dir=cache_dir,
                k1=k1_f,
                b=b_f,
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
                raise RuntimeError("Retriever not initialized. Call retriever.init(...) first.")
            return self._state.retrieve_one(
                query,
                return_markdown=return_markdown,
                excluded_ids=excluded_ids,
            )

    def unload(self) -> None:
        with self._lock:
            self._state = None


# ---------------------------------------------------------------------------
# Module-level singleton instance
# ---------------------------------------------------------------------------
retriever = Bm25sSingletonRetriever()
