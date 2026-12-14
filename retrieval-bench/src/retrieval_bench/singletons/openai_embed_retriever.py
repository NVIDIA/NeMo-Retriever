# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
OpenAI-compatible hosted-endpoint dense-text singleton retriever.

Generic over OpenAI-compatible embedding services (NVIDIA NIM today, other
deployments later): the ``backend_adapter`` resolved in
``pipelines/backends.py`` supplies a request profile (client-side prefixes,
per-role ``extra_body`` fields, normalization policy) and this module owns
batching, response parsing, on-disk caching, scoring, and top-k selection.

Workflow assumptions (intentional):
- Corpus documents are embedded from the ViDoRe v3 ``markdown`` field (text).
- Endpoint URL / API key resolve via the ``os.environ/VAR`` convention used
  elsewhere in the repo (EMBEDDING_OPENAI_BASE_URL / EMBEDDING_OPENAI_API_KEY).
  Both are REQUIRED -- init fails fast if either resolves empty; set a dummy
  key for local deployments that accept any token. Deliberately not the plain
  OPENAI_* vars (and no fallback to them): those are claimed by the agentic
  pipeline's judge/agent LLM endpoint, and a silent fallback would aim the
  embedder at the LLM endpoint whenever the narrow vars were forgotten.
- The embedding cache lives under its own root (default
  ``cache/api_embeddings``) and its key includes the full request profile:
  API embeddings are not bit-identical to locally computed ones, so this
  cache must never alias ``cache/embeddings``.

Known v1 limits: corpus encoding is not shard-checkpointed (a failure past
the client's retry budget loses the in-progress pass), and ``retrieve`` is
serialized under the singleton lock with a synchronous HTTP client.

The exported ``retriever`` object is a module-level singleton with explicit
lifecycle: init(...) -> retrieve(...) -> unload()
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
from urllib.parse import urlsplit

from dotenv import load_dotenv

from retrieval_bench.singletons._shared import (
    hash_corpus_ids10,
    iter_with_progress,
    slugify,
    try_preload_corpus_to_gpu,
)

logger = logging.getLogger(__name__)

try:
    import torch
except ImportError as e:  # pragma: no cover
    raise ImportError("Required dependencies not installed for the API embed retriever. Install: torch") from e


def _resolve_env_indirection(value: Optional[str]) -> Optional[str]:
    """Resolve the ``os.environ/VAR`` convention to the env var's value."""
    if value and str(value).strip().startswith("os.environ/"):
        env_var = str(value).strip().removeprefix("os.environ/")
        return os.environ.get(env_var, None)
    return value


class _OpenAIEmbedState:
    def __init__(
        self,
        *,
        adapter: str,
        model_id: str,
        device: str,
        score_scale: float,
        corpus_batch_size: int,
        max_scoring_batch_size: int,
        top_k: int,
        cache_dir: Path,
        query_prefix: str,
        doc_prefix: str,
        query_extra_body: Dict[str, Any],
        doc_extra_body: Dict[str, Any],
        empty_text_placeholder: str,
        normalize: bool,
        request_timeout_s: float,
        max_retries: int,
        deployment_revision: str = "",
        base_url: str = "os.environ/EMBEDDING_OPENAI_BASE_URL",
        api_key: str = "os.environ/EMBEDDING_OPENAI_API_KEY",
    ) -> None:
        self.adapter = str(adapter)
        self.model_id = str(model_id)
        # Embedding happens remotely; the device only hosts the scoring
        # matmul, so degrade to CPU instead of failing on CPU-only hosts.
        device_eff = str(device or "cpu").strip()
        if device_eff.lower() == "auto":
            device_eff = "cuda"
        if device_eff.startswith("cuda") and not torch.cuda.is_available():
            logger.info("CUDA unavailable; scoring API embeddings on CPU.")
            device_eff = "cpu"
        self.device = device_eff
        self.score_scale = float(score_scale)
        self.corpus_batch_size = int(corpus_batch_size)
        self.max_scoring_batch_size = int(max_scoring_batch_size)
        self.top_k = int(top_k)
        self.cache_dir = Path(cache_dir)
        self.query_prefix = str(query_prefix)
        self.doc_prefix = str(doc_prefix)
        self.query_extra_body = dict(query_extra_body or {})
        self.doc_extra_body = dict(doc_extra_body or {})
        self.empty_text_placeholder = str(empty_text_placeholder)
        self.normalize = bool(normalize)

        self.dataset_name: Optional[str] = None
        self.corpus_ids: Optional[List[str]] = None
        self.corpus_id_to_idx: Optional[Dict[str, int]] = None
        self.corpus_markdown: Optional[List[str]] = None
        self.corpus_embeddings_cpu: Optional[torch.Tensor] = None  # [n, dim] float16
        self.corpus_embeddings_gpu: Optional[torch.Tensor] = None  # [n, dim] float16

        # Endpoint configuration is env-var-only by design: base_url/api_key
        # are not accepted as pipeline args (init_backend rejects them as
        # unknown), so secrets never transit shell history or results JSON.
        base_url_eff = _resolve_env_indirection(base_url)
        if not base_url_eff:
            raise RuntimeError(
                f"No embedding endpoint configured for backend_adapter {self.adapter!r}: "
                f"base_url resolved empty (was {base_url!r}). Set the referenced "
                "environment variable (e.g. in .env)."
            )
        api_key_eff = _resolve_env_indirection(api_key)
        if not api_key_eff:
            # Required even for local deployments that accept any token --
            # set EMBEDDING_OPENAI_API_KEY to a dummy value for those.
            raise RuntimeError(
                f"No embedding API key configured for backend_adapter {self.adapter!r}: "
                f"api_key resolved empty (was {api_key!r}). Set the referenced "
                "environment variable (e.g. in .env)."
            )

        from openai import OpenAI

        self.client = OpenAI(
            base_url=str(base_url_eff),
            api_key=str(api_key_eff),
            timeout=float(request_timeout_s),
            max_retries=int(max_retries),
        )
        # Keep credentials and signed URL parameters out of persisted identities.
        endpoint = urlsplit(str(base_url_eff))
        identity = (endpoint.scheme, endpoint.hostname, endpoint.port, endpoint.path.rstrip("/"), deployment_revision)
        self.deployment_fingerprint = hashlib.sha256(json.dumps(identity).encode()).hexdigest()
        # Model name echoed by the endpoint on the first response. Recorded
        # in cache meta for audit only (never gates cache reuse).
        self.served_model_name: Optional[str] = None
        self.embedding_dim: Optional[int] = None

    # -- cache identity -----------------------------------------------------

    def request_profile(self) -> Dict[str, Any]:
        """Everything that changes what the endpoint returns for a given text."""
        return {
            "adapter": self.adapter,
            "deployment_fingerprint": self.deployment_fingerprint,
            "model_id": self.model_id,
            "query_prefix": self.query_prefix,
            "doc_prefix": self.doc_prefix,
            "query_extra_body": dict(self.query_extra_body),
            "doc_extra_body": dict(self.doc_extra_body),
            "empty_text_placeholder": self.empty_text_placeholder,
            "normalize": self.normalize,
        }

    def _profile_hash10(self) -> str:
        payload = json.dumps(self.request_profile(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:10]

    def _index_dir(self, dataset_name: str, *, corpus_ids_hash10: str) -> Path:
        # Cache identity is the dataset name itself (deliberately NOT the
        # corpus_name_for_dataset alias collapse the hf/bm25 singletons use):
        # datasets that share a corpus each get their own cache entry.
        ds_slug = slugify(dataset_name)
        model_slug = slugify(self.model_id.split("/")[-1])
        key = f"{dataset_name}::{corpus_ids_hash10}::{self._profile_hash10()}"
        key_hash = hashlib.sha256(key.encode("utf-8")).hexdigest()[:10]
        return self.cache_dir / slugify(self.adapter) / model_slug / f"{ds_slug}__{key_hash}"

    def _meta_path(self, dataset_name: str, *, corpus_ids_hash10: str) -> Path:
        return self._index_dir(dataset_name, corpus_ids_hash10=corpus_ids_hash10) / "meta.json"

    def _emb_path(self, dataset_name: str, *, corpus_ids_hash10: str) -> Path:
        return self._index_dir(dataset_name, corpus_ids_hash10=corpus_ids_hash10) / "embeddings.pt"

    def _gating_meta(self, *, dataset_name: str, corpus_ids_hash10: str, num_docs: int) -> Dict[str, Any]:
        return {
            "dataset_name": str(dataset_name),
            "num_docs": int(num_docs),
            "corpus_ids_hash10": str(corpus_ids_hash10),
            "request_profile": self.request_profile(),
        }

    def _load_meta(self, dataset_name: str, *, corpus_ids_hash10: str) -> Optional[Dict[str, Any]]:
        p = self._meta_path(dataset_name, corpus_ids_hash10=corpus_ids_hash10)
        if not p.exists():
            return None
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else None
        except Exception:
            return None

    def _meta_matches(self, meta: Dict[str, Any], *, dataset_name: str, corpus_ids_hash10: str, num_docs: int) -> bool:
        expected = self._gating_meta(dataset_name=dataset_name, corpus_ids_hash10=corpus_ids_hash10, num_docs=num_docs)
        return all(meta.get(key) == value for key, value in expected.items())

    def _write_meta_atomic(self, *, dataset_name: str, corpus_ids_hash10: str, num_docs: int) -> None:
        meta = self._gating_meta(dataset_name=dataset_name, corpus_ids_hash10=corpus_ids_hash10, num_docs=num_docs)
        meta["served_model_name"] = self.served_model_name
        p = self._meta_path(dataset_name, corpus_ids_hash10=corpus_ids_hash10)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, p)

    # -- embedding ----------------------------------------------------------

    def _embed_texts(
        self,
        texts: Sequence[str],
        *,
        role: str,
        batch_size: int = 1,
        progress_desc: Optional[str] = None,
    ) -> torch.Tensor:
        prefix = self.doc_prefix if role == "doc" else self.query_prefix
        extra_body = self.doc_extra_body if role == "doc" else self.query_extra_body
        bs = max(1, int(batch_size))

        starts: Any = range(0, len(texts), bs)
        if progress_desc:
            starts = iter_with_progress(starts, total=(len(texts) + bs - 1) // bs, desc=progress_desc)

        out: List[torch.Tensor] = []
        for i in starts:
            chunk = [str(t) for t in texts[i : i + bs]]
            # Embedding endpoints reject empty/whitespace-only inputs.
            chunk = [c if c.strip() else self.empty_text_placeholder for c in chunk]
            if prefix:
                chunk = [prefix + c for c in chunk]

            kwargs: Dict[str, Any] = {}
            if extra_body:
                kwargs["extra_body"] = dict(extra_body)
            resp = self.client.embeddings.create(
                input=chunk,
                model=self.model_id,
                encoding_format="float",
                **kwargs,
            )
            if len(resp.data) != len(chunk):
                raise RuntimeError(
                    f"Embedding endpoint returned {len(resp.data)} vectors for {len(chunk)} inputs "
                    f"(model {self.model_id!r})."
                )
            if self.served_model_name is None:
                self.served_model_name = getattr(resp, "model", None)

            rows = [item.embedding for item in sorted(resp.data, key=lambda item: item.index)]
            emb = torch.tensor(rows, dtype=torch.float32)
            if self.normalize:
                emb = torch.nn.functional.normalize(emb, p=2, dim=-1)
            out.append(emb.to(torch.float16))

        return torch.cat(out, dim=0) if out else torch.empty((0, 0), dtype=torch.float16)

    def preflight(self) -> None:
        """One probe request so a bad endpoint/model/key fails before the corpus loop."""
        try:
            probe = self._embed_texts(["preflight"], role="query")
        except Exception as e:
            raise RuntimeError(
                f"Embedding endpoint preflight failed for model {self.model_id!r}: " f"{type(e).__name__}: {e}"
            ) from e
        self.embedding_dim = int(probe.shape[-1])

    def _load_or_build_corpus_embeddings(
        self,
        *,
        dataset_name: str,
        corpus_ids: Sequence[str],
        corpus_markdown: Sequence[str],
    ) -> torch.Tensor:
        corpus_ids_hash10 = hash_corpus_ids10(corpus_ids)
        emb_path = self._emb_path(dataset_name, corpus_ids_hash10=corpus_ids_hash10)
        meta = self._load_meta(dataset_name, corpus_ids_hash10=corpus_ids_hash10)

        if meta is not None and self._meta_matches(
            meta,
            dataset_name=dataset_name,
            corpus_ids_hash10=corpus_ids_hash10,
            num_docs=len(corpus_ids),
        ):
            try:
                emb = torch.load(emb_path, map_location="cpu", weights_only=True)
                if not isinstance(emb, torch.Tensor):
                    raise TypeError(f"Expected torch.Tensor in cache, got {type(emb)}")
                if emb.shape[0] != len(corpus_ids):
                    raise ValueError(f"Cached embeddings mismatch: cached={emb.shape[0]} vs corpus={len(corpus_ids)}")
                return emb
            except Exception:
                logger.debug("Cache load failed for %s, recomputing", emb_path, exc_info=True)

        emb_path.parent.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        emb = self._embed_texts(
            corpus_markdown,
            role="doc",
            batch_size=self.corpus_batch_size,
            progress_desc=f"embed corpus via {self.adapter}",
        )
        elapsed = time.time() - t0
        print(f"[cache] corpus embedding took {elapsed:.1f}s ({len(corpus_markdown)} docs via {self.adapter})")

        tmp = emb_path.with_suffix(".pt.tmp")
        torch.save(emb, tmp)
        os.replace(tmp, emb_path)
        self._write_meta_atomic(
            dataset_name=dataset_name,
            corpus_ids_hash10=corpus_ids_hash10,
            num_docs=len(corpus_ids),
        )
        return emb

    # -- retrieval ----------------------------------------------------------

    def embed_query(self, query_text: str) -> torch.Tensor:
        emb = self._embed_texts([str(query_text)], role="query")
        return emb[0].to(self.device)

    def score_query(self, query_embedding: torch.Tensor) -> torch.Tensor:
        emb_gpu = self.corpus_embeddings_gpu
        emb_cpu = self.corpus_embeddings_cpu
        if emb_gpu is None and emb_cpu is None:
            raise RuntimeError("No corpus embeddings available.")

        num_docs = (emb_gpu if emb_gpu is not None else emb_cpu).shape[0]
        device = str(self.device)
        # fp16 matmul is not reliably supported on CPU; score in fp32 there.
        compute_dtype = torch.float16 if device != "cpu" else torch.float32
        scores = torch.empty((num_docs,), dtype=torch.float32, device=device)

        chunk = max(1, int(self.max_scoring_batch_size))
        scale = float(self.score_scale)
        q_col = query_embedding.to(compute_dtype).unsqueeze(1)  # [dim, 1]

        for c_start in range(0, num_docs, chunk):
            c_end = min(c_start + chunk, num_docs)
            c_chunk = emb_gpu[c_start:c_end] if emb_gpu is not None else emb_cpu[c_start:c_end].to(device)
            chunk_scores = torch.matmul(c_chunk.to(compute_dtype), q_col).squeeze(1).float() * scale
            scores[c_start:c_end] = chunk_scores

        return scores

    def retrieve_one(
        self,
        query: str,
        *,
        return_markdown: bool = False,
        excluded_ids: Optional[Sequence[str]] = None,
    ) -> Union[Dict[str, float], Tuple[Dict[str, float], Dict[str, str]]]:
        if (
            self.corpus_ids is None
            or (self.corpus_embeddings_gpu is None and self.corpus_embeddings_cpu is None)
            or self.corpus_markdown is None
        ):
            raise RuntimeError("Retriever not initialized. Call retriever.init(...) first.")

        q_emb = self.embed_query(query)
        scores = self.score_query(q_emb)

        if excluded_ids and self.corpus_id_to_idx:
            excluded_indices = []
            for did in set(str(x) for x in excluded_ids):
                if did == "N/A":
                    continue
                idx = self.corpus_id_to_idx.get(did, None)
                if idx is not None:
                    excluded_indices.append(int(idx))
            if excluded_indices:
                scores[torch.tensor(excluded_indices, device=scores.device)] = float("-inf")

        k = min(int(self.top_k), len(self.corpus_ids))
        topk_scores, topk_indices = torch.topk(scores, k)

        ids = self.corpus_ids
        topk_indices_cpu = topk_indices.cpu().tolist()
        topk_scores_cpu = topk_scores.cpu().tolist()
        run = {ids[int(idx)]: float(score) for idx, score in zip(topk_indices_cpu, topk_scores_cpu)}

        if not return_markdown:
            return run

        md = self.corpus_markdown
        markdown_by_id = {ids[int(idx)]: md[int(idx)] for idx in topk_indices_cpu}
        return run, markdown_by_id


class OpenAIEmbedSingletonRetriever:
    """
    Module-level singleton facade.
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._state: Optional[_OpenAIEmbedState] = None

    def init(
        self,
        *,
        dataset_name: str,
        corpus_ids: Sequence[str],
        corpus: Sequence[Dict[str, Any]],
        adapter: str,
        model_id: str,
        device: str = "cuda",
        top_k: int = 100,
        score_scale: float = 1.0,
        corpus_batch_size: int = 32,
        max_scoring_batch_size: int = 4096,
        query_prefix: str = "",
        doc_prefix: str = "",
        query_extra_body: Optional[Dict[str, Any]] = None,
        doc_extra_body: Optional[Dict[str, Any]] = None,
        empty_text_placeholder: str = "[BLANK]",
        normalize: bool = True,
        cache_dir: Union[str, Path] = "cache/api_embeddings",
        request_timeout_s: float = 120.0,
        max_retries: int = 5,
        deployment_revision: str = "",
    ) -> str:
        """
        Initialize for a dataset and return the deployment fingerprint for trace matching.
        """
        with self._lock:
            # Only the agentic pipeline loads .env at construction; do it
            # here too so EMBEDDING_* from .env works for dense runs as well.
            load_dotenv()

            candidate = _OpenAIEmbedState(
                adapter=adapter,
                model_id=model_id,
                device=device,
                score_scale=score_scale,
                corpus_batch_size=corpus_batch_size,
                max_scoring_batch_size=max_scoring_batch_size,
                top_k=top_k,
                cache_dir=Path(cache_dir),
                query_prefix=query_prefix,
                doc_prefix=doc_prefix,
                query_extra_body=dict(query_extra_body or {}),
                doc_extra_body=dict(doc_extra_body or {}),
                empty_text_placeholder=empty_text_placeholder,
                normalize=normalize,
                request_timeout_s=request_timeout_s,
                max_retries=max_retries,
                deployment_revision=deployment_revision,
            )

            # Any profile change means cached in-memory embeddings are stale.
            if self._state is not None and (
                self._state.request_profile() != candidate.request_profile() or self._state.device != candidate.device
            ):
                self.unload()

            if self._state is None:
                # Preflight BEFORE committing: a failed probe must leave the
                # singleton empty so the next init() builds a fresh state
                # (with freshly resolved env) instead of skipping preflight
                # and reusing a client bound to the bad endpoint.
                candidate.preflight()
                self._state = candidate
            else:
                # Refresh credentials and connection settings even on a cache hit.
                self._state.client = candidate.client
                # Update tunables that don't affect embedding bytes.
                self._state.top_k = int(top_k)
                self._state.score_scale = float(score_scale)
                self._state.corpus_batch_size = int(corpus_batch_size)
                self._state.max_scoring_batch_size = int(max_scoring_batch_size)
                self._state.cache_dir = Path(cache_dir)

            state = self._state
            corpus_markdown = [str(doc.get("markdown", "")) for doc in corpus]
            corpus_ids_list = [str(x) for x in corpus_ids]
            corpus_ids_hash10 = hash_corpus_ids10(corpus_ids_list)

            if (
                state.dataset_name == str(dataset_name)
                and state.corpus_ids is not None
                and hash_corpus_ids10(state.corpus_ids) == corpus_ids_hash10
                and state.corpus_embeddings_cpu is not None
            ):
                should_be_on_gpu = state.device != "cpu" and len(corpus_ids_list) <= state.max_scoring_batch_size
                if should_be_on_gpu and state.corpus_embeddings_gpu is None:
                    state.corpus_embeddings_gpu = try_preload_corpus_to_gpu(state.corpus_embeddings_cpu, state.device)
                if not should_be_on_gpu:
                    state.corpus_embeddings_gpu = None
                return state.deployment_fingerprint

            emb_cpu = state._load_or_build_corpus_embeddings(
                dataset_name=str(dataset_name),
                corpus_ids=corpus_ids_list,
                corpus_markdown=corpus_markdown,
            )

            # A dim change behind the same served name (endpoint upgrade,
            # profile edit) would otherwise surface as a cryptic matmul shape
            # error at the first query.
            if (
                state.embedding_dim is not None
                and emb_cpu.numel() > 0
                and int(emb_cpu.shape[-1]) != int(state.embedding_dim)
            ):
                stale_dir = state._index_dir(str(dataset_name), corpus_ids_hash10=corpus_ids_hash10)
                raise RuntimeError(
                    f"Embedding dim mismatch for model {state.model_id!r}: the endpoint returns "
                    f"{state.embedding_dim}-d vectors but the corpus embeddings are "
                    f"{int(emb_cpu.shape[-1])}-d. If the endpoint changed, delete the stale "
                    f"cache at {stale_dir} to re-embed."
                )

            state.dataset_name = str(dataset_name)
            state.corpus_ids = corpus_ids_list
            state.corpus_id_to_idx = {cid: i for i, cid in enumerate(corpus_ids_list)}
            state.corpus_markdown = corpus_markdown
            state.corpus_embeddings_cpu = emb_cpu

            state.corpus_embeddings_gpu = None
            if state.device != "cpu" and emb_cpu.shape[0] <= state.max_scoring_batch_size:
                state.corpus_embeddings_gpu = try_preload_corpus_to_gpu(emb_cpu, state.device)

            return state.deployment_fingerprint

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
                str(query),
                return_markdown=bool(return_markdown),
                excluded_ids=excluded_ids,
            )

    def unload(self) -> None:
        with self._lock:
            if self._state is None:
                return
            try:
                if self._state.corpus_embeddings_gpu is not None:
                    del self._state.corpus_embeddings_gpu
                if self._state.corpus_embeddings_cpu is not None:
                    del self._state.corpus_embeddings_cpu
                if self._state.corpus_markdown is not None:
                    del self._state.corpus_markdown
            finally:
                self._state = None
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# Module-level singleton instance
# ---------------------------------------------------------------------------
retriever = OpenAIEmbedSingletonRetriever()
