# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
ColEmbed singleton retriever (deep module).

This module encapsulates all heavy retrieval operations for the NeMo Retriever
ColEmbed model behind a small interface:

- init(...): load model + corpus embeddings (cached) once
- retrieve(query): run retrieval for a single query string
- unload(): free GPU/CPU memory

The exported `retriever` object is a module-level singleton.

Indexing is **resumable**: corpus embedding work is checkpointed to disk every
``checkpoint_every_n_batches`` batches under the per-cache-key index dir, so a
preempted run resumes from the last completed shard. This mirrors the contract
``hf_dense_retriever`` exposes for pooled dense backends; the only difference
is that ColEmbed shards are 3-D (``[chunk_docs, seq_len, dim]``) because the
model emits ColBERT-style per-token vectors instead of pooled CLS-style
vectors. ``forward_passages`` already pads to a model-level constant
``seq_len`` per batch, so concatenating across chunks along ``dim=0`` is
shape-safe (the last chunk may be partial in the doc dimension only).
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from retrieval_bench.singletons._shared import (
    hash_corpus_ids10 as _hash_corpus_ids10,
)
from retrieval_bench.singletons._shared import (
    iter_with_progress as _iter_with_progress,
)
from retrieval_bench.singletons._shared import (
    normalize_cuda_device as _normalize_cuda_device,
)
from retrieval_bench.singletons._shared import (
    slugify as _slugify,
)

logger = logging.getLogger(__name__)

try:
    import torch
except ImportError as e:  # pragma: no cover
    raise ImportError(
        "Required dependencies not installed for ColEmbed retriever. "
        "Please install at least: torch (and for actual retrieval: transformers, optionally flash-attn)."
    ) from e


@dataclass
class _CacheMeta:
    """
    Metadata persisted alongside ``embeddings.pt`` to validate that a cached
    consolidated tensor matches the current run's parameters before we trust
    it. Mirrors ``hf_dense_retriever._CacheMeta`` in shape and intent; the
    extra ``seq_len`` / ``dim`` fields are colembed-specific (per-token output
    shape) and let us reject caches written with a model whose token width
    has changed under the same model id.
    """

    dataset_name: str
    model_id: str
    num_docs: int
    corpus_ids_hash10: str
    # ColBERT-style per-token output shape. ``-1`` means "not yet known"
    # (e.g. when computed from an empty corpus); valid caches always pin
    # both axes to positive ints.
    seq_len: int
    dim: int
    # Shard-layout parameters baked into the run_key (see ``_index_dir``);
    # carried in meta.json for symmetry with hf_dense_retriever and to make
    # corruption / migration diagnoses easier.
    corpus_batch_size: int
    checkpoint_every_n_batches: int

    def to_json(self) -> Dict[str, Any]:
        return {
            "dataset_name": self.dataset_name,
            "model_id": self.model_id,
            "num_docs": int(self.num_docs),
            "corpus_ids_hash10": self.corpus_ids_hash10,
            "seq_len": int(self.seq_len),
            "dim": int(self.dim),
            "corpus_batch_size": int(self.corpus_batch_size),
            "checkpoint_every_n_batches": int(self.checkpoint_every_n_batches),
        }


class _ColEmbedState:
    def __init__(
        self,
        *,
        model_id: str,
        device: str,
        max_scoring_batch_size: int,
        batch_size: int,
        corpus_batch_size: int,
        checkpoint_every_n_batches: int,
        top_k: int,
        cache_dir: Path,
    ) -> None:
        self.model_id = model_id
        self.device = device
        self.max_scoring_batch_size = int(max_scoring_batch_size)
        self.batch_size = int(batch_size)
        self.corpus_batch_size = int(corpus_batch_size)
        self.top_k = int(top_k)
        self.cache_dir = cache_dir

        try:
            cev = int(checkpoint_every_n_batches)
        except (TypeError, ValueError) as e:
            raise ValueError(
                f"checkpoint_every_n_batches must be a positive int, got {checkpoint_every_n_batches!r}"
            ) from e
        if cev < 1:
            raise ValueError(f"checkpoint_every_n_batches must be >= 1, got {checkpoint_every_n_batches!r}")
        self.checkpoint_every_n_batches = cev

        self.dataset_name: Optional[str] = None
        self.corpus_ids: Optional[List[str]] = None
        self.corpus_markdown: Optional[List[str]] = None
        self.corpus_embeddings_cpu: Optional[torch.Tensor] = None
        self.corpus_embeddings_gpu: Optional[torch.Tensor] = None

        self.model = self._load_model()

    def _load_model(self):
        # CUDA is required (matching the original pipeline behavior).
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available. ColEmbed retriever requires an NVIDIA GPU.")
        device = _normalize_cuda_device(self.device, retriever_name="ColEmbed retriever")
        self.device = device

        # Compatibility shim for torch/transformers version skew.
        from retrieval_bench.utils.torch_compat import patch_torch_is_autocast_enabled

        patch_torch_is_autocast_enabled()

        # Lazy import so importing this module doesn't require transformers.
        from transformers import AutoModel  # type: ignore

        try:
            model = AutoModel.from_pretrained(
                self.model_id,
                device_map=self.device,
                torch_dtype=torch.bfloat16,
                trust_remote_code=True,
                attn_implementation="flash_attention_2",
            )
        except Exception:
            model = AutoModel.from_pretrained(
                self.model_id,
                device_map=self.device,
                torch_dtype=torch.bfloat16,
                trust_remote_code=True,
                attn_implementation="eager",
            )

        model.eval()
        return model

    # ------------------------------------------------------------------
    # Cache layout (parity with hf_dense_retriever)
    #
    #   <cache_dir>/<model_short>/<ds_slug>/<run_key>/
    #     embeddings.pt        # consolidated [N, seq_len, dim]
    #     meta.json            # _CacheMeta
    #     shards/
    #       c00000000.pt       # chunk 0: cev consecutive batches concatenated
    #       c00000001.pt       # ...
    #     progress.json        # shard-layout fingerprint
    #
    # ``run_key`` encodes (corpus_batch_size, query batch_size,
    # checkpoint_every_n_batches, corpus_ids_hash10) plus a 10-char hash of
    # the same fields. Changing any of those produces a distinct directory.
    # ``checkpoint_every_n_batches`` is included only so the on-disk shard
    # layout is self-consistent with the run_key (it does not affect numeric
    # results); we follow the same convention as hf_dense_retriever for
    # symmetry and easier debugging.
    # ------------------------------------------------------------------

    def _index_dir(self, dataset_name: str, *, corpus_ids_hash10: str) -> Path:
        ds_slug = _slugify(dataset_name)
        model_slug = _slugify(self.model_id.split("/")[-1])
        bs_slug = f"bs{int(self.corpus_batch_size)}"
        qbs_slug = f"qbs{int(self.batch_size)}"
        cev_slug = f"cev{int(self.checkpoint_every_n_batches)}"
        key = (
            f"{dataset_name}::{self.model_id}::"
            f"bs{int(self.corpus_batch_size)}::qbs{int(self.batch_size)}::"
            f"cev{int(self.checkpoint_every_n_batches)}::{corpus_ids_hash10}"
        )
        import hashlib

        key_hash = hashlib.sha256(key.encode("utf-8")).hexdigest()[:10]
        run_key = f"{bs_slug}__{qbs_slug}__{cev_slug}__{key_hash}"
        return self.cache_dir / model_slug / ds_slug / run_key

    def _emb_path(self, dataset_name: str, *, corpus_ids_hash10: str) -> Path:
        return self._index_dir(dataset_name, corpus_ids_hash10=corpus_ids_hash10) / "embeddings.pt"

    def _meta_path(self, dataset_name: str, *, corpus_ids_hash10: str) -> Path:
        return self._index_dir(dataset_name, corpus_ids_hash10=corpus_ids_hash10) / "meta.json"

    def _shards_dir(self, dataset_name: str, *, corpus_ids_hash10: str) -> Path:
        return self._index_dir(dataset_name, corpus_ids_hash10=corpus_ids_hash10) / "shards"

    def _progress_path(self, dataset_name: str, *, corpus_ids_hash10: str) -> Path:
        return self._index_dir(dataset_name, corpus_ids_hash10=corpus_ids_hash10) / "progress.json"

    def _shard_path(self, dataset_name: str, *, corpus_ids_hash10: str, chunk_index: int) -> Path:
        return self._shards_dir(dataset_name, corpus_ids_hash10=corpus_ids_hash10) / f"c{chunk_index:08d}.pt"

    def _build_meta(
        self,
        *,
        dataset_name: str,
        corpus_ids_hash10: str,
        num_docs: int,
        seq_len: int,
        dim: int,
    ) -> _CacheMeta:
        return _CacheMeta(
            dataset_name=str(dataset_name),
            model_id=str(self.model_id),
            num_docs=int(num_docs),
            corpus_ids_hash10=str(corpus_ids_hash10),
            seq_len=int(seq_len),
            dim=int(dim),
            corpus_batch_size=int(self.corpus_batch_size),
            checkpoint_every_n_batches=int(self.checkpoint_every_n_batches),
        )

    def _load_meta(self, dataset_name: str, *, corpus_ids_hash10: str) -> Optional[_CacheMeta]:
        p = self._meta_path(dataset_name, corpus_ids_hash10=corpus_ids_hash10)
        if not p.exists():
            return None
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                return None
            return _CacheMeta(
                dataset_name=str(data.get("dataset_name", "")),
                model_id=str(data.get("model_id", "")),
                num_docs=int(data.get("num_docs", -1)),
                corpus_ids_hash10=str(data.get("corpus_ids_hash10", "")),
                seq_len=int(data.get("seq_len", -1)),
                dim=int(data.get("dim", -1)),
                corpus_batch_size=int(data.get("corpus_batch_size", self.corpus_batch_size)),
                checkpoint_every_n_batches=int(data.get("checkpoint_every_n_batches", self.checkpoint_every_n_batches)),
            )
        except Exception:
            return None

    def _meta_matches(
        self,
        meta: _CacheMeta,
        *,
        dataset_name: str,
        corpus_ids_hash10: str,
        num_docs: int,
    ) -> bool:
        try:
            if meta.dataset_name != str(dataset_name):
                return False
            if meta.model_id != str(self.model_id):
                return False
            if int(meta.num_docs) != int(num_docs):
                return False
            if meta.corpus_ids_hash10 != str(corpus_ids_hash10):
                return False
            if int(meta.corpus_batch_size) != int(self.corpus_batch_size):
                return False
            if int(meta.checkpoint_every_n_batches) != int(self.checkpoint_every_n_batches):
                return False
            return True
        except Exception:
            return False

    def _write_meta_atomic(self, meta: _CacheMeta, *, dataset_name: str, corpus_ids_hash10: str) -> None:
        p = self._meta_path(dataset_name, corpus_ids_hash10=corpus_ids_hash10)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".json.tmp")
        tmp.write_text(
            json.dumps(meta.to_json(), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        os.replace(tmp, p)

    # ------------------------------------------------------------------
    # Embedding (resumable)
    # ------------------------------------------------------------------

    def _embed_one_batch(self, batch: Sequence[Any]) -> torch.Tensor:
        """
        Embed a single batch of corpus items and return the per-token tensor
        on CPU.

        Factored out so tests can monkeypatch this with a deterministic fake
        (no GPU / no transformers needed). Mirrors the hf_dense ``_embed_one_batch``
        seam used by ``test_hf_dense_resume``.
        """
        with torch.no_grad():
            batch_embeddings = self.model.forward_passages(batch, batch_size=len(batch))
            out = batch_embeddings.cpu()
            del batch_embeddings
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        return out

    def _embed_corpus_resumable(
        self,
        corpus: Sequence[Any],
        *,
        dataset_name: str,
        corpus_ids_hash10: str,
        progress_desc: Optional[str] = None,
    ) -> torch.Tensor:
        """
        Embed ``corpus`` in fixed-size batches of ``corpus_batch_size`` and
        persist progress as periodic shards on disk so a re-run after
        interruption resumes from the last completed checkpoint.

        Each shard holds ``checkpoint_every_n_batches`` consecutive batches
        concatenated along dim 0 (the last shard may be partial). Layout::

            shards/c00000000.pt  # batches [0 .. cev)            -> [chunk_docs, seq_len, dim]
            shards/c00000001.pt  # batches [cev .. 2*cev)
            ...
            progress.json        # {layout_version, batch_size, ...}

        On every re-entry we:
          1. Validate ``progress.json`` matches current params; on mismatch
             reset the shards directory.
          2. Load the contiguous prefix of valid shard files.
          3. Embed remaining batches, writing each completed chunk atomically
             via .pt.tmp + os.replace.
          4. Concat all chunks along dim 0 and return.

        Caller is responsible for cleaning up ``shards/`` once the
        consolidated ``embeddings.pt`` has been written.
        """
        bs = max(1, int(self.corpus_batch_size))
        n = len(corpus)
        num_batches = (n + bs - 1) // bs
        cev = max(1, int(self.checkpoint_every_n_batches))
        num_chunks = (num_batches + cev - 1) // cev

        shards_dir = self._shards_dir(dataset_name, corpus_ids_hash10=corpus_ids_hash10)
        progress_path = self._progress_path(dataset_name, corpus_ids_hash10=corpus_ids_hash10)
        shards_dir.mkdir(parents=True, exist_ok=True)

        # Layout schema version. Bumping this is the safest way to invalidate
        # previously-written shards if the on-disk format ever changes.
        layout_version = 1

        expected_progress: Dict[str, Any] = {
            "layout_version": layout_version,
            "batch_size": int(bs),
            "checkpoint_every_n_batches": int(cev),
            "num_batches": int(num_batches),
            "num_chunks": int(num_chunks),
            "num_docs": int(n),
            "model_id": str(self.model_id),
            "corpus_ids_hash10": str(corpus_ids_hash10),
        }
        existing_progress: Optional[Dict[str, Any]] = None
        if progress_path.exists():
            try:
                existing_progress = json.loads(progress_path.read_text(encoding="utf-8"))
            except Exception:
                existing_progress = None

        if existing_progress is not None and existing_progress != expected_progress:
            logger.warning("Discarding stale shard checkpoint at %s (params changed)", shards_dir)
            for f in sorted(shards_dir.glob("*.pt")):
                try:
                    f.unlink()
                except OSError:
                    pass
            try:
                progress_path.unlink()
            except OSError:
                pass
            existing_progress = None

        if existing_progress is None:
            tmp = progress_path.with_suffix(".json.tmp")
            tmp.write_text(
                json.dumps(expected_progress, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            os.replace(tmp, progress_path)

        def _chunk_doc_range(chunk_idx: int) -> Tuple[int, int]:
            start = chunk_idx * cev * bs
            end = min(start + cev * bs, n)
            return start, end

        # Load the contiguous prefix of valid chunk shards.
        completed_chunks: List[Optional[torch.Tensor]] = [None] * num_chunks
        first_missing_chunk = num_chunks
        for c_idx in range(num_chunks):
            shard_path = self._shard_path(
                dataset_name,
                corpus_ids_hash10=corpus_ids_hash10,
                chunk_index=c_idx,
            )
            if not shard_path.exists():
                first_missing_chunk = c_idx
                break
            try:
                t = torch.load(shard_path, map_location="cpu", weights_only=True)
                d_start, d_end = _chunk_doc_range(c_idx)
                expected_rows = d_end - d_start
                if not isinstance(t, torch.Tensor) or t.shape[0] != expected_rows:
                    raise ValueError(f"shard {shard_path} has unexpected shape {tuple(t.shape)}")
                completed_chunks[c_idx] = t
            except Exception:
                logger.warning(
                    "Discarding corrupt shard %s; will recompute from this chunk",
                    shard_path,
                )
                # Drop this shard and any later shards (they may now mismatch
                # the recovered prefix's seq_len/dim if the model changed).
                for stale in range(c_idx, num_chunks):
                    p = self._shard_path(
                        dataset_name,
                        corpus_ids_hash10=corpus_ids_hash10,
                        chunk_index=stale,
                    )
                    if p.exists():
                        try:
                            p.unlink()
                        except OSError:
                            pass
                    completed_chunks[stale] = None
                first_missing_chunk = c_idx
                break

        if first_missing_chunk > 0:
            done_docs = first_missing_chunk * cev * bs
            print(
                f"[cache] resuming corpus embedding: {first_missing_chunk}/{num_chunks} chunks "
                f"(~{min(done_docs, n)}/{n} docs) already on disk at {shards_dir}"
            )

        first_missing_batch = first_missing_chunk * cev

        with torch.no_grad():
            buffered: List[torch.Tensor] = []
            current_chunk = first_missing_chunk
            for b_idx in _iter_with_progress(
                range(first_missing_batch, num_batches),
                total=max(0, num_batches - first_missing_batch),
                desc=progress_desc or f"Indexing corpus ({self.model_id.split('/')[-1]})",
            ):
                start = b_idx * bs
                end = min(start + bs, n)
                buffered.append(self._embed_one_batch(corpus[start:end]))

                # Flush a chunk shard either when the chunk is full or this
                # is the very last batch of the run.
                next_chunk_boundary = (current_chunk + 1) * cev
                is_last_batch = (b_idx + 1) == num_batches
                if (b_idx + 1) == next_chunk_boundary or is_last_batch:
                    chunk_tensor = (
                        torch.cat(buffered, dim=0)
                        if buffered
                        else torch.empty((0, 0, 0), dtype=torch.float16, device="cpu")
                    )
                    shard_path = self._shard_path(
                        dataset_name,
                        corpus_ids_hash10=corpus_ids_hash10,
                        chunk_index=current_chunk,
                    )
                    tmp = shard_path.with_suffix(".pt.tmp")
                    torch.save(chunk_tensor, tmp)
                    os.replace(tmp, shard_path)
                    completed_chunks[current_chunk] = chunk_tensor
                    buffered = []
                    current_chunk += 1

        if num_chunks == 0:
            return torch.empty((0, 0, 0), dtype=torch.float16, device="cpu")
        return torch.cat([t for t in completed_chunks if t is not None], dim=0)

    def _load_or_build_corpus_embeddings(
        self,
        *,
        dataset_name: str,
        corpus_ids: Sequence[str],
        corpus: Sequence[Any],
    ) -> torch.Tensor:
        corpus_ids_hash10 = _hash_corpus_ids10(corpus_ids)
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

        # Build from scratch (or resume from prior shard checkpoints).
        emb_path.parent.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        model_short = self.model_id.split("/")[-1]
        progress_desc = f"Indexing corpus ({dataset_name} | {model_short})"
        emb = self._embed_corpus_resumable(
            corpus,
            dataset_name=dataset_name,
            corpus_ids_hash10=corpus_ids_hash10,
            progress_desc=progress_desc,
        )
        elapsed = time.time() - t0
        print(f"[cache] corpus embedding took {elapsed:.1f}s ({len(corpus)} docs)")

        tmp = emb_path.with_suffix(".pt.tmp")
        torch.save(emb, tmp)
        os.replace(tmp, emb_path)

        # Per-token output shape for meta. ``emb`` is [N, seq_len, dim] when
        # populated; degenerate empty corpora get a [0, 0, 0] sentinel.
        if emb.dim() == 3 and emb.shape[0] > 0:
            seq_len = int(emb.shape[1])
            dim = int(emb.shape[2])
        else:
            seq_len = -1
            dim = -1
        self._write_meta_atomic(
            self._build_meta(
                dataset_name=dataset_name,
                corpus_ids_hash10=corpus_ids_hash10,
                num_docs=len(corpus_ids),
                seq_len=seq_len,
                dim=dim,
            ),
            dataset_name=dataset_name,
            corpus_ids_hash10=corpus_ids_hash10,
        )

        # Consolidated embeddings + meta are now durably on disk; the shard
        # checkpoints have served their purpose. Best-effort cleanup.
        shards_dir = self._shards_dir(dataset_name, corpus_ids_hash10=corpus_ids_hash10)
        progress_path = self._progress_path(dataset_name, corpus_ids_hash10=corpus_ids_hash10)
        try:
            for f in shards_dir.glob("*.pt"):
                try:
                    f.unlink()
                except OSError:
                    pass
            if shards_dir.exists():
                try:
                    shards_dir.rmdir()
                except OSError:
                    pass
            if progress_path.exists():
                progress_path.unlink()
        except Exception:
            logger.debug("Shard cleanup skipped at %s", shards_dir, exc_info=True)

        return emb

    # ------------------------------------------------------------------
    # Query path (unchanged)
    # ------------------------------------------------------------------

    def _embed_query(self, query: str) -> torch.Tensor:
        with torch.no_grad():
            q_emb = self.model.forward_queries([query], batch_size=1).detach()
        return q_emb[0].to(self.device)  # [seq_len, dim] on GPU

    def _score_query(self, query_embedding: torch.Tensor) -> torch.Tensor:
        emb_gpu = self.corpus_embeddings_gpu
        emb_cpu = self.corpus_embeddings_cpu
        if emb_gpu is None and emb_cpu is None:
            raise RuntimeError("No corpus embeddings available.")

        num_corpus = (emb_gpu if emb_gpu is not None else emb_cpu).shape[0]
        device = self.device
        scores = torch.empty(num_corpus, dtype=torch.float32, device=device)

        chunk = max(1, int(self.max_scoring_batch_size))

        with torch.no_grad():
            q_t = query_embedding.transpose(0, 1)  # [dim, q_seq]

            for c_start in range(0, num_corpus, chunk):
                c_end = min(c_start + chunk, num_corpus)
                c_chunk = emb_gpu[c_start:c_end] if emb_gpu is not None else emb_cpu[c_start:c_end].to(device)
                token_sims = torch.matmul(c_chunk, q_t)  # [chunk, c_seq, q_seq]
                chunk_scores = token_sims.max(dim=1).values.float().sum(dim=1)  # [chunk]
                scores[c_start:c_end] = chunk_scores

        return scores

    def retrieve_one(
        self, query: str, *, return_markdown: bool = False
    ) -> Union[Dict[str, float], Tuple[Dict[str, float], Dict[str, str]]]:
        if (
            self.corpus_ids is None
            or (self.corpus_embeddings_gpu is None and self.corpus_embeddings_cpu is None)
            or self.corpus_markdown is None
        ):
            raise RuntimeError("Retriever not initialized. Call retriever.init(...) first.")

        q_emb = self._embed_query(query)
        scores = self._score_query(q_emb)

        k = min(self.top_k, len(self.corpus_ids))
        topk_scores, topk_indices = torch.topk(scores, k)

        corpus_ids = self.corpus_ids
        topk_indices_cpu = topk_indices.cpu().tolist()
        topk_scores_cpu = topk_scores.cpu().tolist()
        run = {corpus_ids[int(idx)]: float(score) for idx, score in zip(topk_indices_cpu, topk_scores_cpu)}

        if not return_markdown:
            return run

        corpus_markdown = self.corpus_markdown
        markdown_by_id = {corpus_ids[int(idx)]: corpus_markdown[int(idx)] for idx in topk_indices_cpu}
        return run, markdown_by_id


class ColEmbedSingletonRetriever:
    """
    A module-level singleton facade for ColEmbed retrieval.

    This wrapper provides explicit lifecycle calls (init/unload) while still
    maintaining a single global instance and hiding all retrieval complexity.
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._state: Optional[_ColEmbedState] = None

    def init(
        self,
        *,
        dataset_name: str,
        corpus_ids: Sequence[str],
        corpus: Sequence[Dict[str, Any]],
        model_id: str = "nvidia/llama-nemoretriever-colembed-1b-v1",
        device: str = "cuda",
        top_k: int = 100,
        batch_size: int = 32,
        corpus_batch_size: int = 32,
        max_scoring_batch_size: int = 256,
        checkpoint_every_n_batches: int = 32,
        cache_dir: str | Path = "cache/embeddings",
    ) -> None:
        """
        Initialize (or re-initialize) the singleton for a given dataset/corpus.

        - Model is loaded once per process (unless model_id/device changes).
        - Corpus embeddings are loaded from cache or computed once per dataset,
          with shard-level checkpointing so a preempted run resumes from the
          last completed checkpoint shard rather than restarting from doc 0.
        """
        with self._lock:
            cache_dir = Path(cache_dir)

            # If state exists but model configuration changed, fully unload.
            if self._state is not None and (self._state.model_id != model_id or self._state.device != device):
                self.unload()

            if self._state is None:
                self._state = _ColEmbedState(
                    model_id=model_id,
                    device=device,
                    max_scoring_batch_size=max_scoring_batch_size,
                    batch_size=batch_size,
                    corpus_batch_size=corpus_batch_size,
                    checkpoint_every_n_batches=checkpoint_every_n_batches,
                    top_k=top_k,
                    cache_dir=cache_dir,
                )
            else:
                # Update tunables (safe). Re-validate ``cev`` here so callers
                # that pass a bad value get the same error as a fresh init.
                try:
                    cev = int(checkpoint_every_n_batches)
                except (TypeError, ValueError) as e:
                    raise ValueError(
                        f"checkpoint_every_n_batches must be a positive int, got {checkpoint_every_n_batches!r}"
                    ) from e
                if cev < 1:
                    raise ValueError(f"checkpoint_every_n_batches must be >= 1, got {checkpoint_every_n_batches!r}")
                self._state.top_k = top_k
                self._state.batch_size = int(batch_size)
                self._state.corpus_batch_size = int(corpus_batch_size)
                self._state.max_scoring_batch_size = int(max_scoring_batch_size)
                self._state.checkpoint_every_n_batches = cev
                self._state.cache_dir = cache_dir

            # If already initialized for the same dataset with same corpus_ids length, keep as-is.
            if (
                self._state.dataset_name == dataset_name
                and self._state.corpus_ids is not None
                and len(self._state.corpus_ids) == len(corpus_ids)
            ):
                return

            corpus_images = [doc["image"] for doc in corpus]
            corpus_markdown = [doc["markdown"] for doc in corpus]

            # (Re)load corpus embeddings for this dataset/corpus.
            corpus_embeddings_cpu = self._state._load_or_build_corpus_embeddings(
                dataset_name=dataset_name,
                corpus_ids=corpus_ids,
                corpus=corpus_images,
            )

            self._state.dataset_name = dataset_name
            self._state.corpus_ids = list(corpus_ids)
            self._state.corpus_markdown = corpus_markdown
            self._state.corpus_embeddings_cpu = corpus_embeddings_cpu

            self._state.corpus_embeddings_gpu = None
            if corpus_embeddings_cpu.shape[0] <= self._state.max_scoring_batch_size:
                self._state.corpus_embeddings_gpu = corpus_embeddings_cpu.to(self._state.device)

    def retrieve(
        self, query: str, *, return_markdown: bool = False
    ) -> Union[Dict[str, float], Tuple[Dict[str, float], Dict[str, str]]]:
        """
        Retrieve top-k corpus items for a single query.

        Note: This method intentionally uses a lock to remain safe if called from
        multiple threads in the future (GPU inference + shared model).
        """
        with self._lock:
            if self._state is None:
                raise RuntimeError("Retriever not initialized. Call retriever.init(...) first.")
            return self._state.retrieve_one(query, return_markdown=return_markdown)

    def unload(self) -> None:
        """Free model + embeddings and release GPU memory."""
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
                if getattr(self._state, "model", None) is not None:
                    del self._state.model
            finally:
                self._state = None
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# Module-level singleton instance
# ---------------------------------------------------------------------------
retriever = ColEmbedSingletonRetriever()
