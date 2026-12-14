# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
HuggingFace dense-text singleton retriever.

This retriever is designed for instruction-tuned embedding models like:
  - hanhainebula/reason-embed-llama-3.1-8b-0928

Workflow assumptions (intentional):
- GPU-only: this model is too large for practical CPU use in our workflow.
- Corpus documents are embedded from the ViDoRe v3 `markdown` field (text).
- Queries default to the wrapper format:
    Instruct: <task_description>\nQuery: <query_text>
  but can alternatively use a full `query_prefix` (for models trained that way).
- Pooling is configurable: mean (default) or last-token pooling.

The exported `retriever` object is a module-level singleton with explicit lifecycle:
  init(...) -> retrieve(...) -> unload()
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from retrieval_bench.nemo_agentic.context import (
    RetrieverContextConfig,
    RetrieverContextFormatter,
    RetrieverContextMode,
    validate_retriever_context_config,
)
from retrieval_bench.pipeline_evaluation.corpus_source import corpus_name_for_dataset
from retrieval_bench.singletons._shared import iter_with_progress as _iter_with_progress

logger = logging.getLogger(__name__)
_ANN_BACKEND_NONE = "none"
_ANN_BACKEND_FAISS = "faiss"
_SUPPORTED_ANN_BACKENDS = {_ANN_BACKEND_NONE, _ANN_BACKEND_FAISS}
_FAISS_FLAT_ADD_BATCH_SIZE = 100_000

try:
    import torch
    import torch.nn.functional as F  # noqa: N812
except ImportError as e:  # pragma: no cover
    raise ImportError("Required dependencies not installed for HF dense retriever. Install: torch") from e


def _hash_corpus_ids10(corpus_ids: Sequence[str]) -> str:
    h = hashlib.sha256()
    for cid in corpus_ids:
        h.update(str(cid).encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()[:10]


def _slugify(value: str) -> str:
    v = (value or "").strip().replace("/", "__")
    return v or "unnamed"


def _normalize_ann_backend(value: Any) -> str:
    backend = str(value or _ANN_BACKEND_NONE).strip().lower()
    if backend not in _SUPPORTED_ANN_BACKENDS:
        raise ValueError(
            f"Invalid ann_backend {value!r}. Must be one of: {', '.join(sorted(_SUPPORTED_ANN_BACKENDS))}."
        )
    return backend


def _last_token_pool(last_hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """
    Pool sentence embedding using the last non-pad token (handles left vs right padding).

    Copied from the reason-embed model card reference implementation.
    """
    # attention_mask: [bs, seq]
    # last_hidden_states: [bs, seq, dim]
    left_padding = attention_mask[:, -1].sum() == attention_mask.shape[0]
    if bool(left_padding):
        return last_hidden_states[:, -1]
    sequence_lengths = attention_mask.sum(dim=1) - 1
    batch_size = last_hidden_states.shape[0]
    return last_hidden_states[torch.arange(batch_size, device=last_hidden_states.device), sequence_lengths]


def _mean_pool(
    last_hidden_states: torch.Tensor,
    attention_mask: torch.Tensor,
    *,
    embedding_dim: Optional[int] = None,
) -> torch.Tensor:
    """
    Mean pool over non-pad tokens.

    attention_mask: [bs, seq] (0/1)
    last_hidden_states: [bs, seq, dim]

    If ``embedding_dim`` is provided (Matryoshka representation truncation),
    the pooled vector is sliced to ``[:, :embedding_dim]`` *before* L2
    normalization so the resulting unit vector lives in the truncated subspace.
    """
    # Upcast is important for numeric stability (matches training/eval reference).
    last_hidden_states = last_hidden_states.to(torch.float32)
    last_hidden_states_masked = last_hidden_states.masked_fill(~attention_mask[..., None].bool(), 0.0)
    denom = attention_mask.sum(dim=1)[..., None].to(torch.float32).clamp(min=1.0)
    embedding = last_hidden_states_masked.sum(dim=1) / denom
    if embedding_dim is not None and int(embedding_dim) > 0:
        embedding = embedding[:, : int(embedding_dim)]
    embedding = F.normalize(embedding, dim=-1)

    # Keep stored embeddings compact (CPU cache is large); compute in fp32, store in fp16.
    return embedding.to(torch.float16)


_VALID_QUANTIZATIONS = ("none", "tanh_int8")


def _apply_tanh_int8_quantization(embeddings: torch.Tensor) -> torch.Tensor:
    """PPLX-style INT8 quantization: floor(127 * tanh(x) + 0.5).

    Output is a float-dtype tensor with integer-valued entries in
    ``{-127, ..., 127}``. Computed in fp32 for tanh precision, then cast back
    to the original dtype so downstream kernels (e.g. F.normalize) keep their
    expected precision.
    """
    orig_dtype = embeddings.dtype
    x = embeddings.to(torch.float32)
    q = (127.0 * torch.tanh(x) + 0.5).floor()
    return q.to(orig_dtype)


def _is_pathlike_model_id(model_id: str) -> bool:
    m = str(model_id or "")
    if not m:
        return False
    if m.startswith(("~", "/", "./", "../")):
        return True
    # If the expanded path exists locally, treat it as a path.
    try:
        p = Path(os.path.expanduser(m))
        return p.exists()
    except Exception:
        return False


def _normalize_model_id(model_id: str) -> str:
    m = str(model_id or "")
    if _is_pathlike_model_id(m):
        return os.path.expanduser(m)
    return m


def _wrap_instruct(task_description: str, query: str) -> str:
    return f"Instruct: {task_description}\nQuery: {query}"


@dataclass(frozen=True, slots=True)
class _CacheMeta:
    # ``corpus_name`` is the cache-key identifier and collapses across
    # dataset_name aliases that share a corpus (e.g. trqa/wiki1 +
    # trqa/wiki2 both map to ``trqa__wiki_partial``). For every dataset without
    # an alias, ``corpus_name == dataset_name``.
    corpus_name: str
    model_id: str
    max_length: int
    pooling: str
    doc_prefix: str
    num_docs: int
    corpus_ids_hash10: str
    quantization: str = "none"
    embedding_dim: Optional[int] = None
    # Shard-layout parameters. These DO affect the cache key (the user wants
    # different batch sizes to produce independent caches because in practice
    # batch size can occasionally perturb numeric results), but they are
    # *informational* on consolidated embeddings — the cache key folds them
    # in for both consolidated and in-progress runs.
    corpus_batch_size: int = 1
    checkpoint_every_n_batches: int = 32
    backend_adapter: str = "hf"
    adapter_config_fingerprint: str = ""
    cache_namespace: str = ""

    def to_json(self) -> Dict[str, Any]:
        out = {
            "corpus_name": self.corpus_name,
            # Legacy field name; written for backwards-compat with tools that
            # still grep for ``dataset_name`` in meta.json. Read with the
            # same fallback in ``_load_meta``.
            "dataset_name": self.corpus_name,
            "model_id": self.model_id,
            "max_length": int(self.max_length),
            "pooling": str(self.pooling),
            "doc_prefix": str(self.doc_prefix),
            "num_docs": int(self.num_docs),
            "corpus_ids_hash10": self.corpus_ids_hash10,
            "quantization": str(self.quantization),
            "embedding_dim": (None if self.embedding_dim is None else int(self.embedding_dim)),
            "corpus_batch_size": int(self.corpus_batch_size),
            "checkpoint_every_n_batches": int(self.checkpoint_every_n_batches),
            "backend_adapter": str(self.backend_adapter),
            "cache_namespace": str(self.cache_namespace),
        }
        if self.adapter_config_fingerprint:
            out["adapter_config_fingerprint"] = str(self.adapter_config_fingerprint)
        return out


class _HfDenseState:
    def __init__(
        self,
        *,
        model_id: str,
        device: str,
        max_length: int,
        pooling: str,
        doc_prefix: str,
        query_prefix: Optional[str],
        task_description: str,
        score_scale: float,
        batch_size: int,
        corpus_batch_size: int,
        max_scoring_batch_size: int,
        top_k: int,
        cache_dir: Path,
        use_sdpa_mask: bool = False,
        quantization: str = "none",
        embedding_dim: Optional[int] = None,
        checkpoint_every_n_batches: int = 32,
        embedding_rank: int = 0,
        embedding_world_size: int = 1,
        ann_backend: str = _ANN_BACKEND_NONE,
        ann_cache_dir: str | Path = "cache/faiss",
        backend_adapter: str = "hf",
        adapter_config_fingerprint: str = "",
        cache_namespace: str = "",
    ) -> None:
        self.model_id = str(model_id)
        self.backend_adapter = str(backend_adapter or "hf")
        self.adapter_config_fingerprint = str(adapter_config_fingerprint or "")
        self.cache_namespace = str(cache_namespace or "")
        self.device = str(device)
        self.max_length = int(max_length)
        self.pooling = str(pooling)
        self.doc_prefix = str(doc_prefix)
        self.query_prefix = str(query_prefix) if isinstance(query_prefix, str) else None
        self.task_description = str(task_description)
        self.score_scale = float(score_scale)
        self.batch_size = int(batch_size)
        self.corpus_batch_size = int(corpus_batch_size)
        self.max_scoring_batch_size = int(max_scoring_batch_size)
        self.top_k = int(top_k)
        self.cache_dir = cache_dir
        self.ann_backend = _normalize_ann_backend(ann_backend)
        self.ann_index = "Flat" if self.ann_backend == _ANN_BACKEND_FAISS else None
        self.ann_cache_dir = Path(ann_cache_dir)
        self.use_sdpa_mask = bool(use_sdpa_mask)
        try:
            cev = int(checkpoint_every_n_batches)
        except (TypeError, ValueError) as e:
            raise ValueError(
                f"checkpoint_every_n_batches must be a positive int, got {checkpoint_every_n_batches!r}"
            ) from e
        if cev < 1:
            raise ValueError(f"checkpoint_every_n_batches must be >= 1, got {checkpoint_every_n_batches!r}")
        self.checkpoint_every_n_batches = cev
        try:
            rank_i = int(embedding_rank)
            world_i = int(embedding_world_size)
        except (TypeError, ValueError) as e:
            raise ValueError(
                f"embedding_rank/world_size must be ints, got rank={embedding_rank!r}, world={embedding_world_size!r}"
            ) from e
        if world_i < 1:
            raise ValueError(f"embedding_world_size must be >= 1, got {world_i!r}")
        if rank_i < 0 or rank_i >= world_i:
            raise ValueError(f"embedding_rank must satisfy 0 <= rank < world_size, got rank={rank_i}, world={world_i}")
        self.embedding_rank = rank_i
        self.embedding_world_size = world_i

        quant = str(quantization or "none").strip().lower()
        if quant not in _VALID_QUANTIZATIONS:
            raise ValueError(
                f"Unsupported quantization {quantization!r}. Must be one of: {', '.join(_VALID_QUANTIZATIONS)}"
            )
        self.quantization = quant

        if embedding_dim is None:
            self.embedding_dim: Optional[int] = None
        else:
            try:
                ed = int(embedding_dim)
            except (TypeError, ValueError) as e:
                raise ValueError(f"embedding_dim must be a positive int or None, got {embedding_dim!r}") from e
            if ed <= 0:
                raise ValueError(f"embedding_dim must be a positive int or None, got {embedding_dim!r}")
            self.embedding_dim = ed

        self.dataset_name: Optional[str] = None
        self.corpus_ids: Optional[List[str]] = None
        self.corpus_id_to_idx: Optional[Dict[str, int]] = None
        self.corpus_markdown: Optional[List[str]] = None
        self.corpus_embeddings_cpu: Optional[torch.Tensor] = None  # [n, dim] float16
        self.corpus_embeddings_gpu: Optional[torch.Tensor] = None  # [n, dim] float16
        self.ann_index_obj: Optional[Any] = None
        self.ann_docids: Optional[List[str]] = None

        self.tokenizer, self.model = self._load_model_and_tokenizer()

    def _pool(self, last_hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        mode = str(self.pooling or "last_token").strip().lower()
        ed = self.embedding_dim

        if self.quantization == "tanh_int8":
            # Mirror training-time order: pool -> [MRL truncate] -> tanh_int8 -> L2 normalize.
            # Compute everything in fp32 for tanh precision, cast to fp16 at the end
            # to match the existing cache dtype contract.
            if mode in ("mean", "avg", "average"):
                hidden = last_hidden_states.to(torch.float32)
                hidden_masked = hidden.masked_fill(~attention_mask[..., None].bool(), 0.0)
                denom = attention_mask.sum(dim=1)[..., None].to(torch.float32).clamp(min=1.0)
                pooled = hidden_masked.sum(dim=1) / denom
            else:
                pooled = _last_token_pool(last_hidden_states, attention_mask).to(torch.float32)
            if ed is not None:
                if ed > pooled.shape[-1]:
                    raise ValueError(
                        f"embedding_dim={ed} exceeds pooled width {pooled.shape[-1]} for model {self.model_id}"
                    )
                pooled = pooled[:, :ed]
            pooled = _apply_tanh_int8_quantization(pooled)
            pooled = F.normalize(pooled, dim=-1)
            return pooled.to(torch.float16)

        if mode in ("mean", "avg", "average"):
            # Legacy mean-pool path: _mean_pool handles the (optional) MRL slice
            # in fp32 before its internal L2 normalization.
            return _mean_pool(last_hidden_states, attention_mask, embedding_dim=ed)
        # Default / legacy last-token. Caller (_embed_texts_batched / embed_query)
        # applies F.normalize after this returns, so slicing here gives the
        # correct unit vector in the truncated subspace.
        pooled = _last_token_pool(last_hidden_states, attention_mask)
        if ed is not None:
            if ed > pooled.shape[-1]:
                raise ValueError(
                    f"embedding_dim={ed} exceeds pooled width {pooled.shape[-1]} for model {self.model_id}"
                )
            pooled = pooled[..., :ed]
        return pooled

    def _load_model_and_tokenizer(self):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available. This dense retriever requires an NVIDIA GPU.")
        if not str(self.device).startswith("cuda"):
            raise RuntimeError(
                f"Invalid device '{self.device}'. This dense retriever is GPU-only; use 'cuda'/'cuda:0'."
            )

        # Compatibility shim for torch/transformers version skew.
        from retrieval_bench.utils.torch_compat import patch_torch_is_autocast_enabled

        patch_torch_is_autocast_enabled()

        from transformers import AutoModel, AutoTokenizer  # type: ignore

        tokenizer = AutoTokenizer.from_pretrained(self.model_id, trust_remote_code=True)
        model = AutoModel.from_pretrained(
            self.model_id,
            trust_remote_code=True,
            torch_dtype=torch.bfloat16,
        )
        model.eval()
        model.to(self.device)
        return tokenizer, model

    def _index_dir(self, corpus_name: str, *, corpus_ids_hash10: str) -> Path:
        # Layout (one dir per (model, corpus, run_key)):
        #   <cache_dir>/<model_short>/<corpus_slug>/<run_key>/
        #     where <run_key> encodes max_length, pooling, doc_prefix,
        #     quantization, embedding_dim, corpus_batch_size,
        #     checkpoint_every_n_batches, AND a 10-char hash of the same
        #     fields (so the hash and the human-readable segment carry the
        #     same params -- changing any of them produces a new dir).
        #
        # ``corpus_name`` collapses dataset_name aliases that share a corpus
        # (e.g. trqa/wiki1 + trqa/wiki2 both key under ``trqa__wiki_partial``); see
        # ``corpus_name_for_dataset``. For all other datasets it equals
        # ``dataset_name``.
        corpus_slug = _slugify(corpus_name)
        model_slug = _slugify(self.model_id.split("/")[-1])
        doc_slug = _slugify(self.doc_prefix)[:32]
        pool_slug = _slugify(self.pooling)
        quant_slug = _slugify(self.quantization)
        ed_slug = "full" if self.embedding_dim is None else f"d{int(self.embedding_dim)}"
        bs_slug = f"bs{int(self.corpus_batch_size)}"
        cev_slug = f"cev{int(self.checkpoint_every_n_batches)}"
        key = (
            f"{corpus_name}::{self.model_id}::{self.max_length}::{pool_slug}::"
            f"{self.doc_prefix}::{corpus_ids_hash10}::q{quant_slug}::{ed_slug}::"
            f"bs{int(self.corpus_batch_size)}::cev{int(self.checkpoint_every_n_batches)}"
        )
        adapter_slug = _slugify(str(getattr(self, "backend_adapter", "hf")))
        if adapter_slug != "hf":
            key += f"::backend_adapter={adapter_slug}"
        adapter_config_fingerprint = str(getattr(self, "adapter_config_fingerprint", ""))
        adapter_config_slug = _slugify(adapter_config_fingerprint) if adapter_config_fingerprint else ""
        if adapter_config_slug:
            key += f"::adapter_config_fingerprint={adapter_config_slug}"
        namespace_raw = str(getattr(self, "cache_namespace", ""))
        namespace_slug = _slugify(namespace_raw) if namespace_raw else ""
        if namespace_slug:
            key += f"::cache_namespace={namespace_slug}"
        key_hash = hashlib.sha256(key.encode("utf-8")).hexdigest()[:10]
        run_key = (
            f"len{self.max_length}__{pool_slug}__doc{doc_slug}__q{quant_slug}__{ed_slug}__"
            f"{bs_slug}__{cev_slug}__{key_hash}"
        )
        if adapter_slug != "hf":
            adapter_part = f"adapter_{adapter_slug}"
            if adapter_config_slug:
                adapter_part += f"_cfg_{adapter_config_slug}"
            run_key = (
                f"len{self.max_length}__{pool_slug}__doc{doc_slug}__q{quant_slug}__{ed_slug}__"
                f"{bs_slug}__{cev_slug}__{adapter_part}__{key_hash}"
            )
        if namespace_slug:
            run_key = f"ns_{namespace_slug}__{run_key}"
        return self.cache_dir / model_slug / corpus_slug / run_key

    def _meta_path(self, corpus_name: str, *, corpus_ids_hash10: str) -> Path:
        return self._index_dir(corpus_name, corpus_ids_hash10=corpus_ids_hash10) / "meta.json"

    def _emb_path(self, corpus_name: str, *, corpus_ids_hash10: str) -> Path:
        return self._index_dir(corpus_name, corpus_ids_hash10=corpus_ids_hash10) / "embeddings.pt"

    def _shards_dir(self, corpus_name: str, *, corpus_ids_hash10: str) -> Path:
        return self._index_dir(corpus_name, corpus_ids_hash10=corpus_ids_hash10) / "shards"

    def _progress_path(self, corpus_name: str, *, corpus_ids_hash10: str) -> Path:
        return self._index_dir(corpus_name, corpus_ids_hash10=corpus_ids_hash10) / "progress.json"

    def _shard_path(self, corpus_name: str, *, corpus_ids_hash10: str, chunk_index: int) -> Path:
        """Path to the shard file holding a single checkpoint chunk.

        A chunk is `checkpoint_every_n_batches` consecutive batches concatenated
        into one tensor (the last chunk may be partial). Naming uses ``cNNNNNNNN.pt``
        so it's visually distinguishable from any prior per-batch ``NNNNNNNN.pt``
        layout.
        """
        return self._shards_dir(corpus_name, corpus_ids_hash10=corpus_ids_hash10) / f"c{chunk_index:08d}.pt"

    def _faiss_run_key(self, corpus_name: str, *, corpus_ids_hash10: str) -> str:
        namespace_raw = str(getattr(self, "cache_namespace", ""))
        namespace_slug = _slugify(namespace_raw) if namespace_raw else ""
        key = f"{corpus_name}::{self.model_id}::{corpus_ids_hash10}::indexFlat::metric_inner_product"
        if namespace_slug:
            key += f"::cache_namespace={namespace_slug}"
        key_hash = hashlib.sha256(key.encode("utf-8")).hexdigest()[:10]
        return f"index_flat__{key_hash}"

    def _faiss_dir(self, corpus_name: str, *, corpus_ids_hash10: str) -> Path:
        emb_dir = self._index_dir(corpus_name, corpus_ids_hash10=corpus_ids_hash10)
        try:
            rel = emb_dir.relative_to(self.cache_dir)
        except ValueError:
            rel = Path(_slugify(self.model_id.split("/")[-1])) / _slugify(corpus_name) / emb_dir.name
        return self.ann_cache_dir / rel / self._faiss_run_key(corpus_name, corpus_ids_hash10=corpus_ids_hash10)

    def _faiss_index_path(self, corpus_name: str, *, corpus_ids_hash10: str) -> Path:
        return self._faiss_dir(corpus_name, corpus_ids_hash10=corpus_ids_hash10) / "index.faiss"

    def _faiss_meta_path(self, corpus_name: str, *, corpus_ids_hash10: str) -> Path:
        return self._faiss_dir(corpus_name, corpus_ids_hash10=corpus_ids_hash10) / "meta.json"

    def _faiss_docids_path(self, corpus_name: str, *, corpus_ids_hash10: str) -> Path:
        return self._faiss_dir(corpus_name, corpus_ids_hash10=corpus_ids_hash10) / "docids.jsonl"

    def _build_meta(self, *, corpus_name: str, corpus_ids_hash10: str, num_docs: int) -> _CacheMeta:
        return _CacheMeta(
            corpus_name=str(corpus_name),
            model_id=str(self.model_id),
            max_length=int(self.max_length),
            pooling=str(self.pooling),
            doc_prefix=str(self.doc_prefix),
            num_docs=int(num_docs),
            corpus_ids_hash10=str(corpus_ids_hash10),
            quantization=str(self.quantization),
            embedding_dim=self.embedding_dim,
            corpus_batch_size=int(self.corpus_batch_size),
            checkpoint_every_n_batches=int(self.checkpoint_every_n_batches),
            backend_adapter=str(getattr(self, "backend_adapter", "hf")),
            adapter_config_fingerprint=str(getattr(self, "adapter_config_fingerprint", "")),
            cache_namespace=str(getattr(self, "cache_namespace", "")),
        )

    def _load_meta(self, corpus_name: str, *, corpus_ids_hash10: str) -> Optional[_CacheMeta]:
        p = self._meta_path(corpus_name, corpus_ids_hash10=corpus_ids_hash10)
        if not p.exists():
            return None
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                return None
            ed_raw = data.get("embedding_dim", None)
            ed = None if ed_raw is None else int(ed_raw)
            # bs/cev are optional in older meta.json files; default to the
            # current state so legacy meta.json (migrated by the rename
            # script) still validates against the current run.
            cbs_raw = data.get("corpus_batch_size", self.corpus_batch_size)
            cev_raw = data.get("checkpoint_every_n_batches", self.checkpoint_every_n_batches)
            # Backwards-compat: meta.json files written before the
            # corpus_name refactor used "dataset_name" as the cache-key
            # field. Fall back to it on read.
            cn_raw = data.get("corpus_name") or data.get("dataset_name", "")
            return _CacheMeta(
                corpus_name=str(cn_raw),
                model_id=str(data.get("model_id", "")),
                max_length=int(data.get("max_length", -1)),
                pooling=str(data.get("pooling", "")),
                doc_prefix=str(data.get("doc_prefix", "")),
                num_docs=int(data.get("num_docs", -1)),
                corpus_ids_hash10=str(data.get("corpus_ids_hash10", "")),
                quantization=str(data.get("quantization", "none")),
                embedding_dim=ed,
                corpus_batch_size=int(cbs_raw),
                checkpoint_every_n_batches=int(cev_raw),
                backend_adapter=str(data.get("backend_adapter", "hf")),
                adapter_config_fingerprint=str(data.get("adapter_config_fingerprint", "")),
                cache_namespace=str(data.get("cache_namespace", "")),
            )
        except Exception:
            return None

    def _meta_matches(self, meta: _CacheMeta, *, corpus_name: str, corpus_ids_hash10: str, num_docs: int) -> bool:
        try:
            if meta.corpus_name != str(corpus_name):
                return False
            if meta.model_id != str(self.model_id):
                return False
            if int(meta.max_length) != int(self.max_length):
                return False
            if str(meta.pooling) != str(self.pooling):
                return False
            if str(meta.doc_prefix) != str(self.doc_prefix):
                return False
            if int(meta.num_docs) != int(num_docs):
                return False
            if meta.corpus_ids_hash10 != str(corpus_ids_hash10):
                return False
            if str(meta.quantization) != str(self.quantization):
                return False
            if meta.embedding_dim != self.embedding_dim:
                return False
            if int(meta.corpus_batch_size) != int(self.corpus_batch_size):
                return False
            if int(meta.checkpoint_every_n_batches) != int(self.checkpoint_every_n_batches):
                return False
            if str(meta.backend_adapter) != str(getattr(self, "backend_adapter", "hf")):
                return False
            if str(meta.adapter_config_fingerprint) != str(getattr(self, "adapter_config_fingerprint", "")):
                return False
            if str(meta.cache_namespace) != str(getattr(self, "cache_namespace", "")):
                return False
            return True
        except Exception:
            return False

    def _write_meta_atomic(self, meta: _CacheMeta, *, corpus_name: str, corpus_ids_hash10: str) -> None:
        p = self._meta_path(corpus_name, corpus_ids_hash10=corpus_ids_hash10)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(meta.to_json(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, p)

    def _sdpa_attention_mask(self, attention_mask: torch.Tensor) -> torch.Tensor:
        """Convert 2D [batch, seq] 0/1 mask to 4D SDPA-compatible float additive mask.

        Returns [batch, 1, 1, seq] with 0.0 for attend positions and a large
        negative value for padded positions.  This format is accepted by all HF
        model architectures and works around custom model code that passes the
        raw mask to SDPA without conversion.
        """
        dtype = next(self.model.parameters()).dtype
        mask_4d = attention_mask.unsqueeze(1).unsqueeze(2).to(dtype=dtype)
        mask_4d = (1.0 - mask_4d) * torch.finfo(dtype).min
        return mask_4d

    def _tokenize(self, texts: Sequence[str]) -> Dict[str, torch.Tensor]:
        batch = self.tokenizer(
            list(texts),
            max_length=int(self.max_length),
            padding=True,
            truncation=True,
            return_tensors="pt",
            pad_to_multiple_of=8,
        )
        return {k: v.to(self.device) for k, v in batch.items()}

    def _embed_one_batch(self, chunk: Sequence[str]) -> torch.Tensor:
        batch = self._tokenize(chunk)
        pooling_mask = batch["attention_mask"]
        if self.use_sdpa_mask:
            batch = {**batch, "attention_mask": self._sdpa_attention_mask(pooling_mask)}
        outputs = self.model(**batch)
        pooled = self._pool(outputs.last_hidden_state, pooling_mask)
        mode = str(self.pooling or "last_token").strip().lower()
        if mode not in ("mean", "avg", "average"):
            pooled = F.normalize(pooled, p=2, dim=1)
        return pooled.detach().to("cpu")

    def _embed_texts_batched(
        self,
        texts: Sequence[str],
        *,
        batch_size: int,
        progress_desc: Optional[str] = None,
    ) -> torch.Tensor:
        out: List[torch.Tensor] = []
        bs = max(1, int(batch_size))
        num_batches = (len(texts) + bs - 1) // bs

        with torch.no_grad():
            for i in _iter_with_progress(
                range(0, len(texts), bs),
                total=num_batches,
                desc=progress_desc or f"Indexing corpus ({self.model_id.split('/')[-1]})",
            ):
                out.append(self._embed_one_batch(texts[i : i + bs]))
        return torch.cat(out, dim=0) if out else torch.empty((0, 0), dtype=torch.float16, device="cpu")

    def _embed_texts_resumable(
        self,
        texts: Sequence[str],
        *,
        batch_size: int,
        corpus_name: str,
        corpus_ids_hash10: str,
        progress_desc: Optional[str] = None,
    ) -> torch.Tensor:
        """
        Embed a corpus in fixed-size batches and persist progress as periodic
        shards on disk so a re-run after interruption resumes from the last
        completed checkpoint.

        Each shard holds ``checkpoint_every_n_batches`` consecutive batches
        (the last shard may be partial), giving one ``torch.save`` call per
        ``checkpoint_every_n_batches * batch_size`` documents.

        Layout under the per-cache-key index dir::
            shards/c00000000.pt  # batches [0 .. N)
            shards/c00000001.pt  # batches [N .. 2N)
            ...
            progress.json        # {batch_size, checkpoint_every_n_batches, ...}

        On every re-entry we:
          1. Validate ``progress.json`` matches current params; on mismatch
             reset the shards directory.
          2. Load the contiguous prefix of valid shard files.
          3. Embed remaining batches, writing each completed chunk atomically.
          4. Concat all chunks and return.

        Caller is responsible for cleaning up ``shards/`` once the consolidated
        ``embeddings.pt`` has been written.
        """
        n = len(texts)

        def _fetch(start: int, end: int) -> Sequence[str]:
            return texts[start:end]

        bs = max(1, int(batch_size))
        num_batches = (n + bs - 1) // bs
        cev = max(1, int(self.checkpoint_every_n_batches))
        num_chunks = (num_batches + cev - 1) // cev

        shards_dir = self._shards_dir(corpus_name, corpus_ids_hash10=corpus_ids_hash10)
        progress_path = self._progress_path(corpus_name, corpus_ids_hash10=corpus_ids_hash10)
        shards_dir.mkdir(parents=True, exist_ok=True)

        # Schema/layout version for the on-disk shard format. Bumping this is
        # the safest way to invalidate old checkpoints when the layout changes.
        layout_version = 2

        expected_progress: Dict[str, Any] = {
            "layout_version": layout_version,
            "batch_size": int(bs),
            "checkpoint_every_n_batches": int(cev),
            "num_batches": int(num_batches),
            "num_chunks": int(num_chunks),
            "num_docs": int(n),
            "max_length": int(self.max_length),
            "pooling": str(self.pooling),
            "doc_prefix": str(self.doc_prefix),
            "model_id": str(self.model_id),
            "backend_adapter": str(getattr(self, "backend_adapter", "hf")),
            "quantization": str(self.quantization),
            "embedding_dim": (None if self.embedding_dim is None else int(self.embedding_dim)),
            "corpus_ids_hash10": str(corpus_ids_hash10),
        }
        adapter_config_fingerprint = str(getattr(self, "adapter_config_fingerprint", ""))
        if adapter_config_fingerprint:
            expected_progress["adapter_config_fingerprint"] = adapter_config_fingerprint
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
            tmp = progress_path.with_name(f"{progress_path.name}.rank{int(self.embedding_rank)}.tmp")
            tmp.write_text(json.dumps(expected_progress, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            os.replace(tmp, progress_path)

        def _chunk_doc_range(chunk_idx: int) -> Tuple[int, int]:
            start = chunk_idx * cev * bs
            end = min(start + cev * bs, n)
            return start, end

        # ------------------------------------------------------------------
        # Memory-frugal consolidation
        # ------------------------------------------------------------------
        # The naive implementation kept every loaded shard alive in a
        # List[Tensor] and then called torch.cat(list_of_shards) at the end,
        # which left BOTH the source list AND the new contiguous output
        # tensor in RAM during the cat, which can double peak host memory for
        # large corpora.
        #
        # The replacement below keeps only a per-chunk boolean tracker in
        # memory during the scan/wait phases, and at the end pre-allocates
        # ONE output tensor of shape (n, dim) and streams shards into it
        # one at a time, freeing each shard tensor immediately after the
        # in-place copy. Peak memory drops from 2 * |E| to |E| + 1 shard,
        # which keeps large corpus builds from duplicating the full matrix.
        #
        # Shapes/dtype are discovered from the first successfully
        # loaded shard (whether found pre-existing, just embedded locally,
        # or arrived from a peer), so we never need to load a shard just
        # to introspect its dim.
        chunk_done: List[bool] = [False] * num_chunks
        shard_dim: Optional[int] = None
        shard_dtype: Optional[torch.dtype] = None

        for c_idx in range(num_chunks):
            shard_path = self._shard_path(corpus_name, corpus_ids_hash10=corpus_ids_hash10, chunk_index=c_idx)
            if not shard_path.exists():
                continue
            try:
                t = torch.load(shard_path, map_location="cpu", weights_only=True)
                d_start, d_end = _chunk_doc_range(c_idx)
                expected_rows = d_end - d_start
                if not isinstance(t, torch.Tensor) or t.shape[0] != expected_rows:
                    raise ValueError(f"shard {shard_path} has unexpected shape {tuple(t.shape)}")
                if shard_dim is None:
                    shard_dim = int(t.shape[1])
                    shard_dtype = t.dtype
                chunk_done[c_idx] = True
                # Drop the tensor immediately. We will reload it in a
                # streaming pass below; the extra disk read is cheap relative
                # to the memory each retained shard would otherwise pin.
                del t
            except Exception:
                logger.warning("Discarding corrupt shard %s; will recompute chunk %d", shard_path, c_idx)
                try:
                    shard_path.unlink()
                except OSError:
                    pass
                chunk_done[c_idx] = False

        done_chunks = sum(1 for v in chunk_done if v)
        if done_chunks > 0:
            done_docs_approx = done_chunks * cev * bs
            print(
                f"[cache] resuming corpus embedding: {done_chunks}/{num_chunks} chunks "
                f"(~{min(done_docs_approx, n)}/{n} docs) already on disk at {shards_dir}"
            )

        missing_chunks = [i for i, v in enumerate(chunk_done) if not v]
        my_chunks = [i for i in missing_chunks if (i % int(self.embedding_world_size)) == int(self.embedding_rank)]

        with torch.no_grad():
            if my_chunks:
                for c_idx in my_chunks:
                    b_start = c_idx * cev
                    b_end = min((c_idx + 1) * cev, num_batches)
                    buffered: List[torch.Tensor] = []
                    for b_idx in range(b_start, b_end):
                        start = b_idx * bs
                        end = min(start + bs, n)
                        buffered.append(self._embed_one_batch(_fetch(start, end)))
                    chunk_tensor = (
                        torch.cat(buffered, dim=0)
                        if buffered
                        else torch.empty((0, 0), dtype=torch.float16, device="cpu")
                    )
                    shard_path = self._shard_path(
                        corpus_name,
                        corpus_ids_hash10=corpus_ids_hash10,
                        chunk_index=c_idx,
                    )
                    tmp = shard_path.with_suffix(".pt.tmp")
                    torch.save(chunk_tensor, tmp)
                    os.replace(tmp, shard_path)
                    if shard_dim is None and chunk_tensor.ndim == 2 and chunk_tensor.shape[1] > 0:
                        shard_dim = int(chunk_tensor.shape[1])
                        shard_dtype = chunk_tensor.dtype
                    chunk_done[c_idx] = True
                    # Drop the in-memory copy; the streaming assembly
                    # below reloads from disk to keep peak RAM bounded.
                    del chunk_tensor
                    buffered.clear()

        # In multi-rank mode, rank 0 waits for all chunk files to appear then
        # consolidates; other ranks return early (cache-corpus helper exits).
        if self.embedding_world_size > 1 and self.embedding_rank != 0:
            return torch.empty((0, 0), dtype=torch.float16, device="cpu")

        if self.embedding_world_size > 1 and self.embedding_rank == 0:
            missing_final = [i for i in range(num_chunks) if not chunk_done[i]]
            if missing_final:
                print(
                    f"[cache] rank0 waiting for {len(missing_final)} chunk(s) from "
                    f"{self.embedding_world_size - 1} peer rank(s)..."
                )
            wait_start = time.time()
            # 24h hard timeout (configurable via env).
            wait_timeout_s = float(os.environ.get("EMBEDDING_MULTIGPU_WAIT_TIMEOUT_SECONDS", 24 * 3600))
            while missing_final:
                if (time.time() - wait_start) > wait_timeout_s:
                    raise TimeoutError(
                        f"Timed out waiting for peer shard files after {wait_timeout_s}s. "
                        f"Still missing chunks: {missing_final[:20]}{' ...' if len(missing_final) > 20 else ''}"
                    )
                time.sleep(5.0)
                for c_idx in list(missing_final):
                    shard_path = self._shard_path(corpus_name, corpus_ids_hash10=corpus_ids_hash10, chunk_index=c_idx)
                    if not shard_path.exists():
                        continue
                    try:
                        t = torch.load(shard_path, map_location="cpu", weights_only=True)
                        d_start, d_end = _chunk_doc_range(c_idx)
                        expected_rows = d_end - d_start
                        if not isinstance(t, torch.Tensor) or t.shape[0] != expected_rows:
                            continue
                        if shard_dim is None:
                            shard_dim = int(t.shape[1])
                            shard_dtype = t.dtype
                        chunk_done[c_idx] = True
                        missing_final.remove(c_idx)
                        # Drop the tensor; the streaming assembly below
                        # will reload it. Keeping it here would re-create
                        # the >440 GiB peak we are trying to avoid.
                        del t
                    except Exception:
                        continue

        if num_chunks == 0:
            return torch.empty((0, 0), dtype=torch.float16, device="cpu")

        # Final assembly: pre-allocate ONE output tensor and stream each
        # shard into its destination slice, freeing the shard tensor
        # immediately after the in-place copy. This is the key fix: peak RAM
        # here is |output| + 1 shard instead of 2 * |output|.
        if shard_dim is None or shard_dtype is None:
            # Defensive: should not happen because every chunk_done==True
            # path sets shard_dim/dtype above, but if every chunk is
            # missing (e.g. empty corpus snuck past num_chunks==0) we
            # return an empty tensor of the canonical fp16 dtype.
            return torch.empty((0, 0), dtype=torch.float16, device="cpu")

        out = torch.empty((n, shard_dim), dtype=shard_dtype, device="cpu")
        for c_idx in range(num_chunks):
            if not chunk_done[c_idx]:
                raise RuntimeError(
                    f"chunk {c_idx} unexpectedly missing during final assembly "
                    f"(corpus={corpus_name}, hash={corpus_ids_hash10})"
                )
            d_start, d_end = _chunk_doc_range(c_idx)
            shard_path = self._shard_path(corpus_name, corpus_ids_hash10=corpus_ids_hash10, chunk_index=c_idx)
            t = torch.load(shard_path, map_location="cpu", weights_only=True)
            # Re-validate shape on the streaming load so a shard that was
            # truncated/replaced between the scan and the assembly does
            # not silently corrupt the output.
            if (
                not isinstance(t, torch.Tensor)
                or t.shape[0] != (d_end - d_start)
                or (t.ndim == 2 and t.shape[1] != shard_dim)
            ):
                raise ValueError(
                    f"shard {shard_path} shape {tuple(t.shape)} no longer matches "
                    f"expected (rows={d_end - d_start}, dim={shard_dim}) at final assembly"
                )
            out[d_start:d_end].copy_(t)
            del t
        return out

    def _load_or_build_corpus_embeddings(
        self,
        *,
        dataset_name: str,
        corpus_ids: Sequence[str],
        corpus_markdown: Sequence[str],
    ) -> torch.Tensor:
        corpus_name = corpus_name_for_dataset(dataset_name)
        corpus_ids_hash10 = _hash_corpus_ids10(corpus_ids)
        emb_path = self._emb_path(corpus_name, corpus_ids_hash10=corpus_ids_hash10)
        meta = self._load_meta(corpus_name, corpus_ids_hash10=corpus_ids_hash10)

        if meta is not None and self._meta_matches(
            meta, corpus_name=corpus_name, corpus_ids_hash10=corpus_ids_hash10, num_docs=len(corpus_ids)
        ):
            if self.embedding_world_size > 1 and self.embedding_rank != 0 and emb_path.exists():
                print(
                    "[cache] embedding shard rank "
                    f"{self.embedding_rank}/{self.embedding_world_size} found completed embedding cache; "
                    "rank 0 will continue."
                )
                raise SystemExit(0)
            try:
                emb = torch.load(emb_path, map_location="cpu", weights_only=True)
                if not isinstance(emb, torch.Tensor):
                    raise TypeError(f"Expected torch.Tensor in cache, got {type(emb)}")
                if emb.shape[0] != len(corpus_ids):
                    raise ValueError(f"Cached embeddings mismatch: cached={emb.shape[0]} vs corpus={len(corpus_ids)}")
                return emb
            except Exception:
                logger.debug("Cache load failed for %s, recomputing", emb_path, exc_info=True)
                pass

        # Build from scratch (or resume from prior shard checkpoints).
        emb_path.parent.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        model_short = self.model_id.split("/")[-1]
        progress_desc = f"Indexing corpus ({dataset_name} | {model_short})"
        emb = self._embed_texts_resumable(
            corpus_markdown,
            batch_size=int(self.corpus_batch_size),
            corpus_name=corpus_name,
            corpus_ids_hash10=corpus_ids_hash10,
            progress_desc=progress_desc,
        )
        elapsed = time.time() - t0
        print(f"[cache] corpus embedding took {elapsed:.1f}s ({len(corpus_markdown)} docs)")
        if self.embedding_world_size > 1 and self.embedding_rank != 0:
            print(
                "[cache] embedding shard rank "
                f"{self.embedding_rank}/{self.embedding_world_size} complete; rank 0 will consolidate."
            )
            raise SystemExit(0)

        tmp = emb_path.with_suffix(".pt.tmp")
        torch.save(emb, tmp)
        os.replace(tmp, emb_path)
        self._write_meta_atomic(
            self._build_meta(corpus_name=corpus_name, corpus_ids_hash10=corpus_ids_hash10, num_docs=len(corpus_ids)),
            corpus_name=corpus_name,
            corpus_ids_hash10=corpus_ids_hash10,
        )

        # Consolidated embeddings + meta are now durably on disk; the shard
        # checkpoints have served their purpose. Best-effort cleanup; leaving
        # them around is harmless (next run will hit the meta-cached fast path).
        shards_dir = self._shards_dir(corpus_name, corpus_ids_hash10=corpus_ids_hash10)
        progress_path = self._progress_path(corpus_name, corpus_ids_hash10=corpus_ids_hash10)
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

    def _expected_faiss_meta(self, *, corpus_name: str, corpus_ids_hash10: str, num_docs: int) -> Dict[str, Any]:
        meta = {
            "corpus_name": str(corpus_name),
            "model_id": str(self.model_id),
            "num_docs": int(num_docs),
            "corpus_ids_hash10": str(corpus_ids_hash10),
            "embedding_cache_dir": str(self._index_dir(corpus_name, corpus_ids_hash10=corpus_ids_hash10)),
            "ann_backend": _ANN_BACKEND_FAISS,
            "ann_index": "Flat",
            "metric": "inner_product",
        }
        adapter = str(getattr(self, "backend_adapter", "hf"))
        if adapter != "hf":
            meta["backend_adapter"] = adapter
        adapter_config_fingerprint = str(getattr(self, "adapter_config_fingerprint", ""))
        if adapter_config_fingerprint:
            meta["adapter_config_fingerprint"] = adapter_config_fingerprint
        return meta

    def _read_faiss_docids(self, path: Path) -> List[str]:
        out: List[str] = []
        with open(path, "r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                out.append(str(json.loads(line).get("docid", "")))
        return out

    def _write_faiss_docids(self, path: Path, docids: Sequence[str]) -> None:
        tmp = path.with_suffix(".jsonl.tmp")
        with open(tmp, "w", encoding="utf-8") as fh:
            for did in docids:
                fh.write(json.dumps({"docid": str(did)}, ensure_ascii=False) + "\n")
        os.replace(tmp, path)

    def _try_load_cached_faiss_index(
        self,
        *,
        corpus_name: str,
        corpus_ids_hash10: str,
        expected_meta: Dict[str, Any],
    ) -> Optional[Any]:
        """Return a cache-hit CPU Flat FAISS index with docids restored, or None."""
        try:
            import faiss  # type: ignore
        except ImportError as e:  # pragma: no cover
            raise ImportError("FAISS support requires faiss-cpu.") from e

        index_path = self._faiss_index_path(corpus_name, corpus_ids_hash10=corpus_ids_hash10)
        meta_path = self._faiss_meta_path(corpus_name, corpus_ids_hash10=corpus_ids_hash10)
        docids_path = self._faiss_docids_path(corpus_name, corpus_ids_hash10=corpus_ids_hash10)
        if not (index_path.exists() and meta_path.exists() and docids_path.exists()):
            return None
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            # Backwards-compat: meta files written before the corpus_name
            # refactor used "dataset_name" as the cache-key field. Promote
            # it to "corpus_name" so the equality check below succeeds for
            # caches built under the pre-refactor name (where corpus_name
            # equals dataset_name for every non-aliased dataset).
            if "corpus_name" not in meta and "dataset_name" in meta:
                meta = {**meta, "corpus_name": meta["dataset_name"]}
            if all(meta.get(k) == v for k, v in expected_meta.items()):
                index = faiss.read_index(str(index_path))
                self.ann_docids = self._read_faiss_docids(docids_path)
                return index
        except Exception:
            logger.debug("FAISS cache load failed for %s, rebuilding", index_path, exc_info=True)
        return None

    def _build_faiss_index_from_embeddings(
        self,
        *,
        corpus_name: str,
        corpus_ids_hash10: str,
        emb: torch.Tensor,
        docids: Sequence[str],
    ) -> Any:
        """
        Build and persist the only supported FAISS index: CPU IndexFlatIP.

        The add loop still chunks the float32 conversion internally so a large
        trqa__wiki_partial matrix is not duplicated in RAM all at once. There are no
        public training, nprobe, index-type, or GPU knobs.
        """
        try:
            import faiss  # type: ignore
            import numpy as np
        except ImportError as e:  # pragma: no cover
            raise ImportError("FAISS support requires faiss-cpu.") from e

        if emb.ndim != 2:
            raise ValueError(f"Expected embeddings shape [num_docs, dim], got {tuple(emb.shape)}")
        if emb.shape[0] != len(docids):
            raise ValueError(f"Embeddings/docids count mismatch: emb={emb.shape[0]} vs docids={len(docids)}")
        if emb.shape[0] == 0:
            raise ValueError(f"Cannot build FAISS index for empty corpus {corpus_name}.")

        dim = int(emb.shape[1])
        index = faiss.IndexFlatIP(dim)
        add_bs = max(1, int(_FAISS_FLAT_ADD_BATCH_SIZE))
        total = int(emb.shape[0])
        for start in range(0, total, add_bs):
            end = min(start + add_bs, total)
            chunk = np.ascontiguousarray(emb[start:end].to(torch.float32).cpu().numpy())
            index.add(chunk)
            del chunk

        index_path = self._faiss_index_path(corpus_name, corpus_ids_hash10=corpus_ids_hash10)
        meta_path = self._faiss_meta_path(corpus_name, corpus_ids_hash10=corpus_ids_hash10)
        docids_path = self._faiss_docids_path(corpus_name, corpus_ids_hash10=corpus_ids_hash10)
        expected_meta = self._expected_faiss_meta(
            corpus_name=corpus_name,
            corpus_ids_hash10=corpus_ids_hash10,
            num_docs=int(emb.shape[0]),
        )
        index_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_index = index_path.with_suffix(".faiss.tmp")
        faiss.write_index(index, str(tmp_index))
        os.replace(tmp_index, index_path)
        tmp_meta = meta_path.with_suffix(".json.tmp")
        tmp_meta.write_text(json.dumps(expected_meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp_meta, meta_path)
        self._write_faiss_docids(docids_path, docids)
        self.ann_docids = [str(x) for x in docids]
        return index

    def _load_or_build_faiss_index(
        self,
        *,
        dataset_name: str,
        corpus_ids: Sequence[str],
        corpus_markdown: Sequence[str],
    ) -> Any:
        corpus_name = corpus_name_for_dataset(dataset_name)
        corpus_ids_hash10 = _hash_corpus_ids10(corpus_ids)
        expected_meta = self._expected_faiss_meta(
            corpus_name=corpus_name, corpus_ids_hash10=corpus_ids_hash10, num_docs=len(corpus_ids)
        )
        cached = self._try_load_cached_faiss_index(
            corpus_name=corpus_name,
            corpus_ids_hash10=corpus_ids_hash10,
            expected_meta=expected_meta,
        )
        if cached is not None:
            return cached

        emb = self._load_or_build_corpus_embeddings(
            dataset_name=dataset_name,
            corpus_ids=corpus_ids,
            corpus_markdown=corpus_markdown,
        )
        if emb.shape[0] != len(corpus_ids):
            raise ValueError(f"Cached embeddings row count {emb.shape[0]} != corpus size {len(corpus_ids)}")
        return self._build_faiss_index_from_embeddings(
            corpus_name=corpus_name,
            corpus_ids_hash10=corpus_ids_hash10,
            emb=emb,
            docids=corpus_ids,
        )

    def search_faiss(self, query_embedding: torch.Tensor, *, fetch_k: int) -> Tuple[List[int], List[float]]:
        if self.ann_index_obj is None:
            raise RuntimeError("FAISS index is not initialized.")
        import numpy as np

        q = np.ascontiguousarray(query_embedding.detach().to(torch.float32).cpu().numpy()[None, :])
        scores, indices = self.ann_index_obj.search(q, int(fetch_k))
        scale = float(self.score_scale)
        out_indices: List[int] = []
        out_scores: List[float] = []
        for idx, score in zip(indices[0].tolist(), scores[0].tolist()):
            if int(idx) < 0:
                continue
            out_indices.append(int(idx))
            out_scores.append(float(score) * scale)
        return out_indices, out_scores

    def _scoring_device(self) -> str:
        """Return a single valid PyTorch device for corpus preload and exact scoring."""
        return str(self.device)

    def embed_query(self, query_text: str, *, task_description_override: Optional[str] = None) -> torch.Tensor:
        # None keeps the legacy instruct wrapper; an explicit empty string means raw query.
        if isinstance(self.query_prefix, str):
            formatted_query = str(self.query_prefix) + str(query_text)
        else:
            task_description = (
                self.task_description if task_description_override is None else str(task_description_override)
            )
            formatted_query = _wrap_instruct(task_description, str(query_text))

        with torch.no_grad():
            batch = self._tokenize([formatted_query])
            pooling_mask = batch["attention_mask"]
            if self.use_sdpa_mask:
                batch = {**batch, "attention_mask": self._sdpa_attention_mask(pooling_mask)}
            outputs = self.model(**batch)
            pooled = self._pool(outputs.last_hidden_state, pooling_mask)
            mode = str(self.pooling or "last_token").strip().lower()
            if mode not in ("mean", "avg", "average"):
                pooled = F.normalize(pooled, p=2, dim=1)

        return pooled[0].detach()  # [dim], stays on GPU

    def score_query(self, query_embedding: torch.Tensor) -> torch.Tensor:
        emb_gpu = self.corpus_embeddings_gpu
        emb_cpu = self.corpus_embeddings_cpu
        if emb_gpu is None and emb_cpu is None:
            raise RuntimeError("No corpus embeddings available.")

        num_docs = (emb_gpu if emb_gpu is not None else emb_cpu).shape[0]
        device = self._scoring_device()
        scores = torch.empty((num_docs,), dtype=torch.float32, device=device)

        chunk = max(1, int(self.max_scoring_batch_size))
        scale = float(self.score_scale)

        with torch.no_grad():
            q_col = query_embedding.to(device).unsqueeze(1)  # [dim, 1]

            for c_start in range(0, num_docs, chunk):
                c_end = min(c_start + chunk, num_docs)
                c_chunk = emb_gpu[c_start:c_end] if emb_gpu is not None else emb_cpu[c_start:c_end].to(device)
                chunk_scores = torch.matmul(c_chunk, q_col).squeeze(1).float() * scale
                scores[c_start:c_end] = chunk_scores

        return scores

    def retrieve_one(
        self,
        query: str,
        *,
        return_markdown: bool = False,
        excluded_ids: Optional[Sequence[str]] = None,
        task_description_override: Optional[str] = None,
    ) -> Union[Dict[str, float], Tuple[Dict[str, float], Dict[str, str]]]:
        # The materialized-corpus path is "ready" if it either has an
        # in-memory embedding tensor (CPU or GPU) OR a built ANN index. When
        # ann_backend="faiss", init deliberately drops the embedding tensors
        # because all dense scoring goes through the FAISS index.
        has_ann_ready = self.ann_backend == _ANN_BACKEND_FAISS and getattr(self, "ann_index_obj", None) is not None
        has_dense_tensor = self.corpus_embeddings_gpu is not None or self.corpus_embeddings_cpu is not None
        if self.corpus_ids is None or (not has_dense_tensor and not has_ann_ready) or self.corpus_markdown is None:
            raise RuntimeError("Retriever not initialized. Call retriever.init(...) first.")

        q_emb = self.embed_query(query, task_description_override=task_description_override)
        if excluded_ids and self.corpus_id_to_idx:
            excluded_indices = []
            for did in set(str(x) for x in excluded_ids):
                if did == "N/A":
                    continue
                idx = self.corpus_id_to_idx.get(did, None)
                if idx is not None:
                    excluded_indices.append(int(idx))
        else:
            excluded_indices = []

        k = min(int(self.top_k), len(self.corpus_ids))
        ids = self.corpus_ids
        if self.ann_backend == _ANN_BACKEND_FAISS:
            fetch_k = min(max(k + len(excluded_indices), k), len(ids))
            topk_indices_cpu, topk_scores_cpu = self.search_faiss(q_emb, fetch_k=fetch_k)
            excluded_set = set(excluded_indices)
            pairs = [
                (idx, score) for idx, score in zip(topk_indices_cpu, topk_scores_cpu) if int(idx) not in excluded_set
            ][:k]
            topk_indices_cpu = [idx for idx, _ in pairs]
            topk_scores_cpu = [score for _, score in pairs]
        else:
            scores = self.score_query(q_emb)
            if excluded_indices:
                scores[torch.tensor(excluded_indices, device=scores.device)] = float("-inf")
            topk_scores, topk_indices = torch.topk(scores, k)
            topk_indices_cpu = topk_indices.cpu().tolist()
            topk_scores_cpu = topk_scores.cpu().tolist()
        run = {ids[int(idx)]: float(score) for idx, score in zip(topk_indices_cpu, topk_scores_cpu)}

        if not return_markdown:
            return run

        md = self.corpus_markdown
        markdown_by_id = {ids[int(idx)]: md[int(idx)] for idx in topk_indices_cpu}
        return run, markdown_by_id


class HfDenseSingletonRetriever:
    """
    Module-level singleton facade.
    """

    backend_adapter = "hf"
    _state_cls = _HfDenseState

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._state: Optional[_HfDenseState] = None
        self._context_formatter: Optional[RetrieverContextFormatter] = None

    def _state_extra_kwargs(self) -> Dict[str, Any]:
        return {}

    def _state_requires_reload(self, state: _HfDenseState) -> bool:
        return False

    def init(
        self,
        *,
        dataset_name: str,
        corpus_ids: Sequence[str],
        corpus: Sequence[Dict[str, Any]],
        model_id: str,
        device: str = "cuda",
        top_k: int = 100,
        max_length: int = 8192,
        pooling: str = "mean",
        doc_prefix: str = "",
        query_prefix: Optional[str] = None,
        task_description: str = "Given the following post, retrieve relevant passages that help answer the post.",
        score_scale: float = 100.0,
        batch_size: int = 1,
        corpus_batch_size: int = 1,
        max_scoring_batch_size: int = 4096,
        cache_dir: str | Path = "cache/hf_dense",
        use_sdpa_mask: bool = False,
        quantization: str = "none",
        embedding_dim: Optional[int] = None,
        checkpoint_every_n_batches: int = 32,
        embedding_rank: int = 0,
        embedding_world_size: int = 1,
        ann_backend: str = _ANN_BACKEND_NONE,
        ann_cache_dir: str | Path = "cache/faiss",
        context_config: Optional[RetrieverContextConfig] = None,
        cache_namespace: str = "",
    ) -> None:
        """
        Initialize (or re-initialize) the singleton for a given dataset/corpus.

        ``quantization`` selects an optional output-side quantization scheme:
        - ``"none"`` (default): legacy fp16 embeddings, no quantization.
        - ``"tanh_int8"``: PPLX-style ``floor(127 * tanh(x) + 0.5)`` applied
          after pooling and before L2 normalization, to honor a model
          trained with INT8 quantization-aware training.

        ``embedding_dim`` selects an optional Matryoshka Representation
        Learning (MRL) truncation: when set to a positive int, pooled
        embeddings are sliced to ``[:, :embedding_dim]`` *before*
        quantization (if any) and L2 normalization. ``None`` (default)
        disables truncation and keeps the model's full hidden width.
        """
        quant_norm = str(quantization or "none").strip().lower()
        ann_backend_norm = _normalize_ann_backend(ann_backend)
        if context_config is not None:
            validate_retriever_context_config(context_config)
            new_formatter: Optional[RetrieverContextFormatter] = RetrieverContextFormatter(context_config)
        else:
            new_formatter = None
        ed_norm: Optional[int]
        if embedding_dim is None:
            ed_norm = None
        else:
            try:
                ed_norm = int(embedding_dim)
            except (TypeError, ValueError) as e:
                raise ValueError(f"embedding_dim must be a positive int or None, got {embedding_dim!r}") from e
            if ed_norm <= 0:
                raise ValueError(f"embedding_dim must be a positive int or None, got {embedding_dim!r}")

        with self._lock:
            cache_dir = Path(cache_dir)
            model_id_norm = _normalize_model_id(model_id)

            if self._state is not None and (
                self._state.model_id != str(model_id_norm)
                or self._state.device != str(device)
                or int(self._state.max_length) != int(max_length)
                or str(self._state.pooling) != str(pooling)
                or str(self._state.doc_prefix) != str(doc_prefix)
                or self._state.use_sdpa_mask != bool(use_sdpa_mask)
                or str(self._state.quantization) != quant_norm
                or self._state.embedding_dim != ed_norm
                or self._state.ann_backend != ann_backend_norm
                or str(getattr(self._state, "backend_adapter", "hf")) != str(self.backend_adapter)
                or str(getattr(self._state, "cache_namespace", "")) != str(cache_namespace or "")
                or self._state_requires_reload(self._state)
            ):
                self.unload()

            if self._state is None:
                self._state = self._state_cls(
                    model_id=str(model_id_norm),
                    device=str(device),
                    max_length=int(max_length),
                    pooling=str(pooling),
                    doc_prefix=str(doc_prefix),
                    query_prefix=query_prefix,
                    task_description=str(task_description),
                    score_scale=float(score_scale),
                    batch_size=int(batch_size),
                    corpus_batch_size=int(corpus_batch_size),
                    max_scoring_batch_size=int(max_scoring_batch_size),
                    top_k=int(top_k),
                    cache_dir=cache_dir,
                    use_sdpa_mask=bool(use_sdpa_mask),
                    quantization=quant_norm,
                    embedding_dim=ed_norm,
                    checkpoint_every_n_batches=int(checkpoint_every_n_batches),
                    embedding_rank=int(embedding_rank),
                    embedding_world_size=int(embedding_world_size),
                    ann_backend=ann_backend_norm,
                    ann_cache_dir=ann_cache_dir,
                    backend_adapter=str(self.backend_adapter),
                    cache_namespace=str(cache_namespace or ""),
                    **self._state_extra_kwargs(),
                )
            else:
                # Update tunables.
                self._state.top_k = int(top_k)
                self._state.batch_size = int(batch_size)
                self._state.corpus_batch_size = int(corpus_batch_size)
                self._state.max_scoring_batch_size = int(max_scoring_batch_size)
                self._state.cache_dir = cache_dir
                self._state.task_description = str(task_description)
                self._state.query_prefix = str(query_prefix) if isinstance(query_prefix, str) else None
                self._state.score_scale = float(score_scale)
                self._state.checkpoint_every_n_batches = max(1, int(checkpoint_every_n_batches))
                self._state.embedding_rank = int(embedding_rank)
                self._state.embedding_world_size = int(embedding_world_size)
                self._state.ann_backend = ann_backend_norm
                self._state.ann_index = "Flat" if ann_backend_norm == _ANN_BACKEND_FAISS else None
                self._state.ann_cache_dir = Path(ann_cache_dir)
                self._state.cache_namespace = str(cache_namespace or "")

            self._context_formatter = new_formatter

            corpus_markdown = [str(doc.get("markdown", "")) for doc in corpus]
            corpus_ids_list = [str(x) for x in corpus_ids]
            corpus_texts_for_embed = [str(self._state.doc_prefix) + md for md in corpus_markdown]

            corpus_ids_hash10 = _hash_corpus_ids10(corpus_ids_list)
            if (
                self._state.dataset_name == str(dataset_name)
                and self._state.corpus_ids is not None
                and _hash_corpus_ids10(self._state.corpus_ids) == corpus_ids_hash10
                and self._state.corpus_embeddings_cpu is not None
            ):
                should_be_on_gpu = len(corpus_ids_list) <= self._state.max_scoring_batch_size
                if should_be_on_gpu and self._state.corpus_embeddings_gpu is None:
                    self._state.corpus_embeddings_gpu = self._state.corpus_embeddings_cpu.to(
                        self._state._scoring_device()
                    )
                if (not should_be_on_gpu) and self._state.corpus_embeddings_gpu is not None:
                    self._state.corpus_embeddings_gpu = None
                return

            self._state.dataset_name = str(dataset_name)
            self._state.corpus_ids = corpus_ids_list
            self._state.corpus_id_to_idx = {cid: i for i, cid in enumerate(corpus_ids_list)}
            self._state.corpus_markdown = corpus_markdown
            self._state.ann_index_obj = None
            self._state.ann_docids = None
            if self._state.ann_backend == _ANN_BACKEND_FAISS:
                index = self._state._load_or_build_faiss_index(
                    dataset_name=str(dataset_name),
                    corpus_ids=corpus_ids_list,
                    corpus_markdown=corpus_texts_for_embed,
                )
                self._state.ann_index_obj = index
                self._state.corpus_embeddings_cpu = None
                self._state.corpus_embeddings_gpu = None
            else:
                emb_cpu = self._state._load_or_build_corpus_embeddings(
                    dataset_name=str(dataset_name),
                    corpus_ids=corpus_ids_list,
                    corpus_markdown=corpus_texts_for_embed,
                )
                self._state.corpus_embeddings_cpu = emb_cpu
                self._state.corpus_embeddings_gpu = None
                if emb_cpu.shape[0] <= self._state.max_scoring_batch_size:
                    self._state.corpus_embeddings_gpu = emb_cpu.to(self._state._scoring_device())

    def retrieve(
        self,
        query: str,
        *,
        return_markdown: bool = False,
        excluded_ids: Optional[Sequence[str]] = None,
        **context_kwargs: Any,
    ) -> Union[Dict[str, float], Tuple[Dict[str, float], Dict[str, str]]]:
        """Run dense retrieval over the indexed corpus."""
        reasoning = context_kwargs.get("reasoning")

        with self._lock:
            if self._state is None:
                raise RuntimeError("Retriever not initialized. Call retriever.init(...) first.")

            force_context_none = bool(context_kwargs.pop("_force_context_none", False))
            formatter = self._context_formatter
            if force_context_none and formatter is not None and formatter.mode is not RetrieverContextMode.NONE:
                formatter = None

            query_text = str(query)
            task_description_override = None
            if formatter is not None:
                query_text = formatter.format_body(
                    query=query_text,
                    reasoning=reasoning,
                )
                if formatter.mode is not RetrieverContextMode.NONE or formatter.config.instruction is not None:
                    task_description_override = formatter.resolved_instruction()

            return self._state.retrieve_one(
                query_text,
                return_markdown=bool(return_markdown),
                excluded_ids=excluded_ids,
                task_description_override=task_description_override,
            )

    def unload(self) -> None:
        with self._lock:
            if self._state is None:
                self._context_formatter = None
                return
            try:
                if self._state.corpus_embeddings_gpu is not None:
                    del self._state.corpus_embeddings_gpu
                if self._state.corpus_embeddings_cpu is not None:
                    del self._state.corpus_embeddings_cpu
                if self._state.corpus_markdown is not None:
                    del self._state.corpus_markdown
                if getattr(self._state, "ann_index_obj", None) is not None:
                    del self._state.ann_index_obj
                if getattr(self._state, "model", None) is not None:
                    del self._state.model
                if getattr(self._state, "tokenizer", None) is not None:
                    del self._state.tokenizer
            finally:
                self._state = None
                self._context_formatter = None
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# Module-level singleton instance
# ---------------------------------------------------------------------------
retriever = HfDenseSingletonRetriever()
