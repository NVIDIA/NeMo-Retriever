# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Shared backend initialization for dense retrieval singletons.

Used by both DenseRetrievalPipeline and AgenticRetrievalPipeline.
"""

from __future__ import annotations

import os
from typing import Any, Dict, Optional, Sequence, Tuple, Union

from retrieval_bench.nemo_agentic.context import (
    RerankerContextConfig,
    RetrieverContextConfig,
    RetrieverContextFormatter,
    RetrieverContextMode,
    parse_retriever_context_mode,
    validate_retriever_context_config,
)
from retrieval_bench.utils.redaction import redact_sensitive_data


def _coerce_context_config(value: Any) -> Optional[RetrieverContextConfig]:
    """Normalize a ``context_config`` override into a RetrieverContextConfig."""
    if value is None:
        return None
    if isinstance(value, RetrieverContextConfig):
        return validate_retriever_context_config(value)
    if isinstance(value, dict):
        kwargs = dict(value)
        if "mode" in kwargs:
            kwargs["mode"] = parse_retriever_context_mode(kwargs["mode"])
        cfg = RetrieverContextConfig(**kwargs)
        return validate_retriever_context_config(cfg)
    raise TypeError(f"context_config must be None, RetrieverContextConfig, or dict; got {type(value).__name__}")


def _context_config_to_dict(
    cfg: Optional[Union[RetrieverContextConfig, RerankerContextConfig]],
) -> Optional[Dict[str, Any]]:
    """Render a retriever/reranker context config as a JSON-friendly dict."""
    if cfg is None:
        return None
    data: Dict[str, Any] = {
        "mode": cfg.mode.value,
        "instruction": cfg.instruction,
        "body_template": cfg.body_template,
        "empty_reasoning_policy": cfg.empty_reasoning_policy,
        "empty_reasoning_placeholder": cfg.empty_reasoning_placeholder,
    }
    if isinstance(cfg, RerankerContextConfig):
        data["empty_global_query_placeholder"] = cfg.empty_global_query_placeholder
    return data


def _embedding_rank_world_from_cfg(cfg: Dict[str, Any]) -> Tuple[int, int]:
    """
    Resolve embedding rank/world for corpus-indexing sharding.

    Priority:
      1) explicit overrides in cfg (embedding_rank / embedding_world_size)
      2) torchrun env vars (RANK / WORLD_SIZE)
      3) single-rank defaults (0 / 1)
    """
    rank_raw = cfg.pop("embedding_rank", os.environ.get("RANK", 0))
    world_raw = cfg.pop("embedding_world_size", os.environ.get("WORLD_SIZE", 1))
    rank = int(rank_raw)
    world = int(world_raw)
    if world < 1:
        raise ValueError(f"embedding_world_size must be >= 1, got {world!r}")
    if rank < 0 or rank >= world:
        raise ValueError(f"embedding_rank must satisfy 0 <= rank < world_size, got rank={rank}, world={world}")
    return rank, world


def _env_embedding_world_size() -> int:
    """Resolve world size from ``WORLD_SIZE`` for backends without per-cfg sharding."""
    world_raw = os.environ.get("WORLD_SIZE")
    if world_raw is None or not str(world_raw).strip():
        return 1
    try:
        world = int(world_raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid WORLD_SIZE={world_raw!r}: expected a positive integer.") from exc
    if world < 1:
        raise ValueError(f"WORLD_SIZE must be >= 1, got {world!r}")
    return world


def _vllm_tensor_parallel_size(backend_adapter: str, vllm_kwargs: Dict[str, Any]) -> int:
    if backend_adapter != "vllm":
        return 1
    raw_tp = vllm_kwargs.get("tensor_parallel_size", 1)
    if raw_tp is None:
        return 1
    if isinstance(raw_tp, bool):
        raise ValueError(f"Invalid tensor_parallel_size={raw_tp!r}: expected a positive integer.")
    try:
        tp = int(raw_tp)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid tensor_parallel_size={raw_tp!r}: expected a positive integer.") from exc
    if tp < 1:
        raise ValueError(f"Invalid tensor_parallel_size={tp!r}: expected a positive integer.")
    return tp


def resolve_local_rank_cuda_device(
    device: str,
    *,
    embedding_world_size: int = 1,
    backend_adapter: Optional[str] = None,
    tensor_parallel_size: int = 1,
) -> str:
    """Resolve unqualified ``"cuda"`` for multi-rank workers.

    Explicit device overrides (e.g. ``"cuda:0"``, ``"cuda:1"``, ``"cuda:0,1"``, ``"cpu"``)
    are preserved unchanged.

    For single-GPU workers (``tensor_parallel_size <= 1`` or non-vLLM adapters), resolves
    ``"cuda"`` to ``"cuda:<LOCAL_RANK>"`` when ``LOCAL_RANK`` is set, validating that the
    ordinal is within the visible CUDA devices. A Slurm task assigned one GPU
    sees it at ordinal zero regardless of its node-local task ID.

    For vLLM workers with ``tensor_parallel_size > 1``:
      - When ``LOCAL_RANK`` is unset, or when a single local worker owns a scheduler-isolated
        ``tp``-GPU allocation (``local_rank == 0`` and ``visible_count == tp``), preserves
        unqualified ``"cuda"`` so vLLM uses all visible GPUs.
      - When ``LOCAL_RANK`` is set and ``(local_rank + 1) * tp <= visible_count``, returns
        the rank-local GPU slice ``"cuda:<start>,...,<end-1>"``.
      - Raises ``ValueError`` when ``tp > visible_count`` or ``(local_rank + 1) * tp > visible_count``
        (including ``local_rank >= 1`` with ``visible_count == tp``, which cannot safely
        distinguish scheduler-isolated workers from a shared-mask ``torchrun`` launch).
    """
    device_str = str(device)
    if device_str.strip().lower() != "cuda":
        return device_str
    if int(embedding_world_size) <= 1:
        return device_str

    if isinstance(tensor_parallel_size, bool):
        raise ValueError(f"Invalid tensor_parallel_size={tensor_parallel_size!r}: expected a positive integer.")
    try:
        tp = int(tensor_parallel_size)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Invalid tensor_parallel_size={tensor_parallel_size!r}: expected a positive integer."
        ) from exc
    if tp < 1:
        raise ValueError(f"Invalid tensor_parallel_size={tp!r}: expected a positive integer.")

    adapter = None if backend_adapter is None else str(backend_adapter).strip().lower()
    effective_tp = tp if adapter in (None, "vllm") else 1

    visible_count: Optional[int] = None
    try:
        import torch

        if torch.cuda.is_available():
            count = int(torch.cuda.device_count())
            if count > 0:
                visible_count = count
    except ImportError:
        pass

    if effective_tp > 1 and visible_count is not None and effective_tp > visible_count:
        raise ValueError(
            f"tensor_parallel_size={effective_tp} requires at least {effective_tp} visible CUDA device(s), "
            f"but only {visible_count} visible."
        )

    local_rank_raw = os.environ.get("LOCAL_RANK")
    if local_rank_raw is None or not str(local_rank_raw).strip():
        return device_str
    try:
        local_rank = int(local_rank_raw)
    except ValueError as exc:
        raise ValueError(f"Invalid LOCAL_RANK={local_rank_raw!r}: expected a non-negative integer.") from exc
    if local_rank < 0:
        raise ValueError(f"Invalid LOCAL_RANK={local_rank!r}: expected a non-negative integer.")

    if effective_tp <= 1:
        # A one-device mask alone could be shared by several torchrun workers.
        # Require the worker to be the corresponding one-GPU Slurm task.
        if (
            visible_count == 1
            and os.environ.get("SLURM_GPUS_PER_TASK") == "1"
            and os.environ.get("SLURM_LOCALID") == str(local_rank)
        ):
            return "cuda:0"
        if visible_count is not None and local_rank >= visible_count:
            raise ValueError(f"LOCAL_RANK={local_rank} is out of range for {visible_count} visible CUDA device(s).")
        return f"cuda:{local_rank}"

    start = local_rank * effective_tp
    end = start + effective_tp
    if local_rank == 0 and visible_count == effective_tp:
        return device_str
    if visible_count is None or end <= visible_count:
        return "cuda:" + ",".join(str(i) for i in range(start, end))
    raise ValueError(
        f"LOCAL_RANK={local_rank} with tensor_parallel_size={effective_tp} requires at least {end} "
        f"visible CUDA device(s) (CUDA device(s) {start}..{end - 1} out of range for {visible_count} visible). "
        "On scheduler-isolated layouts, pass an explicit device or run with LOCAL_RANK=0."
    )


_ANN_BACKEND_NONE = "none"
_ANN_BACKEND_FAISS = "faiss"
_SUPPORTED_ANN_BACKENDS = {_ANN_BACKEND_NONE, _ANN_BACKEND_FAISS}
_VLLM_CAPABLE_BACKENDS = {
    "llama-nv-embed-reasoning-3b",
    "llama-nemotron-embed-1b-v2",
    "ministral-embed",
    "qwen3-embedding-0.6b",
    "qwen3-embedding-4b",
    "qwen3-embedding-8b",
    "agent-ir-4b",
}


def _normalize_ann_backend(value: Any) -> str:
    backend = str(value or _ANN_BACKEND_NONE).strip().lower()
    if backend not in _SUPPORTED_ANN_BACKENDS:
        raise ValueError(
            f"Invalid ann_backend {value!r}. Must be one of: {', '.join(sorted(_SUPPORTED_ANN_BACKENDS))}."
        )
    return backend


def _pop_vllm_kwargs(cfg: Dict[str, Any], *, backend_adapter: str) -> Dict[str, Any]:
    raw = cfg.pop("vllm_kwargs", {})
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise ValueError(f"vllm_kwargs must be a dict, got {type(raw).__name__}.")
    out = dict(raw)
    if out and backend_adapter != "vllm":
        raise ValueError("vllm_kwargs requires backend_adapter='vllm'.")
    return out


def _local_adapter_init_info(backend_adapter: str, vllm_kwargs: Dict[str, Any]) -> Dict[str, Any]:
    if backend_adapter == "hf":
        return {}
    info: Dict[str, Any] = {"backend_adapter": backend_adapter}
    if backend_adapter == "vllm":
        info["vllm_kwargs"] = redact_sensitive_data(dict(vllm_kwargs))
    return info


def _local_adapter_retriever_kwargs(backend_adapter: str, vllm_kwargs: Dict[str, Any]) -> Dict[str, Any]:
    if backend_adapter == "vllm":
        return {"vllm_kwargs": dict(vllm_kwargs)}
    return {}


def _pop_ann_cfg(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Pop ANN options accepted by pooled dense backends."""
    ann_backend = _normalize_ann_backend(cfg.pop("ann_backend", None))
    return {
        "ann_backend": ann_backend,
        "ann_index": "Flat" if ann_backend == _ANN_BACKEND_FAISS else None,
        "ann_cache_dir": str(cfg.pop("ann_cache_dir", "cache/faiss")),
    }


def _ann_retriever_kwargs(ann_cfg: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "ann_backend": ann_cfg.get("ann_backend", _ANN_BACKEND_NONE),
        "ann_cache_dir": str(ann_cfg.get("ann_cache_dir", "cache/faiss")),
    }


def _ann_init_info(ann_cfg: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "ann_backend": ann_cfg.get("ann_backend", _ANN_BACKEND_NONE),
        "ann_index": ann_cfg.get("ann_index", None),
    }


def infer_task_key(dataset_name: Any) -> Optional[str]:
    """
    Extract a task key from supported dataset names.

    Returns:
      - BRIGHT: ``biology`` from ``bright/biology``
      - BrowseComp+: ``browsecomp_plus`` from ``browsecomp_plus`` or ``browsecomp_plus/all``
      - BrowseComp+: ``browsecomp_plus__gold`` from ``browsecomp_plus/gold``
      - TRQA: ``trqa__wiki1`` from ``trqa/wiki1``
      - otherwise: ``None``
    """
    try:
        ds = str(dataset_name or "").strip()
    except Exception:
        return None
    if not ds:
        return None
    parts = [p for p in ds.split("/") if p]
    if len(parts) >= 2 and parts[0].lower() == "bright":
        return parts[1]
    if len(parts) == 1 and parts[0].lower() == "browsecomp_plus":
        return "browsecomp_plus"
    if len(parts) >= 2 and parts[0].lower() == "browsecomp_plus":
        mode = parts[1].lower()
        if mode == "all":
            return "browsecomp_plus"
        return f"browsecomp_plus__{mode}"
    if len(parts) >= 2 and parts[0].lower() == "trqa":
        return f"trqa__{parts[1]}"
    return None


def infer_bright_task_key(dataset_name: Any) -> Optional[str]:
    """Backward-compatible alias for callers that still use the old helper name."""
    return infer_task_key(dataset_name)


VALID_BACKENDS = {
    "bm25",
    "llama-nv-embed-reasoning-3b",
    "llama-nemotron-embed-1b-v2",
    "ministral-embed",
    "llama-nemoretriever-colembed-3b-v1",
    "llama-nemotron-embed-vl-1b-v2",
    "nemotron-colembed-vl-8b-v2",
    "qwen3-embedding-0.6b",
    "qwen3-embedding-4b",
    "qwen3-embedding-8b",
    # AgentIR-4B (https://arxiv.org/abs/2603.04384) -- a LoRA-merged
    # Qwen3-Embedding-4B fine-tuned for reasoning-aware retrieval. Loads
    # through the same singleton, with identical pooling / max_length /
    # normalization conventions.
    "agent-ir-4b",
    # Composite: BM25 + one dense backend, fused with Reciprocal Rank Fusion.
    # Picks its dense arm at runtime via ``--pipeline-args dense_backend=...``.
    # See init_backend("hybrid", ...) below.
    "hybrid",
    "nemotron-3-embed-1b",
}

_BACKEND_DEFAULTS: Dict[str, Dict[str, Any]] = {
    # BM25 (lexical retrieval via `bm25s`). No HF model id; ``model_id`` is a
    # logical name used in init_info / run-dir slugs. Cache lives in its own
    # tree (`cache/bm25s/`) since the format differs from the dense embedding
    # cache and there's no model/quant dimension.
    #
    # k1/b default to BRIGHT's reference BM25 settings (matches xlang-ai/BRIGHT
    # `retrievers.py::retrieval_bm25`, which uses Pyserini+Gensim
    # `LuceneBM25Model(k1=0.9, b=0.4)`). Override via --pipeline-args if you
    # want bm25s defaults (k1=1.5, b=0.75) or task-specific tuning.
    "bm25": {
        "model_id": "bm25",
        "cache_dir": "cache/bm25s",
        "k1": 0.9,
        "b": 0.4,
    },
    "llama-nv-embed-reasoning-3b": {
        "model_id": "nvidia/llama-nv-embed-reasoning-3b",
        "max_length": 8192,
        "pooling": "mean",
        "score_scale": 100.0,
        "corpus_batch_size": 32,
        "max_scoring_batch_size": 4096,
        "query_prefix_fallback": (
            "Instruct: Given the following post, retrieve relevant passages that help answer the post.\nQuery:"
        ),
    },
    "llama-nemotron-embed-1b-v2": {
        "model_id": "nvidia/llama-nemotron-embed-1b-v2",
        "max_length": 8192,
        "pooling": "mean",
        "score_scale": 1.0,
        "corpus_batch_size": 32,
        "max_scoring_batch_size": 4096,
        "query_prefix": "query: ",
        "doc_prefix": "passage: ",
        # Output-side quantization. "none" preserves legacy fp16 embeddings.
        # "tanh_int8" applies PPLX-style floor(127*tanh(x)+0.5) after pooling
        # and before L2 normalization, to match a model trained with INT8 QAT.
        "quantization": "none",
        # Matryoshka Representation Learning (MRL) truncation. When set to a
        # positive int (e.g. 512, 1024) the pooled embedding is sliced to
        # [:, :embedding_dim] before quantization (if any) and L2 normalization.
        # `None` keeps the model's full hidden width (legacy behavior).
        "embedding_dim": None,
    },
    # Ministral-family dense retriever checkpoints using the standard
    # ``query: `` / ``passage: `` prefix format. The ``model_id`` is supplied
    # by the caller via ``--pipeline-args`` so any compatible local or
    # HuggingFace checkpoint can be evaluated.
    "ministral-embed": {
        "model_id": "",
        "max_length": 8192,
        "pooling": "avg",
        "score_scale": 1.0,
        "corpus_batch_size": 4,
        "max_scoring_batch_size": 4096,
        "query_prefix": "query: ",
        "doc_prefix": "passage: ",
        "quantization": "none",
        "embedding_dim": None,
    },
    "llama-nemoretriever-colembed-3b-v1": {
        "model_id": "nvidia/llama-nemoretriever-colembed-3b-v1",
        "batch_size": 32,
        "corpus_batch_size": 32,
        "max_scoring_batch_size": 256,
    },
    "llama-nemotron-embed-vl-1b-v2": {
        "model_id": "nvidia/llama-nemotron-embed-vl-1b-v2",
        "device": "auto",
        "doc_modality": "image_text",
        "doc_max_length": "auto",
        "query_max_length": 10240,
        "corpus_batch_size": 32,
        "max_scoring_batch_size": 4096,
        "max_input_tiles": 6,
        "use_thumbnail": True,
    },
    "nemotron-colembed-vl-8b-v2": {
        "model_id": "nvidia/nemotron-colembed-vl-8b-v2",
        "corpus_batch_size": 32,
        "max_scoring_batch_size": 3000,
        "scoring_chunk_size": 1311,
        "max_input_tiles": 8,
        "use_thumbnail": True,
        "cache_dir": "cache/embeddings",
    },
    # Qwen3-Embedding family (Qwen/Qwen3-Embedding-{0.6B,4B,8B}).
    # These are decoder-only embedding models that:
    #   - use last-token pooling,
    #   - format queries as "Instruct: <task>\nQuery: <q>" (no doc-side prefix),
    #   - ship bf16/fp16 weights (we let the singleton pick the dtype).
    # corpus_batch_size defaults are pinned to ``bs=16`` across the family so
    # agentic and dense runs share the same on-disk embedding caches. The
    # singleton's run-key hash includes ``corpus_batch_size``, so changing it
    # forces a full re-encode of the corpus even when an existing
    # ``embeddings.pt`` is on disk. Override via pipeline-args only when you
    # intentionally want a fresh encode.
    "qwen3-embedding-0.6b": {
        "model_id": "Qwen/Qwen3-Embedding-0.6B",
        "max_length": 8192,
        "pooling": "last_token",
        "score_scale": 1.0,
        "corpus_batch_size": 16,
        "max_scoring_batch_size": 4096,
        "doc_prefix": "",
        "quantization": "none",
        "embedding_dim": None,
    },
    "qwen3-embedding-4b": {
        "model_id": "Qwen/Qwen3-Embedding-4B",
        "max_length": 8192,
        "pooling": "last_token",
        "score_scale": 1.0,
        "corpus_batch_size": 16,
        "max_scoring_batch_size": 4096,
        "doc_prefix": "",
        "quantization": "none",
        "embedding_dim": None,
    },
    "qwen3-embedding-8b": {
        "model_id": "Qwen/Qwen3-Embedding-8B",
        "max_length": 8192,
        "pooling": "last_token",
        "score_scale": 1.0,
        "corpus_batch_size": 16,
        "max_scoring_batch_size": 4096,
        "doc_prefix": "",
        "quantization": "none",
        "embedding_dim": None,
    },
    # AgentIR-4B is a LoRA-merged Qwen3-Embedding-4B. Same architecture,
    # tokenizer, last-token (EOS) pooling, fp16, L2-normalized, and no
    # doc-side prefix (the AgentIR training/encode scripts pass
    # ``--passage_prefix ""``).
    #
    # NOTE on max_length: the paper's reference encode (embed_bcp.sh) pins
    # ``--passage_max_len 4096`` but here we deliberately keep ``max_length``
    # at 8192 -- matching ``qwen3-embedding-4b`` -- so the sweep comparison
    # between the two backends isolates the encoder weights as the only
    # variable (same token budget on both arms). Override via
    # ``--pipeline-args '{"max_length": 4096}'`` if you want to reproduce
    # the paper's released AgentIR_browsecomp-plus index byte-for-byte.
    "agent-ir-4b": {
        "model_id": "Tevatron/AgentIR-4B",
        "max_length": 8192,
        "pooling": "last_token",
        "score_scale": 1.0,
        "corpus_batch_size": 16,
        "max_scoring_batch_size": 4096,
        "doc_prefix": "",
        "quantization": "none",
        "embedding_dim": None,
    },
    # Hybrid (BM25 + dense). The ``model_id`` field is a logical placeholder;
    # the effective model id is computed at init time via
    # ``hybrid_model_id(...)`` and looks like
    #   hybrid__bm25__stemmer_<lang>__k1_<k1>__b_<b>__<dense_backend>__rrf_k_<k>
    # so changing any of those silently invalidates traces/results/logs (and
    # the BM25 sub-cache, transitively, since stemmer/k1/b are baked into the
    # BM25 index dir name too).
    #
    # Defaults: BRIGHT-reference BM25 (k1=0.9, b=0.4) and the canonical RRF
    # k=60. ``dense_backend`` is REQUIRED -- there is no sensible default
    # since the choice of dense arm is the whole point of the hybrid run.
    # ``dense_args`` is a passthrough dict that's merged into the dense arm's
    # backend overrides (e.g. ``{"corpus_batch_size": 8}`` for VRAM-tight
    # configs). The hybrid arm itself owns no on-disk index; it reuses the
    # BM25 and dense caches as-is.
    "hybrid": {
        "model_id": "hybrid",
        "dense_backend": None,
        "dense_args": {},
        "k1": 0.9,
        "b": 0.4,
        "bm25_cache_dir": "cache/bm25s",
        "rrf_k": 60,
    },
}

# ---------------------------------------------------------------------------
# Backend adapters (execution axis, orthogonal to the model identity above)
# ---------------------------------------------------------------------------
#
# ``--backend`` names the model; ``backend_adapter`` names how embeddings are
# produced for it. ``hf`` (the default) is the existing local HuggingFace path.
# ``vllm`` is also local, but swaps the pooled text singleton implementation.
# Endpoint adapters call a hosted OpenAI-compatible embeddings endpoint instead
# of loading weights, so they deliberately do NOT reuse ``_BACKEND_DEFAULTS`` —
# those entries carry local execution knobs (pooling, max_length, quantization,
# prefixes applied client-side) that the serving stack owns remotely.
VALID_BACKEND_ADAPTERS = {
    "hf",
    "nim-openai",
    "vllm",
}

# Per-(adapter, backend) request profiles. Absence of a (backend, adapter)
# pair here is the rejection mechanism: only combinations that someone has
# actually validated against a live endpoint get an entry. Each profile is
# consumed by ``_init_api_backend`` and forwarded to the generic
# ``openai_embed_retriever`` singleton.
#
# Profile fields:
#   model_id           served model name on the endpoint. Defaults to the HF
#                      repo id; override via --pipeline-args if the deployment
#                      serves a different name.
#   query_prefix /     client-side prefixes. Empty for nim-openai because the
#   doc_prefix         NIM applies the query/passage asymmetry server-side via
#                      ``input_type``; a future vllm-openai adapter serving
#                      the raw model would set "query: " / "passage: " here.
#   query_extra_body / non-standard request fields merged into the OpenAI
#   doc_extra_body     embeddings payload per role.
#   normalize          L2-normalize embeddings client-side. Kept True so score
#                      semantics match the local hf path (score_scale=1.0 on
#                      cosine similarities) regardless of server behavior.
#                      Baked into the embedding cache key — flipping it later
#                      re-embeds every corpus at API cost.
#   empty_text_placeholder  substituted for whitespace-only documents, which
#                      embedding endpoints reject.
#
# The endpoint URL / API key are deliberately NOT profile fields and NOT
# accepted via --pipeline-args: the singleton resolves them exclusively from
# the EMBEDDING_OPENAI_BASE_URL / EMBEDDING_OPENAI_API_KEY environment
# variables (both REQUIRED; init fails fast if either is empty — set a dummy
# key for local deployments that accept any token). Env-only keeps secrets
# out of shell history, results JSON, and traces by construction. The plain
# ``OPENAI_*`` vars are not used and not fallen back to: the agentic
# pipeline's judge/agent LLM claims those, and a silent fallback would aim
# the embedder at the LLM endpoint whenever the narrow vars were forgotten.
#   cache_dir          root of the API embedding cache. Separate from
#                      ``cache/embeddings`` by design: API embeddings are not
#                      bit-identical to locally computed ones (server-side
#                      truncation/prefixing), so the two must never alias.
_API_ADAPTER_DEFAULTS: Dict[str, Dict[str, Dict[str, Any]]] = {
    "nim-openai": {
        "llama-nemotron-embed-1b-v2": {
            "model_id": "nvidia/llama-nemotron-embed-1b-v2",
            "score_scale": 1.0,
            "corpus_batch_size": 32,
            "max_scoring_batch_size": 4096,
            "query_prefix": "",
            "doc_prefix": "",
            "query_extra_body": {"input_type": "query", "truncate": "END"},
            "doc_extra_body": {"input_type": "passage", "truncate": "END"},
            "empty_text_placeholder": "[BLANK]",
            "normalize": True,
            "cache_dir": "cache/api_embeddings",
            "request_timeout_s": 600,
            "max_retries": 5,
        },
        "nemotron-3-embed-1b": {
            "model_id": "nvidia/nemotron-3-embed-1b",
            "score_scale": 1.0,
            "corpus_batch_size": 32,
            "max_scoring_batch_size": 4096,
            "query_prefix": "",
            "doc_prefix": "",
            "query_extra_body": {"input_type": "query", "truncate": "END"},
            "doc_extra_body": {"input_type": "passage", "truncate": "END"},
            "empty_text_placeholder": "[BLANK]",
            "normalize": True,
            "cache_dir": "cache/api_embeddings",
            "request_timeout_s": 600,
            "max_retries": 5,
        },
    },
}


def validate_backend_adapter(backend: str, adapter: str) -> None:
    """
    Validate an (backend, adapter) combination, raising ValueError otherwise.

    Called both by the CLI (so unsupported pairs fail before the dataset
    loads) and by ``_init_api_backend`` (so programmatic callers get the same
    error). ``hf`` accepts backends with local defaults.
    """
    if adapter not in VALID_BACKEND_ADAPTERS:
        raise ValueError(
            f"Unknown backend_adapter {adapter!r}. Must be one of: {', '.join(sorted(VALID_BACKEND_ADAPTERS))}"
        )
    if adapter == "hf":
        if backend in VALID_BACKENDS and backend not in _BACKEND_DEFAULTS:
            raise ValueError(f"Backend {backend!r} requires backend_adapter='nim-openai'.")
        return
    if adapter == "vllm":
        if backend in _VLLM_CAPABLE_BACKENDS:
            return
        raise ValueError(
            f"Backend {backend!r} is not supported with backend_adapter {adapter!r}. "
            f"Supported backends for {adapter!r}: {', '.join(sorted(_VLLM_CAPABLE_BACKENDS))}."
        )
    supported = _API_ADAPTER_DEFAULTS.get(adapter, {})
    if backend not in supported:
        supported_names = ", ".join(sorted(supported)) or "(none)"
        raise ValueError(
            f"Backend {backend!r} is not supported with backend_adapter {adapter!r}. "
            f"Supported backends for {adapter!r}: {supported_names}."
        )


def backend_requires_cuda(backend: str, overrides: Optional[Dict[str, Any]] = None) -> bool:
    """
    Whether initializing ``backend`` with ``overrides`` needs a CUDA device.

    BM25 is CPU-only. The OpenAI-compatible endpoint adapter embeds remotely
    and degrades scoring to CPU when CUDA is absent. ``hf`` and ``vllm`` both
    load local weights on GPU. Used by the pipelines' constructor GPU gates
    instead of hard-coding ``backend != "bm25"``.
    """
    if backend == "bm25":
        return False
    adapter = str((overrides or {}).get("backend_adapter", "hf") or "hf")
    return adapter != "nim-openai"


class _NemotronEmbedVLAdapter:
    """Adapter so nemotron_embed_vl matches the retrieve(excluded_ids=...) interface."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner

    def retrieve(
        self,
        query: str,
        *,
        return_markdown: bool = False,
        excluded_ids: Optional[Sequence[str]] = None,
    ) -> Union[Dict[str, float], Tuple[Dict[str, float], Dict[str, str]]]:
        return self._inner.retrieve(
            str(query),
            return_markdown=bool(return_markdown),
            excluded_ids=excluded_ids,
        )

    def unload(self) -> None:
        self._inner.unload()


def _import_text_dense_retriever(backend_adapter: str) -> Any:
    if backend_adapter == "vllm":
        from retrieval_bench.singletons.vllm_dense_retriever import retriever

        return retriever

    from retrieval_bench.singletons.hf_dense_retriever import retriever

    return retriever


def _import_retriever(backend: str, backend_adapter: str = "hf") -> Any:
    """Lazily import the singleton retriever for a given backend."""
    if backend == "bm25":
        from retrieval_bench.singletons.bm25s_retriever import retriever

        return retriever
    elif backend == "llama-nv-embed-reasoning-3b":
        return _import_text_dense_retriever(backend_adapter)
    elif backend in {"llama-nemotron-embed-1b-v2", "ministral-embed"}:
        return _import_text_dense_retriever(backend_adapter)
    elif backend in {"qwen3-embedding-0.6b", "qwen3-embedding-4b", "qwen3-embedding-8b", "agent-ir-4b"}:
        return _import_text_dense_retriever(backend_adapter)
    elif backend == "llama-nemoretriever-colembed-3b-v1":
        from retrieval_bench.singletons.colembed_retriever import retriever

        return retriever
    elif backend == "llama-nemotron-embed-vl-1b-v2":
        from retrieval_bench.singletons.nemotron_embed_vl_dense_retriever import retriever

        return retriever
    elif backend == "nemotron-colembed-vl-8b-v2":
        from retrieval_bench.singletons.nemotron_colembed_vl_v2_retriever import retriever

        return retriever
    elif backend == "hybrid":
        from retrieval_bench.singletons.hybrid_retriever import retriever

        return retriever
    else:
        raise ValueError(f"Unknown backend {backend!r}. Must be one of: {', '.join(sorted(VALID_BACKENDS))}")


def _import_api_retriever(adapter: str) -> Any:
    """
    Lazily import the singleton retriever for an API backend adapter.

    All OpenAI-compatible adapters share one generic singleton; what differs
    between adapters is the request profile in ``_API_ADAPTER_DEFAULTS``.
    Kept separate from ``_import_retriever`` so existing monkeypatches of
    that seam (``lambda _backend: fake``) keep working unchanged.
    """
    from retrieval_bench.singletons.openai_embed_retriever import retriever

    return retriever


def get_backend_defaults(backend: str) -> Dict[str, Any]:
    """Return a copy of the default kwargs for a backend."""
    if backend not in VALID_BACKENDS:
        raise ValueError(f"Unknown backend {backend!r}. Must be one of: {', '.join(sorted(VALID_BACKENDS))}")
    validate_backend_adapter(backend, "hf")
    return dict(_BACKEND_DEFAULTS[backend])


def _init_api_backend(
    backend: str,
    adapter: str,
    *,
    dataset_name: str,
    corpus_ids: Any,
    corpus: Any,
    top_k: int,
    overrides: Dict[str, Any],
    device: str,
) -> Tuple[Any, str, Dict[str, Any]]:
    """
    Initialize an API-hosted embedding backend for a non-``hf`` adapter.

    Mirrors the per-backend branches of ``init_backend`` but sources its
    defaults from ``_API_ADAPTER_DEFAULTS`` instead of ``_BACKEND_DEFAULTS``:
    local execution knobs (pooling, max_length, quantization, ...) have no
    meaning against a hosted endpoint and are rejected as unknown args.

    ``init_info`` intentionally carries the full request profile (it feeds
    the trace config hash, so profile changes invalidate trace reuse) but
    never ``cache_dir``/``device`` — neither affects rankings. The endpoint
    URL / API key are not part of the argument surface at all: the singleton
    resolves them from EMBEDDING_OPENAI_BASE_URL / EMBEDDING_OPENAI_API_KEY,
    so they can never reach results JSON or traces.
    """
    validate_backend_adapter(backend, adapter)

    cfg = {
        key: (dict(value) if isinstance(value, dict) else value)
        for key, value in _API_ADAPTER_DEFAULTS[adapter][backend].items()
    }
    cfg.update(overrides)

    model_id = str(cfg.pop("model_id"))
    score_scale = float(cfg.pop("score_scale", 1.0))
    corpus_batch_size = int(cfg.pop("corpus_batch_size", 32))
    max_scoring_batch_size = int(cfg.pop("max_scoring_batch_size", 4096))
    query_prefix = str(cfg.pop("query_prefix", ""))
    doc_prefix = str(cfg.pop("doc_prefix", ""))
    query_extra_body = dict(cfg.pop("query_extra_body", None) or {})
    doc_extra_body = dict(cfg.pop("doc_extra_body", None) or {})
    empty_text_placeholder = str(cfg.pop("empty_text_placeholder", "[BLANK]"))
    normalize = bool(cfg.pop("normalize", True))
    cache_dir = str(cfg.pop("cache_dir", "cache/api_embeddings"))
    deployment_revision = str(cfg.pop("deployment_revision", ""))
    request_timeout_s = float(cfg.pop("request_timeout_s", 600))
    max_retries = int(cfg.pop("max_retries", 5))
    device = str(cfg.pop("device", device))

    if cfg:
        raise ValueError(
            f"Unknown pipeline arg(s) for backend {backend!r} with backend_adapter {adapter!r}: "
            f"{', '.join(sorted(cfg))}"
        )

    retriever = _import_api_retriever(adapter)
    deployment_fingerprint = retriever.init(
        dataset_name=dataset_name,
        corpus_ids=corpus_ids,
        corpus=corpus,
        top_k=top_k,
        adapter=adapter,
        model_id=model_id,
        device=device,
        score_scale=score_scale,
        corpus_batch_size=corpus_batch_size,
        max_scoring_batch_size=max_scoring_batch_size,
        query_prefix=query_prefix,
        doc_prefix=doc_prefix,
        query_extra_body=query_extra_body,
        doc_extra_body=doc_extra_body,
        empty_text_placeholder=empty_text_placeholder,
        normalize=normalize,
        cache_dir=cache_dir,
        deployment_revision=deployment_revision,
        request_timeout_s=request_timeout_s,
        max_retries=max_retries,
    )
    init_info: Dict[str, Any] = {
        "backend": backend,
        "backend_adapter": adapter,
        "deployment_fingerprint": deployment_fingerprint,
        "model_id": model_id,
        "score_scale": score_scale,
        "corpus_batch_size": corpus_batch_size,
        "max_scoring_batch_size": max_scoring_batch_size,
        "query_prefix": query_prefix,
        "doc_prefix": doc_prefix,
        "query_extra_body": dict(query_extra_body),
        "doc_extra_body": dict(doc_extra_body),
        "empty_text_placeholder": empty_text_placeholder,
        "normalize": normalize,
    }
    return retriever, model_id, init_info


def init_backend(
    backend: str,
    *,
    dataset_name: str,
    corpus_ids: Any,
    corpus: Any,
    top_k: int = 100,
    task_key: Optional[str] = None,
    overrides: Optional[Dict[str, Any]] = None,
    device: str = "cuda",
) -> Tuple[Any, str, Dict[str, Any]]:
    """
    Initialize a retriever backend and return (active_retriever, effective_model_id, init_info).

    The returned retriever object has .retrieve() and .unload() methods.
    ``init_info`` contains backend-specific metadata for the infos dict.

    ``device`` selects the CUDA device the GPU-resident dense singletons
    place their weights on (e.g. ``"cuda"``, ``"cuda:0"``, ``"cuda:1"``). The
    BM25 backend ignores it (CPU only) and the ``llama-nemotron-embed-vl-1b-v2``
    backend's per-call ``"auto"`` override (set via ``overrides["device"]``)
    still wins. For ``hybrid`` the device is forwarded into the dense arm only.

    ``overrides["backend_adapter"]`` selects the execution adapter (default
    ``"hf"``).
    """
    if backend not in VALID_BACKENDS:
        raise ValueError(f"Unknown backend {backend!r}. Must be one of: {', '.join(sorted(VALID_BACKENDS))}")

    overrides = dict(overrides) if overrides else {}

    backend_adapter = str(overrides.pop("backend_adapter", "hf") or "hf")
    if backend_adapter not in VALID_BACKEND_ADAPTERS:
        raise ValueError(
            f"Unknown backend_adapter {backend_adapter!r}. Must be one of: {', '.join(sorted(VALID_BACKEND_ADAPTERS))}"
        )
    validate_backend_adapter(backend, backend_adapter)
    if backend_adapter == "nim-openai":
        return _init_api_backend(
            backend,
            backend_adapter,
            dataset_name=dataset_name,
            corpus_ids=corpus_ids,
            corpus=corpus,
            top_k=top_k,
            overrides=overrides,
            device=device,
        )

    cfg = get_backend_defaults(backend)
    if overrides:
        cfg.update(overrides)

    model_id_raw = cfg.pop("model_id")
    if backend == "ministral-embed" and not str(model_id_raw or "").strip():
        raise ValueError("Backend 'ministral-embed' requires a non-empty model_id override.")
    model_id = os.path.expanduser(str(model_id_raw))
    retriever = _import_retriever(backend, backend_adapter) if backend_adapter != "hf" else _import_retriever(backend)
    init_info: Dict[str, Any] = {"backend": backend}

    if backend == "bm25":
        # BM25 has no HF model; `model_id` is a logical name preserved for
        # tracing/run-dir slugs. Stemmer language is derived from dataset
        # name inside the singleton; we recompute it here for init_info to
        # avoid reaching into singleton internals.
        from retrieval_bench.singletons.bm25s_retriever import bm25_model_id as _bm25_model_id
        from retrieval_bench.utils.corpus_language import corpus_language as _corpus_language

        cache_dir = str(cfg.pop("cache_dir", "cache/bm25s"))
        k1 = float(cfg.pop("k1", 0.9))
        b = float(cfg.pop("b", 0.4))

        if cfg:
            raise ValueError(f"Unknown pipeline arg(s) for backend {backend!r}: {', '.join(sorted(cfg))}")

        retriever.init(
            dataset_name=dataset_name,
            corpus_ids=corpus_ids,
            corpus=corpus,
            top_k=top_k,
            cache_dir=cache_dir,
            k1=k1,
            b=b,
        )
        stemmer_lang = _corpus_language(dataset_name)
        # Encode the stemmer language and BM25 hyperparameters into the
        # effective model_id so the downstream trace_run_name and
        # pipeline_infos all reflect the configuration used. We surface this
        # via ``init_info["pipeline_model_id"]`` so the pipeline can update
        # ``self.model_id`` (which is what the tracing layer keys off of).
        # The ``model_id`` field continues to carry the same logical name as
        # today for log compatibility so logs/results directory names stay
        # aligned with traces/cache.
        effective_model_id = _bm25_model_id(stemmer_language=stemmer_lang, k1=k1, b=b, base=str(model_id))
        init_info.update(
            {
                "model_id": effective_model_id,
                "pipeline_model_id": effective_model_id,
                "stemmer_language": stemmer_lang,
                "k1": k1,
                "b": b,
            }
        )
        return retriever, effective_model_id, init_info

    elif backend == "hybrid":
        # Hybrid (BM25 + one dense arm), fused with Reciprocal Rank Fusion.
        #
        # Both arms are built by recursing into ``init_backend`` so they go
        # through exactly the same code path (and reuse the same on-disk
        # caches) as their standalone counterparts. The hybrid singleton
        # itself owns no on-disk state -- it just holds references to the
        # two arms and fuses per-query at retrieval time.
        from retrieval_bench.singletons.hybrid_retriever import (
            hybrid_model_id as _hybrid_model_id,
        )
        from retrieval_bench.utils.corpus_language import corpus_language as _corpus_language

        dense_backend_raw = cfg.pop("dense_backend", None)
        if not isinstance(dense_backend_raw, str) or not dense_backend_raw:
            raise ValueError(
                "Hybrid backend requires --pipeline-args 'dense_backend=<name>'."
                f" Choose one of: {', '.join(sorted(VALID_BACKENDS - {'bm25', 'hybrid'}))}"
            )
        dense_backend = dense_backend_raw
        if dense_backend not in VALID_BACKENDS or dense_backend in {"bm25", "hybrid"}:
            raise ValueError(
                f"Hybrid dense_backend {dense_backend!r} is not a valid dense backend."
                f" Must be one of: {', '.join(sorted(VALID_BACKENDS - {'bm25', 'hybrid'}))}"
            )

        dense_args_raw = cfg.pop("dense_args", {})
        if dense_args_raw is None:
            dense_args_raw = {}
        if not isinstance(dense_args_raw, dict):
            raise ValueError(f"Hybrid dense_args must be a dict, got {type(dense_args_raw).__name__}.")
        dense_args: Dict[str, Any] = dict(dense_args_raw)

        # A non-hf adapter smuggled into the dense arm would "work" but leave
        # the run half-labeled: the GPU gate, the CLI's ANN check, and
        # results JSON all read only the top level. Reject loudly until
        # hybrid API arms are actually supported.
        if str(dense_args.get("backend_adapter", "hf") or "hf") != "hf":
            raise ValueError(
                "Hybrid dense arms do not support backend_adapter yet; "
                "run the API-backed dense backend standalone instead."
            )

        bm25_cache_dir = str(cfg.pop("bm25_cache_dir", "cache/bm25s"))
        k1 = float(cfg.pop("k1", 0.9))
        b = float(cfg.pop("b", 0.4))
        rrf_k = int(cfg.pop("rrf_k", 60))

        if cfg:
            raise ValueError(f"Unknown pipeline arg(s) for backend {backend!r}: {', '.join(sorted(cfg))}")

        # Build BM25 arm via the shared init_backend path. This guarantees
        # the BM25 arm's effective_model_id matches what a standalone BM25
        # run would produce (so the BM25 sub-cache is shared between
        # standalone and hybrid runs at the same k1/b).
        bm25_arm, bm25_effective_model_id, bm25_init_info = init_backend(
            "bm25",
            dataset_name=dataset_name,
            corpus_ids=corpus_ids,
            corpus=corpus,
            top_k=top_k,
            task_key=task_key,
            overrides={"k1": k1, "b": b, "cache_dir": bm25_cache_dir},
        )

        # Build dense arm. ``task_key`` is forwarded so per-task BRIGHT
        # query prefixes / instructions still apply inside hybrid runs. The
        # caller's ``device`` is forwarded only to the dense arm; BM25 stays
        # CPU regardless.
        dense_arm, dense_effective_model_id, dense_init_info = init_backend(
            dense_backend,
            dataset_name=dataset_name,
            corpus_ids=corpus_ids,
            corpus=corpus,
            top_k=top_k,
            task_key=task_key,
            overrides=dense_args or None,
            device=device,
        )

        # Wire the two arms into the hybrid singleton.
        retriever.init(
            dataset_name=dataset_name,
            corpus_ids=corpus_ids,
            corpus=corpus,
            top_k=top_k,
            bm25_arm=bm25_arm,
            dense_arm=dense_arm,
            rrf_k=rrf_k,
        )

        stemmer_lang = _corpus_language(dataset_name)
        effective_model_id = _hybrid_model_id(
            stemmer_language=stemmer_lang,
            k1=k1,
            b=b,
            dense_backend=dense_backend,
            rrf_k=rrf_k,
            base=str(model_id),
        )
        init_info.update(
            {
                "model_id": effective_model_id,
                "pipeline_model_id": effective_model_id,
                "dense_backend": dense_backend,
                "dense_model_id": dense_effective_model_id,
                "bm25_model_id": bm25_effective_model_id,
                "stemmer_language": stemmer_lang,
                "k1": k1,
                "b": b,
                "rrf_k": rrf_k,
                "bm25_init_info": bm25_init_info,
                "dense_init_info": dense_init_info,
            }
        )
        return retriever, effective_model_id, init_info

    elif backend == "llama-nv-embed-reasoning-3b":
        from retrieval_bench.prompts.task_instructions import (
            NEMO_REASONING_PASSAGE_PREFIX,
            get_task_query_prefix_nemo,
        )

        query_prefix_fallback = str(cfg.pop("query_prefix_fallback"))
        query_prefix = get_task_query_prefix_nemo(task_key=task_key, fallback=query_prefix_fallback)

        pooling = str(cfg.pop("pooling", "mean"))
        max_length = int(cfg.pop("max_length", 8192))
        score_scale = float(cfg.pop("score_scale", 100.0))
        corpus_batch_size = int(cfg.pop("corpus_batch_size", 1))
        max_scoring_batch_size = int(cfg.pop("max_scoring_batch_size", 4096))
        checkpoint_every_n_batches = int(cfg.pop("checkpoint_every_n_batches", 32))
        ann_cfg = _pop_ann_cfg(cfg)
        embedding_rank, embedding_world_size = _embedding_rank_world_from_cfg(cfg)
        vllm_kwargs = _pop_vllm_kwargs(cfg, backend_adapter=backend_adapter)
        effective_device = resolve_local_rank_cuda_device(
            device,
            embedding_world_size=embedding_world_size,
            backend_adapter=backend_adapter,
            tensor_parallel_size=_vllm_tensor_parallel_size(backend_adapter, vllm_kwargs),
        )

        if cfg:
            raise ValueError(f"Unknown pipeline arg(s) for backend {backend!r}: {', '.join(sorted(cfg))}")

        retriever.init(
            dataset_name=dataset_name,
            corpus_ids=corpus_ids,
            corpus=corpus,
            model_id=model_id,
            device=effective_device,
            top_k=top_k,
            max_length=max_length,
            pooling=pooling,
            doc_prefix=str(NEMO_REASONING_PASSAGE_PREFIX),
            query_prefix=str(query_prefix),
            task_description="Given the following post, retrieve relevant passages that help answer the post.",
            score_scale=score_scale,
            batch_size=1,
            corpus_batch_size=corpus_batch_size,
            max_scoring_batch_size=max_scoring_batch_size,
            cache_dir="cache/embeddings",
            checkpoint_every_n_batches=checkpoint_every_n_batches,
            embedding_rank=embedding_rank,
            embedding_world_size=embedding_world_size,
            **_ann_retriever_kwargs(ann_cfg),
            **_local_adapter_retriever_kwargs(backend_adapter, vllm_kwargs),
        )
        init_info.update(
            {
                "model_id": model_id,
                **_local_adapter_init_info(backend_adapter, vllm_kwargs),
                "pooling": pooling,
                "task_key": task_key,
                "query_prefix": str(query_prefix),
                "doc_prefix": str(NEMO_REASONING_PASSAGE_PREFIX),
                "max_length": max_length,
                "score_scale": score_scale,
                "corpus_batch_size": corpus_batch_size,
                "max_scoring_batch_size": max_scoring_batch_size,
                "checkpoint_every_n_batches": checkpoint_every_n_batches,
                **_ann_init_info(ann_cfg),
            }
        )
        return retriever, model_id, init_info

    elif backend in {"llama-nemotron-embed-1b-v2", "ministral-embed"}:
        query_prefix = str(cfg.pop("query_prefix", "query: "))
        doc_prefix = str(cfg.pop("doc_prefix", "passage: "))
        pooling = str(cfg.pop("pooling", "mean"))
        max_length = int(cfg.pop("max_length", 8192))
        score_scale = float(cfg.pop("score_scale", 1.0))
        corpus_batch_size = int(cfg.pop("corpus_batch_size", 32))
        max_scoring_batch_size = int(cfg.pop("max_scoring_batch_size", 4096))
        checkpoint_every_n_batches = int(cfg.pop("checkpoint_every_n_batches", 32))
        quantization = str(cfg.pop("quantization", "none")).strip().lower()
        embedding_dim_raw = cfg.pop("embedding_dim", None)
        ann_cfg = _pop_ann_cfg(cfg)
        embedding_rank, embedding_world_size = _embedding_rank_world_from_cfg(cfg)
        vllm_kwargs = _pop_vllm_kwargs(cfg, backend_adapter=backend_adapter)
        effective_device = resolve_local_rank_cuda_device(
            device,
            embedding_world_size=embedding_world_size,
            backend_adapter=backend_adapter,
            tensor_parallel_size=_vllm_tensor_parallel_size(backend_adapter, vllm_kwargs),
        )
        cache_namespace = str(cfg.pop("cache_namespace", "")).strip()

        valid_quantizations = {"none", "tanh_int8"}
        if quantization not in valid_quantizations:
            raise ValueError(
                f"Invalid quantization {quantization!r} for backend {backend!r}. "
                f"Must be one of: {', '.join(sorted(valid_quantizations))}"
            )

        embedding_dim: Optional[int]
        if embedding_dim_raw is None:
            embedding_dim = None
        else:
            try:
                embedding_dim = int(embedding_dim_raw)
            except (TypeError, ValueError) as e:
                raise ValueError(
                    f"Invalid embedding_dim {embedding_dim_raw!r} for backend {backend!r}: "
                    "must be a positive int or null."
                ) from e
            if embedding_dim <= 0:
                raise ValueError(
                    f"Invalid embedding_dim {embedding_dim_raw!r} for backend {backend!r}: "
                    "must be a positive int or null."
                )

        if cfg:
            raise ValueError(f"Unknown pipeline arg(s) for backend {backend!r}: {', '.join(sorted(cfg))}")

        # NOTE: use_sdpa_mask is intentionally NOT set here. The remote model's
        # ``LlamaBidirectionalModel`` (revision >= 5be83c75, Aug 2026) takes the
        # raw 2D [bsz, seq] ``attention_mask`` and runs it through its own
        # ``_create_bidirectional_mask`` -> ``_prepare_4d_attention_mask`` path.
        # Pre-expanding to 4D here triggers ``ValueError: too many values to
        # unpack (expected 2)`` inside ``AttentionMaskConverter._expand_mask``.
        retriever.init(
            dataset_name=dataset_name,
            corpus_ids=corpus_ids,
            corpus=corpus,
            model_id=model_id,
            device=effective_device,
            top_k=top_k,
            max_length=max_length,
            pooling=pooling,
            doc_prefix=doc_prefix,
            query_prefix=query_prefix,
            task_description="",
            score_scale=score_scale,
            batch_size=1,
            corpus_batch_size=corpus_batch_size,
            max_scoring_batch_size=max_scoring_batch_size,
            cache_dir="cache/embeddings",
            quantization=quantization,
            embedding_dim=embedding_dim,
            checkpoint_every_n_batches=checkpoint_every_n_batches,
            embedding_rank=embedding_rank,
            embedding_world_size=embedding_world_size,
            cache_namespace=cache_namespace,
            **_ann_retriever_kwargs(ann_cfg),
            **_local_adapter_retriever_kwargs(backend_adapter, vllm_kwargs),
        )
        init_info.update(
            {
                "model_id": model_id,
                **_local_adapter_init_info(backend_adapter, vllm_kwargs),
                "pooling": pooling,
                "query_prefix": query_prefix,
                "doc_prefix": doc_prefix,
                "max_length": max_length,
                "score_scale": score_scale,
                "quantization": quantization,
                "embedding_dim": embedding_dim,
                "corpus_batch_size": corpus_batch_size,
                "max_scoring_batch_size": max_scoring_batch_size,
                "checkpoint_every_n_batches": checkpoint_every_n_batches,
                **_ann_init_info(ann_cfg),
            }
        )
        if cache_namespace:
            init_info["cache_namespace"] = cache_namespace
        return retriever, model_id, init_info

    elif backend in {"qwen3-embedding-0.6b", "qwen3-embedding-4b", "qwen3-embedding-8b", "agent-ir-4b"}:
        # Qwen3-Embedding family (and AgentIR-4B, which inherits the same
        # decoder-only embedding architecture): last-token pooling with a
        # query-side instruction wrapper of the form:
        #   Instruct: <task_description>\nQuery: <query_text>
        # The doc side is plain text (no prefix). For datasets with known task
        # instructions we use the registry; otherwise we fall back to a generic
        # retrieval instruction.
        from retrieval_bench.prompts.task_instructions import get_task_description

        pooling = str(cfg.pop("pooling", "last_token"))
        max_length = int(cfg.pop("max_length", 8192))
        score_scale = float(cfg.pop("score_scale", 1.0))
        corpus_batch_size = int(cfg.pop("corpus_batch_size", 32))
        max_scoring_batch_size = int(cfg.pop("max_scoring_batch_size", 4096))
        checkpoint_every_n_batches = int(cfg.pop("checkpoint_every_n_batches", 32))
        doc_prefix = str(cfg.pop("doc_prefix", ""))
        quantization = str(cfg.pop("quantization", "none")).strip().lower()
        embedding_dim_raw = cfg.pop("embedding_dim", None)
        context_config_raw = cfg.pop("context_config", None)
        ann_cfg = _pop_ann_cfg(cfg)
        embedding_rank, embedding_world_size = _embedding_rank_world_from_cfg(cfg)
        vllm_kwargs = _pop_vllm_kwargs(cfg, backend_adapter=backend_adapter)
        effective_device = resolve_local_rank_cuda_device(
            device,
            embedding_world_size=embedding_world_size,
            backend_adapter=backend_adapter,
            tensor_parallel_size=_vllm_tensor_parallel_size(backend_adapter, vllm_kwargs),
        )

        valid_quantizations = {"none", "tanh_int8"}
        if quantization not in valid_quantizations:
            raise ValueError(
                f"Invalid quantization {quantization!r} for backend {backend!r}. "
                f"Must be one of: {', '.join(sorted(valid_quantizations))}"
            )

        embedding_dim: Optional[int]
        if embedding_dim_raw is None:
            embedding_dim = None
        else:
            try:
                embedding_dim = int(embedding_dim_raw)
            except (TypeError, ValueError) as e:
                raise ValueError(
                    f"Invalid embedding_dim {embedding_dim_raw!r} for backend {backend!r}: "
                    "must be a positive int or null."
                ) from e
            if embedding_dim <= 0:
                raise ValueError(
                    f"Invalid embedding_dim {embedding_dim_raw!r} for backend {backend!r}: "
                    "must be a positive int or null."
                )

        if cfg:
            raise ValueError(f"Unknown pipeline arg(s) for backend {backend!r}: {', '.join(sorted(cfg))}")

        task_description = get_task_description(
            task_key=task_key,
            fallback="Given a web search query, retrieve relevant passages that answer the query",
        )
        effective_task_description = task_description
        context_config = _coerce_context_config(context_config_raw)
        if context_config is not None and (
            context_config.mode is not RetrieverContextMode.NONE or context_config.instruction is not None
        ):
            effective_task_description = RetrieverContextFormatter(context_config).resolved_instruction()

        retriever.init(
            dataset_name=dataset_name,
            corpus_ids=corpus_ids,
            corpus=corpus,
            model_id=model_id,
            device=effective_device,
            top_k=top_k,
            max_length=max_length,
            pooling=pooling,
            doc_prefix=doc_prefix,
            query_prefix=None,
            task_description=task_description,
            score_scale=score_scale,
            batch_size=1,
            corpus_batch_size=corpus_batch_size,
            max_scoring_batch_size=max_scoring_batch_size,
            cache_dir="cache/embeddings",
            quantization=quantization,
            embedding_dim=embedding_dim,
            checkpoint_every_n_batches=checkpoint_every_n_batches,
            embedding_rank=embedding_rank,
            embedding_world_size=embedding_world_size,
            context_config=context_config,
            **_ann_retriever_kwargs(ann_cfg),
            **_local_adapter_retriever_kwargs(backend_adapter, vllm_kwargs),
        )
        init_info.update(
            {
                "model_id": model_id,
                **_local_adapter_init_info(backend_adapter, vllm_kwargs),
                "pooling": pooling,
                "task_key": task_key,
                "task_description": effective_task_description,
                "doc_prefix": doc_prefix,
                "max_length": max_length,
                "score_scale": score_scale,
                "quantization": quantization,
                "embedding_dim": embedding_dim,
                "context_config": _context_config_to_dict(context_config),
                "corpus_batch_size": corpus_batch_size,
                "max_scoring_batch_size": max_scoring_batch_size,
                "checkpoint_every_n_batches": checkpoint_every_n_batches,
                **_ann_init_info(ann_cfg),
            }
        )
        return retriever, model_id, init_info

    elif backend == "llama-nemoretriever-colembed-3b-v1":
        batch_size = int(cfg.pop("batch_size", 32))
        corpus_batch_size = int(cfg.pop("corpus_batch_size", 32))
        max_scoring_batch_size = int(cfg.pop("max_scoring_batch_size", 256))
        # Shard cadence for the resumable corpus-indexing path in
        # colembed_retriever._embed_corpus_resumable. Mirrors the contract
        # used by ``llama-nv-embed-reasoning-3b`` / ``llama-nemotron-embed-1b-v2``
        # / ``qwen3-embedding-*`` so callers can pass the same kwarg to every
        # dense backend.
        checkpoint_every_n_batches = int(cfg.pop("checkpoint_every_n_batches", 32))

        if cfg:
            raise ValueError(f"Unknown pipeline arg(s) for backend {backend!r}: {', '.join(sorted(cfg))}")

        embedding_world_size = _env_embedding_world_size()
        effective_device = resolve_local_rank_cuda_device(
            device,
            embedding_world_size=embedding_world_size,
        )

        retriever.init(
            dataset_name=dataset_name,
            corpus_ids=corpus_ids,
            corpus=corpus,
            model_id=model_id,
            device=effective_device,
            top_k=top_k,
            batch_size=batch_size,
            corpus_batch_size=corpus_batch_size,
            max_scoring_batch_size=max_scoring_batch_size,
            checkpoint_every_n_batches=checkpoint_every_n_batches,
            cache_dir="cache/embeddings",
        )
        init_info.update(
            {
                "model_id": model_id,
                "batch_size": batch_size,
                "corpus_batch_size": corpus_batch_size,
                "max_scoring_batch_size": max_scoring_batch_size,
                "checkpoint_every_n_batches": checkpoint_every_n_batches,
            }
        )
        return retriever, model_id, init_info

    elif backend == "llama-nemotron-embed-vl-1b-v2":
        device = str(cfg.pop("device", "auto"))
        doc_modality = str(cfg.pop("doc_modality", "image_text"))
        doc_max_length = cfg.pop("doc_max_length", "auto")

        # Auto-detect: fall back to text-only when the corpus has no images
        # (e.g. BRIGHT text-only datasets).
        if doc_modality != "text" and not any(doc.get("image") is not None for doc in corpus[:5]):
            doc_modality = "text"

        query_max_length = int(cfg.pop("query_max_length", 10240))
        corpus_batch_size = int(cfg.pop("corpus_batch_size", 4))
        max_scoring_batch_size = int(cfg.pop("max_scoring_batch_size", 4096))
        max_input_tiles = int(cfg.pop("max_input_tiles", 6))
        use_thumbnail = bool(cfg.pop("use_thumbnail", True))

        if cfg:
            raise ValueError(f"Unknown pipeline arg(s) for backend {backend!r}: {', '.join(sorted(cfg))}")

        retriever.init(
            dataset_name=dataset_name,
            corpus_ids=corpus_ids,
            corpus=corpus,
            model_id=model_id,
            device=device,
            top_k=top_k,
            doc_modality=doc_modality,
            doc_max_length=doc_max_length,
            query_max_length=query_max_length,
            corpus_batch_size=corpus_batch_size,
            max_scoring_batch_size=max_scoring_batch_size,
            cache_dir="cache/embeddings",
            max_input_tiles=max_input_tiles,
            use_thumbnail=use_thumbnail,
        )
        init_info.update(
            {
                "model_id": model_id,
                "doc_modality": doc_modality,
                "doc_max_length": doc_max_length,
                "query_max_length": query_max_length,
                "max_input_tiles": max_input_tiles,
                "use_thumbnail": use_thumbnail,
                "corpus_batch_size": corpus_batch_size,
                "max_scoring_batch_size": max_scoring_batch_size,
            }
        )
        active = _NemotronEmbedVLAdapter(retriever)
        return active, model_id, init_info

    else:  # nemotron-colembed-vl-8b-v2
        corpus_batch_size = int(cfg.pop("corpus_batch_size", 32))
        max_scoring_batch_size = int(cfg.pop("max_scoring_batch_size", 3000))
        scoring_chunk_size = int(cfg.pop("scoring_chunk_size", 1311))
        max_input_tiles = int(cfg.pop("max_input_tiles", 8))
        use_thumbnail = bool(cfg.pop("use_thumbnail", True))
        cache_dir = str(cfg.pop("cache_dir", "cache/embeddings"))

        if cfg:
            raise ValueError(f"Unknown pipeline arg(s) for backend {backend!r}: {', '.join(sorted(cfg))}")

        embedding_world_size = _env_embedding_world_size()
        effective_device = resolve_local_rank_cuda_device(
            device,
            embedding_world_size=embedding_world_size,
        )

        retriever.init(
            dataset_name=str(dataset_name),
            corpus_ids=corpus_ids,
            corpus=corpus,
            model_id=str(model_id),
            device=effective_device,
            top_k=top_k,
            corpus_batch_size=corpus_batch_size,
            max_scoring_batch_size=max_scoring_batch_size,
            scoring_chunk_size=scoring_chunk_size,
            cache_dir=cache_dir,
            max_input_tiles=max_input_tiles,
            use_thumbnail=use_thumbnail,
        )
        init_info.update(
            {
                "model_id": model_id,
                "corpus_batch_size": corpus_batch_size,
                "max_scoring_batch_size": max_scoring_batch_size,
                "scoring_chunk_size": scoring_chunk_size,
                "max_input_tiles": max_input_tiles,
                "use_thumbnail": use_thumbnail,
            }
        )
        return retriever, model_id, init_info
