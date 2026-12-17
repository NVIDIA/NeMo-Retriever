# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Reranker registry and shared initialization.

Rerankers are cross-encoder-style scoring models invoked between a first-stage
retriever and any downstream consumer (oneshot output or the agent's
``retrieve`` tool). They take (query, candidate_text) pairs and emit a new
relevance score; we replace the retriever's score with the reranker's score
for the top ``depth`` candidates.

Public surface (mirrors :mod:`retrieval_bench.pipelines.backends`):

- :data:`VALID_RERANKERS` -- accepted backend slugs.
- :func:`get_reranker_defaults` -- per-slug default kwargs.
- :func:`init_reranker` -- materialise a singleton reranker and return
  ``(reranker, model_id, init_info)``.

A reranker object exposes:

- ``rerank(query, candidates, depth) -> (list[dict], stats)`` (sync)
- ``arerank(query, candidates, depth) -> (list[dict], stats)`` (async)
- ``unload()`` to free the model from GPU.
- Each call returns a stats dict shaped as::

      {
          "pairs_scored": int,
          "elapsed_ms": float,
          "token_usage": dict | None,
      }

  ``token_usage`` is the flat reranker token-usage dict aggregated by
  :func:`retrieval_bench.usage_utils.merge_reranker_token_usage`
  (keys: ``prompt_tokens``, ``completion_tokens``, ``total_tokens``,
  ``pairs_scored``, ``truncated_pairs``). Backends that can authoritatively
  count the tokens their model saw (the vLLM-backed Qwen3-Reranker family
  and ``llama-nemotron-rerank-1b-v2``) populate this dict. Backends that
  do not expose tokenization emit ``None`` for ``token_usage`` rather than
  approximating with an external tokenizer.
"""

from __future__ import annotations

import os
from typing import Any, Dict, Optional, Tuple

from retrieval_bench.utils.redaction import redact_sensitive_data

VALID_RERANKERS = {
    "qwen3-reranker-0.6b",
    "qwen3-reranker-4b",
    "qwen3-reranker-8b",
    "llama-nemotron-rerank-1b-v2",
}


_RERANKER_DEFAULTS: Dict[str, Dict[str, Any]] = {
    # Qwen3 reranker family: decoder-only causal-LM rerankers that score
    # <query, doc> pairs by reading the logits of yes/no tokens on a
    # specially-formatted prompt. Defaults sized for an 80GB-class GPU.
    "qwen3-reranker-0.6b": {
        "model_id": "Qwen/Qwen3-Reranker-0.6B",
        "max_length": 8192,
        "batch_size": 16,
        "global_query_max_length": 2048,
        "sub_query_max_length": 256,
        "reasoning_max_length": 512,
    },
    "qwen3-reranker-4b": {
        "model_id": "Qwen/Qwen3-Reranker-4B",
        "max_length": 8192,
        "batch_size": 8,
        "global_query_max_length": 2048,
        "sub_query_max_length": 256,
        "reasoning_max_length": 512,
    },
    "qwen3-reranker-8b": {
        "model_id": "Qwen/Qwen3-Reranker-8B",
        "max_length": 8192,
        "batch_size": 4,
        "global_query_max_length": 2048,
        "sub_query_max_length": 256,
        "reasoning_max_length": 512,
    },
    # Llama Nemotron reranker: cross-encoder fine-tuned from Llama-3.2-1B with
    # a sequence-classification head. Scores are raw logits read directly off
    # ``AutoModelForSequenceClassification(...).logits.view(-1)``. The model
    # was evaluated on sequences up to 8192 tokens; we default to that. The
    # batch size mirrors the Qwen3 family's per-script default for parity on
    # 80GB-class GPUs.
    "llama-nemotron-rerank-1b-v2": {
        "model_id": "nvidia/llama-nemotron-rerank-1b-v2",
        "max_length": 8192,
        "batch_size": 4,
    },
}


def get_reranker_defaults(backend: str) -> Dict[str, Any]:
    """Return a copy of the default kwargs for a reranker backend."""
    if backend not in VALID_RERANKERS:
        raise ValueError(f"Unknown reranker backend {backend!r}. Must be one of: {', '.join(sorted(VALID_RERANKERS))}")
    return dict(_RERANKER_DEFAULTS[backend])


_QWEN3_RERANKER_BACKENDS = {
    "qwen3-reranker-0.6b",
    "qwen3-reranker-4b",
    "qwen3-reranker-8b",
}


def _import_reranker(backend: str) -> Any:
    """Lazily import the module-level singleton for ``backend``."""
    if backend in _QWEN3_RERANKER_BACKENDS:
        from retrieval_bench.singletons.qwen_reranker_vllm import reranker

        return reranker

    if backend == "llama-nemotron-rerank-1b-v2":
        from retrieval_bench.singletons.nemotron_reranker import reranker

        return reranker
    raise ValueError(f"Unknown reranker backend {backend!r}. Must be one of: {', '.join(sorted(VALID_RERANKERS))}")


def _parse_positive_int_arg(name: str, raw: Any, *, backend: str) -> int:
    """Validate an integer config value that must be strictly positive."""
    if isinstance(raw, bool) or not isinstance(raw, int):
        raise ValueError(f"Reranker arg {name!r} for backend {backend!r} must be a positive integer.")
    if raw <= 0:
        raise ValueError(f"Reranker arg {name!r} for backend {backend!r} must be a positive integer.")
    return raw


def init_reranker(
    backend: str,
    *,
    overrides: Optional[Dict[str, Any]] = None,
    device: str = "cuda",
) -> Tuple[Any, str, Dict[str, Any]]:
    """Initialise a reranker backend.

    Returns ``(reranker, model_id, init_info)``. ``init_info`` captures the
    effective config (model_id, max_length, batch_size, family, device) for
    use in ``results.json`` and trace metadata.

    ``device`` selects the CUDA device the reranker model is placed on
    (e.g. ``"cuda"``, ``"cuda:0"``, ``"cuda:1"``). Pass a different device
    than the retriever to fan the two stages out across separate GPUs.
    """
    if backend not in VALID_RERANKERS:
        raise ValueError(f"Unknown reranker backend {backend!r}. Must be one of: {', '.join(sorted(VALID_RERANKERS))}")

    cfg = get_reranker_defaults(backend)
    if overrides:
        cfg.update(overrides)

    if "engine" in cfg:
        raise ValueError(
            "Reranker arg 'engine' is no longer supported: "
            "qwen3-reranker-* backends always use vLLM. "
            "Drop 'engine' from --reranker-args."
        )

    model_id = os.path.expanduser(str(cfg.pop("model_id")))
    raw_max_length = cfg.pop("max_length", None)
    raw_batch_size = cfg.pop("batch_size", None)
    raw_global_query_max_length = cfg.pop("global_query_max_length", None)
    raw_sub_query_max_length = cfg.pop("sub_query_max_length", None)
    raw_reasoning_max_length = cfg.pop("reasoning_max_length", None)
    # ``instruction`` overrides the ``<Instruct>:`` line of the Qwen3-Reranker
    # chat-template prompt (see ``QwenRerankerVLLMSingleton.init``). Only the
    # Qwen3-Reranker family exposes an instruction surface; the Nemotron
    # reranker has no such hook (it uses a fixed ``question:/passage:``
    # template). We pop it here, then forward it only on the Qwen path below
    # to keep strict-validation.
    raw_instruction = cfg.pop("instruction", None)

    # Qwen3 rerankers use vLLM and forward arbitrary vLLM kwargs (tensor_parallel_size,
    # gpu_memory_utilization, enforce_eager, dtype, ...) straight to
    # ``vllm.LLM(...)`` via the singleton's ``**vllm_kwargs``. Stash any
    # leftover keys here only for Qwen; non-Qwen backends remain strict.
    qwen_vllm_kwargs: Dict[str, Any] = {}
    is_qwen = backend in _QWEN3_RERANKER_BACKENDS
    if is_qwen:
        qwen_vllm_kwargs = cfg
        cfg = {}

    if cfg:
        raise ValueError(f"Unknown reranker arg(s) for backend {backend!r}: {', '.join(sorted(cfg))}")

    if is_qwen:
        family = "qwen3"
    elif backend == "llama-nemotron-rerank-1b-v2":
        family = "llama-nemotron-rerank"
    else:  # pragma: no cover -- guarded above by VALID_RERANKERS
        raise ValueError(f"No family mapping for reranker backend {backend!r}.")

    max_length = int(raw_max_length) if raw_max_length is not None else 8192
    batch_size = int(raw_batch_size) if raw_batch_size is not None else 8

    # Only the Qwen3-Reranker family has an ``<Instruct>:`` line in its
    # prompt template, so ``instruction`` is meaningful only there. Reject
    # the override loudly for backends that would silently ignore it --
    # passing it through and dropping it would be misleading in the trace
    # (the ``init_info["instruction"]`` would not match what the model saw).
    instruction: Optional[str] = None
    if raw_instruction is not None:
        if not isinstance(raw_instruction, str) or not raw_instruction.strip():
            raise ValueError(f"Reranker arg 'instruction' for backend {backend!r} must be a non-empty string.")
        if family != "qwen3":
            raise ValueError(
                f"Reranker backend {backend!r} (family={family!r}) has no "
                "Instruct: surface; only the Qwen3-Reranker family supports "
                "an 'instruction' override. Drop 'instruction' from "
                "--reranker-args / --reranker-context-instruction, or switch "
                "to a qwen3-reranker-* backend."
            )
        instruction = str(raw_instruction)

    if not is_qwen and any(
        v is not None for v in (raw_global_query_max_length, raw_sub_query_max_length, raw_reasoning_max_length)
    ):
        raise ValueError(
            f"Reranker backend {backend!r} does not support query-field truncation "
            "(global_query_max_length / sub_query_max_length / reasoning_max_length). "
            "These knobs are only valid for qwen3-reranker-* backends."
        )

    global_query_max_length: Optional[int] = None
    sub_query_max_length: Optional[int] = None
    reasoning_max_length: Optional[int] = None
    if is_qwen:
        global_query_max_length = (
            _parse_positive_int_arg(
                "global_query_max_length",
                raw_global_query_max_length,
                backend=backend,
            )
            if raw_global_query_max_length is not None
            else None
        )
        sub_query_max_length = (
            _parse_positive_int_arg(
                "sub_query_max_length",
                raw_sub_query_max_length,
                backend=backend,
            )
            if raw_sub_query_max_length is not None
            else None
        )
        reasoning_max_length = (
            _parse_positive_int_arg(
                "reasoning_max_length",
                raw_reasoning_max_length,
                backend=backend,
            )
            if raw_reasoning_max_length is not None
            else None
        )

    reranker = _import_reranker(backend)
    qwen_extra_init: Dict[str, Any] = {}
    if instruction is not None:
        qwen_extra_init["instruction"] = instruction
    if is_qwen:
        qwen_extra_init["global_query_max_length"] = global_query_max_length
        qwen_extra_init["sub_query_max_length"] = sub_query_max_length
        qwen_extra_init["reasoning_max_length"] = reasoning_max_length
    reranker.init(
        model_id=model_id,
        max_length=max_length,
        batch_size=batch_size,
        family=family,
        device=device,
        **qwen_extra_init,
        **qwen_vllm_kwargs,
    )

    init_info: Dict[str, Any] = {
        "backend": backend,
        "model_id": model_id,
        "max_length": max_length,
        "batch_size": batch_size,
        "family": family,
        "device": device,
    }
    if instruction is not None:
        init_info["instruction"] = instruction
    if is_qwen:
        init_info["global_query_max_length"] = global_query_max_length
        init_info["sub_query_max_length"] = sub_query_max_length
        init_info["reasoning_max_length"] = reasoning_max_length
    if qwen_vllm_kwargs:
        init_info["vllm_kwargs"] = redact_sensitive_data(dict(qwen_vllm_kwargs))
    return reranker, model_id, init_info


__all__ = [
    "VALID_RERANKERS",
    "get_reranker_defaults",
    "init_reranker",
]
