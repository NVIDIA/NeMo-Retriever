# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Llama Nemotron reranker singleton (``nvidia/llama-nemotron-rerank-1b-v2``).

Implementation follows the model card exactly
(https://huggingface.co/nvidia/llama-nemotron-rerank-1b-v2):

- Model: ``AutoModelForSequenceClassification.from_pretrained(model_id,
  trust_remote_code=True, torch_dtype=bfloat16)`` (bf16-capable CUDA only;
  fp16 fallback otherwise).
- Tokenizer: ``AutoTokenizer.from_pretrained(model_id,
  trust_remote_code=True, padding_side="left")``; if ``pad_token is None``
  it is set to ``eos_token`` and ``model.config.pad_token_id`` is set to
  ``tokenizer.eos_token_id``.
- Prompt template (verbatim): ``f"question:{q} \\n \\n passage:{p}"``.
- Scoring: ``scores = model(**batch).logits.view(-1).cpu().tolist()`` -- the
  raw logit. The model card notes users *may* apply a Sigmoid for a
  probability interpretation; we keep raw logits because they are monotonic
  in the same order as the post-sigmoid probabilities and so produce
  identical rankings.

The singleton exposes the project-standard lifecycle: ``init`` (lazy load),
``rerank`` (sync), ``arerank`` (async wrapper), ``unload``.
"""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

try:
    import torch
except ImportError as e:  # pragma: no cover
    raise ImportError("Required dependencies not installed for Nemotron reranker. Install: torch") from e


def _format_pair(query: str, passage: str) -> str:
    """Prompt template from the model card (verbatim)."""
    return f"question:{query} \n \n passage:{passage}"


@dataclass
class _State:
    model_id: str
    max_length: int
    batch_size: int
    family: str
    device: str
    dtype: "torch.dtype"
    tokenizer: Any
    model: Any


def _pick_dtype() -> "torch.dtype":
    if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


class NemotronRerankerSingleton:
    """Thread-safe lazy-loaded ``llama-nemotron-rerank-1b-v2`` reranker."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._state: Optional[_State] = None

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------
    def init(
        self,
        *,
        model_id: str,
        max_length: int = 8192,
        batch_size: int = 4,
        family: str = "llama-nemotron-rerank",
        device: str = "cuda",
    ) -> None:
        with self._lock:
            if (
                self._state is not None
                and self._state.model_id == str(model_id)
                and self._state.max_length == int(max_length)
                and self._state.family == str(family)
                and self._state.device == str(device)
            ):
                self._state.batch_size = int(batch_size)
                return

            if self._state is not None:
                self._free_state()

            if not torch.cuda.is_available():
                raise RuntimeError("Nemotron reranker requires a CUDA device; none was detected.")

            device = str(device)
            dtype = _pick_dtype()

            try:
                from transformers import (  # type: ignore
                    AutoModelForSequenceClassification,
                    AutoTokenizer,
                )
            except ImportError as e:  # pragma: no cover
                raise ImportError(
                    "transformers is required for the Nemotron reranker. Install: pip install 'transformers>=4.44'"
                ) from e

            t0 = time.perf_counter()
            tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True, padding_side="left")
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token

            model = AutoModelForSequenceClassification.from_pretrained(
                model_id, trust_remote_code=True, torch_dtype=dtype
            ).eval()

            if model.config.pad_token_id is None:
                model.config.pad_token_id = tokenizer.eos_token_id

            model = model.to(device)

            self._state = _State(
                model_id=str(model_id),
                max_length=int(max_length),
                batch_size=int(batch_size),
                family=str(family),
                device=device,
                dtype=dtype,
                tokenizer=tokenizer,
                model=model,
            )
            logger.info(
                "Loaded Nemotron reranker %s on %s (dtype=%s) in %.2fs",
                model_id,
                device,
                str(dtype).rsplit(".", 1)[-1],
                time.perf_counter() - t0,
            )

    def unload(self) -> None:
        with self._lock:
            if self._state is None:
                return
            self._free_state()

    def _free_state(self) -> None:
        if self._state is None:
            return
        try:
            if getattr(self._state, "model", None) is not None:
                del self._state.model
            if getattr(self._state, "tokenizer", None) is not None:
                del self._state.tokenizer
        finally:
            self._state = None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # Scoring
    # ------------------------------------------------------------------
    def _score_pairs(self, state: _State, query: str, docs: Sequence[str]) -> Tuple[List[float], Dict[str, int]]:
        """Score (query, doc) pairs and return (scores, token_usage).

        ``token_usage`` is the flat reranker-usage dict described in
        :mod:`retrieval_bench.usage_utils`. For this
        sequence-classifier reranker:

        - ``prompt_tokens`` is the sum of the *unpadded* per-pair token
          counts, computed via ``attention_mask.sum(dim=1)`` so padding
          isn't double-billed across batches.
        - ``completion_tokens`` = 0 (classifier head; no generation).
        - ``truncated_pairs`` counts pairs whose unpadded length hits
          ``state.max_length`` (the HF tokenizer's ``truncation=True``
          ceiling).
        """
        if not docs:
            return [], {
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
                "pairs_scored": 0,
                "truncated_pairs": 0,
            }

        texts = [_format_pair(query, d) for d in docs]
        tokenizer = state.tokenizer

        scores: List[float] = []
        prompt_tokens_total = 0
        truncated_pairs = 0
        bs = max(1, int(state.batch_size))
        for start in range(0, len(texts), bs):
            chunk = texts[start : start + bs]
            batch_dict = tokenizer(
                chunk,
                padding=True,
                truncation=True,
                return_tensors="pt",
                max_length=int(state.max_length),
            )
            # Token accounting BEFORE moving to device: ``attention_mask``
            # is cheap on CPU and unaffected by the bf16/fp16 dtype switch
            # below. Each row's ``sum`` is its unpadded length, which is
            # what we want to bill (not the padded shape).
            attn_mask = batch_dict.get("attention_mask", None)
            if attn_mask is not None:
                per_pair_lens = [int(x) for x in attn_mask.sum(dim=1).tolist()]
            else:
                # ``padding=True`` always returns an attention_mask for HF
                # tokenizers, so we shouldn't hit this branch; if a custom
                # tokenizer ever omits it, fall back to the full padded
                # shape (small over-estimate) rather than crash.
                per_pair_lens = [int(batch_dict["input_ids"].shape[1])] * len(chunk)
            prompt_tokens_total += sum(per_pair_lens)
            truncated_pairs += sum(1 for n in per_pair_lens if n >= int(state.max_length))

            batch_dict = {k: v.to(state.device) for k, v in batch_dict.items()}

            with torch.inference_mode():
                logits = state.model(**batch_dict).logits
                chunk_scores = logits.view(-1).float().detach().cpu().tolist()
            scores.extend(float(s) for s in chunk_scores)

        token_usage: Dict[str, int] = {
            "prompt_tokens": int(prompt_tokens_total),
            "completion_tokens": 0,
            "total_tokens": int(prompt_tokens_total),
            "pairs_scored": int(len(texts)),
            "truncated_pairs": int(truncated_pairs),
        }
        return scores, token_usage

    def rerank(
        self,
        query: str,
        candidates: Sequence[Dict[str, Any]],
        *,
        depth: int,
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        """Re-score the top ``depth`` candidates and return them sorted desc.

        ``candidates`` must each have ``id``, ``score``, ``text``. Items beyond
        ``depth`` are passed through unchanged at the tail (after the reranked
        head), preserving the underlying retriever's order for the long tail.
        """
        with self._lock:
            if self._state is None:
                raise RuntimeError("Reranker not initialized. Call reranker.init(...) first.")
            state = self._state

            cand_list = list(candidates)
            if not cand_list:
                stats = {
                    "pairs_scored": 0,
                    "elapsed_ms": 0.0,
                    "token_usage": {
                        "prompt_tokens": 0,
                        "completion_tokens": 0,
                        "total_tokens": 0,
                        "pairs_scored": 0,
                        "truncated_pairs": 0,
                    },
                }
                return [], stats

            depth_eff = max(0, int(depth))
            head = cand_list[:depth_eff] if depth_eff > 0 else []
            tail = cand_list[depth_eff:] if depth_eff > 0 else list(cand_list)

            t0 = time.perf_counter()
            token_usage: Dict[str, int] = {
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
                "pairs_scored": 0,
                "truncated_pairs": 0,
            }
            if head:
                texts = [str(c.get("text", "")) for c in head]
                new_scores, token_usage = self._score_pairs(state, str(query), texts)
                for c, s in zip(head, new_scores):
                    c["score"] = float(s)
                head.sort(key=lambda x: x["score"], reverse=True)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            stats = {
                "pairs_scored": int(len(head)),
                "elapsed_ms": float(elapsed_ms),
                "token_usage": dict(token_usage),
            }

            return head + tail, stats

    async def arerank(
        self,
        query: str,
        candidates: Sequence[Dict[str, Any]],
        *,
        depth: int,
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        """Async wrapper around :meth:`rerank` using ``asyncio.to_thread``."""
        return await asyncio.to_thread(self.rerank, query, list(candidates), depth=depth)


# ---------------------------------------------------------------------------
# Module-level singleton instance
# ---------------------------------------------------------------------------
reranker = NemotronRerankerSingleton()
