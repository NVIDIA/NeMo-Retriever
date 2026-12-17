# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""vLLM-backed dense text singleton retriever.

This module intentionally reuses the HF dense retriever's cache, FAISS, scoring,
trace-facing behavior, and public singleton interface. The only swapped piece is
the text embedding engine.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
from typing import Any, Dict, List, Optional, Sequence

from retrieval_bench.singletons._shared import (
    resolve_cuda_visible_devices_for_vllm as _cuda_visible_devices_for_vllm,
)
from retrieval_bench.singletons.hf_dense_retriever import (
    HfDenseSingletonRetriever,
    _apply_tanh_int8_quantization,
    _HfDenseState,
    torch,
)
from retrieval_bench.utils.redaction import SENSITIVE_OUTPUT_KEYS

logger = logging.getLogger(__name__)


def _single_pytorch_device(device: str) -> str:
    """Extract a single valid PyTorch device from a vLLM device spec (e.g. 'cuda:0,1' -> 'cuda:0')."""
    raw = str(device or "cuda").strip()
    if not raw.startswith("cuda:"):
        return raw
    suffix = raw.split(":", 1)[1].strip()
    if not suffix:
        return "cuda"
    for raw_part in suffix.replace("+", ",").split(","):
        part = raw_part.strip()
        if part.startswith("cuda:"):
            part = part.split(":", 1)[1].strip()
        if part:
            return f"cuda:{part}"
    return "cuda"


def _vllm_pooling_type(pooling: str) -> str:
    mode = str(pooling or "last_token").strip().lower()
    if mode in {"mean", "avg", "average"}:
        return "MEAN"
    if mode in {"last", "last_token"}:
        return "LAST"
    if mode == "cls":
        return "CLS"
    raise ValueError(f"Unsupported vLLM dense pooling mode {pooling!r}; expected mean, last_token, or cls.")


def _canonicalize_vllm_kwargs(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        out: Dict[str, Any] = {}
        for key, item in sorted(value.items(), key=lambda kv: str(kv[0])):
            out[str(key)] = _canonicalize_vllm_kwargs(item)
        return out
    if isinstance(value, (list, tuple)):
        return [_canonicalize_vllm_kwargs(item) for item in value]
    if isinstance(value, set):
        return sorted(_canonicalize_vllm_kwargs(item) for item in value)
    return repr(value)


def _vllm_kwargs_fingerprint(vllm_kwargs: Optional[Dict[str, Any]]) -> str:
    if not vllm_kwargs:
        return ""
    sanitized = {k: v for k, v in vllm_kwargs.items() if str(k).lower() not in SENSITIVE_OUTPUT_KEYS}
    if not sanitized:
        return ""
    payload = json.dumps(
        _canonicalize_vllm_kwargs(sanitized),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]


class _VllmDenseState(_HfDenseState):
    def __init__(self, *, vllm_kwargs: Optional[Dict[str, Any]] = None, **kwargs: Any) -> None:
        self.vllm_kwargs = dict(vllm_kwargs or {})
        kwargs["backend_adapter"] = "vllm"
        kwargs["adapter_config_fingerprint"] = _vllm_kwargs_fingerprint(self.vllm_kwargs)
        super().__init__(**kwargs)

    def _scoring_device(self) -> str:
        return _single_pytorch_device(self.device)

    def _load_model_and_tokenizer(self):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available. This vLLM dense retriever requires an NVIDIA GPU.")

        try:
            from vllm import LLM  # type: ignore
            from vllm.config import PoolerConfig  # type: ignore
        except ImportError as e:  # pragma: no cover
            raise ImportError(
                "The vLLM embedding adapter requires the vLLM extra (Linux, Python 3.10+). "
                "Install with `pip install -e '.[vllm]'` from a source checkout."
            ) from e

        llm_kwargs: Dict[str, Any] = {
            "model": str(self.model_id),
            "runner": "pooling",
            "convert": "embed",
            "trust_remote_code": True,
            "max_model_len": int(self.max_length),
            "dtype": "bfloat16",
            "pooler_config": PoolerConfig(
                pooling_type=_vllm_pooling_type(self.pooling),
                use_activation=True,
            ),
        }
        llm_kwargs.setdefault("max_num_seqs", max(1, int(self.corpus_batch_size)))
        llm_kwargs.update(self.vllm_kwargs)

        old_cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
        target_cvd = _cuda_visible_devices_for_vllm(self.device, current_visible_devices=old_cvd)
        tp = int(llm_kwargs.get("tensor_parallel_size", 1))

        if target_cvd:
            target_count = len([part for part in target_cvd.split(",") if part])
            if target_count < tp:
                raise RuntimeError(
                    f"vLLM retriever device={self.device!r} exposes {target_count} CUDA device(s), "
                    f"but tensor_parallel_size={tp} requires at least {tp}."
                )
            os.environ["CUDA_VISIBLE_DEVICES"] = target_cvd
            logger.info(
                "vllm_dense_retriever: using CUDA_VISIBLE_DEVICES=%s for vLLM init from device=%r",
                target_cvd,
                self.device,
            )

        try:
            llm = LLM(**llm_kwargs)
        finally:
            if target_cvd:
                if old_cvd is None:
                    os.environ.pop("CUDA_VISIBLE_DEVICES", None)
                else:
                    os.environ["CUDA_VISIBLE_DEVICES"] = old_cvd

        tokenizer = llm.get_tokenizer()
        self.tokenizer = tokenizer
        return tokenizer, llm

    def _token_ids_for_text(self, text: str) -> List[int]:
        try:
            return list(
                self.tokenizer.encode(
                    str(text),
                    add_special_tokens=True,
                    truncation=True,
                    max_length=int(self.max_length),
                )
            )
        except TypeError:
            ids = list(self.tokenizer.encode(str(text), add_special_tokens=True))
            if len(ids) <= int(self.max_length):
                return ids
            side = str(getattr(self.tokenizer, "truncation_side", "right"))
            return ids[-int(self.max_length) :] if side == "left" else ids[: int(self.max_length)]

    def _postprocess_embeddings(self, embeddings: torch.Tensor) -> torch.Tensor:
        pooled = embeddings.to(torch.float32)
        if self.embedding_dim is not None:
            ed = int(self.embedding_dim)
            if ed > pooled.shape[-1]:
                raise ValueError(
                    f"embedding_dim={ed} exceeds pooled width {pooled.shape[-1]} for model {self.model_id}"
                )
            pooled = pooled[..., :ed]

        if self.quantization == "tanh_int8":
            pooled = _apply_tanh_int8_quantization(pooled)

        pooled = torch.nn.functional.normalize(pooled, p=2, dim=-1)
        return pooled.to(torch.float16)

    def _embed_prompts(self, texts: Sequence[str]) -> torch.Tensor:
        if not texts:
            return torch.empty((0, 0), dtype=torch.float16, device="cpu")

        from vllm import PoolingParams  # type: ignore

        prompts = [{"prompt_token_ids": self._token_ids_for_text(str(text))} for text in texts]
        outputs = self.model.embed(
            prompts,
            use_tqdm=False,
            pooling_params=PoolingParams(use_activation=True),
        )
        rows: List[torch.Tensor] = []
        for out in outputs:
            embedding = getattr(getattr(out, "outputs", None), "embedding", None)
            if embedding is None:
                raise RuntimeError(f"Unexpected vLLM embedding output shape for {self.model_id!r}: {out!r}")
            rows.append(torch.tensor(embedding, dtype=torch.float32))

        return self._postprocess_embeddings(torch.stack(rows, dim=0)).to("cpu")

    def _embed_one_batch(self, chunk: Sequence[str]) -> torch.Tensor:
        return self._embed_prompts(chunk)

    def embed_query(self, query_text: str, *, task_description_override: Optional[str] = None) -> torch.Tensor:
        # None keeps the legacy instruct wrapper; an explicit empty string means raw query.
        if isinstance(self.query_prefix, str):
            formatted_query = str(self.query_prefix) + str(query_text)
        else:
            from retrieval_bench.singletons.hf_dense_retriever import _wrap_instruct

            task_description = (
                self.task_description if task_description_override is None else str(task_description_override)
            )
            formatted_query = _wrap_instruct(task_description, str(query_text))
        embedding = self._embed_prompts([formatted_query])[0]
        if getattr(self, "ann_backend", "none") == "faiss":
            return embedding
        return embedding.to(self._scoring_device())


class VllmDenseSingletonRetriever(HfDenseSingletonRetriever):
    backend_adapter = "vllm"
    _state_cls = _VllmDenseState

    def __init__(self) -> None:
        super().__init__()
        self._vllm_kwargs: Dict[str, Any] = {}

    def init(self, *, vllm_kwargs: Optional[Dict[str, Any]] = None, **kwargs: Any) -> None:
        self._vllm_kwargs = dict(vllm_kwargs or {})
        super().init(**kwargs)

    def _state_extra_kwargs(self) -> Dict[str, Any]:
        return {"vllm_kwargs": dict(self._vllm_kwargs)}

    def _state_requires_reload(self, state: _HfDenseState) -> bool:
        return dict(getattr(state, "vllm_kwargs", {})) != dict(self._vllm_kwargs)


retriever = VllmDenseSingletonRetriever()
