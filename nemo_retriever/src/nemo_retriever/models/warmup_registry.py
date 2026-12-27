# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Process-local registry for Hugging Face models warmed at worker startup.

Each :class:`~concurrent.futures.ProcessPoolExecutor` child process owns its
own copy of the registry.  The service layer populates it via
:func:`warm_local_models` from a pool worker initializer before ingest jobs
run, so ``nvidia-smi`` shows VRAM allocation at startup rather than on the
first upload.
"""

from __future__ import annotations

import contextlib
import logging
from collections.abc import Iterator
from typing import Any

from nemo_retriever.models.local_embedder_spec import LocalEmbedderSpec

logger = logging.getLogger(__name__)

_REGISTRY: dict[str, Any] = {}
_IDENTITIES: dict[str, LocalEmbedderSpec] = {}
_WARMED = False


def is_warmup_active() -> bool:
    """Return True after :func:`warm_local_models` has run in this process."""
    return _WARMED


def get_warmed_model(key: str, *, expected_identity: Any | None = None) -> Any | None:
    """Return a pre-loaded model when its identity matches the request."""
    model = _REGISTRY.get(key)
    if model is not None and expected_identity is not None and _IDENTITIES.get(key) != expected_identity:
        return None
    return model


def clear_warmed_models() -> None:
    """Reset registry state (for tests)."""
    global _WARMED
    _REGISTRY.clear()
    _IDENTITIES.clear()
    _WARMED = False


@contextlib.contextmanager
def lend_warmed_model(key: str, model: Any, identity: LocalEmbedderSpec) -> Iterator[None]:
    """Register ``model`` under ``key`` only inside the block, then restore the previous entry."""
    previous = _REGISTRY.get(key), _IDENTITIES.get(key)
    _REGISTRY[key], _IDENTITIES[key] = model, identity
    try:
        yield
    finally:
        if previous[0] is None:
            _REGISTRY.pop(key, None)
            _IDENTITIES.pop(key, None)
        else:
            _REGISTRY[key], _IDENTITIES[key] = previous


def build_warmup_spec(
    extract_params_dict: dict[str, Any] | None,
    embed_params_dict: dict[str, Any] | None,
    asr_params_dict: dict[str, Any] | None,
) -> dict[str, Any] | None:
    """Derive which local models a worker should load from pipeline params."""
    extract = extract_params_dict or {}
    stages: list[str] = []

    if not str(extract.get("page_elements_invoke_url") or "").strip():
        stages.append("page_elements")
    if not str(extract.get("ocr_invoke_url") or "").strip():
        stages.append("ocr")
    if extract.get("use_table_structure") and not str(extract.get("table_structure_invoke_url") or "").strip():
        stages.append("table_structure")

    embed_spec: dict[str, Any] | None = None
    if embed_params_dict:
        from nemo_retriever.common.params import EmbedParams
        from nemo_retriever.models.inference.shared import build_embed_kwargs

        kwargs = build_embed_kwargs(EmbedParams(**embed_params_dict))
        endpoint = str(kwargs.get("embedding_endpoint") or kwargs.get("embed_invoke_url") or "").strip()
        if not endpoint and (kwargs.get("model_name") or kwargs.get("embed_model_name")):
            embed_spec = kwargs

    asr_local = False
    if asr_params_dict is not None:
        endpoints = asr_params_dict.get("audio_endpoints")
        if isinstance(endpoints, (list, tuple)):
            asr_local = not any(str(e or "").strip() for e in endpoints)
        else:
            asr_local = True

    if not stages and embed_spec is None and not asr_local:
        return None

    spec: dict[str, Any] = {
        "stages": stages,
        "ocr_version": extract.get("ocr_version", "v2"),
        "ocr_lang": extract.get("ocr_lang"),
    }
    if embed_spec is not None:
        spec["embed"] = embed_spec
    if asr_local:
        spec["asr"] = True
    return spec


def _preload_local_embedder(model: Any, backend: str) -> None:
    backend = (backend or "hf").strip().lower()
    if backend == "hf" and hasattr(model, "_ensure_loaded"):
        model._ensure_loaded()


def warm_local_models(spec: dict[str, Any]) -> None:
    """Load all models described by *spec* into this process's registry."""
    global _WARMED

    clear_warmed_models()
    stages = set(spec.get("stages") or [])

    if "page_elements" in stages:
        from nemo_retriever.models.local import NemotronPageElementsV3

        logger.info("Warming local model: page_elements")
        _REGISTRY["page_elements"] = NemotronPageElementsV3()

    ocr_needed = "ocr" in stages or "table_structure" in stages
    if ocr_needed and "ocr" not in _REGISTRY:
        from nemo_retriever.common.modality.ocr.config import resolve_ocr_v2_lang
        from nemo_retriever.models.local import NemotronOCRV2

        lang = resolve_ocr_v2_lang(
            str(spec.get("ocr_version", "v2")),
            spec.get("ocr_lang"),
        )
        logger.info("Warming local model: ocr (lang=%s)", lang)
        _REGISTRY["ocr"] = NemotronOCRV2(lang=lang)

    if "table_structure" in stages:
        from nemo_retriever.models.local import NemotronTableStructureV1

        logger.info("Warming local model: table_structure")
        _REGISTRY["table_structure"] = NemotronTableStructureV1()

    embed_spec = spec.get("embed")
    if embed_spec:
        resolved_embed_spec = LocalEmbedderSpec.from_config(embed_spec)
        logger.info("Warming local model: embed (backend=%s)", resolved_embed_spec.backend)
        embedder = resolved_embed_spec.create()
        _preload_local_embedder(embedder, resolved_embed_spec.backend)
        _REGISTRY["embed"] = embedder
        _IDENTITIES["embed"] = resolved_embed_spec

    if spec.get("asr"):
        from nemo_retriever.models.local import ParakeetCTC1B1ASR

        logger.info("Warming local model: asr")
        _REGISTRY["asr"] = ParakeetCTC1B1ASR()

    _WARMED = True
    logger.info(
        "Local model warmup complete in pid=%s — keys=%s",
        __import__("os").getpid(),
        sorted(_REGISTRY.keys()),
    )
