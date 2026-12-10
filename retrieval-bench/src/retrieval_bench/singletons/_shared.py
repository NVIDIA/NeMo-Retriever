# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared utilities used across singleton retrievers."""

from __future__ import annotations

import hashlib
import logging
from typing import Iterable, List, Optional, Sequence, TypeVar

logger = logging.getLogger(__name__)
T = TypeVar("T")

try:
    import torch
except ImportError:
    torch = None  # type: ignore[assignment]


def hash_corpus_ids10(corpus_ids: Sequence[str]) -> str:
    """Return a 10-char hex hash of corpus IDs for cache keying."""
    h = hashlib.sha256()
    for cid in corpus_ids:
        h.update(str(cid).encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()[:10]


def slugify(value: str) -> str:
    """Make a filesystem-friendly string from a model/dataset name."""
    v = (value or "").strip().replace("/", "__")
    return v or "unnamed"


def normalize_cuda_device(device: object, *, retriever_name: str) -> str:
    """Normalize a user-provided device for GPU-only retrievers."""
    device_eff = str(device or "cuda").strip().lower()
    if device_eff == "auto":
        device_eff = "cuda"
    if not device_eff.startswith("cuda"):
        raise RuntimeError(f"Invalid device '{device}'. {retriever_name} is GPU-only; use 'cuda'/'cuda:0'.")
    return device_eff


def resolve_cuda_visible_devices_for_vllm(
    device: str,
    *,
    current_visible_devices: Optional[str] = None,
) -> Optional[str]:
    """Map a PyTorch-style ``cuda:N`` / ``cuda:N,M`` spec to a ``CUDA_VISIBLE_DEVICES`` value.

    When ``current_visible_devices`` is already set (e.g. by a scheduler such as
    ``CUDA_VISIBLE_DEVICES=2,3``), numeric logical indices in ``device`` are
    resolved through that existing mapping rather than overwriting it with raw
    physical device numbers.
    """
    if not isinstance(device, str) or not device.startswith("cuda:"):
        return None
    suffix = device.split(":", 1)[1].strip()
    if not suffix:
        return None
    requested: List[str] = []
    for raw_part in suffix.replace("+", ",").split(","):
        part = raw_part.strip()
        if part.startswith("cuda:"):
            part = part.split(":", 1)[1].strip()
        if part:
            requested.append(part)
    if not requested:
        return None

    if current_visible_devices is None:
        return ",".join(requested)

    visible = [entry.strip() for entry in current_visible_devices.split(",") if entry.strip()]
    resolved: List[str] = []
    for part in requested:
        if part.isdigit():
            idx = int(part)
            if idx < 0 or idx >= len(visible):
                raise RuntimeError(
                    f"Requested CUDA device index {idx} from device={device!r} is out of range for "
                    f"CUDA_VISIBLE_DEVICES={current_visible_devices!r} ({len(visible)} visible device(s))."
                )
            resolved.append(visible[idx])
        else:
            resolved.append(part)
    return ",".join(resolved)


def iter_with_progress(
    iterable: Iterable[T],
    *,
    total: Optional[int] = None,
    desc: Optional[str] = None,
    unit: str = "batch",
) -> Iterable[T]:
    """
    Return a tqdm-wrapped iterable when tqdm is available.

    Falls back to the original iterable if tqdm is unavailable.
    """
    try:
        from tqdm.auto import tqdm
    except ImportError:
        return iterable

    return tqdm(
        iterable,
        total=total,
        desc=desc,
        unit=unit,
        dynamic_ncols=True,
        leave=False,
    )


def try_preload_corpus_to_gpu(corpus_embeddings_cpu: "torch.Tensor", device: str) -> "Optional[torch.Tensor]":
    """
    Attempt to move corpus embeddings to GPU; return None on OOM.

    Handles different OOM exception types across PyTorch versions.
    """
    try:
        return corpus_embeddings_cpu.to(device, non_blocking=True)
    except Exception as e:
        oom_types = tuple(
            t
            for t in (
                getattr(torch, "OutOfMemoryError", None),
                getattr(getattr(torch, "cuda", None), "OutOfMemoryError", None),
            )
            if isinstance(t, type)
        )

        is_oom = False
        if oom_types and isinstance(e, oom_types):
            is_oom = True
        elif isinstance(e, RuntimeError) and "out of memory" in str(e).lower():
            is_oom = True

        if not is_oom:
            raise

        logger.debug("OOM preloading corpus to GPU; falling back to CPU scoring: %s", e)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return None
