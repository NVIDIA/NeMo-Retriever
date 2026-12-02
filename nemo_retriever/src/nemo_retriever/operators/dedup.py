# SPDX-FileCopyrightText: Copyright (c) 2024-25, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import hashlib
from typing import Any, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from nemo_retriever.common.api.internal.mutate.deduplicate import calculate_iou
from nemo_retriever.common.params import DedupParams

_STRUCTURED_COLUMNS = ("table", "chart", "infographic")

BBox = Tuple[float, float, float, float]


def _as_list(value: Any) -> List[Any]:
    """Return an extracted-element cell as a plain list (empty when missing)."""
    if isinstance(value, (list, tuple)):
        return list(value)
    if isinstance(value, np.ndarray) and value.ndim == 1:
        return value.tolist()
    return []


def _bbox(item: Any) -> Optional[BBox]:
    value = item.get("bbox_xyxy_norm") if isinstance(item, dict) else None
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if not isinstance(value, (list, tuple)) or len(value) < 4:
        return None
    return tuple(float(v) for v in value[:4])  # type: ignore[return-value]


def dedup_page_images(
    images: Sequence[Any],
    structured_bboxes: Sequence[BBox],
    infographic_bboxes: Sequence[Optional[BBox]],
    *,
    content_hash: bool = True,
    bbox_iou: bool = True,
    iou_threshold: float = 0.45,
) -> Tuple[List[Any], List[int]]:
    """Decide which of one page's images to keep.

    Returns the kept images in their original order, and for each infographic
    the number of dropped images it overlaps (so captioning can describe it in
    their place). Inputs are not mutated.
    """
    kept: List[Any] = []
    absorbed = [0] * len(infographic_bboxes)
    seen_hashes: set[str] = set()
    for item in images:
        b64 = item.get("image_b64") if isinstance(item, dict) else None
        if content_hash and b64:
            digest = hashlib.md5(b64.encode("utf-8")).hexdigest()
            if digest in seen_hashes:
                continue
            seen_hashes.add(digest)
        image_bbox = _bbox(item) if bbox_iou else None
        if image_bbox is not None and any(calculate_iou(image_bbox, sb) >= iou_threshold for sb in structured_bboxes):
            for index, info_bbox in enumerate(infographic_bboxes):
                if info_bbox is not None and calculate_iou(image_bbox, info_bbox) >= iou_threshold:
                    absorbed[index] += 1
            continue
        kept.append(item)
    return kept, absorbed


def dedup_images(
    batch_df: pd.DataFrame,
    *,
    content_hash: bool = True,
    bbox_iou: bool = True,
    iou_threshold: float = 0.45,
) -> pd.DataFrame:
    """Remove duplicate and overlapping images from the ``images`` column.

    1. **Content-hash dedup** (``content_hash=True``): drop images whose
       ``image_b64`` repeats an earlier image on the same page.
    2. **Bbox IoU dedup** (``bbox_iou=True``): drop images whose
       ``bbox_xyxy_norm`` overlaps a ``table``, ``chart`` or ``infographic``
       entry with IoU >= ``iou_threshold`` (prefer structured content).
       Every infographic records in ``absorbed_images`` how many dropped
       images it overlaps (0 when none), so captioning still describes it.

    Returns a new DataFrame; ``batch_df`` is not modified. Every ``images`` and
    ``infographic`` cell in the result is a plain list.
    """
    if not isinstance(batch_df, pd.DataFrame) or batch_df.empty or "images" not in batch_df.columns:
        return batch_df

    has_infographic = "infographic" in batch_df.columns
    out_images: List[List[Any]] = []
    out_infographics: List[List[Any]] = []
    for _, row in batch_df.iterrows():
        images = _as_list(row.get("images"))
        infographics = _as_list(row.get("infographic")) if has_infographic else []
        structured = [
            bbox
            for column in _STRUCTURED_COLUMNS
            for item in _as_list(row.get(column))
            if (bbox := _bbox(item)) is not None
        ]
        kept, absorbed = dedup_page_images(
            images,
            structured,
            [_bbox(item) for item in infographics],
            content_hash=content_hash,
            bbox_iou=bbox_iou,
            iou_threshold=iou_threshold,
        )
        out_images.append(kept)
        out_infographics.append(
            [
                (
                    {**item, "absorbed_images": int(item.get("absorbed_images") or 0) + count}
                    if isinstance(item, dict)
                    else item
                )
                for item, count in zip(infographics, absorbed)
            ]
        )

    out = batch_df.copy(deep=False)
    out["images"] = pd.Series(out_images, index=batch_df.index, dtype=object)
    if has_infographic:
        out["infographic"] = pd.Series(out_infographics, index=batch_df.index, dtype=object)
    return out


class DedupActor:
    """Ray Data actor for batch-mode image deduplication (CPU-only)."""

    def __init__(self, params: DedupParams) -> None:
        self._kwargs = params.model_dump(mode="python")

    def __call__(self, batch_df: Any) -> Any:
        return dedup_images(batch_df, **self._kwargs)
