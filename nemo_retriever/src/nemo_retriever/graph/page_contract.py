# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Declared Arrow types for the nested page-row columns NRL stages exchange.

Ray infers each block's schema from its Python values. Optional keys and
mixed NumPy/list cells then produce per-block schemas Ray cannot merge, such as
``int64`` in one block and ``null`` in another. Stages that opt in have their
output cast to these types at the executor boundary, so every block of a
declared column has the same type regardless of page content or model.

The contract is model-neutral: it names what downstream stages read, not what
a particular detector or OCR model emits. Label vocabularies are data
(``map<string, int64>``), so a new model can report any labels.
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np
import pandas as pd
import pyarrow as pa

BBOX = pa.list_(pa.float64())
LABEL_COUNTS = pa.map_(pa.string(), pa.int64())

REGION = pa.struct(
    [
        pa.field("bbox_xyxy_norm", BBOX),
        pa.field("text", pa.string()),
        pa.field("image_b64", pa.string()),
        pa.field("stored_image_uri", pa.string()),
        pa.field("caption", pa.string()),
        pa.field("absorbed_images", pa.int64()),
    ]
)

STAGE_ERROR = pa.struct(
    [
        pa.field("stage", pa.string()),
        pa.field("type", pa.string()),
        pa.field("message", pa.string()),
        pa.field("traceback", pa.string()),
    ]
)

DETECTION_SUMMARY = pa.struct(
    [
        pa.field("timing", pa.struct([pa.field("seconds", pa.float64())])),
        pa.field("error", STAGE_ERROR),
        pa.field("num_detections", pa.int64()),
        pa.field("counts_by_label", LABEL_COUNTS),
    ]
)

PAGE_CONTRACT: Mapping[str, pa.DataType] = {
    "images": pa.list_(REGION),
    "table": pa.list_(REGION),
    "chart": pa.list_(REGION),
    "infographic": pa.list_(REGION),
    "ocr": DETECTION_SUMMARY,
    "ocr_v1_counts_by_label": LABEL_COUNTS,
}


class PageContractError(ValueError):
    """Raised when a stage writes a value its declared column type would drop."""


def _plain(value: Any, data_type: pa.DataType, path: str) -> Any:
    """Return ``value`` as plain Python data and reject keys ``data_type`` lacks."""
    if value is None:
        return None
    if isinstance(value, float) and np.isnan(value) and not pa.types.is_floating(data_type):
        return None
    if pa.types.is_list(data_type):
        if isinstance(value, np.ndarray):
            value = value.tolist()
        if not isinstance(value, (list, tuple)):
            raise PageContractError(f"{path}: expected a list, got {type(value).__name__}")
        return [_plain(item, data_type.value_type, f"{path}[]") for item in value]
    if pa.types.is_map(data_type):
        items = value.items() if isinstance(value, Mapping) else value
        return [(key, _plain(item, data_type.item_type, f"{path}.{key}")) for key, item in items if item is not None]
    if pa.types.is_struct(data_type):
        if not isinstance(value, Mapping):
            raise PageContractError(f"{path}: expected a mapping, got {type(value).__name__}")
        declared = {data_type.field(i).name: data_type.field(i).type for i in range(data_type.num_fields)}
        undeclared = sorted(str(key) for key in value if key not in declared)
        if undeclared:
            raise PageContractError(f"{path}: undeclared keys {undeclared}; add them to the page contract")
        return {key: _plain(value.get(key), field_type, f"{path}.{key}") for key, field_type in declared.items()}
    if isinstance(value, np.generic):
        return value.item()
    return value


def conform_to_page_contract(frame: pd.DataFrame) -> pd.DataFrame:
    """Return ``frame`` with each declared column backed by its contract Arrow type.

    Undeclared columns are left unchanged. Raises :class:`PageContractError`
    when a declared column holds a key or shape its type cannot represent.
    """
    if not isinstance(frame, pd.DataFrame):
        return frame
    declared = [column for column in frame.columns if column in PAGE_CONTRACT]
    if not declared:
        return frame
    out = frame.copy(deep=False)
    for column in declared:
        data_type = PAGE_CONTRACT[column]
        values = [_plain(value, data_type, column) for value in frame[column].tolist()]
        out[column] = pd.Series(
            pd.arrays.ArrowExtensionArray(pa.array(values, type=data_type)),
            index=frame.index,
        )
    return out
