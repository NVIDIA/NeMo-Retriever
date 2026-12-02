# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the declared page contract at the Ray operator boundary."""

from functools import partial

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest
import ray

from nemo_retriever.graph.executor import _ArrowPandasOperatorAdapter, arrow_table_to_pandas, ray_dataset_to_pandas
from nemo_retriever.graph.page_contract import PAGE_CONTRACT, PageContractError, conform_to_page_contract
from nemo_retriever.operators.dedup import dedup_images
from nemo_retriever.operators.graph_ops.custom_operator import UDFOperator


def _page(index: int) -> dict:
    labels = [{"chart": 1}, {"text": 2}, {}][index % 3]
    return {
        "page_number": index,
        "images": (
            [{"bbox_xyxy_norm": [0.1, 0.1, 0.5, 0.5], "text": "", "image_b64": f"img{index}"}] if index % 2 == 0 else []
        ),
        "table": [],
        "chart": [{"bbox_xyxy_norm": [0.6, 0.6, 0.9, 0.9], "text": "c"}] if "chart" in labels else [],
        "infographic": [{"bbox_xyxy_norm": [0.1, 0.1, 0.5, 0.5], "text": "i"}] if index % 4 == 0 else [],
        "ocr": {
            "timing": {"seconds": 0.1},
            "error": None,
            "num_detections": sum(labels.values()),
            "counts_by_label": labels,
        },
    }


def test_conform_types_numpy_and_list_cells_identically() -> None:
    numpy_cell = np.empty(1, dtype=object)
    numpy_cell[0] = {"bbox_xyxy_norm": np.array([0.0, 0.0, 1.0, 1.0]), "text": "a"}
    frame = pd.DataFrame({"images": [numpy_cell, [{"bbox_xyxy_norm": [0, 0, 1, 1], "text": "b"}]]})

    out = conform_to_page_contract(frame)

    assert out["images"].dtype.pyarrow_dtype == PAGE_CONTRACT["images"]
    assert out["images"].iloc[0][0]["bbox_xyxy_norm"] == [0.0, 0.0, 1.0, 1.0]
    assert out["images"].iloc[1][0]["text"] == "b"


def test_conform_rejects_undeclared_keys() -> None:
    frame = pd.DataFrame({"infographic": [[{"bbox_xyxy_norm": [0, 0, 1, 1], "text": "", "unexpected": 1}]]})

    with pytest.raises(PageContractError, match=r"infographic\[\]: undeclared keys \['unexpected'\]"):
        conform_to_page_contract(frame)


def test_conform_keeps_any_label_vocabulary() -> None:
    frame = pd.DataFrame({"ocr_v1_counts_by_label": [{"chart": 1, "text": None}, {}, {"new_model_label": 3}]})

    table = pa.Table.from_pandas(conform_to_page_contract(frame), preserve_index=False)

    assert table.schema.field("ocr_v1_counts_by_label").type == PAGE_CONTRACT["ocr_v1_counts_by_label"]
    assert arrow_table_to_pandas(table)["ocr_v1_counts_by_label"].tolist() == [
        {"chart": 1},
        {},
        {"new_model_label": 3},
    ]


def test_conform_leaves_undeclared_columns_alone() -> None:
    frame = pd.DataFrame({"text": ["a"], "custom": [{"any": "shape"}]})

    out = conform_to_page_contract(frame)

    assert out["custom"].iloc[0] == {"any": "shape"}
    assert out["text"].dtype == frame["text"].dtype


@pytest.fixture(scope="module")
def local_ray():
    if ray.is_initialized():
        yield
        return
    ray.init(address="local", num_cpus=2, num_gpus=0, include_dashboard=False, log_to_driver=False)
    yield
    ray.shutdown()


def _contract_stage(dataset, fn, name: str):
    return dataset.map_batches(
        _ArrowPandasOperatorAdapter,
        fn_constructor_kwargs={
            "operator_class": UDFOperator,
            "operator_kwargs": {"fn": fn, "name": name, "page_contract_output": True},
        },
        batch_format="pyarrow",
        batch_size=1,
        concurrency=1,
    )


def _identity(frame: pd.DataFrame) -> pd.DataFrame:
    return frame


def test_dedup_one_row_blocks_merge_under_contract(local_ray) -> None:
    """Mixed pages in one-row blocks: some rewritten, some skipped, with differing OCR labels."""
    dataset = ray.data.from_items([_page(i) for i in range(24)], override_num_blocks=4)
    dataset = _contract_stage(dataset, _identity, "OCR")
    dataset = _contract_stage(dataset, partial(dedup_images), "DedupImages")
    dataset = dataset.map_batches(lambda frame: frame, batch_format="pandas", batch_size=8)

    result = ray_dataset_to_pandas(dataset).sort_values("page_number").reset_index(drop=True)

    assert len(result) == 24
    assert result.loc[0, "images"] == []
    assert result.loc[0, "infographic"][0]["absorbed_images"] == 1
    assert result.loc[0, "ocr"]["counts_by_label"] == {"chart": 1}
    assert result.loc[2, "ocr"]["counts_by_label"] == {}
