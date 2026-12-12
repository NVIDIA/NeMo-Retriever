# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from unittest.mock import Mock, call

import pandas as pd
import pytest

from nemo_retriever.common.params import ExtractParams, ParseParams
from nemo_retriever.graph.graph_pipeline_registry import find_node, get_node_kwargs
from nemo_retriever.graph.ingestor_runtime import build_graph
from nemo_retriever.operators.extract.parse.nemotron_parse import NemotronParseGPUActor
from nemo_retriever.operators.graph_ops import multi_type_extract_operator as multi_type


def _page(index, text):
    return {
        "page_index": index,
        "raster_backend": "cuda",
        "raw_out": "tagged output",
        "stages": {"fullpage": {"finish_reason": "stop", "usage": {"completion_tokens": 12}}},
        "blocks": [
            {"class": "Text", "bbox": [0, 0, 1, 1], "content": text},
            {"class": "Table", "bbox": [0, 0, 1, 1], "text": "raw cells", "content": "<table></table>"},
        ],
    }


def test_pdf_native_pipeline_passes_whole_documents_and_preserves_page_order(monkeypatch):
    params = ExtractParams(
        method="nemotron_parse",
        extract_text=True,
        extract_tables=True,
        dpi=150,
        parse=ParseParams(pdf_model_path="/models/parse35", mode="double", table_format="markdown"),
    )
    graph = build_graph(extraction_mode="pdf", extract_params=params)
    assert find_node(graph, "PDFSplitActor") is None
    assert find_node(graph, "PDFExtractionActor") is None
    graph_kwargs = get_node_kwargs(graph, "NemotronParseActor")
    assert graph_kwargs["pdf_model_path"] == "/models/parse35"
    assert graph_kwargs["pdf_dpi"] == 150

    def unexpected_rasterization(*args, **kwargs):
        pytest.fail("The native PDF path entered NRL's PDFium stages")

    monkeypatch.setattr(multi_type.PDFSplitActor, "run", unexpected_rasterization)
    monkeypatch.setattr(multi_type.PDFExtractionActor, "run", unexpected_rasterization)
    monkeypatch.setattr(
        "nemo_retriever.common.modality.parse.nemotron_parse35_postprocessing._load_parse35_helpers",
        unexpected_rasterization,
    )
    parser = Mock()
    parser.parse_pdf.side_effect = [
        ValueError("corrupt PDF"),
        [_page(0, "first page"), _page(1, "second page")],
    ]
    formatter = Mock(return_value="formatted table")
    create_model = Mock()
    create_model.return_value.create_pdf_parser.return_value = (parser, formatter)
    monkeypatch.setattr("nemo_retriever.models.local.NemotronParse35", create_model)

    actor = multi_type.MultiTypeExtractGPUActor(extraction_mode="auto", extract_params=params)
    monkeypatch.setattr(actor, "_instantiate_resolved", lambda operator, **kwargs: NemotronParseGPUActor(**kwargs))
    batch = pd.DataFrame(
        {"bytes": [b"invalid content", b"%PDF-1.7 example"], "path": ["bad.pdf", "report.pdf"], "row_id": [1, 2]}
    )
    result = actor.run(batch)

    create_model.assert_called_once_with(device="cuda:0", backend="transformers", model_path="/models/parse35")
    assert parser.parse_pdf.call_args_list == [
        call(b"invalid content", mode="double", dpi=150, raster_backend="cuda"),
        call(b"%PDF-1.7 example", mode="double", dpi=150, raster_backend="cuda"),
    ]
    assert result["page_number"].tolist() == [0, 1, 2]
    assert result["source_id"].tolist() == ["bad.pdf_0", "report.pdf_1", "report.pdf_2"]
    assert result["row_id"].tolist() == [1, 2, 2]
    assert result["text"].tolist() == ["", "first page", "second page"]
    assert result.iloc[1]["table"][0]["text"] == "formatted table"
    assert result.iloc[0]["nemotron_parse_v1_2"]["error"]["message"] == "corrupt PDF"
    assert result.iloc[1]["nemotron_parse_v1_2"]["completion"]["status"] == "complete"
    assert result.iloc[1]["nemotron_parse_v1_2"]["raster_backend"] == "cuda"
    parser.close.assert_called_once_with()
    create_model.return_value.unload.assert_called_once_with()


@pytest.mark.parametrize(
    "options, message",
    [
        ({"invoke_url": "http://parse/v1/chat/completions"}, "requires local inference"),
        ({"nemotron_parse_dflash_tokens": 16}, "does not support DFlash2"),
        ({"extract_page_as_image": True}, "does not produce page images"),
        ({"extract_images": True}, "does not produce page images"),
    ],
)
def test_pdf_native_rejects_incompatible_options(options, message):
    with pytest.raises(ValueError, match=message):
        ExtractParams(method="nemotron_parse", parse=ParseParams(pdf_model_path="/models/parse35"), **options)
