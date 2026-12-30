# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Page images passed to Nemotron Parse by the in-process PDF pipeline."""

from __future__ import annotations

import io

import pandas as pd
import pypdfium2 as pdfium

from nemo_retriever.common.params import ExtractParams
from nemo_retriever.operators.graph_ops.multi_type_extract_operator import MultiTypeExtractCPUActor


def test_parse_branch_renders_each_pdf_page(monkeypatch) -> None:
    pdf = pdfium.PdfDocument.new()
    try:
        pdf.new_page(72, 96).close()
        pdf.new_page(96, 72).close()
        buffer = io.BytesIO()
        pdf.save(buffer)
    finally:
        pdf.close()

    op = MultiTypeExtractCPUActor(
        extraction_mode="auto",
        extract_params=ExtractParams(
            method="nemotron_parse",
            extract_page_as_image=False,
            extract_images=False,
            extract_tables=False,
            extract_charts=False,
            extract_infographics=False,
        ),
        split_config={},
    )
    rendered_pages = []

    def record_parse_input(batch):
        rendered_pages.extend(page for page in batch.get("page_image", ()) if page and page.get("image_b64"))
        return batch

    monkeypatch.setattr(op, "_run_parse_pipeline", record_parse_input)
    op.run(pd.DataFrame([{"path": "sample.pdf", "bytes": buffer.getvalue()}]))

    assert len(rendered_pages) == 2
    first, second = (page["orig_shape_hw"] for page in rendered_pages)
    assert first[0] > first[1]
    assert second[0] < second[1]
