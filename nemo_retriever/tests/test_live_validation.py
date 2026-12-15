# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Live stage errors must be checked before publishing results."""

from unittest.mock import Mock

import pandas as pd
import pytest

from nemo_retriever.graph.ingestor_runtime import build_post_extract_graph
from nemo_retriever.ingestor.graph_ingestor import GraphIngestionError, GraphIngestor

lancedb = pytest.importorskip("lancedb", minversion="0.34.0")
ray = pytest.importorskip("ray")


@pytest.fixture
def live_upload(tmp_path, monkeypatch):
    # A failed OCR crop can leave searchable text and a valid embedding on the page.
    page = pd.DataFrame(
        [{"path": "doc.pdf", "text": "text layer", "embedding": [1.0, 0.0], "ocr": {"error": "crop failed"}}]
    )

    def sink_graph(*, vdb_upload_params, webhook_params, **kwargs):
        return build_post_extract_graph(vdb_upload_params=vdb_upload_params, webhook_params=webhook_params)

    # Start at the completed page so no model or Ray actor is needed.
    monkeypatch.setattr("nemo_retriever.ingestor.graph_ingestor.build_graph", sink_graph)
    monkeypatch.setattr(GraphIngestor, "_ray_input", lambda self: page)
    monkeypatch.setattr(ray, "is_initialized", lambda: True)
    monkeypatch.setattr(ray, "cluster_resources", lambda: {"CPU": 4})
    monkeypatch.setattr(ray, "available_resources", lambda: {"CPU": 4})
    post = Mock()
    monkeypatch.setattr("requests.Session.post", post)

    def upload(error_policy="raise", *, webhook=True, vdb=True):
        ingestor = (
            GraphIngestor(run_mode="live", error_policy=error_policy)
            .files("doc.pdf")
            .extract(ocr_invoke_url="https://ocr.invalid")
        )
        if vdb:
            ingestor.vdb_upload(
                vdb_kwargs={"uri": str(tmp_path), "table_name": "pages", "hybrid": False, "vector_dim": 2}
            )
        return ingestor.webhook(endpoint_url="https://notify.invalid") if webhook else ingestor

    return upload, lancedb.connect(str(tmp_path)), post


@pytest.mark.parametrize(
    "stages, options", [({}, {}), ({"webhook": False}, {"return_results": True}), ({"vdb": False}, {})]
)
def test_live_raises_before_upload_and_webhook(live_upload, stages, options):
    upload, db, post = live_upload
    with pytest.raises(GraphIngestionError, match="crop failed"):
        upload(**stages).ingest(**options)

    assert "pages" not in db.list_tables().tables
    post.assert_not_called()


@pytest.mark.parametrize("policy, return_failures", [("collect", False), ("raise", True)])
def test_live_requested_partial_results_still_reach_upload_and_webhook(live_upload, policy, return_failures):
    upload, db, post = live_upload
    result = upload(policy).ingest(return_failures=return_failures)
    if return_failures:
        result, failures = result
        [(source, message)] = failures
        assert source == "doc.pdf"
        assert "crop failed" in message

    assert result.iloc[0]["ocr"]["error"] == "crop failed"
    assert db.open_table("pages").to_arrow()["text"].to_pylist() == ["text layer"]
    post.assert_called_once()
