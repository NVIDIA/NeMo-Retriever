# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A deployed batch graph owns its workers, inputs, and writes."""

import os
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
from unittest.mock import Mock

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from nemo_retriever import live
from nemo_retriever.common.params import EmbedParams, TextChunkParams
from nemo_retriever.common.ray_resource_hueristics import ClusterResources, Resources
from nemo_retriever.graph.executor import RayDataExecutor
from nemo_retriever.graph.ingestor_runtime import build_post_extract_graph
from nemo_retriever.graph.live_executor import _LiveWorkers, _rebatch
from nemo_retriever.graph.pipeline_graph import Graph, Node
from nemo_retriever.ingestor.graph_ingestor import GraphIngestor
from nemo_retriever.operators.embed.operators import _BatchEmbedActor
from nemo_retriever.operators.graph_ops.custom_operator import UDFOperator

ray = pytest.importorskip("ray", minversion="2.56.1")
_HEADERS = {"Authorization": "Bearer key"}


@pytest.fixture(scope="module")
def local_ray() -> Iterator[None]:
    ray.init(address="local", num_cpus=4, num_gpus=0, include_dashboard=False, log_to_driver=False)
    yield
    ray.shutdown()


def _cluster(gpus: int = 0) -> ClusterResources:
    resources = Resources(cpu_count=4, gpu_count=gpus)
    return ClusterResources(total_resources=resources, available_resources=resources)


def test_rebatch_preserves_rows_across_partial_and_empty_frames() -> None:
    rows = pd.DataFrame({"n": range(13)})
    batches = list(_rebatch([rows[:5], rows[:0], rows[5:7], rows[7:]], 4))
    assert [len(batch) for batch in batches] == [4, 4, 4, 1]
    pd.testing.assert_frame_equal(pd.concat(batches, ignore_index=True), rows)


def test_warm_embedder_cannot_publish_under_a_new_model_revision(monkeypatch: pytest.MonkeyPatch) -> None:
    cluster = _cluster(gpus=1)
    workers = _LiveWorkers()
    graph = Graph() >> _BatchEmbedActor(params=EmbedParams(embed_model_name="custom/embed"))
    revisions = Mock(side_effect=["a" * 40, "b" * 40])
    monkeypatch.setattr("nemo_retriever.models.embed_model_spec.resolve_embed_model_revision", revisions)
    plan = RayDataExecutor(graph)
    workers._plan(plan, cluster, graph.resolve(cluster).roots, "pdf")
    with pytest.raises(ValueError, match="pinned revision"):
        workers._plan(plan, cluster, graph.resolve(cluster).roots, "text")


@pytest.mark.integration
def test_failed_actor_start_keeps_warm_worker_and_batch_sizes(local_ray: None) -> None:
    workers = _LiveWorkers()
    data = pd.DataFrame({"n": range(3)})
    tag = UDFOperator(lambda rows: rows.assign(pid=os.getpid(), size=len(rows)))

    def run(graph: Graph) -> pd.DataFrame:
        plan = RayDataExecutor(graph, node_overrides={"UDFOperator": {"batch_size": 2}})
        return workers.run(plan, _cluster(), data, mode="text", shared=False, return_results=True, validate=None)

    try:
        first = run(Graph() >> tag)
        # Only the remote constructor receives the invalid callable.
        bad = Node(UDFOperator(str), operator_kwargs={"fn": None})
        with pytest.raises(ray.exceptions.RayActorError):
            run(Graph() >> tag >> bad)
        assert len(workers.stages) == 1
        second = run(Graph() >> tag)
        assert set(first.pid) == set(second.pid)
        assert os.getpid() not in set(second.pid)
        assert second.sort_values("n")["size"].tolist() == [2, 2, 1]
    finally:
        workers.close()


@pytest.mark.integration
@pytest.mark.parametrize("mode", [None, "auto"])
def test_deployment_owns_configuration_and_workers(
    local_ray: None, tmp_path: Path, mode: str | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tokenizers import Tokenizer, models

    Tokenizer(models.WordLevel({"first": 0, "second": 1})).save(str(tmp_path / "tokenizer.json"))
    params = TextChunkParams(tokenizer_model_id=str(tmp_path))
    pipeline = GraphIngestor(run_mode="batch", node_overrides={"TxtSplitActor": {"concurrency": 1}})
    pipeline.extract(extraction_mode=mode, text_params=params)
    workers = _LiveWorkers()
    monkeypatch.setattr(live, "_LiveWorkers", lambda: workers)
    app = live.create_app(pipeline, api_key="key", max_batch_size=2, batch_wait_ms=100)
    params.tokenizer_model_id = str(tmp_path / "missing")
    pipeline.extract(extraction_mode="pdf")
    with TestClient(app, headers=_HEADERS) as server:

        def submit(text: str) -> str:
            [row] = server.post("/v1/ingest", data={"texts": text}).json()["rows"]
            assert row["path"] == row["metadata"]["source_path"] == "inline://00000000"
            return str(row["text"])

        with ThreadPoolExecutor(max_workers=2) as pool:
            first, second = pool.map(submit, ["first", "second"])
        assert [first, second] == ["first", "second"]
        [stage] = workers.stages.values()
        [actor] = stage.actors
        if mode is None:
            result = server.post("/v1/ingest", files={"files": ("notes [final].txt", b"second")})
            [uploaded] = result.json()["rows"]
            assert uploaded["text"] == "second"
            assert uploaded["path"] == uploaded["metadata"]["source_path"] == "upload://notes [final].txt"
        else:
            assert submit("second") == second
        assert [s.actors for s in workers.stages.values()] == [[actor]]

    with pytest.raises(ray.exceptions.RayActorError):
        ray.get(actor.ready.remote(), timeout=10)


@pytest.mark.integration
def test_rejects_truncated_pdf_and_accepts_blank_page(local_ray: None) -> None:
    pdfium = pytest.importorskip("pypdfium2")

    pdf = BytesIO()
    doc = pdfium.PdfDocument.new()
    doc.new_page(100, 100)
    doc.save(pdf)
    doc.close()
    pipeline = GraphIngestor(run_mode="batch").extract(
        method="pdfium", extract_tables=False, extract_charts=False, extract_infographics=False
    )
    with TestClient(live.create_app(pipeline, api_key="key"), headers=_HEADERS) as server:
        bad = server.post("/v1/ingest", files={"files": ("bad.pdf", pdf.getvalue()[:32])})
        assert bad.status_code == 422 and "Unable to read PDF" in bad.json()["detail"]
        good = server.post("/v1/ingest", files={"files": ("blank.pdf", pdf.getvalue())})
        [page] = good.json()["rows"]
        assert page["page_number"] == 1 and not page["text"]


@pytest.mark.parametrize("webhook", [False, True])
def test_validates_before_upload_or_webhook(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, webhook: bool) -> None:
    lancedb = pytest.importorskip("lancedb", minversion="0.34.0")
    db = lancedb.connect(str(tmp_path))
    post = Mock()
    monkeypatch.setattr("requests.Session.post", post)
    # Start after extraction. Even a failed OCR crop can leave a valid text layer and vector.
    page = pd.DataFrame([{"path": "doc.pdf", "text": "page", "embedding": [1.0, 0.0], "ocr": {"error": "failure"}}])
    monkeypatch.setattr(GraphIngestor, "_input_dataframe", lambda self: page)
    monkeypatch.setattr(GraphIngestor, "_ensure_batch_runtime", lambda self: (None, _cluster()))
    monkeypatch.setattr(
        "nemo_retriever.ingestor.graph_ingestor.build_graph",
        lambda vdb_upload_params, webhook_params, **_: build_post_extract_graph(
            vdb_upload_params=vdb_upload_params, webhook_params=webhook_params
        ),
    )
    pipeline = GraphIngestor(run_mode="batch").extract(ocr_invoke_url="https://ocr.invalid")
    pipeline.vdb_upload(vdb_kwargs={"uri": str(tmp_path), "table_name": "pages", "hybrid": False, "vector_dim": 2})
    if webhook:
        pipeline.webhook(endpoint_url="https://notify.invalid")

    with TestClient(live.create_app(pipeline, api_key="key"), headers=_HEADERS) as server:
        assert server.post("/v1/ingest", files={"files": ("doc.pdf", b"bad")}).status_code == 500
        assert "pages" not in db.list_tables().tables
        post.assert_not_called()
        page["ocr"] = None
        assert server.post("/v1/ingest", files={"files": ("doc.pdf", b"good")}).status_code == 200
    assert db.open_table("pages").to_arrow()["text"].to_pylist() == ["page"]
    assert post.call_count == int(webhook)
