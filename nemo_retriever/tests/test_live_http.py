# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Live deployment contract across the Python client and ASGI application."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Event
from unittest.mock import Mock

import httpx
import pandas as pd
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from nemo_retriever import create_ingestor
from nemo_retriever.ingestor.graph_ingestor import GraphIngestor
from nemo_retriever.live import LiveClient, create_app


def _server(pipeline, **limits):
    return TestClient(create_app(pipeline, api_key="key", **limits), headers={"Authorization": "Bearer key"})


def _submit_texts(server, *texts):
    with ThreadPoolExecutor(max_workers=len(texts)) as pool:
        return list(pool.map(lambda text: server.post("/v1/ingest", data={"texts": text}), texts))


def test_deployment_requires_an_input_free_live_pipeline_and_token():
    with pytest.raises(ValueError, match="run_mode"):
        create_app(create_ingestor(run_mode="batch"), api_key="key")
    with pytest.raises(ValueError, match="without inputs"):
        create_app(create_ingestor(run_mode="live").texts("private"), api_key="key")
    with pytest.raises(ValueError, match="api_key"):
        create_app(create_ingestor(run_mode="live"), api_key=" ")
    with pytest.raises(ValueError, match="max_pending_requests"):
        create_app(create_ingestor(run_mode="live"), api_key="key", max_pending_requests=0)


def test_deployment_rejects_fixed_operation_id():
    pipeline = create_ingestor(run_mode="live").extract().embed().vdb_upload(vdb_kwargs={"stream_operation_id": "one"})
    with pytest.raises(ValueError, match="stream_operation_id"):
        create_app(pipeline, api_key="key")


def test_mounted_deployment_authenticates_before_parsing():
    from contextlib import asynccontextmanager

    app = create_app(create_ingestor(run_mode="live").extract(), api_key="key")

    @asynccontextmanager
    async def lifespan(parent):
        async with app.router.lifespan_context(app):
            yield

    parent = FastAPI(lifespan=lifespan)
    parent.mount("/v1/live", app)
    with TestClient(parent, base_url="http://testserver/v1/live") as client:
        assert client.get("/v1/health").status_code == 200
        for header in ("", "Bearer wrong", "key"):
            response = client.post(
                "/v1/ingest", headers={"Authorization": header, "Content-Type": "multipart/form-data"}
            )
            assert response.status_code == 401
            assert response.headers["WWW-Authenticate"] == "Bearer"
        response = client.post("/v1/ingest", headers={"Authorization": "Bearer key"}, data={"texts": " "})
        assert response.status_code == 200 and response.json()["rows"] == []


def test_invalid_requests_never_start_workers(monkeypatch):
    monkeypatch.setattr(GraphIngestor, "_ensure_batch_runtime", lambda *_: pytest.fail("Ray should not start"))
    with _server(create_ingestor(run_mode="live").extract()) as server:
        for payload in (
            {"data": {"urls": "https://example.com/example.pdf"}},
            {"data": {"texts": "hello"}, "files": {"files": ("a.txt", b"abc")}},
            {"files": {"files": ("../a.txt", b"abc")}},
            {"files": [("files", ("a.txt", b"one")), ("files", ("a.txt", b"two"))]},
            {"files": [("files", ("a.txt", b"abc")), ("files", ("b.pdf", b"pdf"))]},
        ):
            assert server.post("/v1/ingest", **payload).status_code == 422


def test_independent_clients_share_workers_but_never_inputs(monkeypatch, tmp_path):
    pipeline = create_ingestor(run_mode="live").extract()
    path = tmp_path / "Report [final].pdf"
    path.write_bytes(b"contents")

    def run(self):
        assert self._live_pools is pipeline._live_pools
        return self._ray_input().assign(embedding=lambda frame: [list(range(128)) for _ in frame.index])

    monkeypatch.setattr(GraphIngestor, "ingest", run)
    with TestClient(create_app(pipeline, api_key="key")) as server:

        def send(transport, request):
            response = server.post(str(request.url), headers=dict(request.headers), content=request.read())
            return httpx.Response(response.status_code, content=response.content)

        monkeypatch.setattr(httpx.HTTPTransport, "handle_request", send)
        with pytest.raises(httpx.HTTPStatusError, match="401"):
            LiveClient("http://testserver", api_key="wrong").ingest(texts="hello")
        with pytest.raises(ValueError, match="fixed"):
            pipeline.embed()
        pipeline.texts("local")
        first = LiveClient("http://testserver/", api_key="key")
        second = LiveClient("http://testserver", api_key="key")
        with ThreadPoolExecutor(max_workers=2) as pool:
            files = pool.submit(first.ingest, files=[path])
            texts = pool.submit(second.ingest, texts=["one", "two"])
            assert files.result()["path"].tolist() == ["upload://Report [final].pdf"]
            assert texts.result()["text"].tolist() == ["one", "two"]
            assert texts.result()["embedding"].iloc[0] == list(range(128))
        assert pipeline._inline_texts == ["local"] and not pipeline._buffers


def test_batched_calls_restore_source_for_every_chunk_and_isolate_failures(monkeypatch):
    pipeline = create_ingestor(run_mode="live").extract().embed(embedding_endpoint="http://test.invalid/v1")
    groups = []

    def run(self, *, return_failures):
        assert return_failures
        groups.append(self._inline_texts)
        records = []
        failures = []
        for text, path, original in self._ray_input().itertuples(index=False):
            if text == "bad":
                failures.append((path, "private endpoint details"))
            elif text != "empty":
                for i in range(2):
                    records.append(
                        {"text": text, "path": path, "metadata": {"source_path": original}, "embedding": [i]}
                    )
        return pd.DataFrame(records[::-1]), failures

    monkeypatch.setattr(GraphIngestor, "ingest", run)
    with _server(pipeline, max_batch_size=4, batch_wait_ms=1000) as server:
        one, two, empty, bad = _submit_texts(server, "first", "second", "empty", "bad")
        assert len(groups) == 1
        for response, text in [(one, "first"), (two, "second")]:
            rows = response.json()["rows"]
            assert [row["text"] for row in rows] == [text, text]
            assert [row["embedding"] for row in rows] == [[1], [0]]
            assert all(row["path"] == row["metadata"]["source_path"] == "inline://00000000" for row in rows)
        assert empty.json()["rows"] == [] and "text" in empty.json()["columns"]
        assert bad.status_code == 500 and "private" not in bad.text


@pytest.mark.parametrize("stage", ["store", "webhook", "vdb_upload", "dedup"])
def test_requests_that_must_run_alone_are_never_combined(stage, monkeypatch):
    pipeline = getattr(create_ingestor(run_mode="live").extract(), stage)()
    calls = []

    def run(self):
        assert not self._shared_live_request
        calls.append(self._inline_texts)
        return self._ray_input()

    monkeypatch.setattr(GraphIngestor, "ingest", run)
    with _server(pipeline) as server:
        assert all(r.status_code == 200 for r in _submit_texts(server, "a", "b"))
        assert sorted(calls) == [["a"], ["b"]]


def test_simultaneous_text_appends_are_independent_graph_calls(monkeypatch):
    both = Barrier(2, timeout=5)
    pipeline = create_ingestor(run_mode="live").extract().embed().vdb_upload(vdb_kwargs={"overwrite": False})

    def run(self):
        [text] = self._inline_texts
        both.wait()
        return pd.DataFrame([{"input_rows": len(text), "submitted_records": 1}])

    monkeypatch.setattr(GraphIngestor, "ingest", run)
    with _server(pipeline) as server:
        responses = _submit_texts(server, "a", "bb")
        assert [r.json()["rows"][0]["input_rows"] for r in responses] == [1, 2]


@pytest.mark.anyio
async def test_admission_counts_waiting_and_cancelled_calls_until_workers_finish(monkeypatch):
    monkeypatch.setattr("nemo_retriever.live._MAX_ACTIVE_GROUPS", 1)
    entered, release = Event(), Event()
    started = []

    def run(self):
        started.extend(self._inline_texts)
        entered.set()
        assert release.wait(timeout=10)
        return self._ray_input()

    monkeypatch.setattr(GraphIngestor, "ingest", run)
    pipeline = create_ingestor(run_mode="live").extract()
    app = create_app(pipeline, api_key="key", max_pending_requests=2, max_batch_size=1)
    async with app.router.lifespan_context(app), httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://testserver",
        headers={"Authorization": "Bearer key"},
    ) as client:
        active = asyncio.create_task(client.post("/v1/ingest", data={"texts": "active"}))
        try:
            assert await asyncio.to_thread(entered.wait, 5)
            waiting = asyncio.create_task(client.post("/v1/ingest", data={"texts": "waiting"}))
            active.cancel()
            await asyncio.sleep(0)
            assert (await client.get("/v1/health")).status_code == 200
            assert (await client.post("/v1/ingest", headers={"Authorization": "wrong"})).status_code == 401
            rejected = await client.post("/v1/ingest", headers={"Content-Type": "multipart/form-data"})
            assert rejected.status_code == 503 and rejected.headers["Retry-After"] == "1"
            assert started == ["active"]
        finally:
            release.set()
        with pytest.raises(asyncio.CancelledError):
            await active
        assert (await waiting).json()["rows"][0]["text"] == "waiting"
        assert (await client.post("/v1/ingest", data={"texts": "after"})).status_code == 200


def test_reject_oversize_file_and_total_before_materializing_uploads(monkeypatch):
    from tempfile import SpooledTemporaryFile

    pipeline = create_ingestor(run_mode="live").extract()
    monkeypatch.setattr(GraphIngestor, "ingest", lambda self: self._ray_input().drop(columns="bytes"))
    with _server(pipeline, max_file_bytes=256, max_request_bytes=700) as server:
        with monkeypatch.context() as patch:
            patch.setattr(SpooledTemporaryFile, "read", lambda *_: pytest.fail("Oversize upload was read"))
            assert server.post("/v1/ingest", files={"files": ("a.txt", b"x" * 257)}).status_code == 413
            files = [("files", (name, b"x" * 256)) for name in ("a.txt", "b.txt")]
            assert server.post("/v1/ingest", files=files).status_code == 413
            headers = {"Content-Type": "application/x-www-form-urlencoded"}
            chunks = iter([b"texts=", b"x" * 695])
            assert server.post("/v1/ingest", headers=headers, content=chunks).status_code == 413
        valid = server.post("/v1/ingest", files={"files": ("ok.txt", b"x" * 256)})
        assert valid.json()["rows"] == [{"path": "upload://ok.txt"}]


def test_unknown_batch_source_fails_closed_and_worker_recovers_before_shutdown(monkeypatch, caplog):
    pipeline = create_ingestor(run_mode="live").extract()
    close = Mock()
    monkeypatch.setattr(pipeline, "close", close)
    run = Mock(side_effect=[pd.DataFrame({"path": ["unknown"], "text": ["private"]}), pd.DataFrame({"text": ["ok"]})])
    monkeypatch.setattr(GraphIngestor, "ingest", run)
    with _server(pipeline, max_batch_size=2, batch_wait_ms=1000) as server:
        responses = _submit_texts(server, "a", "b")
        assert all(r.status_code == 500 and r.json() == {"detail": "Ingestion failed."} for r in responses)
        [failure] = [r for r in caplog.records if r.name == "nemo_retriever.live"]
        assert failure.getMessage() == "Live ingestion failed (input=texts, requests=2)"
        assert failure.exc_info[0] is KeyError and failure.exc_info[2] is not None
        assert server.post("/v1/ingest", data={"texts": ["x", "y"]}).json()["rows"] == [{"text": "ok"}]

    close.assert_called_once_with()


def test_overlapping_pdfs_with_the_same_name_keep_results_and_failures_separate(monkeypatch):
    entered, release = Event(), Event()

    def run(self):
        assert self._shared_live_request
        [(source, stream)] = self._buffers
        if stream.read() == b"slow":
            entered.set()
            assert release.wait(timeout=10)
            raise RuntimeError("private details")
        return pd.DataFrame([{"path": source, "text": "fast"}])

    monkeypatch.setattr(GraphIngestor, "ingest", run)
    pipeline = create_ingestor(run_mode="live").extract()
    with _server(pipeline) as server:
        with ThreadPoolExecutor(max_workers=2) as pool:
            slow = pool.submit(server.post, "/v1/ingest", files={"files": ("a.pdf", b"slow")})
            try:
                assert entered.wait(timeout=5)
                fast = pool.submit(server.post, "/v1/ingest", files={"files": ("a.pdf", b"fast")})
                assert fast.result(timeout=5).json()["rows"] == [{"path": "upload://a.pdf", "text": "fast"}]
            finally:
                release.set()
            assert slow.result().status_code == 500 and "private" not in slow.result().text


def test_collected_pdf_error_omits_server_traceback(monkeypatch):
    from nemo_retriever.operators.extract.pdf.extract import pdf_extraction
    from nemo_retriever.operators.extract.pdf.split import split_pdf_batch

    counts = {"unembedded": 1, "failed": 1}

    def run(self):
        return pdf_extraction(split_pdf_batch(self._ray_input())).assign(
            error=[[0.5]], error_error="private", error_v1_counts_by_label=[counts]
        )

    monkeypatch.setattr(GraphIngestor, "ingest", run)
    # A custom embedding column must not hide a nested operator error with the same name.
    pipeline = create_ingestor(run_mode="live", error_policy="collect").extract().embed(output_column="error")
    with _server(pipeline) as server:
        response = server.post("/v1/ingest", files={"files": ("broken.pdf", b"not a PDF")})

    assert response.status_code == 200
    [row] = response.json()["rows"]
    assert row["path"] == "upload://broken.pdf"
    assert row["error"] == [0.5]
    assert "private" not in response.text and row["error_v1_counts_by_label"] == counts
    error = row["metadata"]["error"]
    assert error["stage"] == "page_processing"
    assert error["type"]
    assert "traceback" not in error


def test_detector_error_does_not_expose_other_uploads(monkeypatch):
    from nemo_retriever.operators.extract.page_elements.cpu_actor import PageElementDetectionCPUActor

    # The detector attaches the same error to every row when a whole batch fails.
    detector = PageElementDetectionCPUActor()
    fail = Mock(side_effect=RuntimeError("private details from upload://first.pdf"))
    monkeypatch.setattr(detector, "run", fail)
    monkeypatch.setattr(GraphIngestor, "ingest", lambda self: detector(self._ray_input()[["path"]]))
    with _server(create_ingestor(run_mode="live").extract()) as server:

        def submit(name):
            return server.post("/v1/ingest", files={"files": (name, b"input")})

        with ThreadPoolExecutor(max_workers=2) as pool:
            first, second = pool.map(submit, ("first.pdf", "second.pdf"))

    assert fail.call_count == 2
    assert first.status_code == second.status_code == 200
    [row] = second.json()["rows"]
    assert row["path"] == "upload://second.pdf"
    assert row["page_elements_v3"]["error"]["stage"] == "cpu_actor_call"
    assert "first.pdf" not in second.text
    assert "private details" not in first.text


def test_embedding_split_ids_use_the_callers_original_source(monkeypatch, tmp_path):
    from tokenizers import Tokenizer, models

    from nemo_retriever.common.params import TextChunkParams
    from nemo_retriever.models.inference.embedding_input import _parent_id
    from nemo_retriever.operators.extract.txt.ray_data import TxtSplitCPUActor

    Tokenizer(models.WordLevel({"first": 0, "second": 1})).save(str(tmp_path / "tokenizer.json"))
    splitter = TxtSplitCPUActor(params=TextChunkParams(tokenizer_model_id=str(tmp_path)))
    calls = []

    def run(self):
        calls.append(self._inline_texts)
        frame = splitter(self._ray_input())
        for row in frame.to_dict("records"):
            row["metadata"]["embedding_split"] = {"parent_id": _parent_id(row, row["text"])}
        return frame

    monkeypatch.setattr(GraphIngestor, "ingest", run)
    pipeline = create_ingestor(run_mode="live").extract().embed()
    with _server(pipeline, max_batch_size=2, batch_wait_ms=1000) as server:
        results = [r.json()["rows"][0] for r in _submit_texts(server, "first", "second")]
        assert len(calls) == 1
        for row, text in zip(results, ["first", "second"], strict=True):
            assert row["text"] == text
            original = splitter(pd.DataFrame([{"path": "inline://00000000", "text": text}])).iloc[0].to_dict()
            assert row["metadata"]["embedding_split"]["parent_id"] == _parent_id(original, text)
