# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Live deployment contract across the Python client and ASGI application."""

from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock

import httpx
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from nemo_retriever import create_ingestor
from nemo_retriever.ingestor.graph_ingestor import GraphIngestor
from nemo_retriever.live import LiveClient, create_app


@pytest.fixture
def deployment(monkeypatch):
    pipeline = create_ingestor(run_mode="live").extract()
    with TestClient(create_app(pipeline, api_key="test-key")) as server:
        # Exercise httpx request encoding, auth, routing, and response decoding without a socket.
        def send(transport, request):
            response = server.request(
                request.method, request.url.raw_path.decode(), headers=dict(request.headers), content=request.read()
            )
            return httpx.Response(response.status_code, content=response.content)

        monkeypatch.setattr(httpx.HTTPTransport, "handle_request", send)
        yield pipeline, server


def test_deployment_requires_an_input_free_live_pipeline_and_token():
    with pytest.raises(ValueError, match="run_mode"):
        create_app(create_ingestor(run_mode="batch"), api_key="key")
    with pytest.raises(ValueError, match="without inputs"):
        create_app(create_ingestor(run_mode="live").texts("private"), api_key="key")
    with pytest.raises(ValueError, match="api_key"):
        create_app(create_ingestor(run_mode="live"), api_key=" ")


def test_authentication_and_bad_requests_never_start_workers(deployment, monkeypatch):
    pipeline, server = deployment
    monkeypatch.setattr(GraphIngestor, "_ensure_batch_runtime", lambda *_: pytest.fail("Ray should not start"))
    assert server.get("/v1/health").status_code == 200
    assert server.post("/v1/ingest", data={"texts": "hello"}).status_code == 401
    with pytest.raises(httpx.HTTPStatusError, match="401"):
        LiveClient("http://testserver", api_key="wrong").ingest(texts="hello")

    headers = {"Authorization": "Bearer test-key"}
    for payload in (
        {},
        {"data": {"urls": "https://example.com/example.pdf"}},
        {"data": {"texts": "hello"}, "files": {"files": ("a.txt", b"abc")}},
        {"files": {"files": ("../a.txt", b"abc")}},
        {"files": [("files", ("a.txt", b"one")), ("files", ("a.txt", b"two"))]},
        {"files": [("files", ("a.txt", b"abc")), ("files", ("b.pdf", b"pdf"))]},
    ):
        assert server.post("/v1/ingest", headers=headers, **payload).status_code == 422

    empty = LiveClient("http://testserver", api_key="test-key").ingest(texts=" ")
    assert empty.empty and "text" in empty
    assert pipeline.get_dataset() is None


def test_independent_clients_share_workers_but_never_inputs(deployment, monkeypatch, tmp_path):
    pipeline, _ = deployment
    long_text = "word " * 300
    path = tmp_path / "client.txt"
    path.write_text("from disk")

    def run(self):
        assert self._live_pools is pipeline._live_pools
        return self._ray_input().assign(embedding=lambda frame: [list(range(128)) for _ in frame.index])

    monkeypatch.setattr(GraphIngestor, "ingest", run)
    first = LiveClient("http://testserver/", api_key="test-key")
    second = LiveClient("http://testserver", api_key="test-key")
    with ThreadPoolExecutor(max_workers=2) as threads:
        files = threads.submit(first.ingest, files=[path])
        texts = threads.submit(second.ingest, texts=[long_text, "next"])
        assert files.result()["path"].tolist() == ["upload://client.txt"]
        assert texts.result()["text"].tolist() == [long_text, "next"]
        assert texts.result()["embedding"].iloc[0] == list(range(128))
    assert not pipeline._buffers and not pipeline._inline_texts


def test_shutdown_closes_pipeline_even_after_a_failed_call(monkeypatch):
    pipeline = create_ingestor(run_mode="live").extract()
    close = Mock()
    monkeypatch.setattr(pipeline, "close", close)
    monkeypatch.setattr(
        GraphIngestor,
        "ingest",
        Mock(side_effect=[RuntimeError("private endpoint details"), pd.DataFrame({"text": ["ok"]})]),
    )
    with TestClient(create_app(pipeline, api_key="key"), raise_server_exceptions=False) as server:
        headers = {"Authorization": "Bearer key"}
        failure = server.post("/v1/ingest", data={"texts": "bad"}, headers=headers)
        assert failure.status_code == 500
        assert "private endpoint details" not in failure.text
        assert server.post("/v1/ingest", data={"texts": "ok"}, headers=headers).json()["rows"] == [{"text": "ok"}]
    close.assert_called_once_with()


@pytest.mark.parametrize(
    "option,value",
    [
        ("max_pending_requests", 0),
        ("max_batch_size", -1),
        ("batch_wait_ms", -1),
        ("max_file_bytes", 0),
        ("max_request_bytes", 2.5),
    ],
)
def test_invalid_limits_fail_at_deployment(option, value):
    with pytest.raises(ValueError, match=option):
        create_app(create_ingestor(run_mode="live"), api_key="key", **{option: value})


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
    app = create_app(pipeline, api_key="key", max_batch_size=4, batch_wait_ms=1000)
    with TestClient(app, headers={"Authorization": "Bearer key"}) as server:

        def submit(text):
            return server.post("/v1/ingest", data={"texts": text})

        with ThreadPoolExecutor(max_workers=4) as pool:
            one, two, empty, bad = pool.map(submit, ("first", "second", "empty", "bad"))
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
        calls.append(self._inline_texts)
        return self._ray_input()

    monkeypatch.setattr(GraphIngestor, "ingest", run)
    with TestClient(create_app(pipeline, api_key="key"), headers={"Authorization": "Bearer key"}) as server:
        with ThreadPoolExecutor(max_workers=2) as pool:
            responses = list(pool.map(lambda text: server.post("/v1/ingest", data={"texts": text}), ["a", "b"]))
        assert all(r.status_code == 200 for r in responses)
        assert sorted(calls) == [["a"], ["b"]]


@pytest.mark.parametrize(
    "options,overlap",
    [
        ({}, False),
        ({"overwrite": True}, False),
        ({"overwrite": False}, True),
        ({"overwrite": False, "uri": "s3://bucket/table"}, False),
        ({"overwrite": False, "stream_operation_id": "replay"}, False),
        ({"overwrite": False, "_service_table_schema": True}, False),
        ({"overwrite": False, "_service_index_mode": "defer"}, False),
    ],
)
def test_only_single_input_local_appends_can_prepare_concurrently(monkeypatch, options, overlap):
    pipeline = create_ingestor(run_mode="live").extract().embed().vdb_upload(vdb_kwargs=options)

    def run(self):
        return pd.DataFrame([{"shared": self._shared_live_request}])

    monkeypatch.setattr(GraphIngestor, "ingest", run)
    with TestClient(create_app(pipeline, api_key="key"), headers={"Authorization": "Bearer key"}) as server:
        pdf = ("files", ("a.pdf", b"one"))
        for body, expected in [
            ({"files": [pdf]}, overlap),
            ({"files": [pdf, ("files", ("b.pdf", b"two"))]}, False),
            ({"data": {"texts": "one"}}, overlap),
            ({"data": {"texts": ["one", "two"]}}, False),
        ]:
            assert server.post("/v1/ingest", **body).json()["rows"] == [{"shared": expected}]


def test_simultaneous_text_appends_are_independent_graph_calls(monkeypatch):
    from threading import Barrier

    both = Barrier(2, timeout=5)
    pipeline = create_ingestor(run_mode="live").extract().embed().vdb_upload(vdb_kwargs={"overwrite": False})

    def run(self):
        [text] = self._inline_texts
        both.wait()
        return pd.DataFrame([{"input_rows": len(text), "submitted_records": 1}])

    monkeypatch.setattr(GraphIngestor, "ingest", run)
    with TestClient(create_app(pipeline, api_key="key"), headers={"Authorization": "Bearer key"}) as server:
        with ThreadPoolExecutor(max_workers=2) as pool:
            responses = pool.map(lambda text: server.post("/v1/ingest", data={"texts": text}), ["a", "bb"])
            assert [r.json()["rows"][0]["input_rows"] for r in responses] == [1, 2]


def test_overload_rejects_before_form_parsing_and_releases_capacity(monkeypatch):
    from threading import Event

    entered, release = Event(), Event()

    def run(self):
        entered.set()
        assert release.wait(timeout=5)
        return self._ray_input()

    monkeypatch.setattr(GraphIngestor, "ingest", run)
    pipeline = create_ingestor(run_mode="live").extract()
    app = create_app(pipeline, api_key="key", max_pending_requests=1)
    with TestClient(app, headers={"Authorization": "Bearer key"}) as server, ThreadPoolExecutor() as pool:
        active = pool.submit(server.post, "/v1/ingest", data={"texts": "busy"})
        try:
            assert entered.wait(timeout=5)
            assert server.get("/v1/health").status_code == 200
            assert server.post("/v1/ingest", headers={"Authorization": "wrong"}).status_code == 401
            rejected = server.post("/v1/ingest", headers={"Content-Type": "multipart/form-data"})
            assert rejected.status_code == 503
            assert rejected.headers["Retry-After"] == "1"
        finally:
            release.set()
        assert active.result().status_code == 200
        assert server.post("/v1/ingest", data={"texts": "after"}).status_code == 200


def test_pending_limit_includes_the_call_waiting_for_a_worker(monkeypatch):
    import asyncio
    from threading import Event, Lock

    monkeypatch.setattr("nemo_retriever.live._MAX_ACTIVE_GROUPS", 2)
    entered, release = Event(), Event()
    lock = Lock()
    started = []

    def run(self):
        with lock:
            started.append(self._inline_texts[0])
            if len(started) == 2:
                entered.set()
        assert release.wait(timeout=10)
        return self._ray_input()

    monkeypatch.setattr(GraphIngestor, "ingest", run)
    pipeline = create_ingestor(run_mode="live").extract()
    app = create_app(pipeline, api_key="key", max_pending_requests=3, max_batch_size=1)

    async def exercise():
        async with app.router.lifespan_context(app), httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
            headers={"Authorization": "Bearer key"},
        ) as client:
            calls = [asyncio.create_task(client.post("/v1/ingest", data={"texts": str(i)})) for i in range(3)]
            try:
                assert await asyncio.to_thread(entered.wait, 5)
                assert (await client.post("/v1/ingest", data={"texts": "busy"})).status_code == 503
                assert sorted(started) == ["0", "1"]
            finally:
                release.set()
            responses = await asyncio.gather(*calls)
            assert [r.json()["rows"][0]["text"] for r in responses] == [str(i) for i in range(3)]

    asyncio.run(exercise())


def test_reject_oversize_file_and_total_before_materializing_uploads(monkeypatch):
    from tempfile import SpooledTemporaryFile

    pipeline = create_ingestor(run_mode="live").extract()
    monkeypatch.setattr(GraphIngestor, "ingest", lambda self: self._ray_input().drop(columns="bytes"))
    app = create_app(pipeline, api_key="key", max_file_bytes=256, max_request_bytes=700)
    with TestClient(app, headers={"Authorization": "Bearer key"}) as server:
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


def test_cancelled_client_keeps_slot_until_worker_finishes(monkeypatch):
    import asyncio
    from threading import Event

    entered, release = Event(), Event()

    def run(self):
        entered.set()
        assert release.wait(timeout=10)
        return self._ray_input()

    monkeypatch.setattr(GraphIngestor, "ingest", run)
    app = create_app(create_ingestor(run_mode="live").extract(), api_key="key", max_pending_requests=1)

    async def exercise():
        async with app.router.lifespan_context(app), httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
            headers={"Authorization": "Bearer key"},
        ) as client:
            started = asyncio.create_task(client.post("/v1/ingest", data={"texts": "started"}))
            try:
                assert await asyncio.to_thread(entered.wait, 5)
                started.cancel()
                await asyncio.sleep(0)
                response = await client.post("/v1/ingest", data={"texts": "busy"})
                assert response.status_code == 503
            finally:
                release.set()
            with pytest.raises(asyncio.CancelledError):
                await started
            assert (await client.post("/v1/ingest", data={"texts": "after"})).status_code == 200

    asyncio.run(exercise())


def test_unknown_batch_source_fails_closed_and_worker_recovers(monkeypatch, caplog):
    pipeline = create_ingestor(run_mode="live").extract()
    run = Mock(side_effect=[pd.DataFrame({"path": ["unknown"], "text": ["private"]}), pd.DataFrame({"text": ["ok"]})])
    monkeypatch.setattr(GraphIngestor, "ingest", run)
    app = create_app(pipeline, api_key="key", max_batch_size=2, batch_wait_ms=1000)
    with TestClient(app, headers={"Authorization": "Bearer key"}, raise_server_exceptions=False) as server:
        with ThreadPoolExecutor(max_workers=2) as pool:
            responses = list(pool.map(lambda text: server.post("/v1/ingest", data={"texts": text}), ["a", "b"]))
        assert all(r.status_code == 500 and r.json() == {"detail": "Ingestion failed."} for r in responses)
        [failure] = [r for r in caplog.records if r.name == "nemo_retriever.live"]
        assert failure.getMessage() == "Live ingestion failed (input=texts, requests=2)"
        assert failure.exc_info[0] is KeyError and failure.exc_info[2] is not None
        assert server.post("/v1/ingest", data={"texts": ["x", "y"]}).json()["rows"] == [{"text": "ok"}]


@pytest.mark.parametrize("second_name", ["a.pdf", "b.pdf"])
@pytest.mark.parametrize("max_batch_size", [1, 8])
def test_pdf_callers_overlap_without_sharing_results_or_failures(monkeypatch, second_name, max_batch_size):
    from threading import Event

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
    app = create_app(pipeline, api_key="key", max_batch_size=max_batch_size)
    with TestClient(app, headers={"Authorization": "Bearer key"}, raise_server_exceptions=False) as server:
        with ThreadPoolExecutor(max_workers=2) as pool:
            slow = pool.submit(server.post, "/v1/ingest", files={"files": ("a.pdf", b"slow")})
            try:
                assert entered.wait(timeout=5)
                fast = pool.submit(server.post, "/v1/ingest", files={"files": (second_name, b"fast")})
                assert fast.result(timeout=5).json()["rows"] == [{"path": f"upload://{second_name}", "text": "fast"}]
            finally:
                release.set()
            assert slow.result().status_code == 500 and "private" not in slow.result().text


def test_collected_pdf_error_omits_server_traceback(monkeypatch):
    from nemo_retriever.operators.extract.pdf.extract import pdf_extraction
    from nemo_retriever.operators.extract.pdf.split import split_pdf_batch

    def run(self):
        return pdf_extraction(split_pdf_batch(self._ray_input())).assign(error=[[0.5]])

    monkeypatch.setattr(GraphIngestor, "ingest", run)
    # A custom embedding column must not hide a nested operator error with the same name.
    pipeline = create_ingestor(run_mode="live", error_policy="collect").extract().embed(output_column="error")
    app = create_app(pipeline, api_key="key")
    with TestClient(app, headers={"Authorization": "Bearer key"}) as server:
        response = server.post("/v1/ingest", files={"files": ("broken.pdf", b"not a PDF")})

    assert response.status_code == 200
    [row] = response.json()["rows"]
    assert row["path"] == "upload://broken.pdf"
    assert row["error"] == [0.5]
    error = row["metadata"]["error"]
    assert error["stage"] == "page_processing"
    assert error["type"]
    assert "traceback" not in error


def test_collected_errors_keep_numeric_stage_counts(deployment, monkeypatch):
    _, server = deployment
    counts = {"unembedded": 1, "failed": 1}
    output = pd.DataFrame([{"embedding_error": "private details", "embedding_v1_counts_by_label": counts}])
    monkeypatch.setattr(GraphIngestor, "ingest", lambda self: output)
    response = server.post("/v1/ingest", data={"texts": "input"}, headers={"Authorization": "Bearer test-key"})
    assert "private details" not in response.text
    assert response.json()["rows"][0]["embedding_v1_counts_by_label"] == counts


def test_detector_error_does_not_expose_other_uploads(monkeypatch):
    from nemo_retriever.operators.extract.page_elements.cpu_actor import PageElementDetectionCPUActor

    # The detector attaches the same error to every row when a whole batch fails.
    detector = PageElementDetectionCPUActor()
    fail = Mock(side_effect=RuntimeError("private details from upload://first.pdf"))
    monkeypatch.setattr(detector, "run", fail)
    monkeypatch.setattr(GraphIngestor, "ingest", lambda self: detector(self._ray_input()[["path"]]))
    app = create_app(create_ingestor(run_mode="live").extract(), api_key="key", max_batch_size=2, batch_wait_ms=1000)
    with TestClient(app, headers={"Authorization": "Bearer key"}) as server:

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
    app = create_app(
        create_ingestor(run_mode="live").extract().embed(), api_key="key", max_batch_size=2, batch_wait_ms=1000
    )
    with TestClient(app, headers={"Authorization": "Bearer key"}) as server:

        def submit(text):
            return server.post("/v1/ingest", data={"texts": text}).json()["rows"][0]

        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(submit, ["first", "second"]))
        assert len(calls) == 1
        for row, text in zip(results, ["first", "second"], strict=True):
            assert row["text"] == text
            original = splitter(pd.DataFrame([{"path": "inline://00000000", "text": text}])).iloc[0].to_dict()
            assert row["metadata"]["embedding_split"]["parent_id"] == _parent_id(original, text)
