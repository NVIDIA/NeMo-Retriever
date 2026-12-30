# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Contract between independent HTTP clients and one live deployment."""

import asyncio
from collections.abc import AsyncIterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path
from threading import Barrier, Event

import httpx
import pandas as pd
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from nemo_retriever.ingestor.graph_ingestor import GraphIngestor
from nemo_retriever.live import LiveClient, create_app

_HEADERS = {"Authorization": "Bearer key"}
_URL = "/v1/ingest"


@pytest.fixture
def pipeline() -> GraphIngestor:
    return GraphIngestor(run_mode="batch").extract()


def test_deployment_rejects_shared_inputs_and_write_ids(pipeline: GraphIngestor) -> None:
    with pytest.raises(ValueError, match="stream_operation_id"):
        create_app(pipeline.vdb_upload(vdb_kwargs={"stream_operation_id": "fixed"}), api_key="key")
    with pytest.raises(ValueError, match="without inputs"):
        create_app(pipeline.texts("private"), api_key="key")


def test_mounted_app_checks_auth_and_body_limits_before_ingestion(pipeline: GraphIngestor) -> None:
    child = create_app(pipeline, api_key="key", max_file_bytes=64, max_request_bytes=512)

    @asynccontextmanager
    async def lifespan(_parent: FastAPI) -> AsyncIterator[None]:
        async with child.router.lifespan_context(child):
            yield

    parent = FastAPI(lifespan=lifespan)
    parent.mount("/live", child)
    # A missing parent lifespan must fail promptly, even for requests that normally batch.
    stopped = TestClient(parent, headers=_HEADERS)
    assert stopped.post("/live/v1/ingest", data={"texts": "waiting"}).status_code == 503
    with TestClient(parent, base_url="http://testserver/live") as server:
        assert server.post(_URL, headers={"Content-Type": "multipart/form-data"}).status_code == 401
        server.headers.update(_HEADERS)
        assert server.post(_URL, data={"texts": " "}).status_code == 200
        assert server.post(_URL, files={"files": ("a.pdf", b"x" * 65)}).status_code == 413
        chunks = iter([b"texts=", b"x" * 510])
        assert (
            server.post(_URL, headers={"Content-Type": "application/x-www-form-urlencoded"}, content=chunks).status_code
            == 413
        )
        assert server.post(_URL, files={"files": ("../a.pdf", b"")}).status_code == 422
        assert server.post(_URL, files={"files": ("a.pdf", b"")}, data={"texts": "b"}).status_code == 422


def test_clients_exchange_only_their_own_inputs(
    pipeline: GraphIngestor, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def run(request: GraphIngestor) -> pd.DataFrame:
        frame = request._input_dataframe()
        return frame.assign(embedding=pd.Series([list(range(128)) for _ in frame.index]))

    def send(_transport: httpx.HTTPTransport, request: httpx.Request) -> httpx.Response:
        response = server.post(str(request.url), headers=dict(request.headers), content=request.read())
        return httpx.Response(response.status_code, content=response.content)

    document = tmp_path / "report [final].pdf"
    document.write_bytes(b"pdf")
    monkeypatch.setattr(GraphIngestor, "ingest", run)
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", send)
    with TestClient(create_app(pipeline, api_key="key")) as server, ThreadPoolExecutor(2) as pool:
        url = str(server.base_url)
        with pytest.raises(httpx.HTTPStatusError, match="401"):
            LiveClient(url, api_key="wrong").ingest(texts="private")
        upload = pool.submit(LiveClient(url, api_key="key").ingest, files=[document])
        text = LiveClient(url, api_key="key").ingest(texts=["one", "two"])
        assert upload.result()["path"].tolist() == ["upload://report [final].pdf"]
        assert text["text"].tolist() == ["one", "two"]
        assert text["embedding"].iloc[0] == list(range(128))


def test_batch_routes_chunks_empty_results_and_failures_by_source(
    pipeline: GraphIngestor, monkeypatch: pytest.MonkeyPatch
) -> None:
    pipeline.embed(embedding_endpoint="http://test.invalid/v1")

    def run(request: GraphIngestor, *, return_failures: bool) -> tuple[pd.DataFrame, list[tuple[str, str]]]:
        inputs = request._input_dataframe().set_index("text")
        assert return_failures and len(inputs) == 4
        assert set(inputs["_source_path"]) == {"inline://00000000"}
        rows = [{"text": text, "path": inputs.at[text, "path"]} for text in ("a", "b", "a")]
        return pd.DataFrame(rows), [(str(inputs.at["bad", "path"]), "private details")]

    monkeypatch.setattr(GraphIngestor, "ingest", run)
    app = create_app(pipeline, api_key="key", max_batch_size=4, batch_wait_ms=1000)
    with TestClient(app, headers=_HEADERS) as server, ThreadPoolExecutor(4) as pool:
        a, b, empty, bad = pool.map(lambda text: server.post(_URL, data={"texts": text}), ["a", "b", "empty", "bad"])
    assert a.json()["rows"] == [{"text": "a", "path": "inline://00000000"}] * 2
    assert b.json()["rows"] == [{"text": "b", "path": "inline://00000000"}]
    assert empty.json() == {"columns": ["text", "path"], "rows": []}
    assert bad.status_code == 500 and "private" not in bad.text


def test_appends_overlap_without_combining_writes(pipeline: GraphIngestor, monkeypatch: pytest.MonkeyPatch) -> None:
    both = Barrier(2, timeout=5)

    def run(request: GraphIngestor) -> pd.DataFrame:
        [text] = request._inline_texts or []
        both.wait()
        return pd.DataFrame([{"input_rows": len(text), "submitted_records": 1}])

    monkeypatch.setattr(GraphIngestor, "ingest", run)
    app = create_app(pipeline.embed().vdb_upload(vdb_kwargs={"overwrite": False}), api_key="key")
    with TestClient(app, headers=_HEADERS) as server, ThreadPoolExecutor(2) as pool:
        responses = pool.map(lambda text: server.post(_URL, data={"texts": text}), ["a", "bb"])
        assert [r.json()["rows"][0]["input_rows"] for r in responses] == [1, 2]


@pytest.mark.anyio
async def test_cancelled_upload_keeps_its_slot_until_processing_finishes(
    pipeline: GraphIngestor, monkeypatch: pytest.MonkeyPatch
) -> None:
    entered, release = Event(), Event()

    def run(_request: GraphIngestor) -> pd.DataFrame:
        entered.set()
        assert release.wait(timeout=10)
        return pd.DataFrame([{"metadata": [[{"error": {"stage": "extract", "traceback": "private"}}]]}])

    monkeypatch.setattr(GraphIngestor, "ingest", run)
    app = create_app(pipeline, api_key="key", max_pending_requests=1)
    async with app.router.lifespan_context(app), httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://testserver", headers=_HEADERS
    ) as client:
        active = asyncio.create_task(client.post(_URL, files={"files": ("a.pdf", b"pdf")}))
        try:
            assert await asyncio.to_thread(entered.wait, 5)
            active.cancel()
            await asyncio.sleep(0)
            active.cancel()
            await asyncio.sleep(0)
            assert (await client.get("/v1/health")).status_code == 200
            rejected = await client.post(_URL, headers={"Content-Type": "multipart/form-data"})
            assert rejected.status_code == 503 and rejected.headers["Retry-After"] == "1"
        finally:
            release.set()
        with pytest.raises(asyncio.CancelledError):
            await active
        result = await client.post(_URL, data={"texts": "after"})
        assert result.json()["rows"] == [{"metadata": [[{"error": {"stage": "extract"}}]]}]
