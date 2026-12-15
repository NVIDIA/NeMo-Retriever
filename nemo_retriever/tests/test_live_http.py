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
