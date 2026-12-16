# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import base64
import hashlib
import io
import json
import socket
import threading
import time
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
import pypdfium2 as pdfium
import pytest
import uvicorn
from fastmcp import Client
from fastmcp.client.transports import StreamableHttpTransport

from nemo_retriever.always_on.server import Access, create_app, upload

DIM = 64
A, B = {"authorization": "Bearer tokA"}, {"authorization": "Bearer tokB"}


def _vec(text):
    vector = np.zeros(DIM, dtype=np.float32)
    for word in text.lower().split():
        vector[int(hashlib.md5(word.encode()).hexdigest(), 16) % DIM] += 1.0
    return vector / (np.linalg.norm(vector) or 1.0)


class FakeGraph:
    dim = DIM
    model = "fake@0"
    ok = True

    async def embed(self, texts, kind):
        return [_vec(t) for t in texts]

    async def run(self, frame):
        texts = [f"page {i}" for i in range(len(pdfium.PdfDocument(frame["bytes"][0])))]
        return pd.DataFrame({"text": texts, "embedding": [_vec(t) for t in texts]})

    def healthy(self):
        return self.ok


def _pdf(pages):
    doc = pdfium.PdfDocument.new()
    for _ in range(pages):
        doc.new_page(200, 200)
    out = io.BytesIO()
    doc.save(out)
    return base64.b64encode(out.getvalue()).decode()


def text(key, body):
    return {"type": "text", "key": key, "text": body}


@pytest.fixture
def serve(tmp_path: Path):
    running = []

    def start(graph=None, **limits):
        app = create_app(graph or FakeGraph(), tmp_path, Access(tokens={"tokA": "alice", "tokB": "bob"}, **limits))
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
        running.append(server)
        threading.Thread(target=server.run, daemon=True).start()
        while not server.started:
            time.sleep(0.01)
        return httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=30)

    yield start
    for server in running:
        server.should_exit = True


def test_save_search_upsert_isolation_and_delete(serve):
    client = serve()
    add = client.post("/v1/stores/s1/items", headers=A, json={"items": [
        text("cat", "the cat sat on the mat"), text("inv42", "invoice 42 due friday"),
        {"type": "pdf", "filename": "a.pdf", "data_b64": _pdf(2)},
    ]})  # fmt: skip
    assert add.json() == ["cat", "inv42", "a.pdf#0", "a.pdf#1"]
    client.post("/v1/stores/s2/items", headers=A, json={"items": [text("dog", "dogs bark at night")]})
    client.post("/v1/stores/s1/items", headers=B, json={"items": [text("cat", "bob secret cat")]})
    hits = client.post("/v1/stores/s1/search", headers=A, json={"query": "cat mat"}).json()
    assert hits[0]["text"] == "the cat sat on the mat" and all("bob" not in h["text"] for h in hits)

    client.post("/v1/stores/s1/items", headers=A, json={"items": [text("inv42", "invoice 42 paid")]})
    texts = [h["text"] for h in client.post("/v1/stores/s1/search", headers=A, json={"query": "invoice 42"}).json()]
    assert "invoice 42 paid" in texts and "invoice 42 due friday" not in texts

    assert client.delete("/v1/stores/s1", headers=A).status_code == 204
    assert client.post("/v1/stores/s1/search", headers=A, json={"query": "cat"}).json() == []
    assert [h["text"] for h in client.post("/v1/stores/s1/search", headers=B, json={"query": "cat"}).json()] == [
        "bob secret cat"
    ]


def test_a_pdf_upload_replaces_every_page_of_that_filename(serve):
    client = serve()

    def pdf(pages, name="a.pdf"):
        return {"type": "pdf", "filename": name, "data_b64": _pdf(pages)}

    def keys():
        hits = client.post("/v1/stores/s1/search", headers=A, json={"query": "page", "top_k": 50}).json()
        return sorted(h["key"] for h in hits)

    client.post(
        "/v1/stores/s1/items", headers=A, json={"items": [text("a.pdf#notes", "page notes"), pdf(2, "it's.pdf")]}
    )
    first = client.post("/v1/stores/s1/items", headers=A, json={"items": [pdf(3), text("a.pdf", "page notes")]})
    assert first.json() == ["a.pdf", "a.pdf#0", "a.pdf#1", "a.pdf#2"]
    client.post("/v1/stores/s1/items", headers=A, json={"items": [pdf(1), pdf(1, "it's.pdf")]})
    assert keys() == ["a.pdf", "a.pdf#0", "a.pdf#notes", "it's.pdf#0"]
    clash = client.post("/v1/stores/s1/items", headers=A, json={"items": [pdf(1), text("a.pdf#0", "clash")]})
    assert clash.status_code == 422


def test_bad_requests_are_rejected_before_the_pipeline(serve):
    client = serve()
    truncated = base64.b64encode(base64.b64decode(_pdf(2))[:150]).decode()
    cut = client.post("/v1/stores/s3/items", headers=A, json={"items": [
        text("nope", "not saved"), {"type": "pdf", "filename": "cut.pdf", "data_b64": truncated},
    ]})  # fmt: skip
    assert cut.status_code == 422 and "cut.pdf" in cut.json()["detail"]
    assert client.post("/v1/stores/s3/search", headers=A, json={"query": "not saved"}).json() == []
    for items in (
        [{"type": "pdf", "text": "x"}],
        [{"type": "text", "text": "no key"}],
        [text("dup", "first"), text("dup", "second")],
        [{"type": "pdf", "filename": "a.pdf", "data_b64": _pdf(1)}] * 2,
    ):
        assert client.post("/v1/stores/s3/items", headers=A, json={"items": items}).status_code == 422
    assert client.post("/v1/stores/bad%2Fname/search", headers=A, json={"query": "x"}).status_code in (404, 422)
    assert client.post("/v1/stores/s1/search", json={"query": "x"}).status_code == 401
    assert client.delete("/v1/stores/s1", headers={"authorization": "Bearer nope"}).status_code == 401


def test_body_limits_apply_after_auth_and_before_reading(serve):
    client = serve(max_request_bytes=8192)
    body = json.dumps({"items": [{"type": "pdf", "filename": "big.pdf", "data_b64": _pdf(80)}]}).encode()
    headers = A | {"content-type": "application/json"}
    assert len(body) > 8192
    assert client.post("/v1/stores/s1/items", headers=headers, content=body).status_code == 413
    assert client.post("/v1/stores/s1/items", headers=headers | B, content=body).status_code == 413
    nobody = {"authorization": "Bearer nope", "content-type": "application/json"}
    assert client.post("/v1/stores/s1/items", headers=nobody, content=body).status_code == 401
    assert client.post("/v1/stores/s1/items", headers=headers, content=iter([body[:10]])).status_code == 411
    with pytest.raises(ValueError, match="max_request_bytes must not"):
        serve(max_request_bytes=8192, max_inflight_bytes=4096)
    with pytest.raises(ValueError, match="greater than 0"):
        serve(max_requests=0)
    with pytest.raises(ValueError, match="should match pattern"):
        serve(open_owner="../escape")


def test_a_root_keeps_the_embedding_model_it_was_built_with(serve):
    serve()
    other = FakeGraph()
    other.model = "other@1"
    with pytest.raises(ValueError, match="fake@0"):
        serve(other)


def test_health_follows_the_graph(serve):
    graph = FakeGraph()
    client = serve(graph)
    assert client.get("/health").status_code == 200
    graph.ok = False
    assert client.get("/health").status_code == 503


@pytest.mark.parametrize("limits", [{"max_requests": 1}, {"max_request_bytes": 20, "max_inflight_bytes": 20}])
def test_a_full_server_refuses_new_requests_but_still_answers_health(serve, limits):
    entered, release = threading.Event(), threading.Event()

    class Slow(FakeGraph):
        async def embed(self, texts, kind):
            entered.set()
            await asyncio.to_thread(release.wait)
            return await super().embed(texts, kind)

    client = serve(Slow(), **limits)
    held = threading.Thread(
        target=client.post, args=("/v1/stores/s1/search",), kwargs={"headers": A, "json": {"query": "x"}}
    )
    held.start()
    assert entered.wait(10)
    busy = client.post("/v1/stores/s1/search", headers=A, json={"query": "y"})
    assert busy.status_code == 503 and busy.headers["retry-after"] == "1"
    assert client.delete("/v1/stores/s2", headers=A).status_code == (503 if "max_requests" in limits else 204)
    assert client.get("/health").status_code == 200
    release.set()
    held.join()


def mcp(client, store, headers, tool, **arguments):
    async def call():
        url = f"{str(client.base_url).rstrip('/')}/v1/stores/{store}/mcp"
        async with Client(StreamableHttpTransport(url, headers=headers)) as session:
            return (await session.call_tool(tool, arguments)).structured_content

    return asyncio.run(call())


def test_mcp_keeps_memory_serves_contract_per_owner_and_store(serve):
    client = serve()
    assert mcp(client, "s1", A, "save", text="the cat sat on the mat") == mcp(
        client, "s1", A, "save", text="the cat sat on the mat"
    )
    mcp(client, "s1", A, "save", text="ticket owner is ann", key="t.owner")
    mcp(client, "s1", A, "save", text="ticket owner is bob", key="t.owner")
    mcp(client, "s2", A, "save", text="ticket owner is carl", key="t.owner")
    hits = mcp(client, "s1", A, "search", query="ticket owner", top_k=50)["result"]
    assert [h["text"] for h in hits] == ["ticket owner is bob", "the cat sat on the mat"]
    assert {"key", "text", "saved_at", "seq", "distance"} <= hits[0].keys() and hits[0]["seq"] > hits[1]["seq"]
    assert mcp(client, "s1", B, "search", query="ticket owner")["result"] == []
    pages = mcp(client, "s1", A, "add_pdf", filename="a.pdf", data_b64=_pdf(2))["result"]
    assert pages == ["a.pdf#0", "a.pdf#1"]
    rest = client.post("/v1/stores/s1/search", headers=A, json={"query": "page 1"}).json()
    assert rest[0]["key"] == "a.pdf#1"


def test_mcp_needs_a_token_unless_the_server_is_open(serve):
    init = {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}
    assert serve().post("/v1/stores/s1/mcp", json=init).status_code == 401
    as_sidecar = {"host": "memory:8766", "origin": "http://agent:1", "accept": "application/json, text/event-stream"}
    init["params"] = {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "t", "version": "1"}}
    assert serve().post("/v1/stores/s1/mcp", headers=A | as_sidecar, json=init).status_code == 200
    assert serve().post("/v1/stores/bad.name/mcp", headers=A, json=init).status_code == 422
    open_ = serve(open_owner="bench")
    mcp(open_, "s1", {}, "save", text="open fact", key="k")
    assert mcp(open_, "s1", {}, "search", query="open fact")["result"][0]["key"] == "k"
    assert c_search(open_, A) == []


def c_search(client, headers):
    return client.post("/v1/stores/s1/search", headers=headers, json={"query": "open fact"}).json()


def test_mcp_pdf_respects_the_configured_body_limit(serve):
    # Whitespace before startxref leaves all object offsets intact. Base64 takes the request past 4 MiB.
    pdf = base64.b64decode(_pdf(1)).replace(b"startxref", b" " * (3 << 20) + b"startxref")
    payload = base64.b64encode(pdf).decode()
    assert len(payload) > 4 << 20
    client = serve(max_request_bytes=5 << 20)
    assert mcp(client, "s", A, "add_pdf", filename="big.pdf", data_b64=payload)["result"] == ["big.pdf#0"]
    limited = serve(max_request_bytes=4 << 20)
    assert limited.post("/v1/stores/s/mcp", headers=A, content=payload).status_code == 413


def test_upload_sends_each_pdf_as_its_own_request(serve, tmp_path):
    client = serve()
    files = [tmp_path / "one.pdf", tmp_path / "two.pdf"]
    for path, pages in zip(files, (1, 2), strict=True):
        path.write_bytes(base64.b64decode(_pdf(pages)))
    keys = asyncio.run(upload(str(client.base_url), "docs", files, A, concurrency=2))
    assert keys == ["one.pdf#0", "two.pdf#0", "two.pdf#1"]
    with pytest.raises(RuntimeError, match="401"):
        asyncio.run(upload(str(client.base_url), "docs", files, {}, concurrency=2))
    with pytest.raises(ValueError, match="positive"):
        asyncio.run(upload(str(client.base_url), "docs", files, A, concurrency=0))
