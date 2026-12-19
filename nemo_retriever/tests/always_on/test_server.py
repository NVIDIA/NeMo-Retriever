# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import base64
import hashlib
import io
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
from mcp.shared.exceptions import MCPError

from nemo_retriever.always_on.server import Access, create_app, upload

DIM = 64
A, B = {"authorization": "Bearer tokA"}, {"authorization": "Bearer tokB"}
INIT = {
    "jsonrpc": "2.0",
    "id": 1,
    "method": "initialize",
    "params": {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "t", "version": "1"}},
}
ACCEPT = {"accept": "application/json, text/event-stream"}


def _vec(text):
    vector = np.zeros(DIM, dtype=np.float32)
    for word in text.lower().split():
        vector[int(hashlib.md5(word.encode()).hexdigest(), 16) % DIM] += 1.0
    return vector / (np.linalg.norm(vector) or 1.0)


class FakeGraph:
    dim = DIM
    model = "fake@0"

    async def embed(self, texts, kind):
        return [None if len(t) > 1000 else _vec(t) for t in texts]

    async def run(self, frame):
        texts = [f"page {i}" for i in range(len(pdfium.PdfDocument(frame["bytes"][0])))]
        return pd.DataFrame({"text": texts, "embedding": [_vec(t) for t in texts]})


def _pdf(pages):
    doc = pdfium.PdfDocument.new()
    for _ in range(pages):
        doc.new_page(200, 200)
    out = io.BytesIO()
    doc.save(out)
    return base64.b64encode(out.getvalue()).decode()


@pytest.fixture
def serve(tmp_path: Path):
    running = []

    def start(graph=None, pdfs=True, **limits):
        access = Access(tokens={"tokA": "alice", "tokB": "bob"}, **limits)
        app = create_app(graph or FakeGraph(), tmp_path, access, pdfs=pdfs)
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


def call(client, store, headers, tool, **arguments):
    """The tool's result, or its error message."""

    async def run():
        url = f"{str(client.base_url).rstrip('/')}/v1/stores/{store}/mcp"
        async with Client(StreamableHttpTransport(url, headers=headers)) as session:
            out = await session.call_tool(tool, arguments, raise_on_error=False)
        return out.content[0].text if out.is_error else out.structured_content

    return asyncio.run(run())


def keys(client, store="s1", headers=A, query="page"):
    return [h["key"] for h in call(client, store, headers, "search", query=query, top_k=20)["result"]]


def test_save_and_search_keep_memory_serves_contract_per_owner_and_store(serve, tmp_path):
    client = serve()
    assert call(client, "s1", A, "save", text="the cat sat on the mat") == call(
        client, "s1", A, "save", text="the cat sat on the mat"
    )
    call(client, "s1", A, "save", text="ticket owner is ann", key="t.owner")
    call(client, "s1", A, "save", text="ticket owner is bob", key="t.owner")
    call(client, "s2", A, "save", text="ticket owner is carl", key="t.owner")
    call(client, "s1", B, "save", text="bob's own ticket owner", key="b")
    hits = call(client, "s1", A, "search", query="ticket owner", top_k=50)["result"]
    assert [h["text"] for h in hits] == ["ticket owner is bob", "the cat sat on the mat"]
    assert {"key", "text", "saved_at", "seq", "distance"} <= hits[0].keys() and hits[0]["seq"] > hits[1]["seq"]
    assert keys(client, headers=B) == ["b"]
    assert len(call(client, "s1", A, "search", query="ticket owner", top_k=0)["result"]) == 1
    assert call(client, "unsaved", A, "search", query="ticket owner")["result"] == []
    assert not (tmp_path / "alice" / "unsaved.lance").exists()
    assert "input limit" in call(client, "s1", A, "save", text="x" * 1001)
    assert "input limit" in call(client, "s1", A, "search", query="x" * 1001)


def test_a_text_only_server_offers_memory_serves_tools(serve):
    async def tools(client):
        url = f"{str(client.base_url).rstrip('/')}/v1/stores/s1/mcp"
        async with Client(StreamableHttpTransport(url, headers=A)) as session:
            return sorted(tool.name for tool in await session.list_tools())

    assert asyncio.run(tools(serve(pdfs=False))) == ["save", "search"]
    assert asyncio.run(tools(serve())) == ["add_pdf", "save", "search"]


def test_a_pdf_upload_replaces_every_row_of_that_filename(serve):
    client = serve()
    call(client, "s1", A, "save", text="page notes", key="a.pdf#notes")
    call(client, "s1", A, "save", text="page notes", key="a.pdf")
    assert call(client, "s1", A, "add_pdf", filename="it's.pdf", data_b64=_pdf(2))["result"] == [
        "it's.pdf#0",
        "it's.pdf#1",
    ]
    call(client, "s1", A, "add_pdf", filename="a.pdf", data_b64=_pdf(3))
    call(client, "s1", A, "add_pdf", filename="a.pdf", data_b64=_pdf(1))
    call(client, "s1", A, "add_pdf", filename="it's.pdf", data_b64=_pdf(1))
    assert sorted(keys(client)) == ["a.pdf", "a.pdf#0", "a.pdf#notes", "it's.pdf#0"]


def test_bad_pdfs_fail_alone_and_keep_the_earlier_upload(serve):
    class Blank(FakeGraph):
        async def run(self, frame):
            return pd.DataFrame({"text": ["blank"], "embedding": [None]})

    client = serve(Blank())
    call(client, "s1", A, "save", text="page zero", key="a.pdf#0")
    assert "no page could be extracted" in call(client, "s1", A, "add_pdf", filename="a.pdf", data_b64=_pdf(1))
    truncated = base64.b64encode(base64.b64decode(_pdf(2))[:150]).decode()
    assert "'cut.pdf': not a readable PDF" in call(client, "s1", A, "add_pdf", filename="cut.pdf", data_b64=truncated)
    assert keys(client) == ["a.pdf#0"]


def test_requests_are_checked_before_the_body_is_read(serve):
    client = serve(max_request_bytes=8192)
    body = b"x" * 9000
    assert client.post("/v1/stores/s1/mcp", content=body).status_code == 401
    assert client.post("/v1/stores/s1/mcp", headers={"authorization": "Bearer nope"}, content=body).status_code == 401
    assert (
        client.post("/v1/stores/s1/mcp", headers={"authorization": "Bearer \xe9".encode("latin-1")}).status_code == 401
    )
    assert client.post("/v1/stores/bad.name/mcp", headers=A, json=INIT).status_code == 422
    assert client.post("/v1/stores/s1/mcp", headers=A, content=body).status_code == 413
    assert client.post("/v1/stores/s1/mcp", headers=A, content=iter([body[:10]])).status_code == 413
    assert client.post("/v1/stores/s1/mcp", headers=A | ACCEPT, json=INIT).status_code == 200
    with pytest.raises(ValueError, match="greater than 0"):
        serve(max_request_bytes=0)
    with pytest.raises(ValueError, match="should match pattern"):
        serve(open_owner="../escape")
    with pytest.raises(ValueError, match="at least 1 character"):
        Access(tokens={"": "alice"})


def test_an_open_server_maps_requests_without_a_token_to_one_owner(serve):
    client = serve(open_owner="bench")
    call(client, "s1", {}, "save", text="open fact", key="k")
    assert keys(client, headers={}, query="open fact") == ["k"]
    assert keys(client, query="open fact") == []


def test_a_root_keeps_the_embedding_model_it_was_built_with(serve):
    serve()
    other = FakeGraph()
    other.model = "other@1"
    with pytest.raises(ValueError, match="fake@0"):
        serve(other)


def test_add_pdf_respects_the_configured_body_limit(serve):
    # Whitespace before startxref leaves all object offsets intact. Base64 takes the request past 4 MiB.
    pdf = base64.b64decode(_pdf(1)).replace(b"startxref", b" " * (3 << 20) + b"startxref")
    payload = base64.b64encode(pdf).decode()
    assert len(payload) > 4 << 20
    assert call(serve(max_request_bytes=5 << 20), "s", A, "add_pdf", filename="big.pdf", data_b64=payload) == {
        "result": ["big.pdf#0"]
    }
    assert serve(max_request_bytes=4 << 20).post("/v1/stores/s/mcp", headers=A, content=payload).status_code == 413


def test_upload_adds_each_pdf_with_its_own_call(serve, tmp_path):
    client = serve()
    files = [tmp_path / "one.pdf", tmp_path / "two.pdf"]
    for path, pages in zip(files, (1, 2), strict=True):
        path.write_bytes(base64.b64decode(_pdf(pages)))
    url = str(client.base_url).rstrip("/")
    assert asyncio.run(upload(url, "docs", files, "tokA", concurrency=2)) == ["one.pdf#0", "two.pdf#0", "two.pdf#1"]
    with pytest.raises(MCPError):
        asyncio.run(upload(url, "docs", files, None, concurrency=2))
    with pytest.raises(ValueError, match="unique"):
        asyncio.run(upload(url, "docs", [files[0], files[0]], "tokA", concurrency=2))
