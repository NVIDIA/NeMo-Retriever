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

from nemo_retriever.always_on.server import Models, Settings, create_app

DIM = 64


def _vec(text: str) -> list[float]:
    v = np.zeros(DIM, dtype=np.float32)
    for word in text.lower().split():
        v[int(hashlib.md5(word.encode()).hexdigest(), 16) % DIM] += 1.0
    return (v / (np.linalg.norm(v) or 1.0)).tolist()


class FakeGraph:
    async def passages(self, frame: pd.DataFrame) -> pd.DataFrame:
        return frame.assign(vector=[_vec(t) for t in frame["text"]])

    queries = passages

    async def run(self, frame: pd.DataFrame) -> pd.DataFrame:
        texts = [f"page {i}" for i in range(len(pdfium.PdfDocument(frame["bytes"][0])))]
        return pd.DataFrame({"text": texts, "embedding": [_vec(t) for t in texts]})

    def healthy(self) -> bool:
        return True


def _pdf(pages: int) -> str:
    doc = pdfium.PdfDocument.new()
    for _ in range(pages):
        doc.new_page(200, 200)
    out = io.BytesIO()
    doc.save(out)
    return base64.b64encode(out.getvalue()).decode()


@pytest.fixture
def serve(tmp_path: Path):
    running = []

    def start(max_inflight: int = 256, max_request_bytes: int = 1 << 20, max_inflight_bytes: int = 4 << 20) -> str:
        settings = Settings(
            root=tmp_path,
            tokens={"tokA": "alice", "tokB": "bob"},
            max_inflight=max_inflight,
            max_request_bytes=max_request_bytes,
            max_inflight_bytes=max_inflight_bytes,
        )
        app = create_app(settings, Models(graph=FakeGraph(), dim=DIM))
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
        thread = threading.Thread(target=server.run, daemon=True)
        thread.start()
        running.append((server, thread))
        while not server.started:
            time.sleep(0.01)
        return f"http://127.0.0.1:{port}"

    yield start
    for server, thread in running:
        server.should_exit = True
        thread.join(5)


A, B = {"authorization": "Bearer tokA"}, {"authorization": "Bearer tokB"}


def test_rest_isolation_upsert_documents_delete(serve):
    url = serve()
    with httpx.Client(base_url=url) as c:
        add = c.post(
            "/v1/stores/s1/items",
            headers=A,
            json={
                "items": [
                    {"type": "text", "text": "the cat sat on the mat"},
                    {"type": "text", "text": "invoice 42 due friday", "key": "inv42"},
                    {
                        "type": "document",
                        "filename": "a.pdf",
                        "data_b64": _pdf(2),
                    },
                ]
            },
        )
        assert add.status_code == 200 and add.json()["keys"][1:] == ["inv42", "a.pdf#0", "a.pdf#1"]
        c.post("/v1/stores/s2/items", headers=A, json={"items": [{"type": "text", "text": "dogs bark at night"}]})
        c.post("/v1/stores/s1/items", headers=B, json={"items": [{"type": "text", "text": "bob secret cat"}]})

        hits = c.post("/v1/stores/s1/search", headers=A, json={"query": "cat mat"}).json()
        assert hits[0]["text"] == "the cat sat on the mat" and all("bob" not in h["text"] for h in hits)

        c.post(
            "/v1/stores/s1/items",
            headers=A,
            json={"items": [{"type": "text", "text": "invoice 42 paid", "key": "inv42"}]},
        )
        texts = [h["text"] for h in c.post("/v1/stores/s1/search", headers=A, json={"query": "invoice 42"}).json()]
        assert "invoice 42 paid" in texts and "invoice 42 due friday" not in texts

        twice = [{"type": "text", "text": t, "key": "dup"} for t in ("first draft", "second draft")]
        c.post("/v1/stores/s4/items", headers=A, json={"items": twice})
        hits = c.post("/v1/stores/s4/search", headers=A, json={"query": "draft"}).json()
        assert [h["text"] for h in hits] == ["second draft"]

        assert c.post("/v1/stores/s1/search", json={"query": "x"}).status_code == 401
        assert c.get("/health").json() == {"status": "ok"}
        assert (
            c.post("/v1/stores/s1/items", headers=A, json={"items": [{"type": "pdf", "text": "x"}]}).status_code == 422
        )
        truncated = base64.b64encode(base64.b64decode(_pdf(2))[:150]).decode()
        bad = c.post(
            "/v1/stores/s3/items",
            headers=A,
            json={
                "items": [
                    {"type": "text", "text": "not saved"},
                    {"type": "document", "filename": "cut.pdf", "data_b64": truncated},
                ]
            },
        )
        assert bad.status_code == 422 and "cut.pdf" in bad.json()["detail"]
        same_name = [{"type": "document", "filename": "a.pdf", "data_b64": _pdf(1)}] * 2
        assert c.post("/v1/stores/s3/items", headers=A, json={"items": same_name}).status_code == 422
        assert c.post("/v1/stores/s3/search", headers=A, json={"query": "not saved"}).json() == []
        assert c.post("/v1/stores/bad%2Fname/search", headers=A, json={"query": "x"}).status_code in (404, 422)

        assert c.delete("/v1/stores/s1", headers=A).status_code == 204
        assert c.post("/v1/stores/s1/search", headers=A, json={"query": "cat"}).json() == []
        assert [h["text"] for h in c.post("/v1/stores/s1/search", headers=B, json={"query": "cat"}).json()] == [
            "bob secret cat"
        ]


def test_overload_is_429_not_queueing(serve):
    url = serve(max_inflight=4)

    async def burst():
        async with httpx.AsyncClient(base_url=url) as c:
            return await asyncio.gather(
                *(c.post("/v1/stores/s1/search", headers=A, json={"query": "x"}) for _ in range(50))
            )

    codes = [r.status_code for r in asyncio.run(burst())]
    assert set(codes) == {200, 429} and codes.count(200) >= 4


def test_oversized_body_is_413_with_or_without_content_length(serve):
    url = serve(max_request_bytes=8192)
    body = json.dumps({"items": [{"type": "document", "filename": "big.pdf", "data_b64": _pdf(80)}]}).encode()
    assert len(body) > 8192
    headers = A | {"content-type": "application/json"}
    with httpx.Client(base_url=url) as c:
        assert c.post("/v1/stores/s1/items", headers=headers, content=body).status_code == 413
        unknown = {"authorization": "Bearer nope", "content-type": "application/json"}
        assert c.post("/v1/stores/s1/items", headers=unknown, content=body).status_code == 401
        chunked = c.post("/v1/stores/s1/items", headers=headers, content=iter([body[:3000], body[3000:]]))
        assert chunked.status_code == 413
        assert c.post("/v1/stores/s1/search", headers=A, json={"query": "x"}).status_code == 200
    half = json.dumps({"items": [{"type": "document", "filename": "mid.pdf", "data_b64": _pdf(40)}]}).encode()
    assert 4096 < len(half) <= 8192
    tight = serve(max_request_bytes=8192, max_inflight_bytes=4096)
    assert httpx.post(f"{tight}/v1/stores/s1/items", headers=headers, content=half).status_code == 429


def test_mcp_save_search_isolation(serve):
    url = serve()

    def client(token, store):
        headers = {"Authorization": f"Bearer {token}", "X-Store": store}
        return Client(StreamableHttpTransport(f"{url}/mcp", headers=headers))

    async def main():
        async with client("tokA", "chat1") as c:
            assert sorted(t.name for t in await c.list_tools()) == ["save", "search"]
            await c.call_tool("save", {"text": "INC-4821 assignee is Dana", "key": "INC-4821.assignee"})
            await c.call_tool("save", {"text": "INC-4821 assignee is Lee", "key": "INC-4821.assignee"})
            hits = (await c.call_tool("search", {"query": "INC-4821 assignee"})).structured_content["result"]
            assert [h["text"] for h in hits] == ["INC-4821 assignee is Lee"]
        async with client("tokA", "chat2") as c:
            assert (await c.call_tool("search", {"query": "INC-4821"})).structured_content["result"] == []

    asyncio.run(main())
    refused = httpx.post(f"{url}/mcp", headers={"authorization": "Bearer nope"}, json={})
    assert refused.status_code == 401  # before an MCP session opens
