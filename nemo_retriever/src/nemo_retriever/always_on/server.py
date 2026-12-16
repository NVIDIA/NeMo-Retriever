# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Always-on NeMo Retriever over REST and MCP: one resident NRL graph for every session, one LanceDB table per store."""

import asyncio
import base64
import binascii
import hashlib
import hmac
import json
import re
import threading
from collections import defaultdict
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Annotated, Literal, Self, TypeVar

import httpx
import lancedb
import numpy as np
import pandas as pd
import pyarrow as pa
import pypdfium2 as pdfium
import typer
import uvicorn
from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastmcp import FastMCP
from fastmcp.server.dependencies import get_http_request
from fastmcp.server.http import StreamableHTTPASGIApp
from lancedb.db import LanceDBConnection
from pydantic import BaseModel, ConfigDict, Field, PositiveInt, StringConstraints, ValidationError, model_validator
from starlette.routing import Route
from starlette.types import Receive, Scope, Send

from nemo_retriever.always_on.stages import Live, plan_pdf_stages
from nemo_retriever.common.params.models import EmbedParams, ExtractParams
from nemo_retriever.common.ray_runtime import ensure_local_ray_runtime

NAME = r"^[A-Za-z0-9_-]{1,64}$"
Name = Annotated[str, StringConstraints(pattern=NAME)]
Key = Annotated[str, StringConstraints(min_length=1, max_length=256)]
Body = Annotated[str, StringConstraints(min_length=1, max_length=32_768)]
Query = Annotated[str, StringConstraints(min_length=1, max_length=8_192)]
Row = tuple[str, str, np.ndarray]
M = TypeVar("M", bound=BaseModel)
PDFIUM = threading.Lock()  # PDFium is not thread-safe, even across documents
COMPACT_EVERY = 100  # each write adds a fragment, and search slows with every fragment until compaction


class Access(BaseModel):
    """Who may call the server, and how much work it admits at once."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    tokens: dict[str, Name] = Field(description="Bearer token to owner. An owner's stores live under root/owner.")
    open_owner: Name | None = Field(None, description="Owner for requests with no Authorization header.")
    max_requests: PositiveInt = Field(256, description="Requests in flight before new ones get 503.")
    max_request_bytes: PositiveInt = Field(256 << 20, description="Largest body: a 190 MB PDF after base64.")
    max_inflight_bytes: PositiveInt = Field(4 << 30, description="Body bytes held at once before new ones get 503.")

    @model_validator(mode="after")
    def _fits(self) -> Self:
        if self.max_request_bytes > self.max_inflight_bytes:
            msg = "max_request_bytes must not exceed max_inflight_bytes, or every large request would get 503."
            raise ValueError(msg)
        return self


class Text(BaseModel):
    type: Literal["text"]
    key: Key
    text: Body


class Pdf(BaseModel):
    type: Literal["pdf"]
    filename: Key  # its pages are saved as filename#0, filename#1, ...
    data_b64: str


class Add(BaseModel):
    items: Annotated[list[Annotated[Text | Pdf, Field(discriminator="type")]], Field(min_length=1, max_length=64)]

    @model_validator(mode="after")
    def _unique(self) -> Self:
        keys = [item.key for item in self.items if isinstance(item, Text)]
        files = [item.filename for item in self.items if isinstance(item, Pdf)]
        pages = tuple(f"{name}#" for name in files)
        if len(keys) != len(set(keys)) or len(files) != len(set(files)) or any(k.startswith(pages) for k in keys):
            msg = "Keys, filenames, and the page keys of a filename must be unique within a request."
            raise ValueError(msg)
        return self


class Search(BaseModel):
    query: Query
    top_k: Annotated[int, Field(ge=1, le=50)] = 10


class Hit(BaseModel):
    key: str
    text: str
    saved_at: str  # ISO 8601, UTC
    seq: int  # the store's write number; when hits disagree, the higher one is newer
    distance: float


@dataclass
class Stores:
    """One LanceDB directory per owner, one table per store. Writes to a table run one at a time."""

    root: Path
    dim: int
    _locks: defaultdict[tuple[str, str], asyncio.Lock] = field(default_factory=lambda: defaultdict(asyncio.Lock))
    _tables: dict[tuple[str, str], lancedb.table.Table] = field(default_factory=dict)

    def _db(self, owner: str) -> LanceDBConnection:
        return LanceDBConnection(self.root / owner)

    def _table(self, owner: str, store: str) -> lancedb.table.Table:
        if (owner, store) not in self._tables:
            vector = pa.list_(pa.float32(), self.dim)
            columns = [("key", pa.string()), ("text", pa.string()), ("saved_at", pa.string()), ("seq", pa.int64())]
            schema = pa.schema([*columns, ("vector", vector)])
            self._tables[owner, store] = self._db(owner).create_table(store, schema=schema, exist_ok=True)
        return self._tables[owner, store]

    def _add(self, owner: str, store: str, rows: list[Row], documents: list[str]) -> None:
        table = self._table(owner, store)
        # LanceDB filters are SQL text with no bound parameters, so the regex literal is quoted SQL-style.
        pages = [f"^{re.escape(name)}#[0-9]+$".replace("'", "''") for name in documents]
        stale = " OR ".join(f"regexp_like(key, '{pattern}')" for pattern in pages)
        if not rows:
            table.delete(stale)
            return
        keys, texts, vectors = zip(*rows, strict=True)
        flat = pa.array(np.asarray(vectors, dtype=np.float32).reshape(-1))
        now = datetime.now(UTC).isoformat(timespec="milliseconds")
        data = pa.table(
            {
                "key": keys,
                "text": texts,
                "saved_at": [now] * len(rows),
                "seq": [table.version] * len(rows),  # grows with every write, under the store's lock
                "vector": pa.FixedSizeListArray.from_arrays(flat, self.dim),
            }
        )
        merge = table.merge_insert("key").when_matched_update_all().when_not_matched_insert_all()
        if stale:  # one write, so a search sees the old document or the new one, never neither or both
            merge = merge.when_not_matched_by_source_delete(stale)
        merge.execute(data)
        if table.version % COMPACT_EVERY == 0:
            table.optimize(cleanup_older_than=timedelta(minutes=1))  # readers keep a minute-old version

    def _search(self, owner: str, store: str, vector: np.ndarray, top_k: int) -> list[Hit]:
        table = self._table(owner, store)
        columns = ["key", "text", "saved_at", "seq", "_distance"]
        found = table.search(vector).select(columns).limit(top_k).to_list()
        return [Hit.model_validate({**row, "distance": row["_distance"]}) for row in found]

    async def add(self, owner: str, store: str, rows: list[Row], documents: list[str]) -> None:
        """Upsert rows by key; each document listed loses its pages that are not in rows."""
        if not rows and not documents:
            return
        async with self._locks[owner, store]:
            await asyncio.to_thread(self._add, owner, store, rows, documents)

    async def search(self, owner: str, store: str, vector: np.ndarray, top_k: int) -> list[Hit]:
        return await asyncio.to_thread(self._search, owner, store, vector, top_k)

    async def delete(self, owner: str, store: str) -> None:
        async with self._locks[owner, store]:
            self._tables.pop((owner, store), None)
            await asyncio.to_thread(self._db(owner).drop_table, store, ignore_missing=True)


def _check_model(root: Path, model: str) -> None:
    """Vectors from different models are not comparable, even at the same width, so a root keeps one model."""
    record = root / "embedder.json"
    if not record.exists():
        root.mkdir(parents=True, exist_ok=True)
        record.write_text(json.dumps({"model": model}))
    elif (saved := json.loads(record.read_text())["model"]) != model:
        msg = f"{root} holds vectors from {saved}, not {model}. Start with that model or a new root."
        raise ValueError(msg)


def _parse(model: type[M], raw: bytes) -> M:
    try:
        return model.model_validate_json(raw)
    except ValidationError as error:
        raise RequestValidationError(error.errors()) from None


def _decode(pdf: Pdf) -> bytes:
    """Reject an unreadable upload before it takes pipeline capacity; the graph would return it as zero rows."""
    try:
        data = base64.b64decode(pdf.data_b64, validate=True)
        with PDFIUM:
            pdfium.PdfDocument(data).close()
    except (binascii.Error, pdfium.PdfiumError) as error:
        raise HTTPException(422, f"{pdf.filename!r}: not a readable PDF ({error}).") from None
    return data


async def _extract(graph: Live, filename: str, data: bytes) -> list[Row]:
    frame = await graph.run(pd.DataFrame({"bytes": [data], "path": [filename]}))
    pages = zip(frame["text"], frame["embedding"], strict=True)
    return [(f"{filename}#{i}", str(text), vector) for i, (text, vector) in enumerate(pages) if np.ndim(vector)]


def _mcp(graph: Live, stores: Stores) -> FastMCP:
    """``save`` and ``search`` keep ``retriever memory serve``'s contract, so an agent can switch by URL alone."""
    mcp = FastMCP("nemo-retriever-always-on")

    def where() -> tuple[str, str]:
        request = get_http_request()
        return request.state.owner, request.path_params["store"]

    @mcp.tool
    async def save(text: Body, key: Key | None = None) -> dict[str, str]:
        """Save one self-contained fact to memory.

        Pass a short stable key, such as INC-4821.assignee, for a fact that can change:
        saving again with the same key replaces the old version.
        Without a key, saving the same text again keeps a single copy of the fact.
        """
        key = key or hashlib.sha256(text.encode()).hexdigest()[:16]
        (vector,) = await graph.embed([text], "passages")
        await stores.add(*where(), [(key, text, vector)], [])
        return {"key": key}

    @mcp.tool
    async def add_pdf(filename: Key, data_b64: str) -> list[str]:
        """Extract a base64 PDF and save each page as filename#0, filename#1, ...; returns the page keys."""
        data = await asyncio.to_thread(_decode, Pdf(type="pdf", filename=filename, data_b64=data_b64))
        rows = await _extract(graph, filename, data)
        await stores.add(*where(), rows, [filename])
        return [key for key, _, _ in rows]

    @mcp.tool(annotations={"readOnlyHint": True})
    async def search(query: Query, top_k: Annotated[int, Field(ge=1)] = 10) -> list[Hit]:
        """Search the saved facts for ones relevant to the query, best first. Lower distance is closer.

        top_k is at most 20. When hits disagree, the one with the later saved_at, then the higher seq, is newer.
        """
        (vector,) = await graph.embed([query], "queries")
        return await stores.search(*where(), vector, min(top_k, 20))

    return mcp


def create_app(graph: Live, root: Path, access: Access) -> FastAPI:
    """The REST and MCP app over ``graph``, with each owner's stores under ``root / owner``.

    Raises ValueError for a ``root`` whose vectors came from another embedding model.
    """
    _check_model(root, graph.model)
    stores = Stores(root, graph.dim)
    mcp = _mcp(graph, stores).http_app(path="/mcp", stateless_http=True, json_response=True)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        async with mcp.lifespan(app):
            # FastMCP creates a new SDK session manager at startup. Its HTTP helper does not
            # expose the SDK's 4 MiB request limit, which would reject larger base64 PDFs.
            (endpoint,) = [
                route.endpoint
                for route in mcp.routes
                if isinstance(route, Route) and isinstance(route.endpoint, StreamableHTTPASGIApp)
            ]
            endpoint.session_manager.asgi_app.max_body_size = access.max_request_bytes
            yield

    app = FastAPI(title="NeMo Retriever, always-on (experimental)", lifespan=lifespan)
    held = active = 0  # body bytes and requests in flight

    def owner(request: Request) -> str:
        header = request.headers.get("authorization")
        if header is None and access.open_owner:
            return access.open_owner
        scheme, _, token = (header or "").partition(" ")
        owners = [name for known, name in access.tokens.items() if hmac.compare_digest(token, known)]
        if scheme.lower() != "bearer" or not owners:
            raise HTTPException(401, "Missing or unknown bearer token.")
        return owners[0]

    def size_of(request: Request) -> int:
        size = int(request.headers.get("content-length", -1))  # the HTTP parser rejects a malformed one
        if size < 0:
            raise HTTPException(411, "Send a Content-Length header.")
        if size > access.max_request_bytes:
            raise HTTPException(413, f"Request body is over {access.max_request_bytes} bytes.")
        return size

    @asynccontextmanager
    async def admitted(size: int) -> AsyncIterator[None]:
        """Admit a request only if it fits; it and its body count against the budget until the reply."""
        nonlocal held, active
        if held + size > access.max_inflight_bytes or active >= access.max_requests:
            raise HTTPException(503, "Server is at capacity; retry later.", {"Retry-After": "1"})
        held, active = held + size, active + 1
        try:
            yield
        finally:
            held, active = held - size, active - 1

    async def body(request: Request, _: Annotated[str, Depends(owner)]) -> AsyncIterator[bytes]:
        async with admitted(size_of(request)):
            yield await request.body()

    async def gated_mcp(scope: Scope, receive: Receive, send: Send) -> None:
        """The REST checks, in the same order, before the MCP app reads anything."""
        request = Request(scope, receive)
        request.state.owner = owner(request)
        if not re.fullmatch(NAME, request.path_params["store"]):
            raise HTTPException(422, f"Store names match {NAME}.")
        async with admitted(size_of(request)):
            await mcp(scope, receive, send)

    @app.post("/v1/stores/{store}/items")
    async def add(store: Name, who: Annotated[str, Depends(owner)], raw: Annotated[bytes, Depends(body)]) -> list[str]:
        items = _parse(Add, raw).items
        texts = [item for item in items if isinstance(item, Text)]
        pdfs = [item for item in items if isinstance(item, Pdf)]
        datas = [await asyncio.to_thread(_decode, pdf) for pdf in pdfs]  # all valid before any takes capacity
        try:
            async with asyncio.TaskGroup() as group:  # one failure cancels the rest, before admission is released
                vectors = group.create_task(graph.embed([text.text for text in texts], "passages"))
                pages = [group.create_task(_extract(graph, p.filename, d)) for p, d in zip(pdfs, datas, strict=True)]
        except* Exception as errors:
            raise errors.exceptions[0] from None
        rows = [(text.key, text.text, vector) for text, vector in zip(texts, vectors.result(), strict=True)]
        rows += [row for task in pages for row in task.result()]
        await stores.add(who, store, rows, [pdf.filename for pdf in pdfs])
        return [key for key, _, _ in rows]

    @app.post("/v1/stores/{store}/search")
    async def search(
        store: Name, who: Annotated[str, Depends(owner)], raw: Annotated[bytes, Depends(body)]
    ) -> list[Hit]:
        query = _parse(Search, raw)
        (vector,) = await graph.embed([query.query], "queries")
        return await stores.search(who, store, vector, query.top_k)

    @app.delete("/v1/stores/{store}", status_code=204)
    async def delete(store: Name, who: Annotated[str, Depends(owner)]) -> None:
        async with admitted(0):
            await stores.delete(who, store)

    @app.get("/health")
    async def health() -> Response:
        return Response(status_code=200 if graph.healthy() else 503)

    app.mount("/v1/stores/{store}", gated_mcp)  # after the routes, so /items and /search match first
    return app


def main(
    root: Path,
    tokens: Path,
    embed_model: str | None = None,
    host: str = "127.0.0.1",
    port: int = 8080,
    max_requests: int = 256,
    max_request_bytes: int = 256 << 20,
    max_inflight_bytes: int = 4 << 30,
    open_owner: str | None = None,
) -> None:
    """Serve stores under ROOT to the bearer tokens in TOKENS, a JSON file of {"<token>": "<owner>"}.

    Past --max-requests in flight, new requests get 503; /health always answers.
    --embed-model is a Hugging Face id; NRL's default if omitted. With --open-owner, requests without an
    Authorization header act as that owner: only for a server that just one private network can reach.
    """
    ensure_local_ray_runtime()
    access = Access(
        tokens=json.loads(tokens.read_text()),
        open_owner=open_owner,
        max_requests=max_requests,
        max_request_bytes=max_request_bytes,
        max_inflight_bytes=max_inflight_bytes,
    )
    graph = Live(plan_pdf_stages(ExtractParams(), EmbedParams(model_name=embed_model)))
    try:
        app = create_app(graph, root, access)
        # uvicorn's 5 s keep-alive drops idle connections whose next request a busy loop has not read yet.
        uvicorn.run(app, host=host, port=port, timeout_keep_alive=75)
    finally:
        graph.close()


async def upload(url: str, store: str, files: list[Path], headers: dict[str, str], concurrency: int) -> list[str]:
    """POST each PDF as its own request, ``concurrency`` at a time, so each is searchable as soon as it finishes."""
    if concurrency < 1:
        msg = "concurrency must be positive."
        raise ValueError(msg)
    limit = asyncio.Semaphore(concurrency)

    async def one(client: httpx.AsyncClient, path: Path) -> list[str]:
        async with limit:  # read each file only when it can be sent, so a large folder is never all in memory
            pdf = {"type": "pdf", "filename": path.name, "data_b64": base64.b64encode(path.read_bytes()).decode()}
            reply = await client.post(f"/v1/stores/{store}/items", json={"items": [pdf]})
        if reply.is_error:
            msg = f"{path}: HTTP {reply.status_code}: {reply.text}"
            raise RuntimeError(msg)
        return reply.json()

    async with httpx.AsyncClient(base_url=url, headers=headers, timeout=None) as client:
        keys = await asyncio.gather(*(one(client, path) for path in files))
    return [key for one_file in keys for key in one_file]


def _headers(token: str | None) -> dict[str, str]:
    return {"authorization": f"Bearer {token}"} if token else {}


Url = Annotated[str, typer.Option(help="Server address.")]
Token = Annotated[str | None, typer.Option(envvar="NRL_ALWAYS_ON_TOKEN", help="Bearer token; none for --open-owner.")]
app = typer.Typer(help="Always-on NeMo Retriever (experimental): resident models shared by every session.")
app.command("serve")(main)


@app.command("add")
def add_cli(
    store: str,
    files: list[Path],
    url: Url = "http://127.0.0.1:8080",
    token: Token = None,
    concurrency: Annotated[int, typer.Option(min=1, help="PDFs in flight at once.")] = 8,
) -> None:
    """Extract and save PDFs into STORE on a running server; prints the saved page keys."""
    for key in asyncio.run(upload(url, store, files, _headers(token), concurrency)):
        typer.echo(key)


@app.command("search")
def search_cli(
    store: str, query: str, url: Url = "http://127.0.0.1:8080", token: Token = None, top_k: int = 10
) -> None:
    """Search STORE on a running server; prints one JSON hit per line, nearest first."""
    reply = httpx.post(
        f"{url}/v1/stores/{store}/search", json={"query": query, "top_k": top_k}, headers=_headers(token)
    )
    reply.raise_for_status()
    for hit in reply.json():
        typer.echo(json.dumps(hit))


if __name__ == "__main__":
    app()
