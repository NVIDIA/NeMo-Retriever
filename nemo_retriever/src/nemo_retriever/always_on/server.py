# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Always-on NeMo Retriever over MCP: one resident NRL graph for every session, one LanceDB table per store."""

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
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Annotated, cast

import lancedb
import numpy as np
import pandas as pd
import pyarrow as pa
import pypdfium2 as pdfium
import typer
import uvicorn
from fastmcp import Client, FastMCP
from fastmcp.client.transports import StreamableHttpTransport
from fastmcp.server.dependencies import get_http_request
from fastmcp.server.http import StreamableHTTPASGIApp
from lancedb.db import LanceDBConnection
from mcp.server.streamable_http_manager import StreamableHTTPSessionManager
from pydantic import BaseModel, ConfigDict, Field, PositiveInt, StringConstraints
from starlette.applications import Starlette
from starlette.exceptions import HTTPException
from starlette.requests import Request
from starlette.responses import PlainTextResponse
from starlette.routing import Mount, Route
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
PDFIUM = threading.Lock()  # PDFium is not thread-safe, even across documents
COMPACT_EVERY = 100  # each write adds a fragment, and search slows with every fragment until compaction


class Access(BaseModel):
    """Who may call the server, and how much work it admits at once."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    tokens: dict[Annotated[str, StringConstraints(min_length=1)], Name] = Field(
        description="Bearer token to owner. An owner's stores live under root/owner."
    )
    open_owner: Name | None = Field(None, description="Owner for requests with no Authorization header.")
    max_request_bytes: PositiveInt = Field(256 << 20, description="Largest body: a 190 MiB PDF after base64.")


class Hit(BaseModel):
    key: str
    text: str
    saved_at: str  # ISO 8601, UTC
    seq: int  # the store's write number; when hits disagree, the higher one is newer
    distance: float


class Stores:
    """One LanceDB directory per owner, one table per store. Writes to a table run one at a time."""

    def __init__(self, root: Path, dim: int) -> None:
        self._root = root
        self._dim = dim
        self._locks: defaultdict[tuple[str, str], asyncio.Lock] = defaultdict(asyncio.Lock)
        self._tables: dict[tuple[str, str], lancedb.table.Table] = {}

    def _table(self, owner: str, store: str) -> lancedb.table.Table:
        if (owner, store) not in self._tables:
            fields = [("key", pa.string()), ("text", pa.string()), ("saved_at", pa.string()), ("seq", pa.int64())]
            schema = pa.schema([*fields, ("vector", pa.list_(pa.float32(), self._dim))])
            db = LanceDBConnection(self._root / owner)
            self._tables[owner, store] = db.create_table(store, schema=schema, exist_ok=True)
        return self._tables[owner, store]

    def _write(self, owner: str, store: str, rows: list[Row], document: str | None) -> None:
        table = self._table(owner, store)
        keys, texts, vectors = zip(*rows, strict=True)
        now = datetime.now(UTC).isoformat(timespec="milliseconds")
        data = pa.table({
            "key": keys,
            "text": texts,
            "saved_at": [now] * len(rows),
            "seq": [table.version] * len(rows),  # grows with every write, under the store's lock
            "vector": pa.FixedSizeListArray.from_arrays(np.asarray(vectors, dtype=np.float32).reshape(-1), self._dim),
        })  # fmt: skip
        merge = table.merge_insert("key").when_matched_update_all().when_not_matched_insert_all()
        if document:  # in the same write, so a search sees the old document or the new one, never neither or both
            # LanceDB filters are SQL text with no bound parameters, so the regex literal is quoted SQL-style.
            pages = f"^{re.escape(document)}#[0-9]+$".replace("'", "''")
            merge = merge.when_not_matched_by_source_delete(f"regexp_like(key, '{pages}')")
        merge.execute(data)
        if table.version % COMPACT_EVERY == 0:
            table.optimize(cleanup_older_than=timedelta(minutes=1))  # readers keep a minute-old version

    async def write(self, owner: str, store: str, rows: list[Row], document: str | None = None) -> list[str]:
        """Upsert rows by key and return their keys; a ``document`` also loses its rows that are not in ``rows``."""
        async with self._locks[owner, store]:
            await asyncio.to_thread(self._write, owner, store, rows, document)
        return [key for key, _, _ in rows]

    def _search(self, owner: str, store: str, vector: np.ndarray, top_k: int) -> list[dict[str, object]]:
        if (owner, store) not in self._tables and not (self._root / owner / f"{store}.lance").exists():
            return []  # a search must not create the store
        query = self._table(owner, store).search(vector).select(["key", "text", "saved_at", "seq", "_distance"])
        return query.limit(top_k).to_list()

    async def search(self, owner: str, store: str, vector: np.ndarray, top_k: int) -> list[Hit]:
        """The ``top_k`` rows nearest ``vector``, nearest first."""
        found = await asyncio.to_thread(self._search, owner, store, vector, top_k)
        return [Hit.model_validate({**row, "distance": row["_distance"]}) for row in found]


def _decode(filename: str, data_b64: str) -> bytes:
    """Reject an unreadable upload before it takes pipeline capacity; the graph would return it as zero rows."""
    try:
        data = base64.b64decode(data_b64, validate=True)
        with PDFIUM:
            pdfium.PdfDocument(data).close()
    except (binascii.Error, pdfium.PdfiumError) as error:
        msg = f"{filename!r}: not a readable PDF ({error})."
        raise ValueError(msg) from None
    return data


def _whole(vector: np.ndarray | None, what: str) -> np.ndarray:
    """Reject rather than truncate, as ``retriever memory serve`` does, so no saved detail is unsearchable."""
    if vector is None:
        msg = f"The {what} is longer than the embedding model's input limit. Use a shorter {what}."
        raise ValueError(msg)
    return vector


def _check_model(root: Path, model: str) -> None:
    """Vectors from different models are not comparable, even at the same width, so a root keeps one model."""
    record = root / "embedder.json"
    root.mkdir(parents=True, exist_ok=True)
    saved = json.loads(record.read_text())["model"] if record.exists() else model
    if saved != model:
        msg = f"{root} holds vectors from {saved}, not {model}. Start with that model or a new root."
        raise ValueError(msg)
    if not record.exists():
        record.write_text(json.dumps({"model": model}))


def _mcp(graph: Live, stores: Stores, pdfs: bool) -> FastMCP:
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
        await stores.write(*where(), [(key, text, _whole(vector, "text"))])
        return {"key": key}

    async def add_pdf(filename: Key, data_b64: str) -> list[str]:
        """Extract a base64 PDF and save each extracted element (page text, table, chart, ...) as filename#0,
        filename#1, ...; returns those row keys.

        Uploading the same filename again replaces every row of the earlier upload.
        """
        data = await asyncio.to_thread(_decode, filename, data_b64)
        frame = await graph.run(pd.DataFrame({"bytes": [data], "path": [filename]}))
        pages = enumerate(zip(frame["text"], frame["embedding"], strict=True))
        rows = [(f"{filename}#{i}", str(text), vector) for i, (text, vector) in pages if np.ndim(vector)]
        if not rows:  # keep the earlier upload rather than replace it with nothing
            msg = f"{filename!r}: no page could be extracted and embedded."
            raise ValueError(msg)
        return await stores.write(*where(), rows, filename)

    if pdfs:
        mcp.tool(add_pdf)

    @mcp.tool(annotations={"readOnlyHint": True})
    async def search(query: Query, top_k: int = 10) -> list[Hit]:
        """Search the saved facts for ones relevant to the query, best first. Lower distance is closer.

        top_k is clamped to 1-20. When hits disagree, the one with the later saved_at, then the higher seq, is newer.
        """
        (vector,) = await graph.embed([query], "queries")
        return await stores.search(*where(), _whole(vector, "query"), max(1, min(top_k, 20)))

    return mcp


def create_app(graph: Live, root: Path, access: Access, pdfs: bool = True) -> Starlette:
    """An MCP server per store at ``/v1/stores/{store}/mcp``, with each owner's stores under ``root / owner``.

    Without ``pdfs``, the server offers only ``save`` and ``search``.

    Raises ValueError for a ``root`` whose vectors came from another embedding model.
    """
    _check_model(root, graph.model)
    mcp = _mcp(graph, Stores(root, graph.dim), pdfs).http_app(path="/mcp", stateless_http=True, json_response=True)

    @asynccontextmanager
    async def lifespan(app: Starlette) -> AsyncIterator[None]:
        async with mcp.lifespan(app):
            # FastMCP creates the SDK's session manager at startup and does not expose its 4 MiB request limit,
            # which would reject larger base64 PDFs.
            (endpoint,) = [
                r.endpoint for r in mcp.routes if isinstance(r, Route) and isinstance(r.endpoint, StreamableHTTPASGIApp)
            ]
            cast("StreamableHTTPSessionManager", endpoint.session_manager).asgi_app.max_body_size = (
                access.max_request_bytes
            )
            yield

    async def gated(scope: Scope, receive: Receive, send: Send) -> None:
        """Authenticate and admit a request before the MCP app reads its body."""
        request = Request(scope, receive)
        header = request.headers.get("authorization")
        owner = access.open_owner if header is None else _bearer(access.tokens, header)
        # A POST must say how big it is; the HTTP parser rejects a malformed Content-Length.
        size = int(request.headers.get("content-length", -1 if request.method == "POST" else 0))
        if owner is None:
            raise HTTPException(401, "Missing or unknown bearer token.")
        if not re.fullmatch(NAME, request.path_params["store"]):
            raise HTTPException(422, f"Store names match {NAME}.")
        if not 0 <= size <= access.max_request_bytes:
            raise HTTPException(413, f"Send a Content-Length of at most {access.max_request_bytes} bytes.")
        request.state.owner = owner
        await mcp(scope, receive, send)

    async def health(_: Request) -> PlainTextResponse:
        return PlainTextResponse("ok")

    return Starlette(routes=[Route("/health", health), Mount("/v1/stores/{store}", gated)], lifespan=lifespan)


def _bearer(tokens: dict[str, str], header: str) -> str | None:
    scheme, _, token = header.partition(" ")
    owners = [name for known, name in tokens.items() if hmac.compare_digest(token.encode(), known.encode())]
    return owners[0] if scheme.lower() == "bearer" and owners else None


app = typer.Typer(help="Always-on NeMo Retriever (experimental): resident models shared by every session.")


@app.command("serve")
def main(  # noqa: PLR0913, PLR0917  # one parameter per CLI option
    root: Path,
    tokens: Path,
    embed_model: str | None = None,
    host: str = "127.0.0.1",
    port: int = 8080,
    max_requests: Annotated[int, typer.Option(min=1)] = 256,
    max_request_bytes: int = 256 << 20,
    open_owner: str | None = None,
    text_only: bool = False,
) -> None:
    """Serve stores under ROOT to the bearer tokens in TOKENS, a JSON file of {"<token>": "<owner>"}.

    Past --max-requests connections and requests in flight, new ones get 503. --embed-model is a Hugging Face id;
    NRL's default if omitted. With --open-owner, requests without an Authorization header act as that owner: only
    for a server that just one private network can reach. --text-only loads only the embedder and serves save and
    search, without add_pdf.
    """
    ensure_local_ray_runtime()
    owners = json.loads(tokens.read_text())
    access = Access(tokens=owners, open_owner=open_owner, max_request_bytes=max_request_bytes)
    plans = plan_pdf_stages(ExtractParams(), EmbedParams(model_name=embed_model))
    graph = Live(plans[-1:] if text_only else plans)  # the last stage is the embedder
    try:
        # uvicorn's 5 s keep-alive drops idle connections whose next request a busy loop has not read yet.
        app_ = create_app(graph, root, access, pdfs=not text_only)
        uvicorn.run(app_, host=host, port=port, timeout_keep_alive=75, limit_concurrency=max_requests)
    finally:
        graph.close()


async def upload(url: str, store: str, files: list[Path], token: str | None, concurrency: int) -> list[str]:
    """Add each PDF with its own ``add_pdf`` call, ``concurrency`` at a time; returns the row keys."""
    if concurrency < 1 or len({path.name for path in files}) < len(files):
        msg = "concurrency must be positive, and the files' names unique: a store keys rows by filename."
        raise ValueError(msg)
    limit = asyncio.Semaphore(concurrency)
    headers = {"authorization": f"Bearer {token}"} if token else {}

    async def one(client: Client, path: Path) -> list[str]:
        async with limit:  # read each file only when it can be sent, so a large folder is never all in memory
            pdf = base64.b64encode(path.read_bytes()).decode()  # noqa: ASYNC240  # small next to the upload
            result = await client.call_tool("add_pdf", {"filename": path.name, "data_b64": pdf})
        return cast("dict[str, list[str]]", result.structured_content)["result"]

    transport = StreamableHttpTransport(f"{url.rstrip('/')}/v1/stores/{store}/mcp", headers=headers)
    async with Client(transport, timeout=3600) as client:  # a large PDF on a busy server outlasts the 300 s default
        keys = await asyncio.gather(*(one(client, path) for path in files))
    return [key for file_keys in keys for key in file_keys]


@app.command("add")
def add_cli(
    store: str,
    files: list[Path],
    url: Annotated[str, typer.Option(help="Server address.")] = "http://127.0.0.1:8080",
    token: Annotated[str | None, typer.Option(envvar="NRL_ALWAYS_ON_TOKEN", help="None for --open-owner.")] = None,
    concurrency: Annotated[int, typer.Option(min=1, help="PDFs in flight at once.")] = 8,
) -> None:
    """Extract and save PDFs into STORE on a running server; prints the saved row keys."""
    for key in asyncio.run(upload(url, store, files, token, concurrency)):
        typer.echo(key)


if __name__ == "__main__":
    app()
