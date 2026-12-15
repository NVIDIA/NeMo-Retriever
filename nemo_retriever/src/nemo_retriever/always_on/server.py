# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Always-on NeMo Retriever: one resident NRL graph on Ray actors shared by all sessions, one table per store."""

from __future__ import annotations

import asyncio
import base64
import binascii
import hashlib
import hmac
import json
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import Annotated, Literal, Protocol, TypeVar

from fastmcp import FastMCP
from fastmcp.exceptions import ToolError
from fastmcp.server.dependencies import get_http_headers
import lancedb
import numpy as np
import pandas as pd
import pypdfium2 as pdfium
import pyarrow as pa
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, StringConstraints, TypeAdapter, ValidationError, model_validator

from nemo_retriever.always_on.stages import Live, plan_pdf_stages

StoreId = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9_-]{1,64}$")]
R = TypeVar("R")


class TextItem(BaseModel):
    type: Literal["text"]
    text: Annotated[str, StringConstraints(min_length=1, max_length=32_768)]
    key: Annotated[str, StringConstraints(min_length=1, max_length=256)] | None = None


class DocumentItem(BaseModel):
    type: Literal["document"]
    filename: Annotated[str, StringConstraints(min_length=1, max_length=256)]
    data_b64: str


Item = Annotated[TextItem | DocumentItem, Field(discriminator="type")]


class AddRequest(BaseModel):
    items: Annotated[list[Item], Field(min_length=1, max_length=64)]

    @model_validator(mode="after")
    def _distinct_filenames(self) -> AddRequest:
        names = [item.filename for item in self.items if isinstance(item, DocumentItem)]
        if len(names) != len(set(names)):
            raise ValueError("Each document in a request needs its own filename; its pages are keyed filename#i.")
        return self


class AddResponse(BaseModel):
    keys: list[str]


class SearchRequest(BaseModel):
    query: Annotated[str, StringConstraints(min_length=1, max_length=8_192)]
    top_k: Annotated[int, Field(ge=1, le=50)] = 10


class Hit(BaseModel):
    key: str
    text: str
    source: str
    distance: float


class Graph(Protocol):
    """The resident graph: documents run every stage; text uses only the embed stage's actors."""

    passages: Callable[[pd.DataFrame], Awaitable[pd.DataFrame]]
    queries: Callable[[pd.DataFrame], Awaitable[pd.DataFrame]]

    async def run(self, frame: pd.DataFrame) -> pd.DataFrame: ...

    def healthy(self) -> bool: ...


@dataclass(frozen=True)
class Models:
    graph: Graph
    dim: int


@dataclass(frozen=True)
class Settings:
    root: Path
    tokens: dict[str, str]  # bearer token -> owner
    max_inflight: int = 256
    max_request_bytes: int = 256 << 20  # base64 adds a third, so ~190 MB of PDF
    max_inflight_bytes: int = 4 << 30  # bodies held at once, received or being served


def _schema(dim: int) -> pa.Schema:
    return pa.schema(
        [
            ("key", pa.string()),
            ("text", pa.string()),
            ("source", pa.string()),
            ("saved_at", pa.float64()),
            ("vector", pa.list_(pa.float32(), dim)),
        ]
    )


class Stores:
    """One LanceDB directory per owner, one table per store; writes to a store run one at a time."""

    # Each small merge adds a fragment; search slows linearly until the table is compacted.
    COMPACT_EVERY = 100
    # Compaction frees disk only once old versions are pruned; keep a minute for searches still reading them.
    KEEP_VERSIONS_FOR = timedelta(minutes=1)

    def __init__(self, root: Path, dim: int) -> None:
        self._root, self._schema = root, _schema(dim)
        self._locks: dict[tuple[str, str], asyncio.Lock] = {}
        self._writes: dict[tuple[str, str], int] = {}
        self._tables: dict[tuple[str, str], lancedb.table.Table] = {}

    def _db(self, owner: str) -> lancedb.DBConnection:
        return lancedb.connect(self._root / owner)

    async def add(self, owner: str, store: str, rows: list[dict[str, object]]) -> None:
        name = (owner, store)
        rows = list({row["key"]: row for row in rows}.values())  # merge_insert inserts every repeat of a new key
        async with self._locks.setdefault(name, asyncio.Lock()):
            self._writes[name] = self._writes.get(name, 0) + 1
            compact = self._writes[name] % self.COMPACT_EVERY == 0
            await asyncio.to_thread(self._add, owner, store, rows, compact)

    def _table(self, owner: str, store: str, create: bool) -> lancedb.table.Table | None:
        name = (owner, store)
        if name not in self._tables:
            db = self._db(owner)
            if create:
                self._tables[name] = db.create_table(store, schema=self._schema, exist_ok=True)
            elif store in db.list_tables().tables:
                self._tables[name] = db.open_table(store)
        return self._tables.get(name)

    def _add(self, owner: str, store: str, rows: list[dict[str, object]], compact: bool) -> None:
        table = self._table(owner, store, create=True)
        columns = {name: [row[name] for row in rows] for name in ("key", "text", "source", "saved_at")}
        width = self._schema.field("vector").type.list_size
        vectors = np.asarray([row["vector"] for row in rows], dtype=np.float32).reshape(-1)
        columns["vector"] = pa.FixedSizeListArray.from_arrays(pa.array(vectors), width)
        table.merge_insert("key").when_matched_update_all().when_not_matched_insert_all().execute(
            pa.table(columns, schema=self._schema)
        )
        if compact:
            table.optimize(cleanup_older_than=self.KEEP_VERSIONS_FOR)

    async def search(self, owner: str, store: str, vector: np.ndarray, top_k: int) -> list[Hit]:
        return await asyncio.to_thread(self._search, owner, store, vector, top_k)

    def _search(self, owner: str, store: str, vector: np.ndarray, top_k: int) -> list[Hit]:
        table = self._table(owner, store, create=False)
        rows = [] if table is None else table.search(vector).limit(top_k).select(["key", "text", "source"]).to_list()
        return [Hit(distance=row["_distance"], **{k: row[k] for k in ("key", "text", "source")}) for row in rows]

    async def delete(self, owner: str, store: str) -> None:
        name = (owner, store)
        async with self._locks.setdefault(name, asyncio.Lock()):  # an add waits until the table is gone
            self._writes.pop(name, None)
            self._tables.pop(name, None)
            await asyncio.to_thread(self._db(owner).drop_table, store, ignore_missing=True)


def _readable_pdf(item: DocumentItem) -> bytes:
    """Reject unreadable uploads before they take pipeline capacity; the graph would return them as zero rows."""
    try:
        data = base64.b64decode(item.data_b64, validate=True)
        pdfium.PdfDocument(data).close()
    except (binascii.Error, pdfium.PdfiumError) as error:
        raise HTTPException(422, f"{item.filename}: not a readable PDF ({error}).") from None
    return data


def _key(item: TextItem) -> str:
    return item.key or hashlib.sha256(item.text.encode()).hexdigest()[:16]


def _owner(tokens: dict[str, str], authorization: str) -> str | None:
    scheme, _, token = authorization.partition(" ")
    if scheme.lower() != "bearer":
        return None
    return next((name for known, name in tokens.items() if hmac.compare_digest(token, known)), None)


class _Gate:
    """401, 413, and 429 past the byte budget, before any body is read or an MCP session opens. /health is open."""

    def __init__(self, app: Callable[..., Awaitable[None]], tokens: dict[str, str], limit: int, budget: int) -> None:
        self._app, self._tokens, self._limit, self._budget = app, tokens, limit, budget
        self._held = 0

    async def __call__(
        self, scope: dict, receive: Callable[[], Awaitable[dict]], send: Callable[..., Awaitable[None]]
    ) -> None:
        if scope["type"] != "http" or scope["path"] == "/health":
            return await self._app(scope, receive, send)
        headers = dict(scope["headers"])
        if _owner(self._tokens, headers.get(b"authorization", b"").decode("latin-1")) is None:
            return await JSONResponse({"detail": "Missing or unknown bearer token."}, 401)(scope, receive, send)
        too_big = JSONResponse({"detail": f"Request body is over {self._limit} bytes."}, 413)
        length = int(headers.get(b"content-length", 0))  # the HTTP server already rejected a malformed one
        if length > self._limit:
            return await too_big(scope, receive, send)
        held = self._limit if b"transfer-encoding" in headers else length  # a chunked body may grow to the limit
        if self._held + held > self._budget:
            busy = JSONResponse({"detail": "Server is at capacity; retry later."}, 429, {"Retry-After": "1"})
            return await busy(scope, receive, send)
        seen = 0

        async def counted() -> dict:
            nonlocal seen
            message = await receive()
            seen += len(message.get("body", b""))
            if seen > self._limit:
                raise HTTPException(413, too_big.body.decode())
            return message

        self._held += held
        try:
            await self._app(scope, counted, send)
        finally:
            self._held -= held


def create_app(settings: Settings, models: Models) -> FastAPI:
    slots = asyncio.Semaphore(settings.max_inflight)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        async with mcp_app.lifespan(mcp_app):
            yield

    mcp = FastMCP("nemo-retriever")
    mcp_app = mcp.http_app(path="/mcp")
    app = FastAPI(title="NeMo Retriever", lifespan=lifespan)
    app.add_middleware(
        _Gate, tokens=settings.tokens, limit=settings.max_request_bytes, budget=settings.max_inflight_bytes
    )
    stores = Stores(settings.root, models.dim)

    def owner_of(authorization: str) -> str:
        name = _owner(settings.tokens, authorization)
        if name is None:
            raise HTTPException(401, "Missing or unknown bearer token.")
        return name

    def owner(request: Request) -> str:
        return owner_of(request.headers.get("authorization", ""))

    async def admitted(call: Awaitable[R]) -> R:
        # Reject instead of queueing so a full GPU shows up as 429 at once, not as rising latency.
        if slots.locked():
            call.close()
            raise HTTPException(429, "Server is at capacity; retry later.", {"Retry-After": "1"})
        async with slots:
            return await call

    async def embed(texts: list[str], *, query: bool) -> list[np.ndarray]:
        out = await (models.graph.queries if query else models.graph.passages)(pd.DataFrame({"text": texts}))
        return list(out["vector"])

    async def extract(filename: str, data: bytes) -> pd.DataFrame:
        return await models.graph.run(pd.DataFrame([{"bytes": data, "path": filename}]))

    async def add(who: str, store: str, body: AddRequest) -> AddResponse:
        uploads = [item for item in body.items if isinstance(item, DocumentItem)]
        # Decoding and opening up to ~190 MB of PDF would stall every session if it ran on the event loop.
        pdfs = await asyncio.gather(*(asyncio.to_thread(_readable_pdf, item) for item in uploads))
        documents = [(item.filename, data) for item, data in zip(uploads, pdfs)]
        texts = [item for item in body.items if isinstance(item, TextItem)]
        vectors = await embed([item.text for item in texts], query=False) if texts else []
        now = time.time()
        rows: list[dict[str, object]] = [
            {"key": _key(item), "text": item.text, "source": "text", "saved_at": now, "vector": vector}
            for item, vector in zip(texts, vectors)
        ]
        for (filename, _), frame in zip(documents, await asyncio.gather(*(extract(*doc) for doc in documents))):
            rows += [
                {"key": f"{filename}#{i}", "text": str(text), "source": filename, "saved_at": now} | {"vector": vector}
                for i, (text, vector) in enumerate(zip(frame["text"], frame["embedding"]))
                if np.ndim(vector) == 1  # rows the embedder skipped, e.g. empty text, carry None instead of a vector
            ]
        await stores.add(who, store, rows)
        return AddResponse(keys=[str(row["key"]) for row in rows])

    async def search(who: str, store: str, body: SearchRequest) -> list[Hit]:
        (vector,) = await embed([body.query], query=True)
        return await stores.search(who, store, vector, body.top_k)

    @app.post("/v1/stores/{store}/items")
    async def add_route(store: StoreId, body: AddRequest, who: str = Depends(owner)) -> AddResponse:
        return await admitted(add(who, store, body))

    @app.post("/v1/stores/{store}/search")
    async def search_route(store: StoreId, body: SearchRequest, who: str = Depends(owner)) -> list[Hit]:
        return await admitted(search(who, store, body))

    @app.delete("/v1/stores/{store}", status_code=204)
    async def delete_route(store: StoreId, who: str = Depends(owner)) -> None:
        await stores.delete(who, store)

    async def tool(call: Callable[[str, str], Awaitable[R]]) -> R:
        # MCP clients name their store with the X-Store header, so each tool takes only the text or query.
        headers = get_http_headers(include={"authorization"})
        try:
            store = TypeAdapter(StoreId).validate_python(headers.get("x-store", ""))
            return await admitted(call(owner_of(headers.get("authorization", "")), store))
        except ValidationError:
            raise ToolError("Set the X-Store header to a store id of 1-64 letters, digits, '_' or '-'.") from None
        except HTTPException as error:
            raise ToolError(str(error.detail)) from None

    @mcp.tool
    async def save(text: str, key: str | None = None) -> dict[str, str]:
        """Save one self-contained fact. Saving again with the same key replaces it."""
        body = AddRequest(items=[TextItem(type="text", text=text, key=key)])
        response = await tool(lambda who, store: add(who, store, body))
        return {"key": response.keys[0]}

    @mcp.tool(name="search", annotations={"readOnlyHint": True})
    async def search_tool(query: str, top_k: int = 10) -> list[Hit]:
        """Search saved facts for ones relevant to the query, best first. Lower distance is closer."""
        body = SearchRequest(query=query, top_k=max(1, min(top_k, 50)))
        return await tool(lambda who, store: search(who, store, body))

    @app.get("/health")
    async def health() -> JSONResponse:
        ok = models.graph.healthy()
        return JSONResponse({"status": "ok" if ok else "a stage stopped serving"}, 200 if ok else 503)

    app.mount("/", mcp_app)
    return app


def load_models(embed_model: str | None) -> Models:
    """Start one actor pool per stage of the default PDF graph, sized as batch mode sizes it."""
    from nemo_retriever.common.params.models import EmbedParams, ExtractParams
    from nemo_retriever.common.ray_runtime import ensure_local_ray_runtime

    ray = ensure_local_ray_runtime()
    live = Live(ray, plan_pdf_stages(ray, ExtractParams(), EmbedParams(model_name=embed_model)))
    return Models(graph=live, dim=live.embedding_dim(ray))


def main() -> None:
    import argparse

    import uvicorn

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--embed-model", help="HF id of the local embedding model; NRL's default if omitted.")
    parser.add_argument("--tokens", type=Path, required=True, help='JSON file {"<token>": "<owner>"}.')
    parser.add_argument("--max-inflight", type=int, default=256)
    parser.add_argument("--max-request-bytes", type=int, default=Settings.max_request_bytes)
    parser.add_argument("--max-inflight-bytes", type=int, default=Settings.max_inflight_bytes)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()
    settings = Settings(
        root=args.root,
        tokens=json.loads(args.tokens.read_text()),
        max_inflight=args.max_inflight,
        max_request_bytes=args.max_request_bytes,
        max_inflight_bytes=args.max_inflight_bytes,
    )
    models = load_models(args.embed_model)
    # uvicorn's 5 s keep-alive closes connections whose next request the loop has not read yet under load.
    uvicorn.run(create_app(settings, models), host=args.host, port=args.port, timeout_keep_alive=75)


if __name__ == "__main__":
    main()
