# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Always-on NeMo Retriever over HTTP: one resident NRL graph for every session, one LanceDB table per store."""

import asyncio
import base64
import binascii
import hmac
import json
from collections import defaultdict
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from datetime import timedelta
from pathlib import Path
from typing import Annotated, Literal, Self, TypeVar

import lancedb
import numpy as np
import pandas as pd
import pyarrow as pa
import pypdfium2 as pdfium
import typer
import uvicorn
from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from lancedb.db import LanceDBConnection
from pydantic import BaseModel, Field, StringConstraints, ValidationError, model_validator

from nemo_retriever.always_on.stages import Live, plan_pdf_stages
from nemo_retriever.common.params.models import EmbedParams, ExtractParams
from nemo_retriever.common.ray_runtime import ensure_local_ray_runtime

Name = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9_-]{1,64}$")]
Key = Annotated[str, StringConstraints(min_length=1, max_length=256)]
Row = tuple[str, str, np.ndarray]
M = TypeVar("M", bound=BaseModel)
COMPACT_EVERY = 100  # each write adds a fragment, and search slows with every fragment until compaction


class Text(BaseModel):
    type: Literal["text"]
    key: Key
    text: Annotated[str, StringConstraints(min_length=1, max_length=32_768)]


class Pdf(BaseModel):
    type: Literal["pdf"]
    filename: Key  # its pages are saved as filename#0, filename#1, ...
    data_b64: str


class Add(BaseModel):
    items: Annotated[list[Annotated[Text | Pdf, Field(discriminator="type")]], Field(min_length=1, max_length=64)]

    @model_validator(mode="after")
    def _unique(self) -> Self:
        names = [item.key if isinstance(item, Text) else item.filename for item in self.items]
        if len(names) != len(set(names)):
            msg = "Keys and filenames must be unique within a request."
            raise ValueError(msg)
        return self


class Search(BaseModel):
    query: Annotated[str, StringConstraints(min_length=1, max_length=8_192)]
    top_k: Annotated[int, Field(ge=1, le=50)] = 10


class Hit(BaseModel):
    key: str
    text: str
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
            schema = pa.schema([("key", pa.string()), ("text", pa.string()), ("vector", vector)])
            self._tables[owner, store] = self._db(owner).create_table(store, schema=schema, exist_ok=True)
        return self._tables[owner, store]

    def _add(self, owner: str, store: str, rows: list[Row]) -> None:
        keys, texts, vectors = zip(*rows, strict=True)
        flat = pa.array(np.asarray(vectors, dtype=np.float32).reshape(-1))
        data = pa.table({"key": keys, "text": texts, "vector": pa.FixedSizeListArray.from_arrays(flat, self.dim)})
        table = self._table(owner, store)
        table.merge_insert("key").when_matched_update_all().when_not_matched_insert_all().execute(data)
        if table.version % COMPACT_EVERY == 0:
            table.optimize(cleanup_older_than=timedelta(minutes=1))  # readers keep a minute-old version

    def _search(self, owner: str, store: str, vector: np.ndarray, top_k: int) -> list[Hit]:
        found = self._table(owner, store).search(vector).limit(top_k).select(["key", "text", "_distance"]).to_list()
        return [Hit(key=row["key"], text=row["text"], distance=row["_distance"]) for row in found]

    async def add(self, owner: str, store: str, rows: list[Row]) -> None:
        async with self._locks[owner, store]:
            await asyncio.to_thread(self._add, owner, store, rows)

    async def search(self, owner: str, store: str, vector: np.ndarray, top_k: int) -> list[Hit]:
        return await asyncio.to_thread(self._search, owner, store, vector, top_k)

    async def delete(self, owner: str, store: str) -> None:
        async with self._locks[owner, store]:
            self._tables.pop((owner, store), None)
            await asyncio.to_thread(self._db(owner).drop_table, store, ignore_missing=True)


def _parse(model: type[M], raw: bytes) -> M:
    try:
        return model.model_validate_json(raw)
    except ValidationError as error:
        raise RequestValidationError(error.errors()) from None


def _decode(pdf: Pdf) -> bytes:
    """Reject an unreadable upload before it takes pipeline capacity; the graph would return it as zero rows."""
    try:
        data = base64.b64decode(pdf.data_b64, validate=True)
        pdfium.PdfDocument(data).close()
    except (binascii.Error, pdfium.PdfiumError) as error:
        raise HTTPException(422, f"{pdf.filename}: not a readable PDF ({error}).") from None
    return data


def _pages(pdf: Pdf, frame: pd.DataFrame) -> list[Row]:
    pages = zip(frame["text"], frame["embedding"], strict=True)
    return [(f"{pdf.filename}#{i}", str(text), vector) for i, (text, vector) in enumerate(pages) if np.ndim(vector)]


def create_app(
    graph: Live,
    root: Path,
    tokens: dict[str, str],  # bearer token -> owner
    max_request_bytes: int = 256 << 20,  # a 190 MB PDF after base64
    max_inflight_bytes: int = 4 << 30,
    max_requests: int = 256,
) -> FastAPI:
    if max_request_bytes > max_inflight_bytes:
        msg = "max_request_bytes must not exceed max_inflight_bytes, or every large request would get 503."
        raise ValueError(msg)
    app = FastAPI(title="NeMo Retriever, always-on (experimental)")
    stores = Stores(root, graph.dim)
    held = active = 0  # body bytes and requests in flight

    def owner(request: Request) -> str:
        scheme, _, token = request.headers.get("authorization", "").partition(" ")
        owners = [name for known, name in tokens.items() if hmac.compare_digest(token, known)]
        if scheme.lower() != "bearer" or not owners:
            raise HTTPException(401, "Missing or unknown bearer token.")
        return owners[0]

    async def body(request: Request, _: Annotated[str, Depends(owner)]) -> AsyncIterator[bytes]:
        """Read only after the token checks out and the body fits; it counts against the budget until the reply."""
        nonlocal held, active
        size = int(request.headers.get("content-length", -1))  # the HTTP parser rejects a malformed one
        if size < 0:
            raise HTTPException(411, "Send a Content-Length header.")
        if size > max_request_bytes:
            raise HTTPException(413, f"Request body is over {max_request_bytes} bytes.")
        if held + size > max_inflight_bytes or active >= max_requests:
            raise HTTPException(503, "Server is at capacity; retry later.", {"Retry-After": "1"})
        held, active = held + size, active + 1
        try:
            yield await request.body()
        finally:
            held, active = held - size, active - 1

    @app.post("/v1/stores/{store}/items")
    async def add(store: Name, who: Annotated[str, Depends(owner)], raw: Annotated[bytes, Depends(body)]) -> list[str]:
        items = _parse(Add, raw).items
        texts = [item for item in items if isinstance(item, Text)]
        pdfs = [item for item in items if isinstance(item, Pdf)]
        data = await asyncio.gather(*(asyncio.to_thread(_decode, pdf) for pdf in pdfs))
        frames = [pd.DataFrame({"bytes": [one], "path": [pdf.filename]}) for pdf, one in zip(pdfs, data, strict=True)]
        vectors, extracted = await asyncio.gather(
            graph.embed([text.text for text in texts], "passages"), asyncio.gather(*map(graph.run, frames))
        )
        rows = [(text.key, text.text, vector) for text, vector in zip(texts, vectors, strict=True)]
        rows += [row for pdf, frame in zip(pdfs, extracted, strict=True) for row in _pages(pdf, frame)]
        if rows:
            await stores.add(who, store, rows)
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
        await stores.delete(who, store)

    @app.get("/health")
    async def health() -> Response:
        return Response(status_code=200 if graph.healthy() else 503)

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
) -> None:
    """Serve stores under ROOT to the bearer tokens in TOKENS, a JSON file of {"<token>": "<owner>"}.

    Past --max-requests in flight, new requests get 503; /health always answers.
    --embed-model is a Hugging Face id; NRL's default if omitted.
    """
    ensure_local_ray_runtime()
    graph = Live(plan_pdf_stages(ExtractParams(), EmbedParams(model_name=embed_model)))
    app = create_app(graph, root, json.loads(tokens.read_text()), max_request_bytes, max_inflight_bytes, max_requests)
    # uvicorn's 5 s keep-alive drops idle connections whose next request a busy loop has not read yet.
    uvicorn.run(app, host=host, port=port, timeout_keep_alive=75)


if __name__ == "__main__":
    typer.run(main)
