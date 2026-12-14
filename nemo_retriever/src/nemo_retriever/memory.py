# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Agent memory: save short facts and search them, served to agents over MCP.

NRL embeds each fact, and one LanceDB table stores its key, text, save time, save number, and vector.
Saving with a key that is already stored replaces that fact.
"""

from __future__ import annotations

import asyncio
import contextlib
import functools
import hashlib
import signal
import threading
from collections.abc import Callable
from datetime import datetime, timezone
from typing import TYPE_CHECKING, TypedDict, TypeVar

import lancedb
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import typer

from nemo_retriever.common.params import EmbedParams

if TYPE_CHECKING:
    from fastmcp import FastMCP

TABLE = "memory"
MAX_TOP_K = 20
SAVE_TIMEOUT_S = 45.0
SEARCH_TIMEOUT_S = 30.0
EMBED_REQUEST_TIMEOUT_S = 20.0
COMPACT_EVERY = 100  # each save adds a LanceDB fragment; compacting keeps search from scanning thousands of them
QUERY_MAX_TOKENS = 8192  # the fact budget, so a long query is embedded whole rather than split at 128 tokens

Embed = Callable[[str], list[float]]
R = TypeVar("R")


class Hit(TypedDict):
    key: str
    text: str
    saved_at: str  # ISO 8601, UTC, millisecond precision
    seq: int  # number of the save that wrote this fact, counting every save to this memory from 1
    distance: float


class Memory:
    """Facts in one LanceDB table at ``uri``. ``passage`` embeds saved text and ``query`` embeds searches.

    ``close`` releases what the embedders hold. Calling ``close()`` or leaving a ``with`` block runs it.
    """

    def __init__(self, uri: str, passage: Embed, query: Embed, close: Callable[[], None] = lambda: None) -> None:
        self._passage, self._query, self.close = passage, query, close
        self._lock = threading.Lock()
        dim = len(passage("warm up"))  # loads the model now, so a ready server has a loaded model
        query("warm up")
        schema = pa.schema(
            [
                ("key", pa.string()),
                ("text", pa.string()),
                ("saved_at", pa.string()),
                ("seq", pa.int64()),
                ("vector", pa.list_(pa.float32(), dim)),
            ]
        )
        # Raises ValueError when the stored table was written with a model of another dimension.
        self._table = lancedb.connect(uri).create_table(TABLE, schema=schema, exist_ok=True)
        self._seq = int(pc.max(self._table.to_lance().to_table(columns=["seq"])["seq"]).as_py() or 0)

    def __enter__(self) -> Memory:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def save(self, text: str, key: str | None = None) -> str:
        """Store ``text`` under ``key`` and return the key. Without a key, the key is a hash of the text."""
        key = key or hashlib.sha256(text.encode()).hexdigest()[:16]
        vector = self._passage(text)
        with self._lock:
            self._seq += 1
            row = {
                "key": key,
                "text": text,
                "saved_at": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
                "seq": self._seq,
                "vector": vector,
            }
            data = pa.Table.from_pylist([row], schema=self._table.schema)
            self._table.merge_insert("key").when_matched_update_all().when_not_matched_insert_all().execute(data)
            if self._seq % COMPACT_EVERY == 0:
                self._table.optimize()
        return key

    def search(self, query: str, top_k: int = 10) -> list[Hit]:
        """Return the ``top_k`` facts closest to ``query``, closest first."""
        rows = self._table.search(self._query(query)).limit(top_k).to_list()
        return [
            Hit(key=r["key"], text=r["text"], saved_at=r["saved_at"], seq=r["seq"], distance=r["_distance"])
            for r in rows
        ]


def nrl_embedder(params: EmbedParams, lock: threading.Lock) -> Embed:
    """Embed one text with the NRL embed operator, which uses the local GPU model or the hosted endpoint."""
    from nemo_retriever.common.vdb.records import embedding_vector
    from nemo_retriever.operators.embed.operators import _BatchEmbedActor

    operator = _BatchEmbedActor(params=params)

    def embed(text: str) -> list[float]:
        with lock:
            out = operator(pd.DataFrame({params.text_column: [text]}))
        if len(out) != 1:  # the operator splits text over the model's input limit; one part would drop the rest
            raise ValueError(f"The text is too long to embed whole ({len(out)} parts). Use a shorter text.")
        vector = embedding_vector(out[params.output_column].iloc[0])
        if not vector:
            raise RuntimeError("The embedding model returned no vector. Check the model or endpoint and its logs.")
        return [float(v) for v in vector]

    return embed


def open_memory(uri: str, params: EmbedParams) -> Memory:
    """Open the memory at ``uri``, embedding on this machine's GPU when it has one, else at the hosted endpoint.

    Args:
        uri: LanceDB directory or URI that stores the facts.
        params: Embedding model and endpoint. The API key defaults to ``NVIDIA_API_KEY``.

    Returns:
        A ready memory. Close it, or use it in a ``with`` block, to unload the local model.

    Raises:
        ValueError: The stored facts were embedded with a model of another dimension.
        RuntimeError: The hosted endpoint needs an API key, or the model returned no vector.
    """
    from nemo_retriever.common.remote_auth import resolve_remote_api_key
    from nemo_retriever.models.inference.shared import build_embed_kwargs
    from nemo_retriever.models.warmup_registry import get_warmed_model, warm_local_models
    from nemo_retriever.operators.embed.gpu_operator import _BatchEmbedActor as GPUEmbedActor
    from nemo_retriever.operators.embed.operators import _BatchEmbedActor

    update: dict[str, object] = {"api_key": resolve_remote_api_key(params.api_key)}
    if "query_max_length" not in params.model_fields_set:
        update["query_max_length"] = QUERY_MAX_TOKENS
    params = params.model_copy(update=update)
    close: Callable[[], None] = lambda: None
    if _BatchEmbedActor.resolve_operator_class(operator_kwargs={"params": params}) is GPUEmbedActor:
        warm_local_models({"stages": [], "embed": build_embed_kwargs(params)})  # both embedders share this model
        close = functools.partial(_unload_local_model, get_warmed_model("embed"))
    lock = threading.Lock()
    return Memory(
        uri,
        passage=nrl_embedder(params.model_copy(update={"input_type": "passage"}), lock),
        query=nrl_embedder(params.model_copy(update={"input_type": "query"}), lock),
        close=close,
    )


def create_server(memory: Memory) -> FastMCP:
    """Serve ``memory`` as the MCP tools ``save`` and ``search``, plus a ``/health`` route."""
    from fastmcp import FastMCP
    from fastmcp.exceptions import ToolError
    from starlette.requests import Request
    from starlette.responses import JSONResponse

    mcp = FastMCP("nemo-retriever-memory")

    async def bounded(name: str, timeout_s: float, call: Callable[[], R]) -> R:
        try:
            return await asyncio.wait_for(asyncio.to_thread(call), timeout_s)
        except TimeoutError:
            raise ToolError(
                f"Memory did not finish {name} within {timeout_s:g} s; it may still finish. Retry later."
            ) from None

    @mcp.tool
    async def save(text: str, key: str | None = None) -> dict[str, str]:
        """Save one self-contained fact to memory.

        Pass a short stable key, such as INC-4821.assignee, for a fact that can change:
        saving again with the same key replaces the old version.
        Without a key, saving the same text again changes nothing.
        """
        return {"key": await bounded("save", SAVE_TIMEOUT_S, lambda: memory.save(text, key))}

    @mcp.tool(annotations={"readOnlyHint": True})
    async def search(query: str, top_k: int = 10) -> list[Hit]:
        """Search the saved facts for ones relevant to the query, best first. Lower distance is closer.

        top_k is at most 20. When hits disagree, the one with the later saved_at, then the higher seq, is newer.
        """
        limit = max(1, min(top_k, MAX_TOP_K))
        return await bounded("search", SEARCH_TIMEOUT_S, lambda: memory.search(query, limit))

    @mcp.custom_route("/health", methods=["GET"])
    async def health(request: Request) -> JSONResponse:
        return JSONResponse({"status": "ok"})

    return mcp


def _unload_local_model(model: object) -> None:
    from nemo_retriever.models.warmup_registry import clear_warmed_models, get_warmed_model

    if get_warmed_model("embed") is model:  # a later open warms a fresh model instead of reusing the unloaded one
        clear_warmed_models()
    unload = getattr(model, "unload", None)
    if callable(unload):
        unload()


app = typer.Typer(help="Agent memory: save facts and search them over MCP.")


@app.callback()
def _memory() -> None:
    """Agent memory: save facts and search them over MCP."""


@app.command()
def serve(
    uri: str = typer.Argument(..., help="LanceDB directory or URI that stores the facts."),
    host: str = typer.Option("127.0.0.1", help="Address to listen on."),
    port: int = typer.Option(8765, help="Port to listen on. Agents connect to http://HOST:PORT/mcp."),
    model_name: str | None = typer.Option(None, help="Embedding model. Defaults to the NRL default model."),
    embed_invoke_url: str | None = typer.Option(
        None, help="Hosted embedding endpoint. Omit it to embed on the local GPU, when one is available."
    ),
) -> None:
    """Serve the save and search MCP tools over streamable HTTP."""
    params = EmbedParams(
        model_name=model_name, embed_invoke_url=embed_invoke_url, request_timeout_s=EMBED_REQUEST_TIMEOUT_S
    )
    # uvicorn re-raises SIGTERM after shutdown; a KeyboardInterrupt lets the local model unload and free the GPU.
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    with open_memory(uri, params) as memory, contextlib.suppress(KeyboardInterrupt):
        create_server(memory).run(transport="http", host=host, port=port)
