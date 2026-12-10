# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""MCP server that gives an agent the tools of one :class:`MemoryStore`.

Run it with ``python -m nemo_retriever.memory_mcp``.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import signal
import sys
from pathlib import Path

from fastmcp import FastMCP
from starlette.requests import Request
from starlette.responses import JSONResponse
from filelock import FileLock, Timeout

from nemo_retriever.common.schemas.collections import DocumentInfo
from nemo_retriever.memory import Hit, MemoryStore


def _document(info: DocumentInfo) -> dict[str, str | int]:
    return {"document_id": info.document_id, "filename": info.filename, "chunk_count": info.chunk_count}


def build_memory_mcp(store: MemoryStore, *, files_root: str | Path | None = None) -> FastMCP:
    """Create an MCP server whose tools call ``store``; ``ingest_file`` reads only under ``files_root`` when set.

    Close ``store`` after the server stops.
    """
    root = Path(files_root).expanduser().resolve() if files_root is not None else None
    if root is not None and not root.is_dir():
        raise ValueError(f"files_root {str(files_root)!r} is not a directory")
    mcp = FastMCP(
        name="NeMo Retriever Memory",
        instructions=(
            "Long-term memory. Use write or ingest_file to remember, search to recall, and delete to forget. "
            "Every tool takes a collection; use one collection per memory you want kept separate."
        ),
    )

    @mcp.tool(description="Remember text as one document. Writing a document_id that is stored replaces it.")
    def write(text: str, collection: str, document_id: str | None = None) -> dict[str, str | int]:
        return _document(store.write(text, collection=collection, document_id=document_id))

    @mcp.tool(
        description=(
            "Remember a file, such as a PDF, that the server can read at the absolute path. "
            "Ingesting a document_id that is stored replaces it."
        )
    )
    def ingest_file(path: str, collection: str, document_id: str | None = None) -> dict[str, str | int]:
        named = Path(path).expanduser()
        file = named.resolve()
        if root is not None and not file.is_relative_to(root):
            raise ValueError(f"{path!r} is outside the directory this server ingests from")
        if not file.is_file():
            raise ValueError(f"{path!r} is not a file")
        # The name the caller gave selects the extraction, not the name a symlink resolves to.
        return _document(store.ingest(named.name, file.read_bytes(), collection=collection, document_id=document_id))

    @mcp.tool(description="Return the stored chunks closest to the query, best first. Lower distance is closer.")
    def search(query: str, collection: str, top_k: int = 10) -> list[Hit]:
        return store.search(query, collection=collection, top_k=top_k)

    @mcp.tool(description="Forget one document. Returns whether it was stored.")
    def delete(document_id: str, collection: str) -> bool:
        return store.delete(document_id, collection=collection)

    @mcp.tool(description="List the documents stored in a collection.")
    def list_documents(collection: str) -> list[dict[str, str | int]]:
        return [_document(info) for info in store.documents(collection=collection)]

    @mcp.tool(description="Delete a collection and every document in it.")
    def drop_collection(collection: str) -> None:
        store.drop(collection)

    return mcp


_DEFAULT_URI = Path("~/.nemo_retriever/memory-db")


def _lock_lancedb_uri(vdb_kwargs: dict[str, object]) -> FileLock | None:
    """Make a local LanceDB ``uri`` absolute and lock it, so that no other server writes to the same directory."""
    from nemo_retriever.common.vdb.lancedb import _filesystem_lancedb_path

    uri = str(vdb_kwargs.get("uri") or "lancedb")  # LanceDB's default directory
    path = _filesystem_lancedb_path(uri)
    if path is None:
        return None
    path = path.expanduser().resolve()
    if "://" not in uri:  # A file:// URL is kept as given: LanceDB does not unescape it.
        vdb_kwargs["uri"] = str(path)
    # Inside the directory, next to LanceDB's own table locks, so that a writable volume mounted there is enough.
    lock_dir = path / ".nemo-retriever-locks"
    lock_dir.mkdir(parents=True, exist_ok=True)
    lock = FileLock(lock_dir / "memory-mcp.lock")
    try:
        lock.acquire(timeout=0)
    except Timeout:
        raise SystemExit(
            f"Another memory MCP server is using {path}. Connect to that server over --transport http, "
            "or pass another uri in --vdb-kwargs."
        ) from None
    return lock


def _json_object(value: str) -> dict[str, object]:
    parsed = json.loads(value)
    if not isinstance(parsed, dict):
        raise argparse.ArgumentTypeError("must be a JSON object")
    return parsed


def main(argv: list[str] | None = None) -> None:
    """Serve one ``MemoryStore`` over MCP until the process is stopped, then close the store."""
    from nemo_retriever.common.vdb.factory import get_vdb_op_cls

    parser = argparse.ArgumentParser(description="Serve a NeMo Retriever memory store over MCP.")
    parser.add_argument("--vdb", default="lancedb", help="VDB backend name (default: lancedb).")
    parser.add_argument(
        "--vdb-kwargs",
        type=_json_object,
        default={"uri": str(_DEFAULT_URI), "overwrite": False},
        help=f'JSON arguments for the VDB backend (default: {{"uri": "{_DEFAULT_URI}", "overwrite": false}}).',
    )
    parser.add_argument("--scope", default="default", help="Owner of the collections (default: default).")
    parser.add_argument("--files-root", help="Directory ingest_file may read from (default: any readable file).")
    parser.add_argument("--transport", choices=("stdio", "http"), default="stdio")
    parser.add_argument("--host", default="127.0.0.1", help="Bind address for --transport http.")
    parser.add_argument("--port", type=int, default=8000, help="Port for --transport http.")
    args = parser.parse_args(argv)

    lock = _lock_lancedb_uri(args.vdb_kwargs) if args.vdb == "lancedb" else None
    # stdout carries the stdio transport, so report on stderr.
    print(f"Memory: {args.vdb} {args.vdb_kwargs.get('uri')}, scope {args.scope!r}", file=sys.stderr)
    store = MemoryStore(get_vdb_op_cls(args.vdb)(**args.vdb_kwargs), scope=args.scope)
    try:
        with contextlib.suppress(KeyboardInterrupt):  # Ctrl+C or SIGTERM: go on to close the store
            mcp = build_memory_mcp(store, files_root=args.files_root)

            @mcp.custom_route("/health", methods=["GET"])
            async def health(request: Request) -> JSONResponse:
                return JSONResponse({"status": "ok"})

            # Treat SIGTERM as Ctrl+C so that the store is closed and its model processes are not orphaned.
            signal.signal(signal.SIGTERM, signal.default_int_handler)
            # Load the query model before serving, so that /health means it is loaded.
            print("Loading the query model...", file=sys.stderr)
            store.warm_up()
            if args.transport == "http":
                mcp.run(transport="http", host=args.host, port=args.port)
            else:
                mcp.run()
    finally:
        store.close()
        if lock is not None:
            lock.release()


if __name__ == "__main__":
    main()
