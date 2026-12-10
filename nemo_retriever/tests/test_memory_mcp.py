# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The memory MCP tools, called through an MCP client, on a ``MemoryStore`` over an in-memory ``VDB``."""

from __future__ import annotations

import asyncio
from dataclasses import asdict, is_dataclass
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time

import pytest
from fastmcp import Client
from fastmcp.exceptions import ToolError
from filelock import FileLock

from nemo_retriever.memory import MemoryStore
from nemo_retriever import memory_mcp
from nemo_retriever.memory_mcp import build_memory_mcp
from tests.test_memory_store import DictVDB, WordCountIngestor, _embed_queries


def _store() -> MemoryStore:
    return MemoryStore(DictVDB(), ingestor=WordCountIngestor(), embed_queries=_embed_queries)


def _caller(mcp):
    def _call(tool: str, **arguments):
        async def run():
            async with Client(mcp) as client:
                data = (await client.call_tool(tool, arguments)).data
                # The client builds an object per typed search hit; compare hits as plain dicts.
                return [asdict(item) if is_dataclass(item) else item for item in data] if tool == "search" else data

        return asyncio.run(run())

    return _call


@pytest.fixture
def call():
    return _caller(build_memory_mcp(_store()))


def test_tools_are_listed() -> None:
    mcp = build_memory_mcp(_store())

    async def names():
        async with Client(mcp) as client:
            return sorted(tool.name for tool in await client.list_tools())

    assert asyncio.run(names()) == ["delete", "drop_collection", "ingest_file", "list_documents", "search", "write"]


def test_write_search_delete_round_trip(call) -> None:
    apple = call("write", text="apple apple", collection="trial-1")
    call("write", text="banana", collection="trial-1", document_id="fruit")

    hits = call("search", query="apple", collection="trial-1", top_k=1)

    assert hits == [
        {
            "chunk_id": apple["document_id"] + "-0",
            "document_id": apple["document_id"],
            "text": "apple apple",
            "distance": 1.0,
            "filename": apple["filename"],
            "page_number": None,
        }
    ]
    assert call("delete", document_id="fruit", collection="trial-1") is True
    assert call("delete", document_id="fruit", collection="trial-1") is False
    assert call("list_documents", collection="trial-1") == [apple]


def test_ingest_file_reads_the_path_on_the_server(call, tmp_path) -> None:
    path = tmp_path / "notes.txt"
    path.write_text("cherry\ndate")

    stored = call("ingest_file", path=str(path), collection="trial-1")

    assert stored["filename"] == "notes.txt"
    assert stored["chunk_count"] == 2
    assert call("search", query="date", collection="trial-1", top_k=1)[0]["text"] == "date"


def test_drop_collection_removes_only_that_collection(call) -> None:
    call("write", text="apple", collection="trial-1")
    call("write", text="banana", collection="trial-2")

    call("drop_collection", collection="trial-1")

    with pytest.raises(ToolError, match="Collection not found"):
        call("search", query="apple", collection="trial-1")
    assert [hit["text"] for hit in call("search", query="banana", collection="trial-2")] == ["banana"]


def test_errors_reach_the_agent_as_tool_errors(call, tmp_path) -> None:
    with pytest.raises(ToolError):
        call("write", text="apple", collection="trial-1", document_id="not valid")
    with pytest.raises(ToolError):
        call("ingest_file", path=str(tmp_path / "missing.pdf"), collection="trial-1")


def test_ingest_file_is_limited_to_files_root(tmp_path) -> None:
    root = tmp_path / "shared"
    root.mkdir()
    (root / "notes.txt").write_text("apple")
    (tmp_path / "private.txt").write_text("banana")
    call = _caller(build_memory_mcp(_store(), files_root=root))

    assert call("ingest_file", path=str(root / "notes.txt"), collection="trial-1")["chunk_count"] == 1
    (root / "blob").write_text("cherry")
    (root / "alias.txt").symlink_to(root / "blob")
    assert call("ingest_file", path=str(root / "alias.txt"), collection="trial-1")["filename"] == "alias.txt"
    (root / "link.txt").symlink_to(tmp_path / "private.txt")
    for outside in (root / ".." / "private.txt", root / "link.txt"):
        with pytest.raises(ToolError, match="outside the directory"):
            call("ingest_file", path=str(outside), collection="trial-1")
    with pytest.raises(ToolError, match="not a file"):
        call("ingest_file", path=str(root), collection="trial-1")
    with pytest.raises(ValueError, match="not a directory"):
        build_memory_mcp(_store(), files_root=tmp_path / "missing")


def test_main_refuses_vdb_kwargs_that_are_not_an_object() -> None:
    with pytest.raises(SystemExit):
        memory_mcp.main(["--vdb-kwargs", "[]"])


@pytest.fixture
def served(monkeypatch) -> dict:
    """Run ``main`` without models or a transport, and record what it would serve."""
    served: dict = {"store": _store()}
    served["store"].close = lambda: served.update(closed=True)

    def fake_store(vdb, *, scope):
        served.update(vdb=vdb, scope=scope)
        return served["store"]

    monkeypatch.setattr(memory_mcp, "MemoryStore", fake_store)
    monkeypatch.setattr(memory_mcp.signal, "signal", lambda *args: None)
    monkeypatch.setattr(memory_mcp.FastMCP, "run", lambda self, **kwargs: served.update(run=kwargs))
    monkeypatch.setattr(
        "nemo_retriever.common.vdb.factory.get_vdb_op_cls", lambda name: lambda **kwargs: (name, kwargs)
    )
    return served


def test_main_serves_the_configured_store_and_closes_it(served, monkeypatch, tmp_path) -> None:
    monkeypatch.chdir(tmp_path)

    memory_mcp.main(["--vdb-kwargs", '{"uri": "db"}', "--scope", "team", "--transport", "http", "--port", "9000"])

    assert served["vdb"] == ("lancedb", {"uri": str(tmp_path / "db")})
    assert served["scope"] == "team"
    assert served["run"] == {"transport": "http", "host": "127.0.0.1", "port": 9000}
    assert served["closed"]


def test_main_handles_sigterm_and_loads_the_query_model_before_serving(served, monkeypatch, tmp_path) -> None:
    events = []
    monkeypatch.setattr(memory_mcp.signal, "signal", lambda signum, handler: events.append(signum))
    served["store"].warm_up = lambda: events.append("warm_up")
    monkeypatch.setattr(memory_mcp.FastMCP, "run", lambda self, **kwargs: events.append("run"))

    memory_mcp.main(["--vdb-kwargs", json.dumps({"uri": str(tmp_path / "db")})])

    assert events == [signal.SIGTERM, "warm_up", "run"]


def test_failed_model_load_stops_startup_and_releases_the_directory(served, tmp_path) -> None:
    def fail() -> None:
        raise RuntimeError("the query model failed to embed the warm-up query")

    served["store"].warm_up = fail
    args = ["--vdb-kwargs", json.dumps({"uri": str(tmp_path / "db")})]

    with pytest.raises(RuntimeError, match="warm-up query"):
        memory_mcp.main(args)

    assert "run" not in served
    assert served["closed"]
    with _server_lock(tmp_path / "db").acquire(timeout=0):
        pass


def test_http_server_reports_health(served, monkeypatch, tmp_path) -> None:
    from starlette.testclient import TestClient

    monkeypatch.setattr(memory_mcp.FastMCP, "run", lambda self, **kwargs: served.update(app=self.http_app()))

    memory_mcp.main(["--vdb-kwargs", json.dumps({"uri": str(tmp_path / "db")}), "--transport", "http"])

    response = TestClient(served["app"]).get("/health")
    assert (response.status_code, response.json()) == (200, {"status": "ok"})


def test_default_store_is_in_the_home_directory(served, monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))

    memory_mcp.main([])

    assert served["vdb"] == ("lancedb", {"uri": str(tmp_path / ".nemo_retriever" / "memory-db"), "overwrite": False})


def _server_lock(directory: Path) -> FileLock:
    (directory / ".nemo-retriever-locks").mkdir(parents=True, exist_ok=True)
    return FileLock(directory / ".nemo-retriever-locks" / "memory-mcp.lock")


def test_directory_in_a_read_only_parent_is_served(served, tmp_path) -> None:
    uri = tmp_path / "volume" / "db"
    uri.mkdir(parents=True)
    uri.parent.chmod(0o555)
    try:
        memory_mcp.main(["--vdb-kwargs", json.dumps({"uri": str(uri)})])
    finally:
        uri.parent.chmod(0o755)

    assert served["vdb"] == ("lancedb", {"uri": str(uri)})


@pytest.mark.parametrize("spelling", ["{}", "file://{}"])
def test_second_server_on_a_directory_is_refused(served, tmp_path, spelling) -> None:
    uri = tmp_path / "db"
    args = ["--vdb-kwargs", json.dumps({"uri": spelling.format(uri)})]
    with _server_lock(uri):
        with pytest.raises(SystemExit, match="Another memory MCP server is using"):
            memory_mcp.main(args)
        assert "vdb" not in served

    memory_mcp.main(args)
    memory_mcp.main(args)

    assert served["vdb"] == ("lancedb", {"uri": spelling.format(uri)})


@pytest.mark.parametrize("vdb_kwargs", [{}, {"uri": None}, {"uri": ""}])
def test_lancedb_default_directory_is_locked(served, monkeypatch, tmp_path, vdb_kwargs) -> None:
    monkeypatch.chdir(tmp_path)
    with _server_lock(tmp_path / "lancedb"):
        with pytest.raises(SystemExit, match="Another memory MCP server is using"):
            memory_mcp.main(["--vdb-kwargs", json.dumps(vdb_kwargs)])

    memory_mcp.main(["--vdb-kwargs", json.dumps(vdb_kwargs)])

    assert served["vdb"] == ("lancedb", {"uri": str(tmp_path / "lancedb")})


@pytest.mark.parametrize("vdb, uri", [("milvus", "http://localhost:19530"), ("lancedb", "s3://bucket/memory")])
def test_remote_uri_is_passed_unchanged(served, vdb, uri) -> None:
    memory_mcp.main(["--vdb", vdb, "--vdb-kwargs", json.dumps({"uri": uri})])

    assert served["vdb"] == (vdb, {"uri": uri})


def test_escaped_file_url_is_passed_unchanged(served, tmp_path) -> None:
    uri = f"file://{tmp_path}/a%20b"

    memory_mcp.main(["--vdb-kwargs", json.dumps({"uri": uri})])

    assert served["vdb"] == ("lancedb", {"uri": uri})


_SERVE = """
import sys
import threading
import time
from pathlib import Path

from nemo_retriever import memory_mcp
from tests.test_memory_mcp import _store

class Store:
    def __init__(self, vdb, *, scope):
        self._store = _store()
        threading.Thread(target=self._ready, daemon=True).start()
    def _ready(self):
        time.sleep(3)  # until the transport is up
        Path(sys.argv[1]).write_text("ready")
    def __getattr__(self, name):
        return getattr(self._store, name)
    def close(self):
        time.sleep(5)
        Path(sys.argv[1]).write_text("closed")

memory_mcp.MemoryStore = Store
memory_mcp.main(["--vdb-kwargs", '{"uri": "' + sys.argv[2] + '"}'] + sys.argv[3:])
"""


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _serve_http(tmp_path, port: int) -> tuple[subprocess.Popen, Path]:
    """Start ``main`` over HTTP in a subprocess and wait until it serves."""
    marker = tmp_path / "state"
    server = subprocess.Popen(
        [sys.executable, "-c", _SERVE, str(marker), str(tmp_path / "db"), "--transport", "http", "--port", str(port)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)},
    )
    deadline = time.monotonic() + 120
    while not (marker.exists() and _accepts_connections(port)):
        if time.monotonic() > deadline:
            server.kill()
            raise AssertionError("the server did not start")
        time.sleep(0.1)
    return server, marker


def _accepts_connections(port: int) -> bool:
    with socket.socket() as sock:
        return sock.connect_ex(("127.0.0.1", port)) == 0


@pytest.mark.integration
def test_sigterm_closes_the_store(tmp_path) -> None:
    """SIGTERM runs a slow ``close()`` to the end."""
    server, marker = _serve_http(tmp_path, _free_port())
    try:
        server.send_signal(signal.SIGTERM)
        deadline = time.monotonic() + 30
        while marker.read_text() != "closed":
            assert time.monotonic() < deadline, "the store was not closed"
            time.sleep(0.1)
    finally:
        server.kill()


@pytest.mark.integration
def test_sessions_on_one_http_server_share_memory(tmp_path) -> None:
    """Two clients connected at once see each other's writes, and a session that ends leaves the memory."""
    port = _free_port()
    url = f"http://127.0.0.1:{port}/mcp"
    server, _ = _serve_http(tmp_path, port)

    async def run():
        async with Client(url) as first, Client(url) as second:
            await first.call_tool("write", {"text": "apple", "collection": "team"})
            await second.call_tool("write", {"text": "banana", "collection": "team"})
            seen_by_first = (
                await first.call_tool("search", {"query": "banana", "collection": "team", "top_k": 1})
            ).data
        async with Client(url) as third:
            documents = (await third.call_tool("list_documents", {"collection": "team"})).data
        return seen_by_first[0].text, len(documents)

    try:
        assert asyncio.run(run()) == ("banana", 2)
    finally:
        server.terminate()
        try:
            server.wait(timeout=30)
        except subprocess.TimeoutExpired:
            server.kill()
