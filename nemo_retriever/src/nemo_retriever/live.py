# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Serve a configured live ingestion pipeline and submit documents over HTTP."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Sequence
from contextlib import ExitStack, asynccontextmanager, suppress
from copy import copy
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Annotated, Any

import anyio
import httpx
import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from pydantic import BaseModel
from starlette.datastructures import Headers
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from nemo_retriever.common.inline_text import inline_text_source_id, normalize_inline_texts
from nemo_retriever.common.input_files import _is_explicit_glob_path, input_type_for_path
from nemo_retriever.common.stage_errors import ERROR_FIELD_KEYS
from nemo_retriever.graph.live_executor import LiveInputError
from nemo_retriever.ingestor.graph_ingestor import GraphIngestor
from nemo_retriever.ingestor.results import dataframe_to_transport_records
from nemo_retriever.service.auth import BearerAuthMiddleware
from nemo_retriever.service.config import AuthConfig


# Bound the number of graphs feeding the same Ray workers, independently of
# how many HTTP requests can be waiting or sharing one call.
_MAX_ACTIVE_BATCHES = 4


class _Result(BaseModel):
    # Keep the schema even for a document that produced no rows.
    columns: list[str]
    rows: list[dict[str, Any]]


class _Admission:
    """Reserve a slot before FastAPI parses or spools the body, even for chunked uploads."""

    def __init__(self, app: ASGIApp, *, capacity: int, max_bytes: int) -> None:
        self.app = app
        self.slots = asyncio.Semaphore(capacity)
        self.max_bytes = max_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope["method"] != "POST":
            await self.app(scope, receive, send)
            return
        if self.slots.locked():
            response = JSONResponse({"detail": "Live queue full. Retry later."}, 503, headers={"Retry-After": "1"})
            await response(scope, receive, send)
            return

        remaining = self.max_bytes
        detail = f"Reduce the request body to at most {self.max_bytes} bytes."
        length = Headers(scope=scope).get("content-length")
        try:
            if length and not length.isdecimal():
                raise ValueError
            declared = int(length) if length else 0
        except ValueError:
            await JSONResponse({"detail": "Invalid Content-Length."}, 400)(scope, receive, send)
            return
        if declared > remaining:
            await JSONResponse({"detail": detail}, 413)(scope, receive, send)
            return

        async def limited_receive() -> Message:
            nonlocal remaining
            message = await receive()
            remaining -= len(message.get("body", b""))
            if remaining < 0:
                raise HTTPException(413, detail)
            return message

        async with self.slots:
            await self.app(scope, limited_receive, send)


@dataclass
class _Call:
    texts: list[str]
    files: list[UploadFile]
    result: asyncio.Future[_Result]
    deadline: float | None  # Only compatible requests have a batching window.


def _redact_errors(record: dict[str, Any], embedding_column: str | None = None) -> None:
    """Keep actionable stage/type information without returning workers' exception details."""
    for key, value in record.items():
        if value is None or (key == embedding_column and isinstance(value, list)):
            continue
        if key in ERROR_FIELD_KEYS or (embedding_column and key == f"{embedding_column}_error"):
            if isinstance(value, dict):
                public = {field: value[field] for field in ("stage", "type") if field in value}
                if value:
                    record[key] = public or {"message": "Ingestion failed."}
            elif value and isinstance(value, (str, list)):
                record[key] = "Ingestion failed."
        elif isinstance(value, dict):
            _redact_errors(value)
        elif isinstance(value, list):
            for item in value:
                if isinstance(item, dict):
                    _redact_errors(item)


def _execute(pipeline: GraphIngestor, calls: list[_Call]) -> list[_Result | HTTPException]:
    """Run one graph, then route all chunks by source, independent of completion order."""
    request = copy(pipeline)
    request._shared_live_request = calls[0].deadline is not None
    uploads = [file for call in calls for file in call.files]
    if uploads:
        sources = [f"upload://{file.filename}" for file in uploads]
        request.buffers([(source, BytesIO(file.file.read())) for source, file in zip(sources, uploads, strict=True)])
    else:
        sources = [inline_text_source_id(i) for i in range(len(calls))]
        request.texts([text for call in calls for text in call.texts])

    # Isolate strict remote errors by source. For local operators keep the
    # usual ingest policy, which returns collected diagnostics in the rows.
    failures = []
    if len(calls) > 1 and request._remote_stage_diagnostics():
        frame, failures = request.ingest(return_failures=True)
    else:
        frame = request.ingest()
    embedding_column = getattr(pipeline._embed_params, "output_column", None) or "embedding"
    rows = dataframe_to_transport_records(frame, return_embeddings=True, embedding_column=embedding_column)
    for row in rows:
        _redact_errors(row, embedding_column)
    columns = list(frame.columns)
    if len(calls) == 1:
        return [_Result(columns=columns, rows=rows)]

    # Route by logical source, never completion order. One input can produce
    # many rows, no rows, or a source-level failure.
    grouped = {source: _Result(columns=columns, rows=[]) for source in sources}
    failed = {source for source, _ in failures}
    if failed - grouped.keys():
        raise RuntimeError("The live graph returned a failure without a known source.")
    for row in rows:
        source = row["path"]
        metadata = row.get("metadata")
        if uploads:
            # The PDF actor can report a whole failed batch against its first
            # path. Never report the other documents as successfully empty.
            error = metadata.get("error") if isinstance(metadata, dict) else None
            if isinstance(error, dict) and error.get("stage") == "actor_call":
                raise RuntimeError("PDF extraction failed for a group of uploads.")
        else:
            row["path"] = inline_text_source_id(0)
        grouped[source].rows.append(row)

    return [
        HTTPException(500, "Ingestion failed for this source.") if source in failed else grouped[source]
        for source in sources
    ]


async def _collect(
    queue: asyncio.Queue[_Call], first: _Call, batch_size: int, max_bytes: int
) -> tuple[list[_Call], _Call | None]:
    """Drain compatible neighbors. Carry the first incompatible call into the next batch."""
    pending = None
    group = [first]
    if first.deadline is not None:
        names = {file.filename for file in first.files}
        remaining = max_bytes - sum(file.size or 0 for file in first.files)
        with suppress(TimeoutError):
            async with asyncio.timeout_at(first.deadline):
                while len(group) < batch_size:
                    candidate = await queue.get()
                    if candidate.deadline is None or bool(candidate.files) != bool(first.files):
                        pending = candidate
                        break
                    if candidate.files:
                        file = candidate.files[0]
                        remaining -= file.size or 0
                        if file.filename in names or remaining < 0:
                            pending = candidate
                            break
                        names.add(file.filename)
                    group.append(candidate)

    return group, pending


async def _run_batch(pipeline: GraphIngestor, queue: asyncio.Queue[_Call], group: list[_Call]) -> None:
    try:
        results = await asyncio.to_thread(_execute, pipeline, group)
        for call, result in zip(group, results, strict=True):
            if isinstance(result, HTTPException):
                call.result.set_exception(result)
            else:
                call.result.set_result(result)
    except Exception as exc:
        for call in group:
            if not call.result.done():
                call.result.set_exception(exc)
    finally:
        for _ in group:
            queue.task_done()


async def _dispatch(pipeline: GraphIngestor, queue: asyncio.Queue[_Call], batch_size: int, max_bytes: int) -> None:
    """Form groups in arrival order. Independent groups can use the same warm actors."""
    pending = None
    active = asyncio.Semaphore(_MAX_ACTIVE_BATCHES)
    async with asyncio.TaskGroup() as tasks:
        while True:
            first = pending or await queue.get()
            group, pending = await _collect(queue, first, batch_size, max_bytes)
            if first.deadline is None:
                await _run_batch(pipeline, queue, group)
            else:
                await active.acquire()
                task = tasks.create_task(_run_batch(pipeline, queue, group))
                task.add_done_callback(lambda _: active.release())


def create_app(
    pipeline: GraphIngestor,
    *,
    api_key: str,
    max_pending_requests: int = 32,
    max_batch_size: int = 8,
    batch_wait_ms: int = 5,
    max_file_bytes: int = 64 * 1024 * 1024,
    max_request_bytes: int = 128 * 1024 * 1024,
) -> FastAPI:
    """Serve one live pipeline in a single ASGI worker.

    Parameters
    ----------
    pipeline
        A live ingestor configured with stages and no inputs. The application
        owns the ingestor and closes its workers after draining accepted calls.
    api_key
        Bearer token that clients must supply to submit documents.
    max_pending_requests
        Maximum simultaneous uploads, waiting requests and running calls
        combined. Additional requests receive HTTP 503.
    max_batch_size
        Maximum compatible requests per graph call. The server can group
        single texts or single PDFs with distinct filenames. Writes run
        separately. Set to one to disable cross-request batching.
    batch_wait_ms
        Maximum time to wait for a group to fill, in milliseconds.
    max_file_bytes
        Maximum bytes in each uploaded file.
    max_request_bytes
        Maximum bytes in the whole request body including form encoding.
        Exceeding either byte limit returns HTTP 413.

    Returns
    -------
    FastAPI
        An application with a health check and a synchronous ingest endpoint.

    Raises
    ------
    ValueError
        If the pipeline has inputs, is not live, the key is empty, or the
        limits are not positive integers. The wait can also be zero.
    """
    if not isinstance(pipeline, GraphIngestor) or pipeline._live_pools is None:
        raise ValueError("Configure the deployment with create_ingestor(run_mode='live').")
    if pipeline._documents or pipeline._inline_texts or pipeline._buffers or pipeline._urls:
        raise ValueError("Configure the pipeline without inputs. Clients supply documents with each request.")
    if not api_key.strip():
        raise ValueError("Set a non-empty api_key for the live deployment.")
    for name, value in (
        ("max_pending_requests", max_pending_requests),
        ("max_batch_size", max_batch_size),
        ("batch_wait_ms", batch_wait_ms),
        ("max_file_bytes", max_file_bytes),
        ("max_request_bytes", max_request_bytes),
    ):
        minimum = 0 if name == "batch_wait_ms" else 1
        if type(value) is not int or value < minimum:
            raise ValueError(f"Set {name} to an integer of at least {minimum}.")

    max_batch_size = min(max_batch_size, max_pending_requests)
    can_batch = (
        max_batch_size > 1
        and pipeline._error_policy == "raise"
        and pipeline._vdb_upload_params is None
        and not pipeline._effective_source_map()
        and set(pipeline._stage_order) <= {"extract", "embed"}
        and (
            pipeline._embed_params is None
            or (
                pipeline._embed_params.text_column == "text"
                and pipeline._embed_params.output_column not in {"path", "metadata"}
            )
        )
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        queue: asyncio.Queue[_Call] = asyncio.Queue(maxsize=max_pending_requests)
        app.state.queue = queue
        worker = asyncio.create_task(_dispatch(pipeline, queue, max_batch_size, max_request_bytes))
        try:
            yield
        finally:
            await queue.join()
            worker.cancel()
            with suppress(asyncio.CancelledError):
                await worker
            pipeline.close()

    app = FastAPI(title="NeMo Retriever Live", lifespan=lifespan)
    app.add_middleware(_Admission, capacity=max_pending_requests, max_bytes=max_request_bytes)
    app.add_middleware(BearerAuthMiddleware, config=AuthConfig(enabled=True, api_token=api_key))

    @app.get("/v1/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/v1/ingest")
    async def ingest(
        texts: Annotated[list[str] | None, Form()] = None,
        files: Annotated[list[UploadFile] | None, File()] = None,
    ) -> _Result:
        if bool(texts) == bool(files):
            raise HTTPException(422, "Submit either texts or files in one request.")
        if files:
            if len({file.filename for file in files}) != len(files):
                raise HTTPException(422, "Use distinct filenames within one request.")
            for file in files:
                name = file.filename or ""
                if "/" in name or "\\" in name or _is_explicit_glob_path(name) or not input_type_for_path(name):
                    raise HTTPException(422, "Upload a plain filename with a supported extension.")
                if file.size is None or file.size > max_file_bytes:
                    raise HTTPException(413, f"Limit each file to {max_file_bytes} bytes.")

        loop = asyncio.get_running_loop()
        deadline = None
        single_text = texts and len(texts) == 1 and texts[0].strip() and pipeline._extraction_mode in (None, "text")
        single_pdf = (
            files
            and len(files) == 1
            and input_type_for_path(files[0].filename or "") == "pdf"
            and pipeline._extraction_mode in (None, "pdf")
        )
        if can_batch and (single_text or single_pdf):
            deadline = loop.time() + batch_wait_ms / 1000
        call = _Call(texts or [], files or [], loop.create_future(), deadline)
        await app.state.queue.put(call)
        try:
            return await asyncio.shield(call.result)
        except asyncio.CancelledError:
            # FastAPI closes spooled files when the handler exits. An accepted
            # call still owns those files and its capacity until the worker finishes.
            with anyio.CancelScope(shield=True):
                await asyncio.gather(call.result, return_exceptions=True)
            raise
        except LiveInputError as exc:
            raise HTTPException(422, str(exc)) from exc

    return app


class LiveClient:
    """Send inputs to a live deployment without starting Ray on the client.

    Parameters
    ----------
    base_url
        URL of the deployment, including any path prefix.
    api_key
        Bearer token configured by the deployment.
    timeout
        HTTP timeout in seconds, including the wait for a cold pipeline.
    """

    def __init__(self, base_url: str, *, api_key: str, timeout: float = 900) -> None:
        self._url = f"{base_url.rstrip('/')}/v1/ingest"
        self._headers = {"Authorization": f"Bearer {api_key}"}
        self._timeout = timeout

    def ingest(
        self,
        *,
        texts: str | Sequence[str] | None = None,
        files: str | Path | Sequence[str | Path] | None = None,
    ) -> pd.DataFrame:
        """Submit one set of texts or local files and wait for the result.

        Parameters
        ----------
        texts
            One string or a sequence of text documents.
        files
            One path or a sequence of local paths. Only names and contents
            are sent to the deployment.

        Returns
        -------
        pandas.DataFrame
            Extracted rows or the configured pipeline's upload summary.

        Raises
        ------
        ValueError
            If both inputs or neither input are supplied.
        OSError
            If a local file cannot be opened.
        httpx.HTTPError
            If the request fails or the deployment returns an error.
        """
        documents = normalize_inline_texts(texts) if texts is not None else []
        paths = [files] if isinstance(files, (str, Path)) else files or []
        if bool(documents) == bool(paths):
            raise ValueError("Supply either texts or files in one request.")

        with ExitStack() as stack:
            uploads = [("files", (Path(path).name, stack.enter_context(open(path, "rb")))) for path in paths]
            response = httpx.post(
                self._url,
                headers=self._headers,
                data={"texts": documents} if documents else None,
                files=uploads,
                timeout=self._timeout,
            )
        response.raise_for_status()
        result = response.json()
        return pd.DataFrame.from_records(result["rows"], columns=result["columns"])
