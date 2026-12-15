# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Serve a configured live ingestion pipeline and submit documents over HTTP."""

from __future__ import annotations

import asyncio
import hmac
import logging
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
from fastapi.security.utils import get_authorization_scheme_param
from pydantic import BaseModel
from starlette.datastructures import Headers
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from nemo_retriever.common.inline_text import inline_text_source_id, normalize_inline_texts
from nemo_retriever.common.input_files import input_type_for_path
from nemo_retriever.common.params import VdbUploadParams
from nemo_retriever.common.stage_errors import ERROR_FIELD_KEYS
from nemo_retriever.graph.live_executor import LiveInputError
from nemo_retriever.ingestor.graph_ingestor import GraphIngestor
from nemo_retriever.ingestor.results import dataframe_to_transport_records

logger = logging.getLogger(__name__)

# Limit concurrent graph executions independently of HTTP admission and text batching.
_MAX_ACTIVE_GROUPS = 8


class _Result(BaseModel):
    # Keep the schema even for a document that produced no rows.
    columns: list[str]
    rows: list[dict[str, Any]]


class _Admission:
    """Authenticate and reserve a slot before FastAPI parses or spools the body."""

    def __init__(self, app: ASGIApp, *, api_key: str, capacity: int, max_bytes: int) -> None:
        self.app = app
        self.api_key = api_key.strip().encode()
        self.slots = asyncio.Semaphore(capacity)
        self.max_bytes = max_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope["method"] != "POST":
            await self.app(scope, receive, send)
            return
        headers = Headers(scope=scope)
        scheme, token = get_authorization_scheme_param(headers.get("authorization"))
        if scheme.lower() != "bearer" or not hmac.compare_digest(token.encode(), self.api_key):
            response = JSONResponse(
                {"detail": "Missing or invalid bearer token."}, 401, headers={"WWW-Authenticate": "Bearer"}
            )
            await response(scope, receive, send)
            return
        if self.slots.locked():
            response = JSONResponse({"detail": "Live queue full. Retry later."}, 503, headers={"Retry-After": "1"})
            await response(scope, receive, send)
            return

        remaining = self.max_bytes
        detail = f"Reduce the request body to at most {self.max_bytes} bytes."
        length = headers.get("content-length")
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
    shared: bool
    deadline: float | None  # Only single texts have a batching window.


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
    request._shared_live_request = calls[0].shared
    if calls[0].files:
        request.buffers([(f"upload://{file.filename}", BytesIO(file.file.read())) for file in calls[0].files])
    else:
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
    sources = [inline_text_source_id(i) for i in range(len(calls))]
    grouped = {source: _Result(columns=columns, rows=[]) for source in sources}
    failed = {source for source, _ in failures}
    if failed - grouped.keys():
        raise RuntimeError("The live graph returned a failure without a known source.")
    for row in rows:
        source = row["path"]
        row["path"] = inline_text_source_id(0)
        grouped[source].rows.append(row)

    return [
        HTTPException(500, "Ingestion failed for this source.") if source in failed else grouped[source]
        for source in sources
    ]


async def _run_batch(pipeline: GraphIngestor, queue: asyncio.Queue[_Call], group: list[_Call]) -> None:
    try:
        results = await asyncio.to_thread(_execute, pipeline, group)
        for call, result in zip(group, results, strict=True):
            if isinstance(result, HTTPException):
                call.result.set_exception(result)
            else:
                call.result.set_result(result)
    except LiveInputError as exc:
        for call in group:
            call.result.set_exception(HTTPException(422, str(exc)))
    except Exception:
        logger.error(
            "Live ingestion failed (input=%s, requests=%d)",
            "files" if group[0].files else "texts",
            len(group),
            exc_info=True,
        )
        for call in group:
            if not call.result.done():
                call.result.set_exception(HTTPException(500, "Ingestion failed."))
    finally:
        for _ in group:
            queue.task_done()


async def _dispatch(pipeline: GraphIngestor, queue: asyncio.Queue[_Call], batch_size: int) -> None:
    """Form groups in arrival order. Independent groups can use the same warm actors."""
    pending = None
    active = asyncio.Semaphore(_MAX_ACTIVE_GROUPS)
    async with asyncio.TaskGroup() as tasks:
        while True:
            first = pending or await queue.get()
            pending = None
            group = [first]
            if first.deadline is not None:
                # Only combine adjacent single texts. Keep the next request in order.
                with suppress(TimeoutError):
                    async with asyncio.timeout_at(first.deadline):
                        while len(group) < batch_size:
                            pending = await queue.get()
                            if pending.deadline is None:
                                break
                            group.append(pending)
                            pending = None
            if not first.shared:
                await _run_batch(pipeline, queue, group)
            else:
                await active.acquire()
                task = tasks.create_task(_run_batch(pipeline, queue, group))
                task.add_done_callback(lambda _: active.release())
            # Each future can own a large response. Drop it before the queue goes idle.
            del first, group


def _can_overlap_uploads(upload: VdbUploadParams | None) -> bool:
    """Only local LanceDB appends have an independent, per-table serialized write."""
    if upload is None:
        return True
    options = upload.vdb_kwargs
    if (
        upload.vdb_op != "lancedb"
        or options.get("overwrite") is not False
        or options.get("_service_table_schema")
        or options.get("_service_index_mode") is not None
    ):
        return False
    from nemo_retriever.common.vdb.lancedb import _is_filesystem_lancedb_uri

    return _is_filesystem_lancedb_uri(options.get("uri") or "lancedb")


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
        freezes its configuration and closes its workers after draining accepted
        calls. To change stages or settings, deploy a new pipeline.
    api_key
        Bearer token that clients must supply to submit documents.
    max_pending_requests
        Maximum simultaneous uploads, waiting requests and running calls
        combined. Additional requests receive HTTP 503.
    max_batch_size
        Maximum compatible single-text requests per graph call. Set to one
        to disable grouping. Up to eight compatible graph calls can share
        workers. Explicit local LanceDB appends prepare each text or PDF
        independently. Table writes remain serialized.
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
        If the pipeline has inputs or a fixed LanceDB stream operation ID,
        the mode is invalid, the key is empty, or the limits are invalid.
    """
    if not isinstance(pipeline, GraphIngestor) or pipeline._live_pools is None:
        raise ValueError("Configure the deployment with create_ingestor(run_mode='live').")
    if pipeline._documents or pipeline._inline_texts or pipeline._buffers or pipeline._urls:
        raise ValueError("Configure the pipeline without inputs. Clients supply documents with each request.")
    upload = pipeline._vdb_upload_params
    if upload and upload.vdb_op == "lancedb" and upload.vdb_kwargs.get("stream_operation_id") is not None:
        raise ValueError("Remove stream_operation_id from the deployment. Each request is a separate write.")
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

    pipeline._freeze_live_config()
    pipeline = copy(pipeline)
    max_batch_size = min(max_batch_size, max_pending_requests)
    can_share = (
        pipeline._error_policy == "raise"
        and not pipeline._effective_source_map()
        and _can_overlap_uploads(pipeline._vdb_upload_params)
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
        worker = asyncio.create_task(_dispatch(pipeline, queue, max_batch_size))
        try:
            yield
        finally:
            await queue.join()
            worker.cancel()
            with suppress(asyncio.CancelledError):
                await worker
            pipeline.close()

    app = FastAPI(title="NeMo Retriever Live", lifespan=lifespan)
    app.add_middleware(_Admission, api_key=api_key, capacity=max_pending_requests, max_bytes=max_request_bytes)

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
                if "/" in name or "\\" in name or not input_type_for_path(name):
                    raise HTTPException(422, "Upload a plain filename with a supported extension.")
                if file.size is None or file.size > max_file_bytes:
                    raise HTTPException(413, f"Limit each file to {max_file_bytes} bytes.")

        loop = asyncio.get_running_loop()
        deadline = None
        single_text = (
            texts and len(texts) == 1 and texts[0].strip() and pipeline._extraction_mode in (None, "auto", "text")
        )
        single_pdf = (
            files
            and len(files) == 1
            and input_type_for_path(files[0].filename or "") == "pdf"
            and pipeline._extraction_mode in (None, "pdf")
        )
        shared = bool(can_share and (single_text or single_pdf))
        if shared and single_text and pipeline._vdb_upload_params is None and max_batch_size > 1:
            deadline = loop.time() + batch_wait_ms / 1000
        call = _Call(texts or [], files or [], loop.create_future(), shared, deadline)
        await app.state.queue.put(call)
        try:
            return await asyncio.shield(call.result)
        except asyncio.CancelledError:
            # FastAPI closes spooled files when the handler exits. An accepted
            # call still owns those files and its capacity until the worker finishes.
            with anyio.CancelScope(shield=True):
                await asyncio.gather(call.result, return_exceptions=True)
            raise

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
        self._headers = {"Authorization": f"Bearer {api_key.strip()}"}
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
