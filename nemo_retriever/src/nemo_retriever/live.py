# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Serve one configured Ray pipeline to independent HTTP clients."""

import asyncio
import hmac
import logging
from collections.abc import AsyncIterator, Sequence
from contextlib import AsyncExitStack, ExitStack, asynccontextmanager, closing, suppress
from copy import copy, deepcopy
from io import BytesIO
from pathlib import Path
from typing import Annotated, Literal, overload

import anyio
import httpx
import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.routing import APIRoute
from fastapi.security.utils import get_authorization_scheme_param
from pydantic import BaseModel, ConfigDict, NonNegativeInt, PositiveInt, StringConstraints, validate_call
from starlette.datastructures import Headers
from starlette.types import Message, Receive, Scope, Send

from nemo_retriever.common.inline_text import inline_text_source_id, normalize_inline_texts
from nemo_retriever.common.input_files import input_type_for_path
from nemo_retriever.common.params import VdbUploadParams
from nemo_retriever.common.stage_errors import ERROR_FIELD_KEYS
from nemo_retriever.graph.live_executor import LiveInputError, _LiveWorkers
from nemo_retriever.ingestor import Ingestor
from nemo_retriever.ingestor.graph_ingestor import GraphIngestor
from nemo_retriever.ingestor.results import dataframe_to_transport_records

logger = logging.getLogger(__name__)
_MAX_ACTIVE_GROUPS = 8


type _Input = tuple[Literal["texts"], list[str]] | tuple[Literal["files"], list[UploadFile]]
type _Paths = str | Path | Sequence[str | Path]


class _Result(BaseModel):
    columns: list[str]
    rows: list[dict[str, object]]


type _Outcome = _Result | HTTPException


def _admission(api_key: str, capacity: int, max_bytes: int) -> type[APIRoute]:
    """Authenticate and reserve capacity before FastAPI parses or spools the form."""
    key = api_key.encode()
    slots = asyncio.Semaphore(capacity)

    class IngestRoute(APIRoute):
        async def handle(self, scope: Scope, receive: Receive, send: Send) -> None:
            if scope["method"] != "POST":
                await super().handle(scope, receive, send)
                return
            headers = Headers(scope=scope)
            scheme, token = get_authorization_scheme_param(headers.get("authorization"))
            if scheme.lower() != "bearer" or not hmac.compare_digest(token.encode(), key):
                raise HTTPException(401, "Missing or invalid bearer token.", headers={"WWW-Authenticate": "Bearer"})
            if slots.locked():
                raise HTTPException(503, "Live queue full. Retry later.", headers={"Retry-After": "1"})
            remaining = max_bytes
            detail = f"Reduce the request body to at most {max_bytes} bytes."
            length = headers.get("content-length", "0")
            if not length.isdecimal() or len(length) > 20:
                raise HTTPException(400, "Invalid Content-Length.")
            if int(length) > remaining:
                raise HTTPException(413, detail)

            async def limited_receive() -> Message:
                nonlocal remaining
                message = await receive()
                remaining -= len(message.get("body", b""))
                if remaining < 0:
                    raise HTTPException(413, detail)
                return message

            async with slots:
                await super().handle(scope, limited_receive, send)

    return IngestRoute


def _redact(key: str, value: object, embedding: str | None = None) -> object:
    """Keep stage and type, never worker tracebacks or another caller's details."""
    if key == embedding and isinstance(value, list):
        return value
    if value and (key in ERROR_FIELD_KEYS or (embedding and key == f"{embedding}_error")):
        if isinstance(value, dict):
            return {k: value[k] for k in ("stage", "type") if k in value} or {"message": "Ingestion failed."}
        return "Ingestion failed." if isinstance(value, (str, list)) else value
    if isinstance(value, dict):
        return {k: _redact(k, v) for k, v in value.items()}
    if isinstance(value, list):
        return [_redact("", item) for item in value]
    return value


def _execute(pipeline: GraphIngestor, data: _Input, shared: bool, count: int) -> list[_Outcome]:
    request = copy(pipeline)
    request._shared_live_request = shared
    if data[0] == "files":
        request.buffers([(f"upload://{f.filename}", BytesIO(f.file.read())) for f in data[1]])
    else:
        request.texts(data[1])

    failures = []
    if count > 1 and request._remote_stage_diagnostics():
        frame, failures = request.ingest(return_failures=True)
    else:
        frame = request.ingest()
    embedding = getattr(request._embed_params, "output_column", None) or "embedding"
    rows = dataframe_to_transport_records(frame, return_embeddings=True, embedding_column=embedding)
    # Route every chunk by source, including out-of-order rows and empty results.
    grouped = {inline_text_source_id(i): _Result(columns=list(frame.columns), rows=[]) for i in range(count)}
    single = inline_text_source_id(0)
    for row in rows:
        source = single
        if count > 1:
            source, row["path"] = row["path"], single
        grouped[source].rows.append({k: _redact(k, v, embedding) for k, v in row.items()})
    failed = {source for source, _ in failures}
    if failed - grouped.keys():
        raise RuntimeError("The live graph returned a failure without a known source.")
    return [HTTPException(500, "Ingestion failed for this source.") if k in failed else v for k, v in grouped.items()]


def _local_append(upload: VdbUploadParams) -> bool:
    from nemo_retriever.common.vdb.lancedb import _is_filesystem_lancedb_uri

    options = upload.vdb_kwargs
    return (
        upload.vdb_op == "lancedb"
        and options.get("overwrite") is False
        and not options.get("_service_table_schema")
        and options.get("_service_index_mode") is None
        and _is_filesystem_lancedb_uri(options.get("uri") or "lancedb")
    )


class _Deployment:
    """One ASGI worker owns the pending text batch and all active graph calls."""

    def __init__(self, graph: GraphIngestor, batch_size: int, wait_ms: int, file_limit: int) -> None:
        self.graph = graph
        self.workers = graph._live_workers = _LiveWorkers()
        self.batch_size = batch_size
        self.wait = wait_ms / 1000
        self.file_limit = file_limit
        self.pending: list[tuple[str, asyncio.Future[_Outcome]]] = []
        self.timer: asyncio.TimerHandle
        self.tasks: asyncio.TaskGroup | None = None
        embed, upload = graph._embed_params, graph._vdb_upload_params
        self.can_share = (
            graph._error_policy == "raise"
            and not graph._effective_source_map()
            and (upload is None or _local_append(upload))
            and set(graph._stage_order) <= {"extract", "embed"}
            and (embed is None or (embed.text_column == "text" and embed.output_column not in {"path", "metadata"}))
        )
        self.limit = _MAX_ACTIVE_GROUPS if self.can_share else 1
        self.active = asyncio.Semaphore(self.limit)
        self.gate = asyncio.Lock()

    @asynccontextmanager
    async def lifespan(self, _app: FastAPI) -> AsyncIterator[None]:
        with closing(self.workers):
            async with asyncio.TaskGroup() as tasks:
                self.tasks = tasks
                yield
                self.tasks = None
                self.flush(tasks)

    async def run(self, data: _Input, shared: bool, replies: list[asyncio.Future[_Outcome]]) -> None:
        try:
            # Reserve all slots together for exclusive calls, so two writers cannot deadlock.
            async with AsyncExitStack() as slots:
                async with self.gate:
                    for _ in range(1 if shared else self.limit):
                        await slots.enter_async_context(self.active)
                outcomes = await asyncio.to_thread(_execute, self.graph, data, shared, len(replies))
        except LiveInputError as exc:
            outcomes = [HTTPException(422, str(exc)) for _ in replies]
        except Exception:
            logger.exception("Live ingestion failed (input=%s, requests=%d)", data[0], len(replies))
            outcomes = [HTTPException(500, "Ingestion failed.") for _ in replies]
        for reply, outcome in zip(replies, outcomes, strict=True):
            reply.set_result(outcome)

    def flush(self, tasks: asyncio.TaskGroup) -> None:
        if self.pending:
            self.timer.cancel()
            texts, replies = zip(*self.pending, strict=True)
            tasks.create_task(self.run(("texts", list(texts)), True, list(replies)))
            self.pending.clear()

    async def ingest(
        self,
        texts: Annotated[list[str] | None, Form()] = None,
        files: Annotated[list[UploadFile] | None, File()] = None,
    ) -> _Result:
        tasks = self.tasks
        if tasks is None:
            raise HTTPException(503, "Start the live application's ASGI lifespan before accepting requests.")
        if bool(texts) == bool(files):
            raise HTTPException(422, "Submit either texts or files in one request.")
        mode = self.graph._extraction_mode
        data: _Input
        if files:
            names = {f.filename or "" for f in files}
            if len(names) != len(files) or any("/" in n or "\\" in n or not input_type_for_path(n) for n in names):
                raise HTTPException(422, "Use distinct, plain filenames with supported extensions.")
            if any(f.size is None or f.size > self.file_limit for f in files):
                raise HTTPException(413, f"Limit each file to {self.file_limit} bytes.")
            data = ("files", files)
            single_pdf = len(files) == 1 and input_type_for_path(files[0].filename or "") == "pdf"
            shared = self.can_share and single_pdf and mode in (None, "pdf")
        else:
            texts = texts or []
            data = ("texts", texts)
            shared = self.can_share and len(texts) == 1 and bool(texts[0].strip()) and mode in (None, "auto", "text")

        loop = asyncio.get_running_loop()
        reply: asyncio.Future[_Outcome] = loop.create_future()
        if shared and texts and self.graph._vdb_upload_params is None:
            self.pending.append((texts[0], reply))
            if len(self.pending) == 1:
                self.timer = loop.call_later(self.wait, self.flush, tasks)
            if len(self.pending) == self.batch_size:
                self.flush(tasks)
        else:
            self.flush(tasks)
            tasks.create_task(self.run(data, shared, [reply]))
        return await _wait_for_result(reply)


async def _wait_for_result(reply: asyncio.Future[_Outcome]) -> _Result:
    try:
        result = await asyncio.shield(reply)
    except asyncio.CancelledError:
        # Hold the admission slot and spooled files until the accepted work finishes.
        with anyio.CancelScope(shield=True):
            while not reply.done():
                with suppress(asyncio.CancelledError):
                    await asyncio.shield(reply)
        raise
    if isinstance(result, HTTPException):
        raise result
    return result


@validate_call(config=ConfigDict(strict=True, arbitrary_types_allowed=True, hide_input_in_errors=True))
def create_app(
    pipeline: Ingestor,
    *,
    api_key: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)],
    max_pending_requests: PositiveInt = 32,
    max_batch_size: PositiveInt = 8,
    batch_wait_ms: NonNegativeInt = 5,
    max_file_bytes: PositiveInt = 64 * 1024 * 1024,
    max_request_bytes: PositiveInt = 128 * 1024 * 1024,
) -> FastAPI:
    """Serve an input-free batch pipeline in one ASGI worker.

    Parameters
    ----------
    pipeline
        Batch ingestor with no inputs. The app copies its settings once.
        Create a new app and redeploy to change them.
    api_key
        Bearer token required for ingestion.
    max_pending_requests
        Capacity across uploads, queued requests, and active calls.
        Further requests receive HTTP 503.
    max_batch_size
        Maximum compatible single-text requests per batch. Set to 1 to disable batching.
    batch_wait_ms
        Milliseconds to wait for a text batch to fill.
    max_file_bytes
        Maximum bytes per uploaded file.
    max_request_bytes
        Maximum bytes for the entire form, including encoding overhead.
        Exceeding either byte limit returns HTTP 413.

    Returns
    -------
    FastAPI
        App that shares Ray workers until its ASGI lifespan ends.

    Raises
    ------
    ValueError
        If the pipeline has inputs, uses another run mode, or sets a fixed
        LanceDB stream operation ID. Also raised for a blank key or invalid limits.
    """
    if not isinstance(pipeline, GraphIngestor) or pipeline._run_mode != "batch":
        raise ValueError("Configure the deployment with create_ingestor(run_mode='batch').")
    if pipeline._documents or pipeline._inline_texts or pipeline._buffers or pipeline._urls:
        raise ValueError("Configure the pipeline without inputs. Clients supply documents with each request.")
    graph = deepcopy(pipeline)
    upload = graph._vdb_upload_params
    if upload and upload.vdb_op == "lancedb" and upload.vdb_kwargs.get("stream_operation_id") is not None:
        raise ValueError("Remove stream_operation_id from the deployment. Each request is a separate write.")
    deployment = _Deployment(graph, min(max_batch_size, max_pending_requests), batch_wait_ms, max_file_bytes)
    app = FastAPI(title="NeMo Retriever Live", lifespan=deployment.lifespan)

    @app.get("/v1/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    route = _admission(api_key, max_pending_requests, max_request_bytes)
    app.router.add_api_route("/v1/ingest", deployment.ingest, methods=["POST"], route_class_override=route)
    return app


class LiveClient:
    """Submit documents without starting Ray on the client.

    Parameters
    ----------
    base_url
        Deployment URL, including any mount prefix.
    api_key
        Bearer token configured on the server.
    timeout
        HTTPX timeout in seconds. Allow for model startup on the first call.
    """

    def __init__(self, base_url: str, *, api_key: str, timeout: float = 900) -> None:
        self._url = f"{base_url.rstrip('/')}/v1/ingest"
        self._headers = {"Authorization": f"Bearer {api_key.strip()}"}
        self._timeout = timeout

    @overload
    def ingest(self, *, texts: str | Sequence[str]) -> pd.DataFrame: ...

    @overload
    def ingest(self, *, files: _Paths) -> pd.DataFrame: ...

    def ingest(self, *, texts: str | Sequence[str] | None = None, files: _Paths | None = None) -> pd.DataFrame:
        """Send either inline texts or local files and return the rows or write summary.

        Parameters
        ----------
        texts
            One text document or a sequence of documents.
        files
            Local paths with distinct filenames. Only names and contents are sent.

        Returns
        -------
        pandas.DataFrame
            Extracted rows or the configured pipeline's upload summary.

        Raises
        ------
        ValueError
            If both input types or neither are supplied.
        OSError
            If a local file cannot be opened.
        httpx.HTTPError
            If the request fails or the server returns an error.
        """
        documents = normalize_inline_texts(texts) if texts is not None else []
        paths = [files] if isinstance(files, (str, Path)) else files or []
        if bool(documents) == bool(paths):
            raise ValueError("Supply either texts or files in one request.")
        with ExitStack() as stack:
            uploads = [("files", (Path(path).name, stack.enter_context(open(path, "rb")))) for path in paths]
            response = httpx.post(
                self._url, headers=self._headers, data={"texts": documents}, files=uploads, timeout=self._timeout
            )
        response.raise_for_status()
        result = _Result.model_validate_json(response.content)
        return pd.DataFrame.from_records(result.rows, columns=result.columns)
