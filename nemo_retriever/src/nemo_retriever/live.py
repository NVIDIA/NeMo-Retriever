# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Serve a configured live ingestion pipeline and submit documents over HTTP."""

from __future__ import annotations

from collections.abc import AsyncIterator, Sequence
from contextlib import ExitStack, asynccontextmanager
from copy import copy
from io import BytesIO
from pathlib import Path
from typing import Annotated, Any

import httpx
import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from pydantic import BaseModel

from nemo_retriever.common.inline_text import normalize_inline_texts
from nemo_retriever.common.input_files import _is_explicit_glob_path, input_type_for_path
from nemo_retriever.graph.live_executor import LiveInputError
from nemo_retriever.ingestor.graph_ingestor import GraphIngestor
from nemo_retriever.ingestor.results import dataframe_to_transport_records
from nemo_retriever.service.auth import BearerAuthMiddleware
from nemo_retriever.service.config import AuthConfig


class _Result(BaseModel):
    # Keep the schema even for a document that produced no rows.
    columns: list[str]
    rows: list[dict[str, Any]]


def _read_upload(upload: UploadFile) -> tuple[str, BytesIO]:
    name = upload.filename or ""
    if "/" in name or "\\" in name or _is_explicit_glob_path(name) or not input_type_for_path(name):
        raise HTTPException(422, "Upload a plain filename with a supported extension.")
    return f"upload://{name}", BytesIO(upload.file.read())


def create_app(pipeline: GraphIngestor, *, api_key: str) -> FastAPI:
    """Serve one live pipeline in a single ASGI worker.

    Parameters
    ----------
    pipeline
        A live ingestor configured with stages and no inputs. The application
        takes ownership of the ingestor and closes its workers at shutdown.
    api_key
        Bearer token that clients must supply to submit documents.

    Returns
    -------
    FastAPI
        An application with a health check and a synchronous ingest endpoint.

    Raises
    ------
    ValueError
        If the pipeline is not an input-free live ingestor or the key is empty.
    """
    if not isinstance(pipeline, GraphIngestor) or pipeline._live_pools is None:
        raise ValueError("Configure the deployment with create_ingestor(run_mode='live').")
    if pipeline._documents or pipeline._inline_texts or pipeline._buffers or pipeline._urls:
        raise ValueError("Configure the pipeline without inputs. Clients supply documents with each request.")
    workers = pipeline._live_pools
    if not api_key.strip():
        raise ValueError("Set a non-empty api_key for the live deployment.")

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            pipeline.close()

    app = FastAPI(title="NeMo Retriever Live", lifespan=lifespan)
    app.add_middleware(BearerAuthMiddleware, config=AuthConfig(enabled=True, api_token=api_key))

    @app.get("/v1/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/v1/ingest")
    def ingest(
        texts: Annotated[list[str] | None, Form()] = None,
        files: Annotated[list[UploadFile] | None, File()] = None,
    ) -> _Result:
        if bool(texts) == bool(files):
            raise HTTPException(422, "Submit either texts or files in one request.")

        if files and len({file.filename for file in files}) != len(files):
            raise HTTPException(422, "Use distinct filenames within one request.")

        # Keep uploads spooled while waiting for the workers. Only the active
        # request materializes bytes. Its fluent inputs and result stay local.
        with workers.lock:
            request = copy(pipeline)
            if files:
                request.buffers([_read_upload(upload) for upload in files])
            elif texts:
                request.texts(texts)
            try:
                result = request.ingest()
            except LiveInputError as exc:
                raise HTTPException(422, str(exc)) from exc
        rows = dataframe_to_transport_records(
            result, return_embeddings=True, embedding_column=getattr(pipeline._embed_params, "output_column", None)
        )
        return _Result(columns=list(result.columns), rows=rows)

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
