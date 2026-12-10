# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Agent memory: write, search, and forget documents in VDB collections."""

from __future__ import annotations

import contextlib
import hashlib
import threading
from io import BytesIO
from typing import Callable, TypedDict

import pandas as pd
from pydantic import TypeAdapter

from nemo_retriever.common.schemas.collections import (
    CollectionCreateRequest,
    CollectionName,
    DocumentId,
    DocumentInfo,
    IngestOperation,
)
from nemo_retriever.common.vdb.adt_vdb import VDB, CollectionWriteContext, VDBResourceConflict, VDBResourceNotFound
from nemo_retriever.common.vdb.records import to_client_vdb_records
from nemo_retriever.ingestor.graph_ingestor import GraphIngestor
from nemo_retriever.operators.vdb import RetrieveVdbOperator
from nemo_retriever.query.expansion import QUERY_INDEX_COLUMN

_LIST_PAGE_SIZE = 200
_COLLECTION_NAME = TypeAdapter(CollectionName)
_DOCUMENT_ID = TypeAdapter(DocumentId)


class Hit(TypedDict):
    """One stored chunk returned by :meth:`MemoryStore.search`; a lower ``distance`` is closer."""

    chunk_id: str
    document_id: str
    text: str
    distance: float
    filename: str
    page_number: int | None


class MemoryStore:
    """Documents an agent can write, search, and forget, kept in collections of one ``VDB``.

    ``ingestor`` is a ``run_mode="inprocess"`` ingestor with extraction and embedding configured and no VDB
    upload; the default is ``GraphIngestor(run_mode="inprocess").extract().embed()``. ``embed_queries`` adds the
    embedding column to a frame of query text and defaults to a second copy of the ingestor's embedding model that
    embeds queries. Stores with different
    ``scope`` values do not see each other's collections. Writes from several threads run one at a time.
    """

    def __init__(
        self,
        vdb: VDB,
        *,
        ingestor: GraphIngestor | None = None,
        embed_queries: Callable[[pd.DataFrame], pd.DataFrame] | None = None,
        scope: str = "default",
    ) -> None:
        self._vdb = vdb
        self._scope = scope
        self._ingestor = ingestor or GraphIngestor(run_mode="inprocess").extract().embed()
        if self._ingestor._run_mode != "inprocess":
            raise ValueError("MemoryStore needs a run_mode='inprocess' ingestor")
        self._embed_params = self._ingestor._embed_params
        if self._embed_params is None:
            raise ValueError("MemoryStore needs an ingestor with an embedding stage; call .embed() on it")
        self._write_lock = threading.Lock()
        self._embed_lock = threading.Lock()
        self._query_embedder = None
        if embed_queries is None:
            from nemo_retriever.operators.embed.operators import _BatchEmbedActor

            embed_queries = self._query_embedder = _BatchEmbedActor(
                params=self._embed_params.model_copy(update={"input_type": "query"})
            )
        self._embed_queries = embed_queries
        self._retrieve = RetrieveVdbOperator(
            vdb=vdb,
            _query_text_column=self._embed_params.text_column,
            embedding_column=self._embed_params.output_column,
        )

    def warm_up(self) -> None:
        """Load the query model now so that the first search does not wait for it; raise if it fails to embed."""
        with self._embed_lock:
            embedded = self._embed_queries(
                pd.DataFrame({self._embed_params.text_column: ["warm up"], QUERY_INDEX_COLUMN: [0]})
            )
        if embedded[self._embed_params.output_column].isna().any():
            raise RuntimeError(
                "The query model failed to embed a warm-up query. Check the embedding model or endpoint settings, "
                "and NVIDIA_API_KEY or NGC_API_KEY for a hosted endpoint, then retry."
            )

    def write(self, text: str, *, collection: str, document_id: str | None = None) -> DocumentInfo:
        """Store ``text`` as one document whose id defaults to its SHA-256; an id that is stored is replaced."""
        data = text.encode("utf-8")
        name = hashlib.sha256(data).hexdigest() if document_id is None else _DOCUMENT_ID.validate_python(document_id)
        return self.ingest(f"{name}.txt", data, collection=collection, document_id=name)

    def ingest(self, filename: str, data: bytes, *, collection: str, document_id: str | None = None) -> DocumentInfo:
        """Extract, embed, and store one file, replacing a stored document that has the same id.

        ``filename`` selects the extraction, and the id defaults to the SHA-256 of ``content``.
        """
        sha256 = hashlib.sha256(data).hexdigest()
        document_id = _DOCUMENT_ID.validate_python(sha256 if document_id is None else document_id)
        request = CollectionCreateRequest(name=_COLLECTION_NAME.validate_python(collection))
        with self._write_lock:
            rows, failures = self._ingestor.buffers([(filename, BytesIO(data))]).ingest(return_failures=True)
            # With remote stages configured, the ingestor reports only their errors, so check every column too.
            failures = failures or [
                GraphIngestor._public_failure_tuple(record) for record in GraphIngestor._stage_error_records(rows)
            ]
            if failures:
                raise ValueError(
                    f"{filename!r} was not stored because part of it failed to ingest: {failures[0][1]!r}. "
                    "A stored document with this id is unchanged. Fix the cause, then retry."
                )
            records = to_client_vdb_records(rows, embedding_column=self._embed_params.output_column)
            if not records:
                raise ValueError(
                    f"{filename!r} produced nothing to store. Check that it has extractable content "
                    "and that its extension matches its type."
                )
            with contextlib.suppress(VDBResourceConflict):  # the collection exists
                self._vdb.create_collection(scope=self._scope, request=request)
            stored = self._exists(collection, document_id)
            self._vdb.write_collection(
                records,
                context=CollectionWriteContext(
                    scope=self._scope,
                    collection_name=collection,
                    document_id=document_id,
                    document_version=sha256,
                    content_sha256=sha256,
                    filename=filename,
                    operation=IngestOperation.REPLACE if stored else IngestOperation.APPEND,
                ),
            )
            return self._vdb.get_document(scope=self._scope, collection_name=collection, document_id=document_id)

    def search(self, query: str, *, collection: str, top_k: int = 10) -> list[Hit]:
        """Return the stored chunks closest to ``query``, best first, each with its ``document_id`` and ``text``."""
        if not query.strip() or top_k < 1:
            raise ValueError("search needs a non-empty query and top_k of at least 1")
        frame = pd.DataFrame({self._embed_params.text_column: [query], QUERY_INDEX_COLUMN: [0]})
        with self._embed_lock:  # the embedder loads its model on first use
            embedded = self._embed_queries(frame)
        hits, _strategies = self._retrieve.run(
            embedded,
            scope=self._scope,
            collection_name=collection,
            query_texts=[query],
            top_k=top_k,
        )
        return [
            Hit(
                chunk_id=hit["chunk_id"],
                document_id=hit["document_id"],
                text=hit["text"],
                distance=hit["distance"],
                filename=hit["filename"],
                page_number=hit.get("page_number"),
            )
            for hit in hits[0]
        ]

    def delete(self, document_id: str, *, collection: str) -> bool:
        """Forget one document and return whether it was stored; raise ``RuntimeError`` if deletion is unfinished."""
        result = self._vdb.delete_document(
            scope=self._scope, collection_name=collection, document_id=document_id, if_exists=True
        )
        if result.existed and not result.deleted:
            raise RuntimeError(f"document {document_id!r} is not deleted yet ({result.status}); delete it again")
        return result.existed

    def documents(self, *, collection: str) -> list[DocumentInfo]:
        """List every document stored in ``collection``."""
        items: list[DocumentInfo] = []
        token = None
        while True:
            page = self._vdb.list_documents(
                scope=self._scope, collection_name=collection, limit=_LIST_PAGE_SIZE, continuation_token=token
            )
            items.extend(page.items)
            token = page.next_token
            if token is None:
                return items

    def drop(self, collection: str) -> None:
        """Delete ``collection`` and its documents if it exists; raise ``RuntimeError`` if deletion did not finish."""
        result = self._vdb.delete_collection(scope=self._scope, collection_name=collection, if_exists=True)
        if result.existed and not result.deleted:
            raise RuntimeError(f"collection {collection!r} is not deleted yet ({result.status}); drop it again")

    def close(self) -> None:
        """Close the ingestor and release the model that embeds queries."""
        try:
            self._ingestor.close()
        finally:
            model = getattr(getattr(self._query_embedder, "_resolved_delegate", None), "_model", None)
            if model is not None:
                model.unload()

    def _exists(self, collection: str, document_id: str) -> bool:
        try:
            self._vdb.get_document(scope=self._scope, collection_name=collection, document_id=document_id)
        except VDBResourceNotFound:
            return False
        return True
