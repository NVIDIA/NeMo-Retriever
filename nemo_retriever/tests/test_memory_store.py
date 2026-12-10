# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``MemoryStore`` on a minimal in-memory ``VDB`` and on LanceDB, with a stand-in for the models."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pandas as pd
import pytest

from nemo_retriever.common.schemas.collections import (
    CollectionDeleteResult,
    CollectionInfo,
    DocumentDeleteResult,
    DocumentInfo,
    DocumentPage,
    IngestOperation,
)
from nemo_retriever.common.vdb.adt_vdb import VDB, CollectionWriteResult, VDBResourceConflict, VDBResourceNotFound
from nemo_retriever.memory import MemoryStore

_WORDS = ("apple", "banana", "cherry", "date")
_NOW = "2026-01-01T00:00:00Z"


def _vector(text: str) -> list[float]:
    return [float(text.count(word)) for word in _WORDS]


class WordCountIngestor:
    """Stands in for the ingestor: one row per line, embedded as word counts."""

    def __init__(self) -> None:
        self._embed_params = type("Params", (), {"text_column": "text", "output_column": "embedding"})()
        self._run_mode = "inprocess"
        self.failures: list[tuple[str, str]] = []
        self.row_error: dict | None = None

    def buffers(self, buffers):
        self._buffers = buffers
        return self

    def ingest(self, return_failures: bool = False):
        ((name, data),) = self._buffers
        lines = data.getvalue().decode().splitlines()
        rows = pd.DataFrame(
            {
                "text": lines,
                "path": name,
                "embedding": [_vector(line) for line in lines],
                "metadata": [
                    {"source_path": name, "content_metadata": {"type": "text"}, "error": self.row_error} for _ in lines
                ],
            }
        )
        return (rows, self.failures) if return_failures else rows


def _embed_queries(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.assign(embedding=frame["text"].map(_vector))


class DictVDB(VDB):
    """Only the abstract ``VDB`` methods, so a call outside the interface fails."""

    def __init__(self) -> None:
        self.collections: dict[tuple[str, str], dict[str, tuple[DocumentInfo, list[dict]]]] = {}

    def create_index(self, **kwargs: Any) -> None:
        raise AssertionError("not part of the collection contract")

    write_to_index = retrieval = run = update_collection = list_collections = create_index

    def create_collection(self, *, scope, request) -> CollectionInfo:
        if (scope, request.name) in self.collections:
            raise VDBResourceConflict("Collection already exists")
        self.collections[(scope, request.name)] = {}
        return self.get_collection(scope=scope, collection_name=request.name)

    def get_collection(self, *, scope, collection_name) -> CollectionInfo:
        if (scope, collection_name) not in self.collections:
            raise VDBResourceNotFound("Collection not found")
        return CollectionInfo(name=collection_name, scope=scope, created_at=_NOW, updated_at=_NOW)

    def delete_collection(self, *, scope, collection_name, if_exists) -> CollectionDeleteResult:
        existed = self.collections.pop((scope, collection_name), None) is not None
        return CollectionDeleteResult(
            name=collection_name, scope=scope, existed=existed, deleted=existed, status="deleted"
        )

    def _documents(self, scope, collection_name):
        self.get_collection(scope=scope, collection_name=collection_name)
        return self.collections[(scope, collection_name)]

    def get_document(self, *, scope, collection_name, document_id) -> DocumentInfo:
        documents = self._documents(scope, collection_name)
        if document_id not in documents:
            raise VDBResourceNotFound("Document not found")
        return documents[document_id][0]

    def list_documents(self, *, scope, collection_name, limit, continuation_token) -> DocumentPage:
        infos = [info for info, _records in self._documents(scope, collection_name).values()]
        start = int(continuation_token or 0)
        end = start + limit
        return DocumentPage(items=infos[start:end], next_token=str(end) if end < len(infos) else None)

    def delete_document(self, *, scope, collection_name, document_id, if_exists) -> DocumentDeleteResult:
        existed = self._documents(scope, collection_name).pop(document_id, None) is not None
        return DocumentDeleteResult(
            document_id=document_id,
            collection_name=collection_name,
            scope=scope,
            existed=existed,
            deleted=existed,
            status="deleted",
        )

    def write_collection(self, records, *, context) -> CollectionWriteResult:
        documents = self._documents(context.scope, context.collection_name)
        assert (context.operation is IngestOperation.REPLACE) == (context.document_id in documents)
        chunks = [record for batch in records for record in batch]
        info = DocumentInfo(
            document_id=context.document_id,
            collection_name=context.collection_name,
            scope=context.scope,
            filename=context.filename,
            content_sha256=context.content_sha256,
            document_version=context.document_version,
            status="ready",
            chunk_count=len(chunks),
            created_at=_NOW,
            updated_at=_NOW,
        )
        documents[context.document_id] = (info, chunks)
        return CollectionWriteResult(written=len(chunks), total_rows=len(chunks))

    def retrieve_collection(self, vectors, *, scope, collection_name, query_texts, top_k, **kwargs):
        chunks = [
            (info, index, record["metadata"])
            for info, records in self._documents(scope, collection_name).values()
            for index, record in enumerate(records)
        ]

        def hits(vector):
            scored = sorted(
                (
                    (sum((a - b) ** 2 for a, b in zip(vector, metadata["embedding"])), info, index, metadata)
                    for info, index, metadata in chunks
                ),
                key=lambda item: item[0],
            )
            return [
                {
                    "chunk_id": f"{info.document_id}-{index}",
                    "document_id": info.document_id,
                    "text": metadata["content"],
                    "distance": distance,
                    "filename": info.filename,
                }
                for distance, info, index, metadata in scored[:top_k]
            ]

        return [hits(vector) for vector in vectors], ["dense"]


def _lancedb(tmp_path) -> VDB:
    pytest.importorskip("lancedb", minversion="0.34.0")
    from nemo_retriever.common.vdb.lancedb import LanceDB

    return LanceDB(uri=str(tmp_path / "db"), overwrite=False, vector_dim=len(_WORDS), build_index=False)


@pytest.fixture(params=["dict", "lancedb"])
def store(request, tmp_path) -> MemoryStore:
    vdb = DictVDB() if request.param == "dict" else _lancedb(tmp_path)
    return MemoryStore(vdb, ingestor=WordCountIngestor(), embed_queries=_embed_queries)


def test_written_text_is_found_by_search(store) -> None:
    apple = store.write("apple apple", collection="trial-1")
    store.write("banana", collection="trial-1")

    hits = store.search("apple", collection="trial-1", top_k=1)

    assert [hit["text"] for hit in hits] == ["apple apple"]
    assert hits[0]["document_id"] == apple.document_id
    assert apple.chunk_count == 1


def test_same_content_twice_keeps_one_document(store) -> None:
    first = store.write("cherry", collection="trial-1")
    second = store.write("cherry", collection="trial-1")

    assert first.document_id == second.document_id
    assert [doc.document_id for doc in store.documents(collection="trial-1")] == [first.document_id]
    assert len(store.search("cherry", collection="trial-1")) == 1


def test_writing_an_existing_id_replaces_its_content(store) -> None:
    store.write("apple", collection="trial-1", document_id="note")
    replaced = store.ingest("note.txt", b"banana\ndate", collection="trial-1", document_id="note")

    assert replaced.chunk_count == 2
    assert sorted(hit["text"] for hit in store.search("banana", collection="trial-1")) == ["banana", "date"]


def test_deleted_document_is_no_longer_found(store) -> None:
    store.write("apple", collection="trial-1", document_id="keep")
    store.write("banana", collection="trial-1", document_id="forget")

    assert store.delete("forget", collection="trial-1") is True
    assert store.delete("forget", collection="trial-1") is False

    assert [doc.document_id for doc in store.documents(collection="trial-1")] == ["keep"]
    assert [hit["text"] for hit in store.search("banana", collection="trial-1")] == ["apple"]


def test_collections_and_scopes_are_isolated(store) -> None:
    other_scope = MemoryStore(store._vdb, ingestor=WordCountIngestor(), embed_queries=_embed_queries, scope="other")
    store.write("apple", collection="trial-1")
    store.write("banana", collection="trial-2")
    other_scope.write("cherry", collection="trial-1")

    assert [hit["text"] for hit in store.search("apple", collection="trial-1")] == ["apple"]
    assert [hit["text"] for hit in other_scope.search("apple", collection="trial-1")] == ["cherry"]

    store.drop("trial-1")

    with pytest.raises(VDBResourceNotFound):
        store.search("apple", collection="trial-1")
    assert [hit["text"] for hit in store.search("banana", collection="trial-2")] == ["banana"]
    assert [hit["text"] for hit in other_scope.search("cherry", collection="trial-1")] == ["cherry"]


def test_content_with_nothing_to_store_is_refused(store) -> None:
    with pytest.raises(ValueError, match="produced nothing to store"):
        store.write("", collection="trial-1")
    with pytest.raises(VDBResourceNotFound):
        store.documents(collection="trial-1")


def test_memory_survives_a_restart(tmp_path) -> None:
    first = MemoryStore(_lancedb(tmp_path), ingestor=WordCountIngestor(), embed_queries=_embed_queries)
    apple = first.write("apple", collection="trial-1")
    first.close()

    second = MemoryStore(_lancedb(tmp_path), ingestor=WordCountIngestor(), embed_queries=_embed_queries)

    assert [doc.document_id for doc in second.documents(collection="trial-1")] == [apple.document_id]
    assert [hit["text"] for hit in second.search("apple", collection="trial-1", top_k=1)] == ["apple"]


def test_partly_failed_ingest_stores_nothing_and_keeps_the_stored_document(store) -> None:
    store.write("apple", collection="trial-1", document_id="note")
    store._ingestor.failures = [("note.txt", "page 2 failed")]

    with pytest.raises(ValueError, match="page 2 failed"):
        store.write("banana", collection="trial-1", document_id="note")

    assert [hit["text"] for hit in store.search("banana", collection="trial-1")] == ["apple"]


def test_error_in_an_ingested_row_stores_nothing_when_the_ingestor_reports_no_failure(store) -> None:
    store.write("apple", collection="trial-1", document_id="note")
    store._ingestor.row_error = {
        "stage": "pdf_extraction",
        "type": "RuntimeError",
        "message": "pdfium failed to render page 2",
        "traceback": 'File "/opt/worker/extract.py", line 1',
    }

    with pytest.raises(ValueError, match="column metadata, path error: .*pdfium failed to render page 2") as raised:
        store.write("banana", collection="trial-1", document_id="note")
    assert "/opt/worker" not in str(raised.value)

    assert [hit["text"] for hit in store.search("banana", collection="trial-1")] == ["apple"]


def test_close_releases_the_query_model(store) -> None:
    unloaded = []
    model = SimpleNamespace(unload=lambda: unloaded.append(True))
    store._query_embedder = SimpleNamespace(_resolved_delegate=SimpleNamespace(_model=model))

    store.close()

    assert unloaded == [True]


@pytest.mark.parametrize("document_id", ["", "a/b", "my note", "_x", "x" * 129])
def test_invalid_document_id_is_refused_before_anything_is_stored(store, document_id) -> None:
    store.write("apple", collection="trial-1")

    with pytest.raises(ValueError):
        store.write("banana", collection="trial-1", document_id=document_id)

    assert len(store.documents(collection="trial-1")) == 1
    assert [hit["text"] for hit in store.search("banana", collection="trial-1")] == ["apple"]


def test_invalid_collection_name_is_refused(store) -> None:
    with pytest.raises(ValueError):
        store.write("apple", collection="trial 1")


def test_writes_from_several_threads_all_land(store) -> None:
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(4) as pool:
        infos = list(pool.map(lambda i: store.write(_WORDS[i % 2], collection="trial-1"), range(8)))

    assert len({info.document_id for info in infos}) == 2
    assert len(store.documents(collection="trial-1")) == 2


@pytest.mark.parametrize("query, top_k", [("", 1), ("  ", 1), ("apple", 0)])
def test_search_refuses_an_empty_query_or_no_results(store, query, top_k) -> None:
    store.write("apple", collection="trial-1")

    with pytest.raises(ValueError, match="non-empty query"):
        store.search(query, collection="trial-1", top_k=top_k)


def test_ingestor_without_an_embedding_stage_is_refused() -> None:
    ingestor = WordCountIngestor()
    ingestor._embed_params = None

    with pytest.raises(ValueError, match="embedding stage"):
        MemoryStore(DictVDB(), ingestor=ingestor)


def test_batch_ingestor_is_refused() -> None:
    ingestor = WordCountIngestor()
    ingestor._run_mode = "batch"

    with pytest.raises(ValueError, match="inprocess"):
        MemoryStore(DictVDB(), ingestor=ingestor)


def test_documents_reads_every_page(store, monkeypatch) -> None:
    monkeypatch.setattr("nemo_retriever.memory._LIST_PAGE_SIZE", 2)
    ids = {store.write(f"fact number {n}", collection="notes").document_id for n in range(5)}

    assert {info.document_id for info in store.documents(collection="notes")} == ids


def test_concurrent_searches_embed_one_at_a_time() -> None:
    """Two first searches must not both load the query model."""
    import threading
    import time
    from concurrent.futures import ThreadPoolExecutor

    active: list[int] = []
    overlapped = threading.Event()

    def embed(frame: pd.DataFrame) -> pd.DataFrame:
        active.append(1)
        if len(active) > 1:
            overlapped.set()
        time.sleep(0.05)
        active.pop()
        return _embed_queries(frame)

    store = MemoryStore(DictVDB(), ingestor=WordCountIngestor(), embed_queries=embed)
    store.write("apple", collection="trial-1")

    with ThreadPoolExecutor(4) as pool:
        hits = list(pool.map(lambda _: store.search("apple", collection="trial-1"), range(4)))

    assert not overlapped.is_set()
    assert all(hit[0]["text"] == "apple" for hit in hits)


def test_unfinished_deletion_raises() -> None:
    class PendingVDB(DictVDB):
        def delete_document(self, **kwargs) -> DocumentDeleteResult:
            done = super().delete_document(**kwargs)
            return done.model_copy(update={"deleted": False, "status": "deleting", "cleanup_pending": True})

        def delete_collection(self, **kwargs) -> CollectionDeleteResult:
            done = super().delete_collection(**kwargs)
            return done.model_copy(update={"deleted": False, "status": "deleting", "cleanup_pending": True})

    store = MemoryStore(PendingVDB(), ingestor=WordCountIngestor(), embed_queries=_embed_queries)
    store.write("apple", collection="trial-1", document_id="doc")

    with pytest.raises(RuntimeError, match="not deleted yet"):
        store.delete("doc", collection="trial-1")
    with pytest.raises(RuntimeError, match="not deleted yet"):
        store.drop("trial-1")


def test_warm_up_loads_only_the_query_model_and_stores_nothing() -> None:
    ingestor, embedded = WordCountIngestor(), []
    vdb = DictVDB()
    store = MemoryStore(
        vdb, ingestor=ingestor, embed_queries=lambda frame: embedded.append(frame) or _embed_queries(frame)
    )

    store.warm_up()

    assert not hasattr(ingestor, "_buffers")
    assert [frame["text"].tolist() for frame in embedded] == [["warm up"]]
    assert vdb.collections == {}


def test_warm_up_raises_when_the_query_model_fails() -> None:
    store = MemoryStore(
        DictVDB(), ingestor=WordCountIngestor(), embed_queries=lambda frame: frame.assign(embedding=None)
    )

    with pytest.raises(RuntimeError, match="query model"):
        store.warm_up()
