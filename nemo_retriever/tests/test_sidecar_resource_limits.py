# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Sidecar lifetime and capacity remain bounded through failed admission."""

import asyncio
import json
import threading
from types import SimpleNamespace

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from nemo_retriever.service.config import (
    PipelineOverridesConfig,
    PipelinePoolConfig,
    ServiceConfig,
    SinksConfig,
    WorkQueueConfig,
)
from nemo_retriever.service.routers import ingest
from nemo_retriever.service.services.job_tracker import JobTracker
from nemo_retriever.service.services.pipeline_pool import PoolType, WorkItem
from nemo_retriever.service.services.sidecar_store import SidecarStore
from nemo_retriever.service.services.work_queue import SidecarAttachment, WorkBroker


def _put(store, **kwargs):
    return store.put(filename="metadata.csv", content_type="text/csv", payload=b"x", **kwargs)


@pytest.mark.parametrize("ttl", [float("inf"), float("-inf"), float("nan"), 1e300, 1e10, 3601, 0, -1])
def test_invalid_ttl_is_rejected_before_storage(ttl):
    store = SidecarStore(max_entries=1)
    with pytest.raises(ValueError, match="ttl_s"):
        _put(store, ttl_s=ttl)
    assert store.stats()["entries"] == 0
    assert _put(store, ttl_s=60)
    with pytest.raises(ValueError, match="ttl_s"):
        SidecarStore(default_ttl_s=ttl)


@pytest.mark.parametrize("ttl", ["inf", "-inf", "nan", "1e300", "1e10", "3601", "0", "-1"])
def test_invalid_upload_ttl_preserves_capacity_for_next_caller(monkeypatch, ttl):
    from nemo_retriever.service.services import sidecar_store

    store = SidecarStore(max_entries=1)
    monkeypatch.setattr(sidecar_store, "get_sidecar_store", lambda: store)
    app = FastAPI()
    app.state.config = ServiceConfig()
    app.include_router(ingest.router, prefix="/v1")
    with TestClient(app, raise_server_exceptions=False) as client:
        invalid = client.post("/v1/ingest/sidecar", files={"file": ("x.csv", b"x")}, data={"ttl_s": ttl})
        assert invalid.status_code == 422, invalid.text
        assert store.stats()["entries"] == 0
        valid = client.post("/v1/ingest/sidecar", files={"file": ("x.csv", b"x")}, data={"ttl_s": 60})
        assert valid.status_code == 201, valid.text
        assert store.stats()["entries"] == 1


def test_restore_never_exceeds_capacity_even_for_unreserved_consumption():
    store = SidecarStore(max_entries=1)
    original = _put(store)
    assert store.consume(original.sidecar_id) is original
    replacement = _put(store)
    assert store.restore(original) is False
    assert store.stats()["entries"] == 1
    assert store.get(replacement.sidecar_id) is replacement


@pytest.mark.parametrize("mode", ["gateway", "standalone"])
def test_whole_document_dry_run_keeps_sidecar_available(monkeypatch, mode):
    from nemo_retriever.service.services import sidecar_store

    store = SidecarStore(max_entries=1)
    entry = _put(store)
    tracker = JobTracker()
    tracker.register_job("job", expected_documents=1)
    monkeypatch.setattr(sidecar_store, "get_sidecar_store", lambda: store)
    monkeypatch.setattr(ingest, "get_job_tracker", lambda: tracker)
    app = FastAPI()
    app.state.config = ServiceConfig(
        mode=mode,
        pipeline_overrides=PipelineOverridesConfig(sinks=SinksConfig(vdb_uri_schemes=["s3://"])),
    )
    app.include_router(ingest.router, prefix="/v1")
    metadata = {
        "pipeline": {
            "vdb_upload_params": {
                "vdb_op": "lancedb",
                "vdb_kwargs": {"uri": "s3://corpus/db"},
                "meta_dataframe_id": entry.sidecar_id,
                "meta_source_field": "source",
                "meta_fields": ["title"],
            }
        }
    }
    with TestClient(app) as client:
        for _ in range(2):
            response = client.post(
                "/v1/ingest/job/job/whole",
                headers={"X-Nemo-Dry-Run": "true"},
                files={"file": ("document.txt", b"text", "text/plain")},
                data={"metadata": json.dumps(metadata)},
            )
            assert response.status_code == 202, response.text
            assert store.get(entry.sidecar_id) is entry
            assert tracker.get_job("job").document_ids == []
        assert store.delete(entry.sidecar_id)
        assert _put(store)


@pytest.mark.parametrize("outcome", ["success", "rejected", "cancelled", "duplicate", "registration_error"])
def test_admission_holds_capacity_until_commit_or_rollback(monkeypatch, outcome):
    from nemo_retriever.service.services import sidecar_store

    store = SidecarStore(max_entries=1)
    entry = _put(store)
    assert store.consume(entry.sidecar_id, reserve=True) is entry
    assert store.consume(entry.sidecar_id, reserve=True) is None
    assert store.delete(entry.sidecar_id) is False
    tracker = JobTracker()
    tracker.register_job("job", expected_documents=1)
    monkeypatch.setattr(sidecar_store, "get_sidecar_store", lambda: store)
    monkeypatch.setattr(ingest, "get_job_tracker", lambda: tracker)
    request = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(config=ServiceConfig(mode="gateway"))))
    item = WorkItem(id="attempt", payload=b"text", filename="x.txt", job_id="job", sidecar_attachment=(entry, None))
    if outcome == "duplicate":
        monkeypatch.setattr(ingest, "_register_document_under_job", lambda **kwargs: (object(), False))
    if outcome == "registration_error":

        def reject_registration(**kwargs):
            raise HTTPException(409, "registration rejected")

        monkeypatch.setattr(ingest, "_register_document_under_job", reject_registration)

    async def run():
        entered, release = asyncio.Event(), asyncio.Event()

        async def enqueue(*args, **kwargs):
            entered.set()
            await release.wait()
            if outcome == "rejected":
                raise HTTPException(429, "queue full")

        monkeypatch.setattr(ingest, "_gateway_enqueue", enqueue)
        task = asyncio.create_task(
            ingest._submit_job_work_item(request, PoolType.REALTIME, item, manifest_entry_id=None)
        )
        if outcome not in {"duplicate", "registration_error"}:
            await entered.wait()
            with pytest.raises(RuntimeError, match="full"):
                _put(store)
            assert store.stats()["entries"] == 1
            if outcome == "cancelled":
                task.cancel()
            else:
                release.set()
        if outcome == "cancelled":
            with pytest.raises(asyncio.CancelledError):
                await task
        elif outcome in {"rejected", "registration_error"}:
            with pytest.raises(HTTPException):
                await task
        else:
            await task

    asyncio.run(run())
    if outcome == "success":
        assert store.stats()["entries"] == 0
        assert _put(store)
    else:
        assert store.get(entry.sidecar_id) is entry
        assert store.stats()["entries"] == 1
    if outcome in {"rejected", "cancelled", "registration_error"}:
        assert tracker.get_document(item.id) is None


def test_expired_reservation_cannot_be_restored(monkeypatch):
    from nemo_retriever.service.services import sidecar_store

    clock = [100.0]
    monkeypatch.setattr(sidecar_store.time, "time", lambda: clock[0])
    store = SidecarStore()
    entry = _put(store, ttl_s=1)
    store.consume(entry.sidecar_id, reserve=True)
    clock[0] = 102.0
    assert store.restore(entry) is False
    assert store.stats()["entries"] == 0


def test_concurrent_broker_spooling_keeps_rollback_capacity(tmp_path, monkeypatch):
    from nemo_retriever.service.services import sidecar_store, work_queue

    store = SidecarStore(max_entries=3)
    tracker = JobTracker()
    tracker.register_job("job", expected_documents=3)
    config = ServiceConfig(mode="gateway")
    request = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(config=config)))
    items = []
    for index in range(3):
        entry = _put(store)
        store.consume(entry.sidecar_id, reserve=True)
        attachment = SidecarAttachment(payload=entry.payload, filename=entry.filename, content_type=entry.content_type)
        items.append(
            WorkItem(
                id=f"attempt-{index}",
                payload=b"text",
                filename="x.txt",
                job_id="job",
                sidecar_attachment=(entry, attachment),
            )
        )
    broker = WorkBroker(
        WorkQueueConfig(spool_directory=str(tmp_path / "spool")), PipelinePoolConfig(realtime_queue_size=1)
    )
    monkeypatch.setattr(sidecar_store, "get_sidecar_store", lambda: store)
    monkeypatch.setattr(ingest, "get_job_tracker", lambda: tracker)
    monkeypatch.setattr(work_queue, "get_work_broker", lambda: broker)
    entered, release = threading.Event(), threading.Event()
    original_write = broker._write_spool

    def delayed_write(path, payload):
        entered.set()
        if not release.wait(timeout=5):
            raise TimeoutError("test did not release spooling")
        original_write(path, payload)

    monkeypatch.setattr(broker, "_write_spool", delayed_write)

    async def run():
        await broker.start()
        tasks = [
            asyncio.create_task(ingest._submit_job_work_item(request, PoolType.REALTIME, item, manifest_entry_id=None))
            for item in items
        ]
        try:
            assert await asyncio.to_thread(entered.wait, 5)
            for _ in range(3):
                with pytest.raises(RuntimeError, match="full"):
                    _put(store)
            release.set()
            results = await asyncio.gather(*tasks, return_exceptions=True)
            assert sum(result is None for result in results) == 1
            assert sum(isinstance(result, HTTPException) and result.status_code == 429 for result in results) == 2
            assert store.stats()["entries"] == 2
            assert sum(store.get(item.sidecar_attachment[0].sidecar_id) is not None for item in items) == 2
            _put(store)
            assert store.stats()["entries"] == 3
        finally:
            release.set()
            await asyncio.gather(*tasks, return_exceptions=True)
            await broker.shutdown()

    asyncio.run(run())
