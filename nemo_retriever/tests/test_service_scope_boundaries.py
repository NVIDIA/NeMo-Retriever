# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Public credentials cannot access internal callbacks or another scope's metrics."""

import asyncio
import json
import threading
import time
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from nemo_retriever.service.app import create_app
from nemo_retriever.service.auth import BearerAuthMiddleware
from nemo_retriever.service.config import AuthConfig, ServiceConfig
from nemo_retriever.service.routers import metrics
from nemo_retriever.service.services.job_tracker import JobTracker, get_job_tracker
from nemo_retriever.service.services.metrics import IngestMetrics


def _auth(tmp_path):
    path = tmp_path / "tokens.json"
    path.write_text(
        json.dumps(
            {
                "tokens": [
                    {"token": "alpha-token", "scopes": ["alpha"]},
                    {"token": "beta-token", "scopes": ["beta"]},
                ]
            }
        )
    )
    return AuthConfig(enabled=True, scope_token_file=str(path))


def _headers(scope):
    return {"Authorization": f"Bearer {scope}-token", "X-NRL-Scope": scope}


@pytest.mark.parametrize("token", [None, "internal-secret"])
@pytest.mark.parametrize("enabled", [False, True])
def test_internal_routes_require_dedicated_credential(tmp_path, token, enabled):
    auth = _auth(tmp_path).model_copy(update={"enabled": enabled, "bypass_paths": ["/v1/internal"]})
    app = FastAPI()
    app.add_middleware(BearerAuthMiddleware, config=auth, internal_api_token=token)

    @app.post("/v1/internal/job-callback")
    def callback():
        return {"ok": True}

    with TestClient(app) as client:
        assert client.post("/v1/internal/job-callback", headers=_headers("beta")).status_code == 401
        response = client.post("/v1/internal/job-callback", headers={"X-NRL-Internal-Token": token or "guess"})
        assert response.status_code == (200 if token else 401)


@pytest.mark.parametrize("accept", ["application/json", "text/html"])
def test_metrics_are_scoped_including_individual_lookups(tmp_path, monkeypatch, accept):
    auth = _auth(tmp_path)
    tracker, meter = JobTracker(), IngestMetrics()
    for scope in ("alpha", "beta"):
        job_id = f"{scope}-job"
        tracker.register_job(job_id, expected_documents=1, scope=scope)
        meter.record_job_created(job_id)
        meter.record_document_accepted(document_id=f"{scope}-doc", job_id=job_id, file_size_bytes=7)
        meter.record_page_accepted(page_id=f"{scope}-page", document_id=f"{scope}-doc", job_id=job_id)
    meter.record_request("private-global-endpoint")
    monkeypatch.setattr(metrics, "get_metrics", lambda: meter)
    monkeypatch.setattr(metrics, "get_job_tracker", lambda: tracker)
    app = FastAPI()
    app.state.config = ServiceConfig(auth=auth)
    app.add_middleware(BearerAuthMiddleware, config=auth)
    app.include_router(metrics.router, prefix="/v1")
    with TestClient(app) as client:
        headers = {**_headers("beta"), "Accept": accept}
        response = client.get("/v1/ingest/metrics", headers=headers)
        assert response.status_code == 200
        assert "beta-doc" in response.text
        assert "alpha" not in response.text
        assert "total_requests" not in response.text
        assert "private-global-endpoint" not in response.text
        if accept == "application/json":
            body = response.json()
            assert body["total_documents_accepted"] == 1
            assert body["documents"][0]["pages_submitted"] == 1
            assert body["documents"][0]["pages_failed"] == 0
        for suffix in ("job/{s}-job", "job/{s}-job/errors", "document/{s}-doc", "page/{s}-page"):
            assert client.get("/v1/ingest/metrics/" + suffix.format(s="alpha"), headers=headers).status_code == 404
            assert client.get("/v1/ingest/metrics/" + suffix.format(s="beta"), headers=headers).status_code == 200
        # Metrics must fail closed after their owning job is no longer tracked.
        monkeypatch.setattr(metrics, "get_job_tracker", lambda: None)
        assert client.get("/v1/ingest/metrics/document/beta-doc", headers=headers).status_code == 404
        assert "beta-doc" not in client.get("/v1/ingest/metrics", headers=headers).text


def test_forged_callback_cannot_discard_delayed_worker_result(tmp_path, monkeypatch):
    release = threading.Event()

    async def work(item):
        while not release.is_set():
            await asyncio.sleep(0.01)
        return 1, [{"text": "genuine"}]

    from nemo_retriever.service.services import pipeline_executor

    monkeypatch.setattr(pipeline_executor, "create_realtime_work_fn", lambda cfg: work)
    monkeypatch.setattr(pipeline_executor, "create_batch_work_fn", lambda cfg: work)
    config = ServiceConfig(auth=_auth(tmp_path))
    with TestClient(create_app(config)) as client:
        try:
            response = client.post(
                "/v1/ingest/job", headers=_headers("alpha"), json={"expected_documents": 1, "retain_results": True}
            )
            assert response.status_code == 201, response.text
            job_id = response.json()["job_id"]
            response = client.post(
                f"/v1/ingest/job/{job_id}/document",
                headers=_headers("alpha"),
                files={"file": ("document.txt", b"inert text", "text/plain")},
            )
            assert response.status_code == 202, response.text
            document_id = response.json()["document_id"]
            assert document_id not in client.get("/v1/ingest/metrics", headers=_headers("beta")).text
            response = client.post(
                "/v1/internal/job-callback",
                headers=_headers("beta"),
                json={"id": document_id, "status": "completed", "result_rows": 0},
            )
            assert response.status_code == 401
            release.set()
            deadline = time.monotonic() + 5
            tracker = get_job_tracker()
            while tracker.get_document(document_id).result_rows is None and time.monotonic() < deadline:
                time.sleep(0.01)
            assert tracker.get_document(document_id).result_rows == 1
            assert tracker.get_document(document_id).result_data == [{"text": "genuine"}]
        finally:
            release.set()


def test_scoped_documents_and_pages_outlive_their_metric_job(monkeypatch):
    from nemo_retriever.service.services import metrics as metrics_store

    monkeypatch.setattr(metrics_store, "MAX_JOBS", 1)
    tracker, meter = JobTracker(), IngestMetrics()
    for scope in ("beta", "alpha"):
        job_id = f"{scope}-job"
        tracker.register_job(job_id, expected_documents=1, scope=scope)
        meter.record_job_created(job_id)
        meter.record_document_accepted(document_id=f"{scope}-doc", job_id=job_id, file_size_bytes=7)
        meter.record_page_accepted(page_id=f"{scope}-page", document_id=f"{scope}-doc", job_id=job_id)
    assert meter.get_job("beta-job") is None
    assert tracker.get_job("beta-job") is not None
    monkeypatch.setattr(metrics, "get_job_tracker", lambda: tracker)
    request = SimpleNamespace(
        app=SimpleNamespace(state=SimpleNamespace(config=ServiceConfig(auth=AuthConfig(enabled=True)))),
        state=SimpleNamespace(authorized_scope="beta"),
    )
    snapshot = metrics._scope_snapshot(request, meter.snapshot())
    assert snapshot.jobs == []
    assert [doc.document_id for doc in snapshot.documents] == ["beta-doc"]
    assert [page.page_id for page in snapshot.recent_pages] == ["beta-page"]
    assert snapshot.total_documents_accepted == 1
    assert snapshot.total_pages_accepted == 1
    assert snapshot.total_bytes_accepted == 7
