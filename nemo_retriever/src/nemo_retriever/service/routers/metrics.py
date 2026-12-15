# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Metrics endpoints for inspecting ingest activity at job, document, and page level."""

from __future__ import annotations

import json
import logging
from collections import Counter

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse

from nemo_retriever.service.auth import authorized_scope
from nemo_retriever.service.services.job_tracker import get_job_tracker

from nemo_retriever.service.services.metrics import (
    DocumentMetric,
    IngestMetricsSnapshot,
    JobMetric,
    PageMetric,
    get_metrics,
)

logger = logging.getLogger(__name__)

router = APIRouter(tags=["metrics"])

_HTML_TEMPLATE = """\
<!doctype html>
<html lang="en"><head>
<meta charset="utf-8"><title>{title}</title>
<style>
  body {{ font-family: monospace; background: #1e1e2e; color: #cdd6f4; padding: 2rem; }}
  pre  {{ background: #181825; padding: 1.5rem; border-radius: 8px;
          overflow-x: auto; font-size: 14px; line-height: 1.5; }}
  h1   {{ color: #89b4fa; font-size: 1.4rem; }}
</style>
</head><body><h1>{title}</h1><pre>{payload}</pre></body></html>
"""


def _require_metrics(request: Request):
    m = get_metrics()
    if m is None:
        mode = getattr(request.app.state, "config", None)
        mode_label = mode.mode if mode else "unknown"
        raise HTTPException(
            status_code=404,
            detail=(
                f"IngestMetrics is not available on this pod (mode={mode_label}). "
                "In split topology, metrics are tracked on the gateway pod. "
                "Query the gateway's /v1/ingest/metrics endpoint instead."
            ),
        )
    return m


def _html_or_json(request: Request, model, *, title: str = "Metrics", exclude: set[str] | None = None):
    accept = request.headers.get("accept", "")
    if "text/html" in accept:
        payload = json.dumps(
            (
                model.model_dump(mode="json", exclude=exclude)
                if hasattr(model, "model_dump")
                else [m.model_dump(mode="json") for m in model]
            ),
            indent=2,
        )
        return HTMLResponse(_HTML_TEMPLATE.format(title=title, payload=payload))
    if exclude is not None:
        return JSONResponse(model.model_dump(mode="json", exclude=exclude))
    return model


def _job_visible(request: Request, job_id: str | None) -> bool:
    """Fail closed when an authenticated metric has no tracked scope owner."""
    if not request.app.state.config.auth.enabled:
        return True
    tracker = get_job_tracker()
    job = tracker.get_job(job_id) if tracker is not None and job_id is not None else None
    return job is not None and job.scope == authorized_scope(request)


def _scope_snapshot(request: Request, snapshot: IngestMetricsSnapshot) -> IngestMetricsSnapshot:
    if not request.app.state.config.auth.enabled:
        return snapshot
    # Global counters cannot be attributed to a scope. Report only retained,
    # authorized records and their counts, without copying service-wide totals.
    visibility: dict[str | None, bool] = {}

    def visible(job_id: str | None) -> bool:
        if job_id not in visibility:
            visibility[job_id] = _job_visible(request, job_id)
        return visibility[job_id]

    jobs = [job for job in snapshot.jobs if visible(job.job_id)]
    documents = [doc for doc in snapshot.documents if visible(doc.job_id)]
    pages = [page for page in snapshot.recent_pages if visible(page.job_id)]
    categories = Counter(doc.file_category for doc in documents if doc.file_category)
    byte_categories: Counter[str] = Counter()
    for doc in documents:
        if doc.file_category:
            byte_categories[doc.file_category] += doc.file_size_bytes
    return IngestMetricsSnapshot(
        service_started_at=snapshot.service_started_at,
        uptime_s=snapshot.uptime_s,
        total_bytes_accepted=sum(doc.file_size_bytes for doc in documents) + sum(p.file_size_bytes for p in pages),
        total_documents_accepted=len(documents),
        total_pages_accepted=len(pages),
        active_jobs=sum(job.status == "active" for job in jobs),
        active_documents=sum(doc.status == "accepted" for doc in documents),
        documents_by_category=dict(categories),
        bytes_by_category=dict(byte_categories),
        jobs=jobs,
        documents=documents,
        recent_pages=pages,
    )


# ------------------------------------------------------------------
# GET /v1/ingest/metrics  — full snapshot
# ------------------------------------------------------------------


@router.get(
    "/ingest/metrics",
    response_model=IngestMetricsSnapshot,
    summary="Full ingest metrics snapshot",
)
async def ingest_metrics(request: Request):
    m = _require_metrics(request)
    snapshot = _scope_snapshot(request, m.snapshot())
    # Only top-level service counters are omitted. Keep the detailed record
    # schemas and the unauthenticated monitoring response unchanged.
    exclude = (
        set(type(snapshot).model_fields) - snapshot.model_fields_set if request.app.state.config.auth.enabled else None
    )
    return _html_or_json(request, snapshot, title="Ingest Metrics", exclude=exclude)


# ------------------------------------------------------------------
# GET /v1/ingest/metrics/job/{job_id}  — single job
# ------------------------------------------------------------------


@router.get(
    "/ingest/metrics/job/{job_id}",
    response_model=JobMetric,
    summary="Metrics for a single job",
)
async def ingest_metrics_job(job_id: str, request: Request):
    m = _require_metrics(request)
    job = m.get_job(job_id)
    if job is None or not _job_visible(request, job_id):
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found")
    return _html_or_json(request, job, title=f"Job {job_id[:12]}")


# ------------------------------------------------------------------
# GET /v1/ingest/metrics/job/{job_id}/errors  — error documents in job
# ------------------------------------------------------------------


@router.get(
    "/ingest/metrics/job/{job_id}/errors",
    response_model=list[DocumentMetric],
    summary="Documents with errors for a specific job",
)
async def ingest_metrics_job_errors(job_id: str, request: Request):
    m = _require_metrics(request)
    if m.get_job(job_id) is None or not _job_visible(request, job_id):
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found")
    errors = m.get_job_error_documents(job_id)
    accept = request.headers.get("accept", "")
    if "text/html" in accept:
        payload = json.dumps([d.model_dump(mode="json") for d in errors], indent=2)
        return HTMLResponse(
            _HTML_TEMPLATE.format(
                title=f"Job {job_id[:12]} — {len(errors)} error(s)",
                payload=payload,
            )
        )
    return errors


# ------------------------------------------------------------------
# GET /v1/ingest/metrics/document/{document_id}  — single document
# ------------------------------------------------------------------


@router.get(
    "/ingest/metrics/document/{document_id}",
    response_model=DocumentMetric,
    summary="Metrics for a single document",
)
async def ingest_metrics_document(document_id: str, request: Request):
    m = _require_metrics(request)
    doc = m.get_document(document_id)
    if doc is None or not _job_visible(request, doc.job_id):
        raise HTTPException(status_code=404, detail=f"Document '{document_id}' not found")
    return _html_or_json(request, doc, title=f"Document {document_id[:12]}")


# ------------------------------------------------------------------
# GET /v1/ingest/metrics/page/{page_id}  — single page
# ------------------------------------------------------------------


@router.get(
    "/ingest/metrics/page/{page_id}",
    response_model=PageMetric,
    summary="Metrics for a single page",
)
async def ingest_metrics_page(page_id: str, request: Request):
    m = _require_metrics(request)
    page = m.get_page(page_id)
    if page is None or not _job_visible(request, page.job_id):
        raise HTTPException(status_code=404, detail=f"Page '{page_id}' not found")
    return _html_or_json(request, page, title=f"Page {page_id[:12]}")
