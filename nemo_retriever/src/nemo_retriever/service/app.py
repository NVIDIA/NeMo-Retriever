# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FastAPI application factory for the retriever service mode."""

from __future__ import annotations

import asyncio
import logging
import os
import sys
import uuid
from contextlib import asynccontextmanager
from logging.handlers import RotatingFileHandler
from typing import AsyncIterator

from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint

from nemo_retriever.service.config import ServiceConfig

logger = logging.getLogger(__name__)


def _configure_logging(config: ServiceConfig) -> None:
    """Set up root logger with both console and rotating-file handlers."""
    root = logging.getLogger()
    root.setLevel(config.logging.level.upper())

    fmt = logging.Formatter(config.logging.format)

    console = logging.StreamHandler(sys.stderr)
    console.setFormatter(fmt)
    root.addHandler(console)

    file_handler = RotatingFileHandler(
        config.logging.file,
        maxBytes=50 * 1024 * 1024,  # 50 MiB
        backupCount=5,
    )
    file_handler.setFormatter(fmt)
    root.addHandler(file_handler)

    logger.info(
        "Logging configured: level=%s file=%s",
        config.logging.level,
        config.logging.file,
    )


def _apply_resource_limits(config: ServiceConfig) -> None:
    """Best-effort resource capping (Linux only for some features)."""
    res = config.resources

    if res.gpu_devices:
        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(res.gpu_devices)
        logger.info("CUDA_VISIBLE_DEVICES set to %s", os.environ["CUDA_VISIBLE_DEVICES"])

    if res.max_cpu_cores is not None:
        try:
            cpus = set(range(res.max_cpu_cores))
            os.sched_setaffinity(0, cpus)
            logger.info("CPU affinity restricted to %d cores", res.max_cpu_cores)
        except (AttributeError, OSError) as exc:
            logger.warning("Could not set CPU affinity: %s", exc)

    if res.max_memory_mb is not None:
        try:
            import resource as _resource

            limit_bytes = res.max_memory_mb * 1024 * 1024
            _resource.setrlimit(_resource.RLIMIT_AS, (limit_bytes, limit_bytes))
            logger.info("Memory limit set to %d MiB", res.max_memory_mb)
        except (ImportError, ValueError, OSError) as exc:
            logger.warning("Could not set memory limit: %s", exc)


def _check_media_dependencies(mode: str) -> None:
    """Log a startup banner when ``ffmpeg``/``ffprobe`` are missing.

    Audio and video ingestion uploads fail with HTTP 501 when these
    binaries are absent (see :func:`enforce_media_dependencies`). Surfacing
    a clear WARNING at startup gives operators a chance to fix
    the deployment (set ``INSTALL_FFMPEG=true`` or bake FFmpeg
    into a custom image) before the first media upload arrives, instead
    of debugging a worker traceback after the fact.

    The gateway pod does not run pipeline workers, so its missing FFmpeg
    is only a problem if it also classifies media uploads — which it
    does (it computes the routing category before forwarding). The
    warning therefore applies to every service role.
    """
    from nemo_retriever.common.modality.audio.media_interface import (
        CONTAINER_FFMPEG_INSTALL_ENV,
        MANUAL_FFMPEG_INSTALL_COMMAND,
        is_media_available,
        missing_media_dependencies,
    )

    if is_media_available():
        logger.info(
            "Media dependencies (ffmpeg, ffprobe) detected — audio/video ingestion enabled (mode=%s)",
            mode,
        )
        return

    missing = ", ".join(missing_media_dependencies()) or "ffmpeg, ffprobe"
    logger.warning(
        "Media dependencies missing in this container: %s. Audio and video "
        "uploads will be rejected with HTTP 501 (mode=%s). To enable "
        "media ingestion, run the service container with "
        "`docker run %s ...`, install FFmpeg manually with `%s`, or build a "
        "custom image that includes ffmpeg/ffprobe.",
        missing,
        mode,
        CONTAINER_FFMPEG_INSTALL_ENV,
        MANUAL_FFMPEG_INSTALL_COMMAND,
    )


@asynccontextmanager
async def _lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Startup / shutdown lifecycle for the service.

    Note:
        The config object (`app.state.config`) is constructed prior to app startup,
        typically via a factory that parses YAML, environment variables, or other
        runtime configuration sources, and validates it as a `ServiceConfig` object.
    """
    # The config is built externally (before this function is called) and stored on `app.state.config`.
    config: ServiceConfig = app.state.config
    mode = config.mode

    from nemo_retriever.service.services.event_bus import (
        init_event_bus,
        shutdown_event_bus,
    )
    from nemo_retriever.service.services.job_tracker import (
        init_job_tracker,
        shutdown_job_tracker,
    )
    from nemo_retriever.service.services.metrics import init_metrics, shutdown_metrics
    from nemo_retriever.service.services.pipeline_pool import (
        init_pipeline_pool,
        shutdown_pipeline_pool,
    )
    from nemo_retriever.service.services.proxy import init_proxy, shutdown_proxy
    from nemo_retriever.service.services.sidecar_store import init_sidecar_store, shutdown_sidecar_store
    from nemo_retriever.service.services.worker_result_store import validate_result_store
    from nemo_retriever.service.services.work_queue import init_work_broker, shutdown_work_broker

    validate_result_store()

    if mode in ("gateway", "standalone"):
        app.state.metrics = init_metrics()
    else:
        app.state.metrics = None

    tracker = init_job_tracker()
    if app.state.metrics is not None:
        tracker.add_terminal_observer(app.state.metrics.record_terminal_transition)
    event_bus = init_event_bus()
    tracker.set_event_bus(event_bus)
    app.state.sidecar_store = (
        init_sidecar_store(max_payload_bytes=config.sidecar_store.max_payload_bytes)
        if mode in ("gateway", "standalone")
        else None
    )

    if mode == "gateway":
        app.state.proxy = init_proxy(
            config.gateway,
            internal_api_token=config.vectordb.internal_api_token,
            public_auth_header=config.auth.header_name,
        )
        app.state.work_broker = await init_work_broker(config.work_queue, config.pipeline)
        app.state.pipeline_pool = None
    else:
        from nemo_retriever.service.services.pipeline_executor import (
            create_batch_work_fn,
            create_realtime_work_fn,
        )

        rt_fn = create_realtime_work_fn(config) if mode in ("standalone", "realtime") else None
        bt_fn = create_batch_work_fn(config) if mode in ("standalone", "batch") else None
        app.state.proxy = None
        app.state.work_broker = None
        app.state.pipeline_pool = init_pipeline_pool(
            config.pipeline,
            mode=mode,
            realtime_work_fn=rt_fn,
            batch_work_fn=bt_fn,
            work_queue_config=config.work_queue,
            auth_config=config.auth,
            internal_api_token=config.vectordb.internal_api_token,
        )

        if (
            mode in ("standalone", "realtime", "batch")
            and config.local_models.enabled
            and config.local_models.warmup_on_startup
        ):
            from nemo_retriever.service.services.pipeline_executor import (
                warmup_process_pool_workers,
            )

            warmup_status = await asyncio.to_thread(warmup_process_pool_workers)
            logger.info("Local model warmup status: %s", warmup_status)

    _check_media_dependencies(mode)

    logger.info(
        "Retriever service started — mode=%s host=%s port=%d",
        mode,
        config.server.host,
        config.server.port,
    )

    yield

    from nemo_retriever.service.services.pipeline_executor import (
        shutdown_process_executors,
    )

    shutdown_process_executors()
    await shutdown_work_broker()
    await shutdown_proxy()
    await shutdown_pipeline_pool()
    local_reranker = getattr(app.state, "local_reranker", None)
    if local_reranker is not None:
        unload = getattr(local_reranker, "unload", None)
        if callable(unload):
            await asyncio.to_thread(unload)
        app.state.local_reranker = None
    shutdown_sidecar_store()
    shutdown_event_bus()
    shutdown_job_tracker()
    shutdown_metrics()
    from nemo_retriever.service.metrics_otel import shutdown_metrics as shutdown_otel_metrics

    shutdown_otel_metrics()
    logger.info("Retriever service stopped")


class _RequestIdMiddleware(BaseHTTPMiddleware):
    """Attach a unique ``request_id`` to every incoming HTTP request."""

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        request.state.request_id = uuid.uuid4().hex
        response = await call_next(request)
        return response


def create_app(config: ServiceConfig) -> FastAPI:
    """Build and return a fully-configured :class:`FastAPI` application."""
    _configure_logging(config)
    _apply_resource_limits(config)

    lifespan = _lifespan
    mcp_asgi_app = None
    if config.mcp.enabled:
        try:
            from fastmcp.utilities.lifespan import combine_lifespans

            from nemo_retriever.service.mcp_server import (
                build_mcp_app,
                settings_from_service_config,
            )

            mcp_asgi_app = build_mcp_app(settings_from_service_config(config))
            lifespan = combine_lifespans(_lifespan, mcp_asgi_app.lifespan)
        except ImportError as exc:
            mcp_asgi_app = None
            logger.warning(
                "FastMCP service integration failed to initialise; /mcp will not be mounted: %s",
                exc,
            )

    from nemo_retriever.service.metrics_otel import configure_metrics, instrument_app as instrument_otel_metrics
    from nemo_retriever.service.tracing import configure_tracing
    from nemo_retriever.version import get_service_api_version

    configure_metrics(service_role=config.mode)
    configure_tracing(service_role=config.mode)

    app = FastAPI(
        title="Retriever Service",
        description="Low-latency document ingestion service powered by nemo-retriever",
        version=get_service_api_version(),
        docs_url="/docs",
        lifespan=lifespan,
    )
    app.state.config = config

    app.add_middleware(_RequestIdMiddleware)

    from nemo_retriever.service.auth import BearerAuthMiddleware

    app.add_middleware(
        BearerAuthMiddleware,
        config=config.auth,
        internal_api_token=config.vectordb.internal_api_token,
        service_mode=config.mode,
    )
    logger.info(
        "Scope authorization configured (enabled=%s, header=%s, secret_file=%s, allow_unscoped_dev=%s)",
        config.auth.enabled,
        config.auth.header_name,
        bool(config.auth.scope_token_file),
        config.auth.allow_unscoped_dev,
    )

    if mcp_asgi_app is not None:
        app.mount(config.mcp.path, mcp_asgi_app)
        logger.info("FastMCP service endpoint mounted at %s", config.mcp.path)

    from nemo_retriever.service.routers import admin, collections, ingest, metrics, work
    from nemo_retriever.service.services.prometheus import instrument_app

    app.include_router(ingest.router, prefix="/v1")
    app.include_router(collections.router, prefix="/v1")
    app.include_router(metrics.router, prefix="/v1")
    # Admin/internal endpoints — pool_stats etc. Registered on every
    # role; the handler self-reports an empty pool dict on gateway pods.
    app.include_router(admin.router, prefix="/v1")
    app.include_router(work.router, prefix="/v1")
    instrument_otel_metrics(app, role=config.mode)
    instrument_app(app, role=config.mode)

    if config.mode == "gateway":
        from pathlib import Path as _Path

        from fastapi.staticfiles import StaticFiles

        from nemo_retriever.service.routers import dashboard

        app.include_router(dashboard.router, prefix="/v1/dashboard")
        _dashboard_static = _Path(__file__).parent / "dashboard" / "static"
        if _dashboard_static.is_dir():
            app.mount(
                "/v1/dashboard/static",
                StaticFiles(directory=str(_dashboard_static)),
                name="dashboard-static",
            )

    @app.get("/v1/live", tags=["system"], summary="Shallow liveness probe")
    async def live() -> dict:
        """Report whether this service process can answer HTTP requests."""
        return {"status": "ok", "mode": config.mode}

    @app.get("/v1/health", tags=["system"], summary="Deep readiness probe")
    async def health() -> JSONResponse:
        """Report whether this service role is ready to serve its workload."""
        base: dict = {"status": "ok", "mode": config.mode}
        if (
            config.mode in ("standalone", "realtime", "batch")
            and config.local_models.enabled
            and config.local_models.warmup_on_startup
        ):
            from nemo_retriever.service.services.pipeline_executor import (
                get_service_warmup_status,
            )

            warmup = get_service_warmup_status()
            base["models_warm"] = bool(warmup.get("complete"))
            base["local_models_warmup"] = warmup
            if not warmup.get("complete"):
                base["status"] = "starting"
        if config.mode == "gateway":
            from nemo_retriever.service.services.proxy import get_proxy

            proxy = get_proxy()
            if proxy is None:
                base["status"] = "unavailable"
                base["backends"] = {"status": "unavailable", "error": "Gateway proxy not initialised"}
            else:
                from nemo_retriever.service.services.pipeline_pool import PoolType

                realtime, batch = await asyncio.gather(
                    proxy.check_backend(PoolType.REALTIME),
                    proxy.check_backend(PoolType.BATCH),
                )
                base["backends"] = {
                    "realtime": realtime,
                    "batch": batch,
                }
                if any(backend["status"] != "ok" for backend in base["backends"].values()):
                    base["status"] = "unavailable"

        status_code = 200 if base["status"] == "ok" else 503

        return JSONResponse(status_code=status_code, content=base)

    @app.exception_handler(Exception)
    async def _unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled exception on %s %s", request.method, request.url.path)
        return JSONResponse(
            status_code=500,
            content={
                "detail": f"{type(exc).__name__}: {exc}",
                "method": request.method,
                "path": request.url.path,
                "mode": config.mode,
            },
        )

    return app
