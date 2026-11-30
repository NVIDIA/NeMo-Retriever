# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Detached, credential-safe configuration reports (not replay artifacts).

Capture uses the graph and scheduling decisions already made by execution.
It never resolves a graph, starts a runtime, or inspects a live model.
"""

from __future__ import annotations

import inspect
import math
import os
import platform
import re
from dataclasses import fields, is_dataclass
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit
from uuid import uuid4

from pydantic import BaseModel

_REDACTED = "[REDACTED]"
_ENVIRONMENT = (
    "CUDA_VISIBLE_DEVICES",
    "HF_HOME",
    "HF_HUB_CACHE",
    "HF_HUB_OFFLINE",
    "RETRIEVER_ENABLE_TORCH_TRT",
    "RETRIEVER_NEMOTRON_OCR_MODEL_DIR",
    "NEMOTRON_OCR_MODEL_DIR",
    "NEMOTRON_OCR_V2_MODEL_DIR",
    "AUDIO_GRPC_ENDPOINT",
    "AUDIO_FUNCTION_ID",
    "RETRIEVER_PARAKEET_SEGMENT_GAP_SECS",
    "RETRIEVER_PARAKEET_MAX_SEGMENT_SECS",
    "RETRIEVER_PARAKEET_MAX_CHUNK_SECS",
    "VLLM_DEEP_GEMM_WARMUP",
    "VLLM_USE_FLASHINFER_SAMPLER",
)


def _secret(name: str) -> bool:
    # Do not confuse token counts or tokenizer settings with credentials.
    normalized = re.sub(r"[^a-z0-9]", "_", name.lower())
    compact = normalized.replace("_", "")
    return (
        normalized in {"key", "token", "sig", "signature", "headers", "storage_options", "auth", "connection_string"}
        or bool(
            set(normalized.split("_"))
            & {"password", "passwd", "secret", "authorization", "cookie", "credential", "credentials"}
        )
        or compact.endswith(
            (
                "apikey",
                "token",
                "accesskey",
                "accesskeyid",
                "privatekey",
                "secretkey",
                "accountkey",
            )
        )
    )


def _safe_string(value: str) -> str:
    if "://" not in value:
        return value

    # Parse comma-separated Parse endpoints individually, and sanitize URLs
    # embedded in prompts without changing the surrounding prompt text.
    return re.sub(
        r"[A-Za-z][A-Za-z0-9+.-]*://[^\s<>\"']+",
        lambda match: ",".join(
            _safe_url(endpoint) for endpoint in re.split(r",(?=[A-Za-z][A-Za-z0-9+.-]*://)", match.group(0))
        ),
        value,
    )


def _safe_url(value: str) -> str:
    try:
        parsed = urlsplit(value)
        # Query parameters and fragments can carry signed URLs or arbitrary
        # credentials. Retain their names, never their values.
        netloc = parsed.netloc.rsplit("@", 1)[-1]
        query = urlencode([(key, _REDACTED) for key, _ in parse_qsl(parsed.query, keep_blank_values=True)])
        return urlunsplit((parsed.scheme, netloc, parsed.path, query, _REDACTED if parsed.fragment else ""))
    except ValueError:
        return _REDACTED


def json_value(value: Any, *, name: str = "", _active: set[int] | None = None) -> Any:
    """Normalize without invoking repr, custom serializers, or opaque iterators.

    Unknown objects, cycles, and nonfinite floats have explicit descriptors.
    Raw document payloads are never passed to this function by the recorder.
    """
    if _secret(name):
        return None if value is None else _REDACTED
    if name == "meta_dataframe" and value is not None:
        return {"unavailable": "input data omitted", "type": f"{type(value).__module__}.{type(value).__qualname__}"}
    if value is None or isinstance(value, (bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else {"unavailable": "nonfinite number"}
    if isinstance(value, str):
        return _safe_string(value)
    active = set() if _active is None else _active
    identity = id(value)
    if len(active) >= 32:
        return {"unavailable": "maximum configuration depth exceeded"}
    if identity in active:
        return {"unavailable": "recursive value"}
    active.add(identity)
    try:
        if isinstance(value, BaseModel):
            return {key: json_value(getattr(value, key), name=key, _active=active) for key in type(value).model_fields}
        if is_dataclass(value) and not isinstance(value, type):
            return {f.name: json_value(getattr(value, f.name), name=f.name, _active=active) for f in fields(value)}
        if isinstance(value, dict):
            return {
                str(key) if isinstance(key, (str, int, float, bool)) else "<opaque key>": json_value(
                    item, name=key if isinstance(key, str) else "", _active=active
                )
                for key, item in value.items()
            }
        if isinstance(value, (list, tuple)):
            return [json_value(item, _active=active) for item in value]
        return {"unavailable": "opaque value", "type": f"{type(value).__module__}.{type(value).__qualname__}"}
    except Exception:
        # Reporting extensions must not replace the result/error of ingestion.
        return {"unavailable": "configuration could not be inspected"}
    finally:
        active.remove(identity)


def configured(ingestor: Any) -> dict[str, Any]:
    """Project the existing fluent state; no second mutable settings store."""
    stage_names = (
        "extract",
        "text",
        "html",
        "audio_chunk",
        "asr",
        "video_frame",
        "video_text_dedup",
        "av_fuse",
        "embed",
        "caption",
        "dedup",
        "store",
        "vdb_upload",
        "webhook",
    )
    constructor = (
        "ray_address",
        "ray_log_to_driver",
        "debug",
        "allow_no_gpu",
        "batch_size",
        "num_cpus",
        "num_gpus",
        "node_overrides",
        "show_progress",
        "error_policy",
    )
    return json_value(
        {
            "constructor": {name: getattr(ingestor, "_" + name) for name in constructor},
            "stages": {name: getattr(ingestor, "_" + name + "_params") for name in stage_names},
            "extraction_mode": ingestor._extraction_mode,
            "split_config": ingestor._split_config,
            "stage_order": ingestor._stage_order,
            "url_fetch": ingestor._url_fetch_params,
            "inputs": {
                "files": len(ingestor._documents),
                "urls": len(ingestor._urls),
                "buffers": len(ingestor._buffers),
                "texts": len(ingestor._inline_texts or []),
            },
        }
    )


def current_report(ingestor: Any) -> dict[str, Any]:
    return {"schema_version": 1, "run_mode": ingestor._run_mode, "configured": configured(ingestor)}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class RunConfigReport:
    """One bounded report, enriched at the actual planning/execution boundaries."""

    def __init__(self, ingestor: Any) -> None:
        self.data = current_report(ingestor)
        self.data.update(
            {
                "run": {"id": str(uuid4()), "status": "running", "started_at": _now(), "finished_at": None},
                "execution": {},
                "effective": {"plans": [], "graphs": []},
                "runtime": {
                    "python": platform.python_version(),
                    "packages": {},
                    "driver_environment": json_value(
                        {key: os.environ[key] for key in _ENVIRONMENT if key in os.environ}
                    ),
                },
                "coverage": {
                    "graphs": "not_resolved",
                    "limitations": [
                        "Worker-internal model defaults, actual actor placement, and remote deployment "
                        "configuration are not observed.",
                        "Opaque values use descriptors; credentials, headers, storage options, and URL query "
                        "values are redacted.",
                        "Input contents and paths are omitted; supply a dataset identity alongside benchmark results.",
                    ],
                },
            }
        )
        for package in ("nemo-retriever", "ray", "pandas", "pyarrow"):
            try:
                self.data["runtime"]["packages"][package] = version(package)
            except PackageNotFoundError:
                self.data["runtime"]["packages"][package] = None

    def plan(self, **values: Any) -> None:
        self.data["effective"]["plans"].append(json_value(values))

    def attach(self, executor: Any, phase: str) -> Any:
        graphs = self.data["effective"]["graphs"]
        entry = {"graph_id": f"graph_{len(graphs)}", "phase": phase, "resolved": False, "nodes": []}
        graphs.append(entry)
        executor._config_capture = GraphConfigCapture(entry, self.data["coverage"])
        return executor

    def finish(self, status: str) -> None:
        self.data["run"].update(status=status, finished_at=_now())


class GraphConfigCapture:
    """Capture concrete graph kwargs and final scheduling without live objects."""

    def __init__(self, entry: dict[str, Any], coverage: dict[str, Any]) -> None:
        self.entry = entry
        self.coverage = coverage
        self._nodes: dict[int, dict[str, Any]] = {}

    def resolved(self, graph: Any, resources: Any) -> None:
        self.entry["resources"] = json_value(resources)
        self.entry["resolved"] = True
        # Streaming executors may resolve the graph again for a second segment.
        self._nodes = {}
        nodes: list[Any] = []

        def visit(node: Any) -> None:
            if id(node) in self._nodes:
                return
            record: dict[str, Any] = {"node_id": f"node_{len(nodes)}"}
            self._nodes[id(node)] = record
            nodes.append(node)
            for child in node.children:
                visit(child)

        for root in graph.roots:
            visit(root)
        old = {n["node_id"]: n for n in self.entry["nodes"]}
        records = []
        for node in nodes:
            record = self._nodes[id(node)]
            record.update(
                {
                    "name": node.name,
                    "operator_class": f"{node.operator_class.__module__}.{node.operator_class.__qualname__}",
                    "operator_kwargs": json_value(node.operator_kwargs),
                    "children": [self._nodes[id(child)]["node_id"] for child in node.children],
                }
            )
            if record["node_id"] in old and "execution" in old[record["node_id"]]:
                record["execution"] = old[record["node_id"]]["execution"]
            try:
                record["constructor_defaults"] = json_value(
                    {
                        key: param.default
                        for key, param in inspect.signature(node.operator_class.__init__).parameters.items()
                        if key != "self" and param.default is not inspect.Parameter.empty
                    }
                )
            except (TypeError, ValueError):
                record["constructor_defaults"] = {"unavailable": "signature unavailable"}
            records.append(record)
        self.entry["roots"] = [self._nodes[id(node)]["node_id"] for node in graph.roots]
        self.entry["nodes"] = records
        self.coverage["graphs"] = "resolved_driver_configuration"

    def scheduling(self, node: Any, **values: Any) -> None:
        self._nodes[id(node)]["execution"] = json_value(values)

    def stream_sink(self, node: Any, **values: Any) -> None:
        # The streaming sink runs from the original graph on the driver rather
        # than from the cloned graph used to build the Ray dataset.
        for record in self.entry["nodes"]:
            if record["name"] == node.name:
                record["execution"] = json_value(values)
                break
