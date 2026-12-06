# SPDX-FileCopyrightText: Copyright (c) 2024-25, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Executor that keeps one pool of Ray actors per graph stage alive between ingest calls."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
import logging
from pathlib import Path
import queue
import threading
import time
from functools import partial
from typing import Any

import pandas as pd
from pydantic import BaseModel

from nemo_retriever.common.input_files import (
    _is_explicit_glob_path,
    expand_input_file_patterns,
    raise_input_path_not_found,
)
from nemo_retriever.common.ray_resource_hueristics import ClusterResources, gather_cluster_resources
from nemo_retriever.common.ray_runtime import ensure_local_ray_runtime
from nemo_retriever.graph.executor import _RESOURCE_RELEASE_WAIT_SECONDS, RayDataExecutor, _concurrency_target
from nemo_retriever.graph.operator_resolution import resolve_graph
from nemo_retriever.graph.pipeline_graph import Node
from nemo_retriever.operators.vdb import IngestVdbOperator

logger = logging.getLogger(__name__)

# Calls queued on one actor beyond the one it is running, so an actor never waits on the driver.
_CALLS_IN_FLIGHT_PER_ACTOR = 4
# Files read per source batch. Reading lazily starts the first stage before the last file is read.
_SOURCE_FILES_PER_BATCH = 16
_ACTOR_MAX_RESTARTS = 3
# How long a new stage waits for the CPUs and GPUs of actors that were just stopped.
_RELEASE_WAIT_SECONDS = 10.0
_END = object()


class _StageActor:
    """One graph operator, constructed once in a Ray actor."""

    def __init__(self, operator_class: type, operator_kwargs: dict[str, Any]) -> None:
        self._operator = operator_class(**operator_kwargs)

    def run(self, frame: pd.DataFrame) -> pd.DataFrame:
        # Call the operator as batch mode does, so operators that turn a failed batch into error rows still do.
        result = self._operator(frame)
        # PDF extraction returns a list of error records when a whole batch fails.
        return result if isinstance(result, pd.DataFrame) else pd.DataFrame(result)


class _ActorPool:
    """The long-lived actors of one stage."""

    def __init__(self, ray: Any, node: Node, *, size: int, num_cpus: float, num_gpus: float, batch_size: int) -> None:
        self.config = _stage_config(node, size, num_cpus, num_gpus, batch_size)
        self.batch_size = batch_size
        self.calls_per_actor = _CALLS_IN_FLIGHT_PER_ACTOR * int(getattr(node.operator_class, "UDF_THREADS", 1))
        self.actors = [
            ray.remote(_StageActor)
            .options(
                num_cpus=num_cpus,
                num_gpus=num_gpus,
                max_concurrency=int(getattr(node.operator_class, "UDF_THREADS", 1)),
                max_restarts=_ACTOR_MAX_RESTARTS,
                max_task_retries=_ACTOR_MAX_RESTARTS,
            )
            .remote(node.operator_class, node.operator_kwargs)
            for _ in range(size)
        ]


class LiveActorPools:
    """Stage actor pools shared by every ``LiveExecutor`` that is given this object.

    Pools are keyed by node name and its occurrence in the graph. A later graph
    reuses a pool when its node has the same operator class and constructor
    arguments, so models load once.
    """

    def __init__(self) -> None:
        self._pools: dict[tuple[str, int], _ActorPool] = {}
        # Held for a whole ingest call: calls that share pools run one at a time.
        self._lock = threading.Lock()
        self._ray: Any = None

    def close(self) -> None:
        """Stop every actor and release its CPU, GPU, and model memory.

        Waits for a running ``ingest`` call to finish, so do not call it from
        inside one.
        """
        with self._lock:
            self._close_locked()

    def _close_locked(self) -> None:
        for key in list(self._pools):
            self._kill(key)

    def _kill(self, key: tuple[str, int]) -> None:
        for actor in self._pools.pop(key).actors:
            self._ray.kill(actor, no_restart=True)


def plan_resources(ray: Any) -> ClusterResources:
    """Cluster resources for planning a live graph: totals, so loaded actors do not shrink the plan."""
    cluster = gather_cluster_resources(ray)
    return cluster.model_copy(update={"available_resources": cluster.total_resources})


def _fits(ray: Any, missing: list[tuple[Node, dict[str, Any]]], wait_seconds: float) -> bool:
    """Whether free CPUs and GPUs hold the planned actors, waiting for killed actors to release theirs."""
    cpus = sum(config["size"] * config["num_cpus"] for _node, config in missing)
    gpus = sum(config["size"] * config["num_gpus"] for _node, config in missing)
    deadline = time.monotonic() + wait_seconds
    while True:
        free = ray.available_resources()
        if free.get("CPU", 0.0) >= cpus and free.get("GPU", 0.0) >= gpus:
            return True
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.1)


def _comparable(value: Any) -> Any:
    """Snapshot operator arguments so params models and ``functools.partial`` compare by content."""
    if isinstance(value, BaseModel):
        # Private attributes record how API keys were given, which the model fields alone do not show.
        return (type(value), value.model_dump(), _comparable(dict(value.__pydantic_private__ or {})))
    if isinstance(value, partial):
        return (value.func, _comparable(value.args), _comparable(value.keywords))
    if isinstance(value, dict):
        return {key: _comparable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_comparable(item) for item in value]
    return value


def _stage_config(node: Node, size: int, num_cpus: float, num_gpus: float, batch_size: int) -> tuple:
    return (node.operator_class, _comparable(node.operator_kwargs), size, num_cpus, num_gpus, batch_size)


class LiveExecutor(RayDataExecutor):
    """Run a graph on long-lived Ray actors instead of a Ray Data pipeline.

    Pool sizes, CPU and GPU reservations, and stage batch sizes come from the
    same node overrides and resource preflight as :class:`RayDataExecutor`.
    The first ``ingest`` call creates the actors; later calls on the same
    ``pools`` reuse them, so a call pays no actor or model start-up.

    A VDB upload and the stages after it run in the calling process. Other
    operators marked ``REQUIRES_GLOBAL_BATCH`` are rejected. Calls that share
    ``pools`` run one at a time. Result row order is not preserved.
    """

    def __init__(self, graph: Any, *, pools: LiveActorPools, **kwargs: Any) -> None:
        super().__init__(graph, **kwargs)
        self._pools = pools

    def _ensure_pools(self, ray: Any, nodes: list[Node]) -> list[_ActorPool]:
        pools = self._pools._pools
        self._pools._ray = ray
        keys = [
            (node.name, sum(other.name == node.name for other in nodes[:index])) for index, node in enumerate(nodes)
        ]
        cluster = plan_resources(ray)
        # Sizes automatically planned pools; feasibility is checked below against free resources.
        self._preflight_resources(nodes, cluster.total_cpu_count(), cluster.total_gpu_count())
        configs = []
        for node in nodes:
            overrides = self._node_overrides.get(node.name, {})
            configs.append(
                dict(
                    size=_concurrency_target(overrides.get("concurrency", 1)),
                    num_cpus=overrides.get("num_cpus", self._default_num_cpus),
                    num_gpus=self._scheduled_num_gpus(node, overrides, cluster.total_gpu_count()),
                    batch_size=self._node_batch_size(node, overrides),
                )
            )
        changed = [
            key
            for key, node, config in zip(keys, nodes, configs)
            if key in pools and pools[key].config != _stage_config(node, **config)
        ]
        for key in changed:
            logger.info("Live stage %s changed configuration; restarting its actors.", key[0])
            self._pools._kill(key)
        missing = [(node, config) for key, node, config in zip(keys, nodes, configs) if key not in pools]
        unused = [key for key in pools if key not in keys]
        if missing and not _fits(ray, missing, _RELEASE_WAIT_SECONDS if not unused else _RESOURCE_RELEASE_WAIT_SECONDS):
            # Free the loaded stages this graph does not use, then check once more.
            for key in unused:
                self._pools._kill(key)
            if not unused or not _fits(ray, missing, _RELEASE_WAIT_SECONDS):
                raise ValueError(
                    "Infeasible Ray CPU/GPU plan: free resources cannot hold live stages "
                    f"{[node.name for node, _config in missing]}. "
                    "Call close() to release the actors that are already loaded."
                )
        missing_keys = [key for key in keys if key not in pools]
        for key, (node, config) in zip(missing_keys, missing):
            pools[key] = _ActorPool(ray, node, **config)
        return [pools[key] for key in keys]

    def _ingest_graph(
        self,
        data: Any,
        *,
        return_results: bool,
        validate_batch: Callable[[pd.DataFrame], None] | None = None,
    ) -> pd.DataFrame:
        ray = ensure_local_ray_runtime(self._ray_address)
        nodes = self._linearize(resolve_graph(self.graph, plan_resources(ray)))
        is_global = [bool(getattr(node.operator_class, "REQUIRES_GLOBAL_BATCH", False)) for node in nodes]
        split = is_global.index(True) if True in is_global else len(nodes)
        remote, driver = nodes[:split], nodes[split:]
        if driver and not isinstance(driver[0].operator, IngestVdbOperator):
            raise ValueError(
                f"run_mode='live' does not support {driver[0].name}, which needs the whole dataset in one batch. "
                "Use run_mode='batch'."
            )
        stream = bool(driver) and driver[0].operator._supports_stream_ingest()
        if not return_results and (not stream or len(driver) > 1):
            raise ValueError("return_results=False requires a terminal VDB that supports streaming")
        with self._pools._lock:
            try:
                return self._run(ray, remote, driver, data, stream, return_results, validate_batch)
            except ray.exceptions.RayActorError:
                # An actor is out of restarts: drop this graph's actors so the next call starts new ones.
                self._pools._close_locked()
                raise

    def _run(
        self,
        ray: Any,
        remote: list[Node],
        driver: list[Node],
        data: Any,
        stream: bool,
        return_results: bool,
        validate_batch: Callable[[pd.DataFrame], None] | None,
    ) -> pd.DataFrame:
        failed = threading.Event()
        errors: list[BaseException] = []
        frames: Iterable[pd.DataFrame] = self._source_frames(data)
        threads = []
        for node, pool in zip(remote, self._ensure_pools(ray, remote)):
            output: queue.Queue = queue.Queue(maxsize=2 * _CALLS_IN_FLIGHT_PER_ACTOR)
            thread = threading.Thread(
                target=_run_stage,
                args=(ray, pool, frames, output, failed, errors),
                name=f"live-{node.name}",
                daemon=True,
            )
            thread.start()
            threads.append(thread)
            frames = _drain(output, failed)

        results: list[pd.DataFrame] = []
        input_rows = 0

        def checked() -> Iterator[pd.DataFrame]:
            nonlocal input_rows
            for frame in frames:
                if validate_batch is not None:
                    validate_batch(frame)
                input_rows += len(frame)
                if return_results:
                    results.append(frame)
                yield frame
            if errors:
                raise errors[0]

        try:
            if stream:
                submitted_records = driver[0].operator._stream_ingest(checked())
                if not return_results:
                    return pd.DataFrame([{"input_rows": input_rows, "submitted_records": submitted_records}])
                driver = driver[1:]
            else:
                for _frame in checked():
                    pass
            result = _concat(results)
            for node in driver:
                result = node.operator.run(result)
            return result
        except BaseException:
            failed.set()
            raise
        finally:
            for thread in threads:
                thread.join()

    @staticmethod
    def _source_frames(data: Any) -> Iterator[pd.DataFrame]:
        if isinstance(data, pd.DataFrame):
            yield data
            return
        if not isinstance(data, (str, list)):
            raise TypeError(f"data must be a pandas.DataFrame, file path, or list of paths, got {type(data).__name__}")
        rows = []
        paths = expand_input_file_patterns(data)
        if not any(Path(path).is_file() for path in paths):
            raise FileNotFoundError(f"No input files found for {data!r}")
        for path in paths:
            file_path = Path(path)
            if file_path.is_file():
                rows.append({"bytes": file_path.read_bytes(), "path": str(file_path.resolve())})
            elif not _is_explicit_glob_path(path):
                raise_input_path_not_found(path)
            if len(rows) == _SOURCE_FILES_PER_BATCH:
                yield pd.DataFrame(rows)
                rows = []
        if rows:
            yield pd.DataFrame(rows)


def _concat(frames: list[pd.DataFrame]) -> pd.DataFrame:
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _rebatch(frames: Iterable[pd.DataFrame], batch_size: int) -> Iterator[pd.DataFrame]:
    """Regroup frames into frames of ``batch_size`` rows; the last may be smaller."""
    held: list[pd.DataFrame] = []
    held_rows = 0
    for frame in frames:
        if len(frame) == 0:
            continue
        held.append(frame)
        held_rows += len(frame)
        if held_rows < batch_size:
            continue
        merged = _concat(held) if len(held) > 1 else frame
        for start in range(0, held_rows - held_rows % batch_size, batch_size):
            yield merged.iloc[start : start + batch_size]
        held = [merged.iloc[held_rows - held_rows % batch_size :]] if held_rows % batch_size else []
        held_rows %= batch_size
    if held_rows:
        yield _concat(held) if len(held) > 1 else held[0]


def _put(output: queue.Queue, item: Any, failed: threading.Event) -> None:
    while not failed.is_set():
        try:
            output.put(item, timeout=0.1)
            return
        except queue.Full:
            continue


def _drain(source: queue.Queue, failed: threading.Event) -> Iterator[pd.DataFrame]:
    while True:
        try:
            item = source.get(timeout=0.1)
        except queue.Empty:
            if failed.is_set():
                return
            continue
        if item is _END:
            return
        yield item


def _run_stage(
    ray: Any,
    pool: _ActorPool,
    frames: Iterable[pd.DataFrame],
    output: queue.Queue,
    failed: threading.Event,
    errors: list[BaseException],
) -> None:
    """Send batches to the least-loaded actor and pass each result on as it completes."""
    in_flight: dict[Any, int] = {}
    load = [0] * len(pool.actors)

    def collect(block: bool) -> None:
        done, _ = ray.wait(list(in_flight), num_returns=1, timeout=None if block else 0)
        for ref in done:
            load[in_flight.pop(ref)] -= 1
            _put(output, ray.get(ref), failed)

    try:
        for frame in _rebatch(frames, pool.batch_size):
            while min(load) >= pool.calls_per_actor:
                collect(block=True)
            if failed.is_set():
                return
            index = load.index(min(load))
            in_flight[pool.actors[index].run.remote(frame)] = index
            load[index] += 1
            collect(block=False)
        while in_flight and not failed.is_set():
            collect(block=True)
    except BaseException as error:  # noqa: BLE001 - reported to the caller of ingest()
        errors.append(error)
        failed.set()
    finally:
        if in_flight:  # after a failure: leave no call running on the actors for the next ingest to wait behind
            for ref in in_flight:
                ray.cancel(ref)
            ray.wait(list(in_flight), num_returns=len(in_flight), fetch_local=False)
        _put(output, _END, failed)
