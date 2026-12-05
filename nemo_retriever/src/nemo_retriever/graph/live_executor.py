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
from typing import Any

import pandas as pd

from nemo_retriever.common.input_files import (
    _is_explicit_glob_path,
    expand_input_file_patterns,
    raise_input_path_not_found,
)
from nemo_retriever.common.ray_resource_hueristics import gather_cluster_resources
from nemo_retriever.common.ray_runtime import ensure_local_ray_runtime
from nemo_retriever.graph.executor import RayDataExecutor, _concurrency_target
from nemo_retriever.graph.operator_resolution import resolve_graph
from nemo_retriever.graph.pipeline_graph import Node

logger = logging.getLogger(__name__)

# Calls queued on one actor beyond the one it is running, so an actor never waits on the driver.
_CALLS_IN_FLIGHT_PER_ACTOR = 4
# Files read per source batch. Reading lazily starts the first stage before the last file is read.
_SOURCE_FILES_PER_BATCH = 16
_ACTOR_MAX_RESTARTS = 3
_END = object()


class _StageActor:
    """One graph operator, constructed once in a Ray actor."""

    def __init__(self, operator_class: type, operator_kwargs: dict[str, Any]) -> None:
        self._operator = operator_class(**operator_kwargs)

    def run(self, frame: pd.DataFrame) -> pd.DataFrame:
        return self._operator.run(frame)


class _ActorPool:
    """The long-lived actors of one stage."""

    def __init__(self, ray: Any, node: Node, *, size: int, num_cpus: float, num_gpus: float, batch_size: int) -> None:
        self.operator_class = node.operator_class
        self.operator_kwargs = node.operator_kwargs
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

    def serves(self, node: Node) -> bool:
        return self.operator_class is node.operator_class and self.operator_kwargs == node.operator_kwargs


class LiveActorPools:
    """Stage actor pools shared by every ``LiveExecutor`` that is given this object.

    Pools are keyed by node name and its occurrence in the graph. A later graph
    reuses a pool when its node has the same operator class and constructor
    arguments, so models load once.
    """

    def __init__(self) -> None:
        self._pools: dict[tuple[str, int], _ActorPool] = {}
        self._lock = threading.Lock()
        self._ray: Any = None

    def close(self) -> None:
        """Stop every actor and release its CPU, GPU, and model memory."""
        with self._lock:
            for key in list(self._pools):
                self._kill(key)

    def _kill(self, key: tuple[str, int]) -> None:
        for actor in self._pools.pop(key).actors:
            self._ray.kill(actor, no_restart=True)


class LiveExecutor(RayDataExecutor):
    """Run a graph on long-lived Ray actors instead of a Ray Data pipeline.

    Pool sizes, CPU and GPU reservations, and stage batch sizes come from the
    same node overrides and resource preflight as :class:`RayDataExecutor`.
    The first ``ingest`` call creates the actors; later calls on the same
    ``pools`` reuse them, so a call pays no actor or model start-up.

    Operators marked ``REQUIRES_GLOBAL_BATCH``, including a VDB upload, run in
    the calling process. Result row order is not preserved.
    """

    def __init__(self, graph: Any, *, pools: LiveActorPools, **kwargs: Any) -> None:
        super().__init__(graph, **kwargs)
        self._pools = pools

    def _ensure_pools(self, ray: Any, nodes: list[Node]) -> list[_ActorPool]:
        pools = self._pools._pools
        keys = [
            (node.name, sum(other.name == node.name for other in nodes[:index])) for index, node in enumerate(nodes)
        ]
        with self._pools._lock:
            self._pools._ray = ray
            for key, node in zip(keys, nodes):
                if key in pools and not pools[key].serves(node):
                    logger.info("Live stage %s changed configuration; restarting its actors.", node.name)
                    self._pools._kill(key)
            missing = [node for key, node in zip(keys, nodes) if key not in pools]
            if not missing:
                return [pools[key] for key in keys]
            cluster = gather_cluster_resources(ray)
            cluster = (
                self._preflight_resources(
                    missing, cluster.available_cpu_count(), cluster.available_gpu_count(), cluster_resources=cluster
                )
                or cluster
            )
            for key, node in zip(keys, nodes):
                if key in pools:
                    continue
                overrides = self._node_overrides.get(node.name, {})
                pools[key] = _ActorPool(
                    ray,
                    node,
                    size=_concurrency_target(overrides.get("concurrency", 1)),
                    num_cpus=overrides.get("num_cpus", self._default_num_cpus),
                    num_gpus=self._scheduled_num_gpus(node, overrides, cluster.available_gpu_count()),
                    batch_size=self._node_batch_size(node, overrides),
                )
            return [pools[key] for key in keys]

    def _ingest_graph(
        self,
        data: Any,
        *,
        return_results: bool,
        validate_batch: Callable[[pd.DataFrame], None] | None = None,
    ) -> pd.DataFrame:
        ray = ensure_local_ray_runtime(self._ray_address)
        nodes = self._linearize(resolve_graph(self.graph, gather_cluster_resources(ray)))
        sink_index = self._stream_ingest_index(nodes, require_terminal=not return_results)
        if sink_index is not None and not nodes[sink_index].operator._supports_stream_ingest():
            if not return_results:
                raise ValueError("return_results=False in live mode requires a terminal VDB that supports streaming")
            sink_index = None
        remote = [node for node in nodes if not getattr(node.operator_class, "REQUIRES_GLOBAL_BATCH", False)]
        stage_pools = self._ensure_pools(ray, remote)

        failed = threading.Event()
        errors: list[BaseException] = []
        frames: Iterable[pd.DataFrame] = self._source_frames(data)
        threads = []
        for node, pool in zip(remote, stage_pools):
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

        try:
            if sink_index is None:
                result = _concat(list(checked()))
                for node in nodes:
                    if node not in remote:
                        result = node.operator.run(result)
                results = [result]
            else:
                submitted_records = nodes[sink_index].operator._stream_ingest(checked())
        except BaseException:
            failed.set()
            raise
        finally:
            for thread in threads:
                thread.join()
        if errors:
            raise errors[0]
        if not return_results:
            return pd.DataFrame([{"input_rows": input_rows, "submitted_records": submitted_records}])
        result = _concat(results)
        if sink_index is not None:
            for node in nodes[sink_index + 1 :]:
                result = node.operator.run(result)
        return result

    @staticmethod
    def _source_frames(data: Any) -> Iterator[pd.DataFrame]:
        if isinstance(data, pd.DataFrame):
            yield data
            return
        if not isinstance(data, (str, list)):
            raise TypeError(f"data must be a pandas.DataFrame, file path, or list of paths, got {type(data).__name__}")
        rows = []
        for path in expand_input_file_patterns(data):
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
        _put(output, _END, failed)
