# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Executor that keeps one pool of Ray actors per graph stage alive between ingest calls."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Collection, Iterable, Iterator
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
import threading
import time
from types import ModuleType
from typing import TYPE_CHECKING, Any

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
from nemo_retriever.graph.pipeline_graph import Graph, Node
from nemo_retriever.operators.vdb import IngestVdbOperator

if TYPE_CHECKING:
    from ray import ObjectRef
    from ray.actor import ActorHandle

# Calls queued on one actor thread beyond the one it is running, so an actor never waits on the driver.
_CALLS_QUEUED_PER_THREAD = 4
# Files read per source batch. Reading lazily starts the first stage before the last file is read.
_SOURCE_FILES_PER_BATCH = 16
_ACTOR_MAX_RESTARTS = 3
# How long a new stage waits for the CPUs and GPUs of actors that were just stopped.
_RELEASE_WAIT_SECONDS = 10.0

LiveInput = pd.DataFrame | str | list[str]


class _StageActor:
    """One graph operator, constructed once in a Ray actor."""

    def __init__(self, operator_class: type, operator_kwargs: dict[str, object]) -> None:
        self._operator = operator_class(**operator_kwargs)

    def run(self, frame: pd.DataFrame) -> pd.DataFrame:
        # Call the operator as batch mode does, so operators that turn a failed batch into error rows still do.
        result = self._operator(frame)
        # PDF extraction returns a list of error records when a whole batch fails.
        return result if isinstance(result, pd.DataFrame) else pd.DataFrame(result)


@dataclass(frozen=True)
class _StageSpec:
    """Everything that decides whether loaded actors can serve a graph node."""

    name: str
    operator_class: type
    arguments: object
    actors: int
    num_cpus: float
    num_gpus: float
    batch_size: int
    # The planner chose the actor count and GPU share, so loaded actors with others can serve this node.
    auto_sized: bool


@dataclass(frozen=True, eq=False)
class _Stage:
    spec: _StageSpec
    actors: list[ActorHandle]
    threads: int


def _comparable(value: object) -> object:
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


def sets_gpu_share(node_overrides: dict[str, dict[str, Any]], *params: object) -> bool:
    """Whether the caller set a stage's GPU share through node overrides or a params model's ``batch_tuning``."""
    if any("num_gpus" in override for override in node_overrides.values()):
        return True
    for model in params:
        tuning = getattr(model, "batch_tuning", None)
        if tuning is not None and any(
            value is not None for name, value in tuning.model_dump().items() if name.startswith("gpu_")
        ):
            return True
    return False


def _fits(ray: ModuleType, specs: list[_StageSpec], wait_seconds: float) -> bool:
    """Whether free CPUs and GPUs hold the planned actors, waiting for stopped actors to release theirs."""
    cpus = sum(spec.actors * spec.num_cpus for spec in specs)
    gpus = sum(spec.actors * spec.num_gpus for spec in specs)
    deadline = time.monotonic() + wait_seconds
    while True:
        free = ray.available_resources()
        if free.get("CPU", 0.0) >= cpus and free.get("GPU", 0.0) >= gpus:
            return True
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.1)


class LiveActorPools:
    """Stage actors shared by every ``LiveExecutor`` given this object, so models load once."""

    def __init__(self) -> None:
        self.stages: list[_Stage] = []
        # Held for a whole ingest call: calls that share this object run one at a time.
        self.lock = threading.Lock()

    def close(self) -> None:
        """Stop every actor and release its CPU, GPU, and model memory, after a running ``ingest`` call finishes."""
        with self.lock:
            self.stop(self.stages)

    def stop(self, stages: list[_Stage]) -> None:
        import ray

        for stage in list(stages):
            self.stages.remove(stage)
            for actor in stage.actors:
                ray.kill(actor, no_restart=True)

    def _reuse(self, specs: list[_StageSpec], *, any_size: bool) -> list[_Stage | None]:
        """Pair each spec with a loaded stage that can serve it; ``any_size`` lets planner-sized stages keep theirs."""
        idle = list(self.stages)
        reused: list[_Stage | None] = []
        for spec in specs:
            for stage in idle:
                loaded = stage.spec
                keeps = any_size and spec.auto_sized
                if loaded == (replace(spec, actors=loaded.actors, num_gpus=loaded.num_gpus) if keeps else spec):
                    idle.remove(stage)
                    reused.append(stage)
                    break
            else:
                reused.append(None)
        return reused

    def acquire(self, ray: ModuleType, wanted: list[tuple[_StageSpec, Node]]) -> list[_Stage]:
        """Return one stage per node, reusing loaded stages and starting the rest."""
        specs = [spec for spec, _node in wanted]
        names = {spec.name for spec in specs}
        # A planner-sized stage keeps the size it loaded with: the plan moves with free GPU memory and the graph.
        reused = self._reuse(specs, any_size=True)
        # A loaded stage of this graph that cannot serve it is replaced; stages of other graphs stay while they fit.
        self.stop([stage for stage in self.stages if stage.spec.name in names and stage not in reused])
        missing = [spec for spec, stage in zip(specs, reused, strict=True) if stage is None]
        if missing:
            exact = self._reuse(specs, any_size=False)
            spare = [stage for stage in self.stages if stage not in exact]
            if not _fits(ray, missing, _RESOURCE_RELEASE_WAIT_SECONDS if spare else _RELEASE_WAIT_SECONDS):
                # Make room: keep only the stages that are loaded exactly as planned.
                self.stop(spare)
                reused = exact
                missing = [spec for spec, stage in zip(specs, reused, strict=True) if stage is None]
                if not spare or not _fits(ray, missing, _RELEASE_WAIT_SECONDS):
                    raise ValueError(
                        f"Infeasible Ray CPU/GPU plan: free resources cannot hold live stages "
                        f"{[spec.name for spec in missing]}. "
                        "Call close() to release the actors that are already loaded."
                    )
        return [stage or self._start(ray, spec, node) for (spec, node), stage in zip(wanted, reused, strict=True)]

    def _start(self, ray: ModuleType, spec: _StageSpec, node: Node) -> _Stage:
        threads = int(getattr(spec.operator_class, "UDF_THREADS", 1))
        actor_class = ray.remote(_StageActor).options(
            num_cpus=spec.num_cpus,
            num_gpus=spec.num_gpus,
            max_concurrency=threads,
            max_restarts=_ACTOR_MAX_RESTARTS,
            max_task_retries=_ACTOR_MAX_RESTARTS,
        )
        actors = [actor_class.remote(spec.operator_class, node.operator_kwargs) for _ in range(spec.actors)]
        self.stages.append(_Stage(spec, actors, threads))
        return self.stages[-1]


class LiveExecutor(RayDataExecutor):
    """Run a graph on long-lived Ray actors instead of a Ray Data pipeline.

    Actor counts, CPU and GPU reservations, and batch sizes come from the same
    node overrides and resource preflight as :class:`RayDataExecutor`. A
    terminal VDB upload runs in the calling process; other operators marked
    ``REQUIRES_GLOBAL_BATCH`` are rejected. Result row order is not preserved.
    """

    def __init__(self, graph: Graph, *, pools: LiveActorPools, gpu_share_set: bool = False, **kwargs: Any) -> None:
        super().__init__(graph, **kwargs)
        self._pools = pools
        # A planner-sized stage keeps its loaded size only while the caller sets no GPU share for any stage.
        self._planner_sized_nodes: Collection[str] = () if gpu_share_set else self._auto_concurrency_nodes

    @staticmethod
    def plan_resources(ray: ModuleType) -> ClusterResources:
        """Cluster totals, so the actors this executor keeps loaded do not shrink the next plan."""
        cluster = gather_cluster_resources(ray)
        return cluster.model_copy(update={"available_resources": cluster.total_resources})

    def _specs(self, nodes: list[Node], cluster: ClusterResources) -> list[_StageSpec]:
        # Sizes automatically planned pools; acquire() checks the result against free resources.
        self._preflight_resources(nodes, cluster.total_cpu_count(), cluster.total_gpu_count())
        specs = []
        for node in nodes:
            overrides = self._node_overrides.get(node.name, {})
            specs.append(
                _StageSpec(
                    name=node.name,
                    operator_class=node.operator_class,
                    arguments=_comparable(node.operator_kwargs),
                    actors=_concurrency_target(overrides.get("concurrency", 1)),
                    num_cpus=overrides.get("num_cpus", self._default_num_cpus),
                    num_gpus=self._scheduled_num_gpus(node, overrides, cluster.total_gpu_count()),
                    batch_size=self._node_batch_size(node, overrides),
                    auto_sized=node.name in self._planner_sized_nodes,
                )
            )
        return specs

    def _ingest_graph(
        self,
        data: LiveInput,
        *,
        return_results: bool,
        validate_batch: Callable[[pd.DataFrame], None] | None = None,
    ) -> pd.DataFrame:
        ray = ensure_local_ray_runtime(self._ray_address)
        cluster = self.plan_resources(ray)
        nodes = self._linearize(resolve_graph(self.graph, cluster))
        is_sink = [isinstance(node.operator, IngestVdbOperator) for node in nodes]
        split = is_sink.index(True) if True in is_sink else len(nodes)
        # The VDB upload and what follows it, such as a webhook, run in this process on the finished rows.
        nodes, (sink, *after_sink) = nodes[:split], [node.operator for node in nodes[split:]] or [None]
        for node in nodes:
            if getattr(node.operator_class, "REQUIRES_GLOBAL_BATCH", False):
                raise ValueError(
                    f"run_mode='live' does not support {node.name}, which needs the whole dataset in one batch. "
                    "Use run_mode='batch'."
                )
        streams = sink is not None and sink._supports_stream_ingest()
        if not return_results and (not streams or after_sink):
            raise ValueError("return_results=False requires a terminal VDB that supports streaming")

        running: list[Iterator[pd.DataFrame]] = []
        with self._pools.lock:
            try:
                frames = self._source_frames(data)
                for stage in self._pools.acquire(ray, list(zip(self._specs(nodes, cluster), nodes, strict=True))):
                    frames = _run_stage(ray, stage, frames)
                    running.append(frames)
                result = _finish(frames, sink, streams=streams, return_results=return_results, validate=validate_batch)
                for operator in after_sink:
                    result = operator.run(result)
                return result
            except ray.exceptions.RayActorError:
                # An actor is out of restarts: stop every actor so the next call starts new ones.
                self._pools.stop(self._pools.stages)
                raise
            finally:
                # After a failure, cancel what the stages still have running, last stage first.
                for stage_frames in reversed(running):
                    stage_frames.close()

    @staticmethod
    def _source_frames(data: LiveInput) -> Iterator[pd.DataFrame]:
        if isinstance(data, pd.DataFrame):
            yield data
            return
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


def _finish(
    frames: Iterable[pd.DataFrame],
    sink: IngestVdbOperator | None,
    *,
    streams: bool,
    return_results: bool,
    validate: Callable[[pd.DataFrame], None] | None,
) -> pd.DataFrame:
    """Validate the last stage's frames, write them to ``sink``, and return the rows or the write summary."""
    results: list[pd.DataFrame] = []
    input_rows = 0

    def checked() -> Iterator[pd.DataFrame]:
        nonlocal input_rows
        for frame in frames:
            if validate is not None:
                validate(frame)
            input_rows += len(frame)
            if return_results:
                results.append(frame)
            yield frame

    if sink is not None and streams:
        submitted_records = sink._stream_ingest(checked())
        if not return_results:
            return pd.DataFrame([{"input_rows": input_rows, "submitted_records": submitted_records}])
    else:
        deque(checked(), maxlen=0)
    result = pd.concat(results, ignore_index=True) if results else pd.DataFrame()
    return result if sink is None or streams else sink.run(result)


def _rebatch(frames: Iterable[pd.DataFrame], batch_size: int) -> Iterator[pd.DataFrame]:
    """Regroup frames into frames of ``batch_size`` rows; the last may be smaller."""
    if batch_size < 1:
        raise ValueError(f"batch_size must be at least 1, got {batch_size}")
    held: list[pd.DataFrame] = []
    rows = 0
    yielded = False
    first_empty: pd.DataFrame | None = None
    for frame in frames:
        if frame.empty:  # holding it would keep it in memory until the next full batch
            if first_empty is None:
                first_empty = frame.iloc[:0]
            continue
        held.append(frame)
        rows += len(frame)
        if rows >= batch_size:
            merged = pd.concat(held, ignore_index=True) if len(held) > 1 else frame
            full = rows - rows % batch_size
            for start in range(0, full, batch_size):
                yield merged.iloc[start : start + batch_size]
            yielded = True
            # Hold no empty remainder: its columns would be added to the next frame, which may be another type.
            held, rows = ([merged.iloc[full:]] if rows > full else []), rows - full
    if rows:
        yield pd.concat(held, ignore_index=True) if len(held) > 1 else held[0]
    elif not yielded and first_empty is not None:
        yield first_empty  # an all-empty input still passes on its columns


def _run_stage(ray: ModuleType, stage: _Stage, frames: Iterable[pd.DataFrame]) -> Iterator[pd.DataFrame]:
    """Send batches to the least-loaded actor and yield each result as it completes."""
    in_flight: dict[ObjectRef, int] = {}
    load = [0] * len(stage.actors)

    def finished(*, block: bool) -> Iterator[pd.DataFrame]:
        done, _ = ray.wait(list(in_flight), num_returns=1, timeout=None if block else 0)
        for ref in done:
            load[in_flight.pop(ref)] -= 1
            yield ray.get(ref)

    try:
        for frame in _rebatch(frames, stage.spec.batch_size):
            while min(load) >= _CALLS_QUEUED_PER_THREAD * stage.threads:
                yield from finished(block=True)
            index = load.index(min(load))
            in_flight[stage.actors[index].run.remote(frame)] = index
            load[index] += 1
            yield from finished(block=False)
        while in_flight:
            yield from finished(block=True)
    finally:
        # After a failure, leave no call running on the actors for the next ingest to wait behind.
        for ref in in_flight:
            ray.cancel(ref)
        if in_flight:
            ray.wait(list(in_flight), num_returns=len(in_flight), fetch_local=False)
