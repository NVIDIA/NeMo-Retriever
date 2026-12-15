# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Executor that keeps one pool of Ray actors per graph stage alive between ingest calls."""

from __future__ import annotations

from collections import Counter, defaultdict, deque
from collections.abc import Callable, Iterable, Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from pathlib import Path
import threading
import time
from types import ModuleType
from typing import TYPE_CHECKING, Any

import pandas as pd

from nemo_retriever.common.input_files import (
    _is_explicit_glob_path,
    expand_input_file_patterns,
    input_type_for_path,
    raise_input_path_not_found,
)
from nemo_retriever.common.ray_resource_hueristics import ClusterResources, gather_cluster_resources
from nemo_retriever.common.ray_runtime import ensure_local_ray_runtime
from nemo_retriever.graph.executor import RayDataExecutor, _concurrency_target
from nemo_retriever.graph.operator_resolution import resolve_graph
from nemo_retriever.graph.pipeline_graph import Graph, Node
from nemo_retriever.operators.embed.operators import _BatchEmbedActor
from nemo_retriever.operators.extract.pdf.split import PDFSplitCPUActor
from nemo_retriever.operators.graph_ops.webhook_operator import WebhookNotifyOperator
from nemo_retriever.operators.vdb import IngestVdbOperator

if TYPE_CHECKING:
    from ray import ObjectRef
    from ray.actor import ActorHandle

# A direct call can prefetch work. Each concurrent HTTP call instead has
# one outstanding call per actor thread.
_MAX_CALLS_PER_THREAD = 4
# Files read per source batch. Reading lazily starts the first stage before the last file is read.
_SOURCE_FILES_PER_BATCH = 16
_ACTOR_MAX_RESTARTS = 3
# Allow cold model initialization, but never wait indefinitely for an unplaceable actor.
_ACTOR_START_TIMEOUT_SECONDS = 900.0
# How long a new stage waits for the CPUs and GPUs of actors that were just stopped.
_RELEASE_WAIT_SECONDS = 10.0

_LiveInput = pd.DataFrame | str | list[str]


class LiveInputError(ValueError):
    """Raised for unreadable PDF inputs or a graph that live mode cannot execute.

    Submit inputs that share one extraction graph, or use batch mode for
    mixed inputs and operations that require the entire dataset.
    """


class _StageActor:
    """One graph operator, constructed once in a Ray actor."""

    def __init__(self, operator_class: type, operator_kwargs: dict[str, object]) -> None:
        self._operator = operator_class(**operator_kwargs)

    def ready(self) -> None:
        """A call to this method completes once Ray has placed the actor and its constructor has succeeded."""

    def run(self, frame: pd.DataFrame) -> pd.DataFrame:
        # Call the operator as batch mode does, so operators that turn a failed batch into error rows still do.
        result = self._operator(frame)
        # PDF extraction returns a list of error records when a whole batch fails.
        return result if isinstance(result, pd.DataFrame) else pd.DataFrame(result)


@dataclass(frozen=True)
class _StageSpec:
    """A stage in a fixed pipeline and its initial resource plan."""

    name: str
    operator_class: type
    extraction_mode: str | None
    actors: int
    num_cpus: float
    num_gpus: float
    batch_size: int

    @property
    def key(self) -> tuple[str | None, str, type]:
        return self.extraction_mode, self.name, self.operator_class


@dataclass(frozen=True, eq=False)
class _Stage:
    spec: _StageSpec
    actors: list[ActorHandle]
    threads: int
    # Aggregate load across requests. Each request also enforces its own
    # limit so a long document cannot fill every actor's queue.
    pending: Counter[int] = field(default_factory=Counter)
    lock: threading.Lock = field(default_factory=threading.Lock)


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


class _LiveActorPools:
    """Stage actors retained between calls on one live ingestor."""

    def __init__(self) -> None:
        self.stages: list[_Stage] = []
        self.lock = threading.Condition()
        self._startup = threading.Lock()
        self._requests = 0  # Shared calls, including planning and result handling.
        self._leases = 0  # Calls currently using actors.
        self._waiting = 0
        self._reset = False
        self._embedding: tuple[str | None, str | None] | None = None

    def _drain(self, *, requests: bool) -> None:
        """Pause new shared calls so an eviction or close cannot starve."""
        self._waiting += 1
        try:
            self.lock.wait_for(lambda: not self._leases and (not requests or not self._requests))
        finally:
            self._waiting -= 1
            self.lock.notify_all()

    @contextmanager
    def _request(self, *, shared: bool) -> Iterator[None]:
        """Only independent deployment requests may share actors."""
        with self.lock:
            if not shared:
                self._drain(requests=True)
                yield
                return
            self.lock.wait_for(lambda: not self._waiting)
            self._requests += 1
        try:
            yield
        finally:
            with self.lock:
                self._requests -= 1
                self.lock.notify_all()

    @contextmanager
    def _lease(self, ray: ModuleType, wanted: list[tuple[_StageSpec, Node]]) -> Iterator[list[_Stage]]:
        """Reserve the stage set before startup. Finishing calls never wait for a new actor."""
        with ExitStack() as lease:
            with self._startup:
                with self.lock:
                    reused = self._admit(ray, [spec for spec, _ in wanted])
                    self._leases += 1
                    lease.callback(self._release)
                stages = self._start_missing(ray, wanted, reused)
            try:
                yield stages
            except ray.exceptions.RayActorError:
                # The dead actor may still be in use by other requests.
                with self.lock:
                    self._reset = True
                raise

    def _release(self) -> None:
        with self.lock:
            self._leases -= 1
            if not self._leases:
                self.lock.notify_all()
                if self._reset:
                    self._reset = False
                    self._stop(self.stages)

    def close(self) -> None:
        """Drain requests and stop the workers owned by this pool."""
        with self._request(shared=False):
            self._stop(self.stages)

    def _stop(self, stages: list[_Stage]) -> None:
        import ray

        for stage in list(stages):
            self.stages.remove(stage)
            for actor in stage.actors:
                ray.kill(actor, no_restart=True)

    def _admit(self, ray: ModuleType, specs: list[_StageSpec]) -> list[_Stage | None]:
        """Use the loaded workers until a new input type needs their resources."""
        if self._reset:
            self._drain(requests=False)
        loaded: dict[tuple[str | None, str, type], deque[_Stage]] = defaultdict(deque)
        for stage in self.stages:
            loaded[stage.spec.key].append(stage)
        reused = [loaded[s.key].popleft() if loaded[s.key] else None for s in specs]
        missing = [s for s, stage in zip(specs, reused, strict=True) if stage is None]
        if not missing or _fits(ray, missing, 0):
            return reused
        if self._leases:
            # Active workers cannot be retired. A failed call may also reset the pool.
            self._drain(requests=False)
            return self._admit(ray, specs)

        # A shared stage (e.g. embedding) can use a different fraction of a GPU
        # in a larger graph. Keep the workers that already fit the new plan.
        exact = [stage if stage and stage.spec == s else None for s, stage in zip(specs, reused, strict=True)]
        self._stop([stage for stage in self.stages if stage not in exact])
        missing = [s for s, stage in zip(specs, exact, strict=True) if stage is None]
        if _fits(ray, missing, _RELEASE_WAIT_SECONDS):
            return exact
        raise ValueError(
            f"Infeasible Ray CPU/GPU plan: free resources cannot hold live stages "
            f"{[spec.name for spec in missing]}. Reduce the requested workers or free cluster resources."
        )

    def _start_missing(
        self, ray: ModuleType, wanted: list[tuple[_StageSpec, Node]], reused: list[_Stage | None]
    ) -> list[_Stage]:
        # Ray returns handles before placement or initialization. Submit all stages together,
        # then publish them only once every new actor is ready to accept work.
        planned: list[_Stage] = []
        started: list[_Stage] = []
        with ExitStack() as rollback:
            for (spec, node), stage in zip(wanted, reused, strict=True):
                if stage is None:
                    stage = self._start(ray, spec, node, rollback)
                    started.append(stage)
                planned.append(stage)
            if started:
                ready = [actor.ready.remote() for stage in started for actor in stage.actors]
                try:
                    ray.get(ready, timeout=_ACTOR_START_TIMEOUT_SECONDS)
                except ray.exceptions.GetTimeoutError as exc:
                    raise TimeoutError(
                        f"Live actor startup timeout after {_ACTOR_START_TIMEOUT_SECONDS:g}s for stages "
                        f"{[stage.spec.name for stage in started]}. Check Ray CPU/GPU placement and model startup logs."
                    ) from exc
            self.stages.extend(started)
            rollback.pop_all()
        return planned

    @staticmethod
    def _start(ray: ModuleType, spec: _StageSpec, node: Node, rollback: ExitStack) -> _Stage:
        threads = int(getattr(spec.operator_class, "UDF_THREADS", 1))
        actor_class = ray.remote(_StageActor).options(
            num_cpus=spec.num_cpus,
            num_gpus=spec.num_gpus,
            max_concurrency=threads,
            max_restarts=_ACTOR_MAX_RESTARTS,
            max_task_retries=_ACTOR_MAX_RESTARTS,
        )
        actors = []
        for _ in range(spec.actors):
            actor = actor_class.remote(spec.operator_class, node.operator_kwargs)
            rollback.callback(ray.kill, actor, no_restart=True)
            actors.append(actor)
        return _Stage(spec, actors, threads)


class _LiveExecutor(RayDataExecutor):
    """Run a graph on long-lived Ray actors instead of a Ray Data pipeline.

    Actor counts, CPU and GPU reservations, and batch sizes come from the same
    node overrides and resource preflight as :class:`RayDataExecutor`. A
    terminal VDB upload runs in the calling process; other operators marked
    ``REQUIRES_GLOBAL_BATCH`` are rejected. Result row order is not preserved.
    """

    def __init__(
        self,
        graph: Graph,
        *,
        pools: _LiveActorPools,
        extraction_mode: str | None = None,
        shared: bool = False,
        collect_failures: bool = False,
        **kwargs: Any,
    ) -> None:
        super().__init__(graph, **kwargs)
        self._pools = pools
        self._shared = shared
        self._collect_failures = collect_failures
        # Live starts explicit pools at their maximum. Reserve that capacity before the
        # shared planner assigns spare resources to automatic pools, on our own copy.
        self._node_overrides = {name: override.copy() for name, override in self._node_overrides.items()}
        for name, override in self._node_overrides.items():
            if name not in self._auto_concurrency_nodes and isinstance(override.get("concurrency"), tuple):
                override["concurrency"] = _concurrency_target(override["concurrency"])
        self._extraction_mode = extraction_mode

    @staticmethod
    def _plan_resources(ray: ModuleType) -> ClusterResources:
        """Cluster totals, so the actors this executor keeps loaded do not shrink the next plan."""
        cluster = gather_cluster_resources(ray)
        return cluster.model_copy(update={"available_resources": cluster.total_resources})

    def _specs(self, nodes: list[Node], cluster: ClusterResources) -> list[_StageSpec]:
        # Size automatic pools first. Admission checks the plan against free resources.
        self._preflight_resources(nodes, cluster.total_cpu_count(), cluster.total_gpu_count())
        specs = []
        for node in nodes:
            overrides = self._node_overrides.get(node.name, {})
            mode = self._extraction_mode
            if isinstance(node.operator, _BatchEmbedActor):
                # Share the model across input types. A moving Hub revision must
                # never label previously loaded weights with a new sink identity.
                mode = None
                params = node.operator_kwargs["params"]
                model = (params.embed_model_name or params.model_name, params.embed_model_revision)
                with self._pools.lock:
                    if self._pools._embedding is not None and self._pools._embedding != model:
                        raise ValueError("Embedding model changed. Redeploy the live pipeline with a pinned revision.")
                    self._pools._embedding = model
            specs.append(
                _StageSpec(
                    name=node.name,
                    operator_class=node.operator_class,
                    extraction_mode=mode,
                    actors=_concurrency_target(overrides.get("concurrency", 1)),
                    num_cpus=overrides.get("num_cpus", self._default_num_cpus),
                    num_gpus=self._scheduled_num_gpus(node, overrides, cluster.total_gpu_count()),
                    batch_size=self._node_batch_size(node, overrides),
                )
            )
        return specs

    def _ingest_graph(
        self,
        data: _LiveInput,
        *,
        return_results: bool,
        validate_batch: Callable[[pd.DataFrame], None] | None = None,
    ) -> pd.DataFrame:
        with self._pools.lock:
            ray = ensure_local_ray_runtime(self._ray_address)
        cluster = self._plan_resources(ray)
        nodes = self._linearize(resolve_graph(self.graph, cluster))
        # Publish only validated output. A webhook can also be the only sink.
        split = next(
            (
                i
                for i, node in enumerate(nodes)
                if isinstance(node.operator, (IngestVdbOperator, WebhookNotifyOperator))
            ),
            len(nodes),
        )
        driver_ops = [node.operator for node in nodes[split:]]
        nodes = nodes[:split]
        sink = driver_ops.pop(0) if driver_ops and isinstance(driver_ops[0], IngestVdbOperator) else None
        for node in nodes:
            if getattr(node.operator_class, "REQUIRES_GLOBAL_BATCH", False):
                raise LiveInputError(
                    f"run_mode='live' does not support {node.name}, which needs the whole dataset in one batch. "
                    "Use run_mode='batch'."
                )
        streams = sink is not None and sink._supports_stream_ingest()
        if not return_results and (not streams or driver_ops):
            raise ValueError("return_results=False requires a terminal VDB that supports streaming")

        running: list[Iterator[pd.DataFrame]] = []
        wanted = list(zip(self._specs(nodes, cluster), nodes, strict=True))
        with self._pools._lease(ray, wanted) as stages:
            try:
                frames = self._source_frames(data)
                calls_per_thread = 1 if self._shared else _MAX_CALLS_PER_THREAD
                for stage in stages:
                    frames = _run_stage(ray, stage, frames, calls_per_thread)
                    running.append(frames)
                    if stage.spec.operator_class is PDFSplitCPUActor and not self._collect_failures:
                        frames = map(_validate_pdf_split, frames)
                result = _finish(
                    frames,
                    sink,
                    streams=streams,
                    return_results=return_results,
                    validate=validate_batch,
                    prepare=self._shared,
                )
                for operator in driver_ops:
                    result = operator.run(result)
                return result
            finally:
                # After a failure, cancel what the stages still have running, last stage first.
                for stage_frames in reversed(running):
                    stage_frames.close()

    @staticmethod
    def _source_frames(data: _LiveInput) -> Iterator[pd.DataFrame]:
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


def _validate_pdf_split(frame: pd.DataFrame) -> pd.DataFrame:
    """Catch document failures before extraction turns them into page errors."""
    for row in frame.itertuples(index=False):
        if row.page_number != 0 or input_type_for_path(row.path or "") != "pdf":
            continue
        match row.metadata:
            case {"error": {"stage": "split_pdf", "type": "PdfiumError"}}:
                raise LiveInputError("Unable to read PDF. Supply a valid PDF that does not require a password.")
    return frame


def _finish(
    frames: Iterable[pd.DataFrame],
    sink: IngestVdbOperator | None,
    *,
    streams: bool,
    return_results: bool,
    validate: Callable[[pd.DataFrame], None] | None,
    prepare: bool = False,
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
        submitted_records = sink._stream_ingest(checked(), prepare=prepare)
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


def _run_stage(
    ray: ModuleType, stage: _Stage, frames: Iterable[pd.DataFrame], calls_per_thread: int
) -> Iterator[pd.DataFrame]:
    """Send batches to the least-loaded actor and yield each result as it completes."""
    in_flight: dict[ObjectRef, int] = {}
    load = [0] * len(stage.actors)
    limit = calls_per_thread * stage.threads

    def finished(*, block: bool) -> Iterator[pd.DataFrame]:
        done, _ = ray.wait(list(in_flight), num_returns=1, timeout=None if block else 0)
        for ref in done:
            index = in_flight.pop(ref)
            load[index] -= 1
            with stage.lock:
                stage.pending[index] -= 1
            yield ray.get(ref)

    try:
        for frame in _rebatch(frames, stage.spec.batch_size):
            while min(load) >= limit:
                yield from finished(block=True)
            with stage.lock:
                eligible = (i for i, count in enumerate(load) if count < limit)
                index = min(eligible, key=stage.pending.__getitem__)
                stage.pending[index] += 1
            load[index] += 1
            in_flight[stage.actors[index].run.remote(frame)] = index
            yield from finished(block=False)
        while in_flight:
            yield from finished(block=True)
    finally:
        if any(load):
            with stage.lock:
                for index, outstanding in enumerate(load):
                    stage.pending[index] -= outstanding
        # After a failure, leave no call running on the actors for the next ingest to wait behind.
        for ref in in_flight:
            ray.cancel(ref)
        if in_flight:
            ray.wait(list(in_flight), num_returns=len(in_flight), fetch_local=False)
