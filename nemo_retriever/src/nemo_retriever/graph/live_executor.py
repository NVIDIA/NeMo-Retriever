# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run the batch plan on Ray actors owned by one HTTP deployment."""

from __future__ import annotations

import threading
import time
from collections import Counter
from collections.abc import Callable, Generator, Iterable, Iterator
from contextlib import ExitStack, closing, contextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, cast

import pandas as pd

from nemo_retriever.common.input_files import input_type_for_path
from nemo_retriever.common.ray_resource_hueristics import ClusterResources
from nemo_retriever.graph.executor import RayDataExecutor, _concurrency_target
from nemo_retriever.graph.operator_resolution import resolve_graph
from nemo_retriever.graph.pipeline_graph import Node
from nemo_retriever.operators.abstract_operator import AbstractOperator
from nemo_retriever.operators.embed.operators import _BatchEmbedActor
from nemo_retriever.operators.extract.pdf.split import PDFSplitCPUActor
from nemo_retriever.operators.graph_ops.webhook_operator import WebhookNotifyOperator
from nemo_retriever.operators.vdb import IngestVdbOperator

if TYPE_CHECKING:
    from ray import ObjectRef
    from ray.actor import ActorHandle


class LiveInputError(ValueError):
    """An input error safe to report to the submitting client."""


class _Worker:
    def __init__(self, operator: type[AbstractOperator], kwargs: dict[str, object]) -> None:
        self.operator = operator(**kwargs)

    def ready(self) -> None:
        """Ray can only run this method after the model has loaded."""

    def run(self, frame: pd.DataFrame) -> pd.DataFrame:
        result = self.operator(frame)
        # Some operators report a failed batch as a list of error rows.
        return result if isinstance(result, pd.DataFrame) else pd.DataFrame(result)


@dataclass
class _Stage:
    name: str
    batch_size: int
    count: int
    num_cpus: float
    num_gpus: float
    threads: int
    actors: list[ActorHandle[_Worker]] = field(default_factory=list)
    pending: Counter[int] = field(default_factory=Counter)
    lock: threading.Lock = field(default_factory=threading.Lock)

    def start(self, node: Node, rollback: ExitStack) -> None:
        import ray

        worker = ray.remote(_Worker).options(
            num_cpus=self.num_cpus,
            num_gpus=self.num_gpus,
            max_concurrency=self.threads,
            max_restarts=3,
            max_task_retries=3,
        )
        for _ in range(self.count):
            actor = cast("ActorHandle[_Worker]", worker.remote(node.operator_class, node.operator_kwargs))
            rollback.callback(ray.kill, actor, no_restart=True)
            self.actors.append(actor)

    def run(self, frames: Iterable[pd.DataFrame], shared: bool) -> Generator[pd.DataFrame]:
        """Balance total load, limiting each concurrent request to one call per worker thread."""
        import ray

        limit = self.threads * (1 if shared else 4)
        load = [0] * self.count
        pending: dict[ObjectRef[pd.DataFrame], int] = {}

        def completed(timeout: int | None) -> Iterator[pd.DataFrame]:
            done, _ = ray.wait(list(pending), timeout=timeout)
            for ref in done:
                i = pending.pop(ref)
                load[i] -= 1
                with self.lock:
                    self.pending[i] -= 1
                yield ray.get(ref)

        try:
            for frame in _rebatch(frames, self.batch_size):
                while min(load) >= limit:
                    yield from completed(None)
                with self.lock:
                    eligible = (i for i, n in enumerate(load) if n < limit)
                    i = min(eligible, key=self.pending.__getitem__)
                    self.pending[i] += 1
                load[i] += 1
                pending[self.actors[i].run.remote(frame)] = i
                yield from completed(0)
            while pending:
                yield from completed(None)
        finally:
            with self.lock:
                self.pending.subtract(dict(enumerate(load)))
            for ref in pending:
                ray.cancel(ref)
            if pending:
                ray.wait(list(pending), num_returns=len(pending), fetch_local=False)


def _rebatch(frames: Iterable[pd.DataFrame], size: int) -> Iterator[pd.DataFrame]:
    """Carry only a partial batch forward. Preserve the schema even if every frame is empty."""
    if size < 1:
        raise ValueError("Set batch_size to at least one.")
    held: list[pd.DataFrame] = []
    rows = 0
    empty: pd.DataFrame | None = None
    seen = False
    for frame in frames:
        if frame.empty:
            empty = frame.iloc[:0]
            continue
        seen = True
        held.append(frame)
        rows += len(frame)
        if rows < size:
            continue
        merged = pd.concat(held, ignore_index=True) if len(held) > 1 else frame
        full = rows - rows % size
        for start in range(0, full, size):
            yield merged.iloc[start : start + size]
        rows -= full
        held = [merged.iloc[full:]] if rows else []
    if held:
        yield pd.concat(held, ignore_index=True) if len(held) > 1 else held[0]
    elif empty is not None and not seen:
        yield empty


def _check_pdf(frame: pd.DataFrame) -> pd.DataFrame:
    for row in frame.itertuples(index=False):
        match row.metadata:
            case {"error": {"stage": "split_pdf", "type": "PdfiumError"}} if (
                row.page_number == 0 and input_type_for_path(str(row.path)) == "pdf"
            ):
                raise LiveInputError("Unable to read PDF. Supply a valid PDF that does not require a password.")
    return frame


# A deployment has one fixed graph per input type and a single shared embedding model.
type _Key = tuple[str | None, int, type[AbstractOperator]]


class _LiveWorkers:
    def __init__(self) -> None:
        self.stages: dict[_Key, _Stage] = {}
        self.lock = threading.Lock()
        self._idle = threading.Condition()
        self._actors = ExitStack()
        self._active = 0
        self._failed = False
        self._embedding: tuple[str | None, str | None] | None = None

    def close(self) -> None:
        """Drain and release this deployment's workers, leaving the Ray cluster running."""
        with self._idle:
            self._idle.wait_for(lambda: not self._active)
            self._actors.close()
            self.stages.clear()
            self._failed = False

    def _plan(
        self, plan: RayDataExecutor, cluster: ClusterResources, nodes: list[Node], mode: str | None
    ) -> dict[_Key, tuple[_Stage, Node]]:
        # The batch planner can grow explicit pools. Live reserves their maximum up front.
        for name in plan._node_overrides.keys() - plan._auto_concurrency_nodes:
            override = plan._node_overrides[name]
            override["concurrency"] = _concurrency_target(override.get("concurrency", 1))
        gpus = cluster.total_gpu_count()
        plan._preflight_resources(nodes, cluster.total_cpu_count(), gpus)
        wanted = {}
        for index, node in enumerate(nodes):
            if getattr(node.operator_class, "REQUIRES_GLOBAL_BATCH", False):
                raise LiveInputError(f"{node.name} needs the whole dataset. Use batch ingestion.")
            key = (mode, index, node.operator_class)
            if isinstance(node.operator, _BatchEmbedActor):
                params = node.operator_kwargs["params"]
                model = (params.embed_model_name or params.model_name, params.embed_model_revision)
                if self._embedding is not None and self._embedding != model:
                    raise ValueError("Embedding model changed. Redeploy with a pinned revision.")
                self._embedding = model
                key = (None, 0, node.operator_class)
            opts = plan._node_overrides.get(node.name, {})
            stage = _Stage(
                node.name,
                plan._node_batch_size(node),
                _concurrency_target(opts.get("concurrency", 1)),
                opts.get("num_cpus", plan._default_num_cpus),
                plan._scheduled_num_gpus(node, opts, gpus),
                int(getattr(node.operator_class, "UDF_THREADS", 1)),
            )
            wanted[key] = stage, node
        return wanted

    def _start(self, wanted: dict[_Key, tuple[_Stage, Node]]) -> list[_Stage]:
        import ray

        available: Callable[[], dict[str, float]] = ray.available_resources

        def fits() -> bool:
            missing = [wanted[key][0] for key in wanted.keys() - self.stages.keys()]
            free = available()
            return sum(s.count * s.num_cpus for s in missing) <= free.get("CPU", 0) and sum(
                s.count * s.num_gpus for s in missing
            ) <= free.get("GPU", 0)

        if self._failed or (wanted.keys() - self.stages.keys() and not fits()):
            # Let current calls finish before reclaiming capacity for a different input type.
            self.close()
            deadline = time.monotonic() + 10
            while not fits():
                if time.monotonic() >= deadline:
                    raise ValueError("Insufficient Ray CPU/GPU capacity. Reduce worker counts or free resources.")
                time.sleep(0.1)

        new = {key: stage for key, (stage, _) in wanted.items() if key not in self.stages}
        with ExitStack() as rollback:
            for key, stage in new.items():
                stage.start(wanted[key][1], rollback)
            if new:
                ray.get([actor.ready.remote() for stage in new.values() for actor in stage.actors], timeout=900)
                self.stages.update(new)
                self._actors.enter_context(rollback.pop_all())
        return [self.stages[key] for key in wanted]

    @contextmanager
    def _acquire(
        self, plan: RayDataExecutor, cluster: ClusterResources, nodes: list[Node], mode: str | None
    ) -> Iterator[list[_Stage]]:
        import ray

        # Serialize cold starts. Completing requests never need the startup lock.
        with self.lock:
            stages = self._start(self._plan(plan, cluster, nodes, mode))
            with self._idle:
                self._active += 1
        try:
            yield stages
        except ray.exceptions.RayActorError:
            self._failed = True
            raise
        finally:
            with self._idle:
                self._active -= 1
                self._idle.notify_all()

    def run(
        self,
        plan: RayDataExecutor,
        cluster: ClusterResources,
        data: pd.DataFrame,
        *,
        mode: str | None,
        shared: bool,
        return_results: bool,
        validate: Callable[[pd.DataFrame], None] | None,
        collect: bool = False,
    ) -> pd.DataFrame:
        nodes = plan._linearize(resolve_graph(plan.graph, cluster))
        # The graph builder appends uploads and webhooks after the row operators.
        split = next(
            (i for i, n in enumerate(nodes) if isinstance(n.operator, (IngestVdbOperator, WebhookNotifyOperator))),
            len(nodes),
        )
        nodes, outputs = nodes[:split], [node.operator for node in nodes[split:]]
        with self._acquire(plan, cluster, nodes, mode) as stages, ExitStack() as running:
            frames: Iterable[pd.DataFrame] = [data]
            for node, stage in zip(nodes, stages, strict=True):
                frames = running.enter_context(closing(stage.run(frames, shared)))
                if node.operator_class is PDFSplitCPUActor and not collect:
                    frames = map(_check_pdf, frames)

            input_rows = 0

            def checked() -> Iterator[pd.DataFrame]:
                nonlocal input_rows
                for frame in frames:
                    if validate is not None:
                        validate(frame)
                    input_rows += len(frame)
                    yield frame

            if not return_results:
                [sink] = outputs
                if not isinstance(sink, IngestVdbOperator) or not sink._supports_stream_ingest():
                    raise ValueError("Live summaries require a streaming VDB upload.")
                count = sink._stream_ingest(checked(), prepare=shared or validate is not None)
                return pd.DataFrame([{"input_rows": input_rows, "submitted_records": count}])

            result = pd.concat(checked(), ignore_index=True)
            for operator in outputs:
                if isinstance(operator, IngestVdbOperator) and operator._supports_stream_ingest():
                    operator._stream_ingest([result])
                else:
                    operator.run(result)
            return result
