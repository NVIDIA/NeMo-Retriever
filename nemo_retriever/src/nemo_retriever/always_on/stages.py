# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Always-on NRL: every graph stage is a pool of Ray actors, loaded once and shared by all requests.

Rows waiting at a stage, from any request, go out together in the next call (continuous batching).
A request's rows move in batch-sized chunks, so one document's pages occupy every stage at once.
"""

from __future__ import annotations

import asyncio
from collections import deque
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd
from ray.exceptions import ActorDiedError, ActorUnavailableError, RayActorError

REQ = "_req"
Method = Literal["run", "passages", "queries"]
# Calls each actor holds beyond those it is running, so it never waits for the driver.
_QUEUED_PER_ACTOR = 1
_RESTART_TIMEOUT_S = 600  # loading the models again on a restarted actor


@dataclass(frozen=True)
class StagePlan:
    name: str
    operator_class: type
    operator_kwargs: dict[str, Any]
    actors: int
    num_cpus: float
    num_gpus: float
    batch_rows: int


def _rows(vectors: Any) -> list[np.ndarray]:
    """Local embedders return a torch tensor (often bf16); hand callers plain float32 rows."""
    return list(np.asarray(vectors.float().cpu() if hasattr(vectors, "cpu") else vectors, dtype=np.float32))


class _Actor:
    def __init__(self, cls: type, kwargs: dict[str, Any]) -> None:
        self._operator = cls(**kwargs)

    def run(self, frame: pd.DataFrame) -> pd.DataFrame:
        out = self._operator(frame)
        return out if isinstance(out, pd.DataFrame) else pd.DataFrame(out)  # extraction returns error records

    def passages(self, frame: pd.DataFrame) -> pd.DataFrame:
        return frame.assign(vector=_rows(self._operator._model.embed(frame["text"].tolist())))

    def queries(self, frame: pd.DataFrame) -> pd.DataFrame:
        return frame.assign(vector=_rows(self._operator._model.embed_queries(frame["text"].tolist())))


class Stage:
    """One method on a pool of actors. Each free slot takes waiting rows round-robin across requests, up to
    ``batch_rows``, so a large document cannot hold a small one behind all of its pages. (Text from one save
    is a single frame of up to 64 rows, taken whole.)"""

    def __init__(self, actors: list[Any], threads: int, method: Method, batch_rows: int) -> None:
        self._actors, self._method, self.batch_rows = actors, method, batch_rows
        self._slots = len(actors) * (threads + _QUEUED_PER_ACTOR)
        self._waiting: dict[object, deque[tuple[pd.DataFrame, asyncio.Future[pd.DataFrame]]]] = {}
        self._ready: asyncio.Event | None = None
        self._tasks: list[asyncio.Task[None]] = []
        self._lost: set[Any] = set()  # actors Ray could not restart, until one answers again
        self._isolating = asyncio.Lock()
        self.calls = self.rows = 0

    async def __call__(self, frame: pd.DataFrame, request: object = None) -> pd.DataFrame:
        if not self._tasks:
            self._ready = asyncio.Event()
            actors = self._actors
            self._tasks = [asyncio.create_task(self._serve(actors[i % len(actors)])) for i in range(self._slots)]
        future: asyncio.Future[pd.DataFrame] = asyncio.get_running_loop().create_future()
        self._waiting.setdefault(request if request is not None else future, deque()).append((frame, future))
        self._ready.set()
        return await future

    def healthy(self) -> bool:
        return not self._lost and not any(task.done() for task in self._tasks)

    def _take(self) -> list[tuple[pd.DataFrame, asyncio.Future[pd.DataFrame]]]:
        taken, rows = [], 0
        while self._waiting:
            request = next(iter(self._waiting))  # the request whose turn is oldest
            queue = self._waiting[request]
            if taken and rows + len(queue[0][0]) > self.batch_rows:
                break
            del self._waiting[request]
            taken.append(queue.popleft())
            rows += len(taken[-1][0])
            if queue:
                self._waiting[request] = queue  # back of the line: the next request goes first
        if not self._waiting:
            self._ready.clear()
        return taken

    async def _serve(self, actor: Any) -> None:
        while True:
            await self._ready.wait()
            waiting = self._take()
            if not waiting:
                continue
            out = await self._call(actor, waiting)
            # A crash also fails the call queued behind it on the same actor, so a lone request is retried too.
            if isinstance(out, Exception) and (len(waiting) > 1 or isinstance(out, RayActorError)):
                async with self._isolating:  # one at a time, so only a request's own crash can fail its retry
                    for one in waiting:
                        _deliver([one], await self._call(actor, [one]))
            else:
                _deliver(waiting, out)

    async def _call(self, actor: Any, waiting: list[tuple[pd.DataFrame, Any]]) -> pd.DataFrame | Exception:
        merged = pd.concat([f.assign(**{REQ: i}) for i, (f, _) in enumerate(waiting)], ignore_index=True)
        try:
            out = await getattr(actor, self._method).remote(merged)
        except Exception as error:
            out = error
        if isinstance(out, ActorDiedError):  # not raised for a crash Ray restarts the actor from
            self._lost.add(actor)
        elif not isinstance(out, Exception):
            self._lost.discard(actor)
        if isinstance(out, RayActorError):
            try:  # so the retries, one request at a time, run on the new process
                await asyncio.wait_for(_restarted(actor), _RESTART_TIMEOUT_S)
            except asyncio.TimeoutError:
                self._lost.add(actor)
        self.calls, self.rows = self.calls + 1, self.rows + len(merged)
        if isinstance(out, Exception):
            return out
        if REQ not in out and not out.empty:
            return RuntimeError(f"{self._method} returned rows without the {REQ} column")
        return out


async def _restarted(actor: Any) -> None:
    while True:
        try:
            return await actor.__ray_ready__.remote()
        except ActorUnavailableError:
            await asyncio.sleep(0.1)
        except ActorDiedError:
            return


def _deliver(waiting: list[tuple[pd.DataFrame, asyncio.Future[pd.DataFrame]]], out: pd.DataFrame | Exception) -> None:
    # An operator can return a bare empty frame with no REQ column, e.g. a zero-page PDF from the split stage.
    parts = dict(tuple(out.groupby(REQ, sort=False))) if isinstance(out, pd.DataFrame) and REQ in out else {}
    for i, (_, future) in enumerate(waiting):
        if future.done():  # a cancelled caller no longer waits for it
            continue
        if isinstance(out, Exception):
            future.set_exception(out)
        else:
            future.set_result(parts.get(i, out.iloc[0:0]).drop(columns=REQ, errors="ignore").reset_index(drop=True))


class Live:
    """A linear NRL graph on resident actors. ``run`` may be awaited by any number of requests at once."""

    def __init__(self, ray: Any, plans: list[StagePlan]) -> None:
        self.names = [plan.name for plan in plans]
        self._actors = [_start(ray, plan) for plan in plans]
        self.stages = [
            Stage(actors, _threads(plan), "run", plan.batch_rows) for plan, actors in zip(plans, self._actors)
        ]
        embed, threads, rows = self._actors[-1], _threads(plans[-1]), plans[-1].batch_rows
        self.passages = Stage(embed, threads, "passages", rows)
        self.queries = Stage(embed, threads, "queries", rows)
        ray.get([actor.__ray_ready__.remote() for actors in self._actors for actor in actors])  # models load now

    def embedding_dim(self, ray: Any) -> int:
        """Embed once outside any event loop: warms the engine and gives the table schema its width."""
        frame = ray.get(self._actors[-1][0].passages.remote(pd.DataFrame({"text": ["warmup"]})))
        return len(frame["vector"][0])

    async def run(self, frame: pd.DataFrame, start: int = 0, request: object = None) -> pd.DataFrame:
        request = object() if request is None else request
        for i in range(start, len(self.stages)):
            if frame.empty:
                break
            n = self.stages[i].batch_rows
            if len(frame) > n:
                chunks = [frame.iloc[j : j + n] for j in range(0, len(frame), n)]
                parts = await asyncio.gather(*(self.run(c, i, request) for c in chunks))
                return pd.concat(parts, ignore_index=True)
            frame = await self.stages[i](frame, request)
        return frame

    def healthy(self) -> bool:
        """False once Ray cannot restart an actor, or a stage's serving task exits (only if its loop closed)."""
        return all(stage.healthy() for stage in [*self.stages, self.passages, self.queries])

    def stats(self) -> dict[str, tuple[int, int]]:
        """Calls, failed ones included, and rows each stage has run, for tests and diagnostics."""
        return {name: (s.calls, s.rows) for name, s in zip(self.names, self.stages)}


def _threads(plan: StagePlan) -> int:
    return int(getattr(plan.operator_class, "UDF_THREADS", 1))


def _start(ray: Any, plan: StagePlan) -> list[Any]:
    remote = ray.remote(_Actor).options(
        num_cpus=plan.num_cpus,
        num_gpus=plan.num_gpus,
        max_concurrency=_threads(plan),
        # A call that crashes the actor fails instead of crashing it again; the stage then retries each
        # request in that call alone, so only the one that crashes it fails.
        max_restarts=-1,
        max_task_retries=0,
    )
    return [remote.remote(plan.operator_class, plan.operator_kwargs) for _ in range(plan.actors)]


def plan_pdf_stages(ray: Any, extract_params: Any, embed_params: Any) -> list[StagePlan]:
    """The default PDF graph, sized by the planner batch mode uses on this cluster."""
    from nemo_retriever.common.ray_resource_hueristics import gather_cluster_resources
    from nemo_retriever.graph import RayDataExecutor
    from nemo_retriever.graph.executor import _concurrency_target
    from nemo_retriever.graph.ingestor_runtime import (
        batch_tuning_to_node_overrides,
        build_graph,
        default_concurrency_node_names,
    )
    from nemo_retriever.graph.operator_resolution import resolve_graph
    from nemo_retriever.ingestor.plans import resolve_effective_extract_params

    extract_params = resolve_effective_extract_params(
        extract_params, caption_params=None, dedup_params=None, store_params=None
    )
    cluster = gather_cluster_resources(ray)
    graph = build_graph(extraction_mode="pdf", extract_params=extract_params, embed_params=embed_params)
    executor = RayDataExecutor(
        graph,
        node_overrides=batch_tuning_to_node_overrides(
            extract_params, embed_params, cluster_resources=cluster, extraction_mode="pdf"
        ),
        auto_concurrency_nodes=default_concurrency_node_names(extract_params, embed_params, None, None),
    )
    nodes = RayDataExecutor._linearize(resolve_graph(graph, cluster))
    cpus, gpus = cluster.total_cpu_count(), cluster.total_gpu_count()
    executor._preflight_resources(nodes, cpus, gpus)
    plans = []
    for node in nodes:
        o = executor._node_overrides.get(node.name, {})
        plans.append(
            StagePlan(
                name=node.name,
                operator_class=node.operator_class,
                operator_kwargs=node.operator_kwargs,
                actors=_concurrency_target(o.get("concurrency", 1)),
                num_cpus=float(o.get("num_cpus", 1)),
                num_gpus=executor._scheduled_num_gpus(node, o, gpus),
                batch_rows=int(o.get("batch_size", 1)),
            )
        )
    return plans
