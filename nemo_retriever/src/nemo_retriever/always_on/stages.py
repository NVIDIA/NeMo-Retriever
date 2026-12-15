# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Always-on NRL: each graph stage is a pool of Ray actors, loaded once and shared by every request.

A free actor slot takes the next waiting chunk of each request in turn, up to the stage's batch size. Rows from
many sessions share one call, and a large document cannot hold a small one behind all of its pages.
"""

# pyright: reportPrivateUsage=false
# plan_pdf_stages reads batch mode's planner internals; tests/always_on/test_plan.py guards them.

from __future__ import annotations

import asyncio
import logging
from collections import deque
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, Protocol, cast

import numpy as np
import pandas as pd
import ray
import torch
from ray.exceptions import ActorDiedError

from nemo_retriever.common.params.models import EmbedParams, ExtractParams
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

if TYPE_CHECKING:
    from ray.actor import ActorHandle

REQ = "_req"
Method = Literal["run", "passages", "queries"]
Embedding = Literal["passages", "queries"]
Pending = tuple[pd.DataFrame, "asyncio.Future[pd.DataFrame]"]
LOG = logging.getLogger(__name__)
CALL_TIMEOUT_S = 600.0  # a call this slow means its actor is stuck restarting


@dataclass(frozen=True)
class StagePlan:
    name: str
    operator_class: type
    operator_kwargs: dict[str, object]
    actors: int
    num_cpus: float
    num_gpus: float
    batch_rows: int
    threads: int = 1


class _Embedder(Protocol):
    def embed(self, texts: list[str]) -> torch.Tensor: ...
    def embed_queries(self, texts: list[str]) -> torch.Tensor: ...


class _Actor:
    def __init__(self, cls: type, kwargs: dict[str, object]) -> None:
        self._operator = cls(**kwargs)

    def run(self, frame: pd.DataFrame) -> pd.DataFrame:
        out: object = self._operator(frame)
        if not isinstance(out, pd.DataFrame):  # NRL's PDF extractor returns error records when it fails
            msg = f"{type(self._operator).__name__} failed: {out!r:.1000}"
            raise TypeError(msg)
        if REQ not in out and not out.empty:  # NRL's split returns a bare empty frame for a zero-page PDF
            msg = f"{type(self._operator).__name__} returned rows without the {REQ} column"
            raise TypeError(msg)
        return out if REQ in out else pd.DataFrame({REQ: []})

    def passages(self, frame: pd.DataFrame) -> pd.DataFrame:
        return frame.assign(vector=_float32(self._model().embed(frame["text"].tolist())))

    def queries(self, frame: pd.DataFrame) -> pd.DataFrame:
        return frame.assign(vector=_float32(self._model().embed_queries(frame["text"].tolist())))

    def _model(self) -> _Embedder:
        return cast("_Embedder", self._operator._model)  # NRL's embed operator has no public model


def _float32(vectors: torch.Tensor) -> list[np.ndarray]:
    """Local embedders return torch tensors, often bf16; callers get plain float32 rows."""
    return list(torch.as_tensor(vectors).float().cpu().numpy())


class Stage:
    """One method on a pool of actors, awaited by any number of requests at once."""

    def __init__(self, actors: list[ActorHandle[_Actor]], method: Method, plan: StagePlan) -> None:
        self.batch_rows = plan.batch_rows
        # One call queued on each actor beyond those it runs, so it never waits for the driver. Actors alternate,
        # so the free slot that serves first (the longest waiting) is on an idle actor when there is one.
        self._slots = [getattr(actor, method) for _ in range(plan.threads + 1) for actor in actors]
        self._dead = [False] * len(self._slots)
        self._waiting: dict[object, deque[Pending]] = {}
        self._changed = asyncio.Condition()
        self._isolating = asyncio.Lock()
        self._serving: list[asyncio.Task[None]] = []
        self.calls = 0

    @property
    def dead(self) -> bool:
        stopped = any(task.done() and not task.cancelled() for task in self._serving)  # by an error
        return any(self._dead) or stopped

    async def __call__(self, frame: pd.DataFrame, request: object) -> pd.DataFrame:
        if not self._serving:
            self._serving = [asyncio.create_task(self._serve(i)) for i in range(len(self._slots))]
            for task in self._serving:
                task.add_done_callback(_log_stop)
        future: asyncio.Future[pd.DataFrame] = asyncio.get_running_loop().create_future()
        async with self._changed:
            self._waiting.setdefault(request, deque()).append((frame, future))
            self._changed.notify()
        return await future

    async def _serve(self, slot: int) -> None:
        while True:
            async with self._changed:
                await self._changed.wait_for(lambda: bool(self._waiting))
                batch = self._take()
            out = await self._call(slot, batch)
            if not isinstance(out, Exception):
                _deliver(batch, out)
                continue
            async with self._isolating:  # each request alone, one at a time, so a bad one fails only itself
                for one in batch:
                    _deliver([one], await self._call(slot, [one]))

    def _take(self) -> list[Pending]:
        batch: list[Pending] = []
        rows = 0
        while self._waiting:
            request, queue = next(iter(self._waiting.items()))  # the request waiting longest for its turn
            if batch and rows + len(queue[0][0]) > self.batch_rows:
                break
            del self._waiting[request]
            batch.append(queue.popleft())
            rows += len(batch[-1][0])
            if queue:
                self._waiting[request] = queue  # back of the line
        return batch

    async def _call(self, slot: int, batch: list[Pending]) -> pd.DataFrame | Exception:
        merged = pd.concat([frame.assign(**{REQ: i}) for i, (frame, _) in enumerate(batch)], ignore_index=True)
        self.calls += 1
        try:
            out = cast("pd.DataFrame", await asyncio.wait_for(self._slots[slot].remote(merged), CALL_TIMEOUT_S))
        except Exception as error:  # every failure goes back to the requests in the call
            self._dead[slot] = isinstance(error, ActorDiedError | TimeoutError)  # the actor is not coming back
            return error
        self._dead[slot] = False
        return out


def _deliver(batch: list[Pending], out: pd.DataFrame | Exception) -> None:
    for i, (_, future) in enumerate(batch):
        if future.done():  # its caller was cancelled
            continue
        if isinstance(out, Exception):
            future.set_exception(out)
        else:
            future.set_result(out.loc[out[REQ] == i].drop(columns=REQ).reset_index(drop=True))


class Live:
    """A linear NRL graph on resident actors, plus text embedding on the graph's last stage."""

    def __init__(self, plans: list[StagePlan]) -> None:
        pools = [_start(plan) for plan in plans]
        ray.get([actor.__ray_ready__.remote() for pool in pools for actor in pool])  # the models load here
        self.stages = [Stage(pool, "run", plan) for plan, pool in zip(plans, pools, strict=True)]
        self._embed = {kind: Stage(pools[-1], kind, plans[-1]) for kind in ("passages", "queries")}
        (warm,) = ray.get([pools[-1][0].passages.remote(pd.DataFrame({"text": ["warm up"]}))])
        self.dim = len(warm["vector"][0])

    async def run(self, frame: pd.DataFrame, start: int = 0, request: object | None = None) -> pd.DataFrame:
        """A chunk moves on as soon as its stage returns it, so one document's pages fill every stage at once."""
        request = request or object()
        for i in range(start, len(self.stages)):
            n = self.stages[i].batch_rows
            if len(frame) > n:
                chunks = [self.run(frame.iloc[j : j + n], i, request) for j in range(0, len(frame), n)]
                return pd.concat(await asyncio.gather(*chunks), ignore_index=True)
            frame = await self.stages[i](frame, request) if len(frame) else frame
        return frame

    async def embed(self, texts: list[str], kind: Embedding) -> list[np.ndarray]:
        stage, request = self._embed[kind], object()
        n = stage.batch_rows
        parts = await asyncio.gather(
            *(stage(pd.DataFrame({"text": texts[i : i + n]}), request) for i in range(0, len(texts), n))
        )
        return [vector for part in parts for vector in part["vector"]]

    def healthy(self) -> bool:
        return not any(stage.dead for stage in [*self.stages, *self._embed.values()])


def _start(plan: StagePlan) -> list[ActorHandle[_Actor]]:
    # Ray restarts a crashed actor and runs the calls it lost once more there; Stage then retries them alone.
    actor = ray.remote(_Actor).options(
        num_cpus=plan.num_cpus,
        num_gpus=plan.num_gpus,
        max_concurrency=plan.threads,
        max_restarts=-1,
        max_task_retries=1,
    )
    return [
        cast("ActorHandle[_Actor]", actor.remote(plan.operator_class, plan.operator_kwargs)) for _ in range(plan.actors)
    ]


def plan_pdf_stages(extract_params: ExtractParams, embed_params: EmbedParams) -> list[StagePlan]:
    """The default PDF graph, sized by batch mode's planner. tests/always_on/test_plan.py guards the internals."""
    extract_params = (
        resolve_effective_extract_params(extract_params, caption_params=None, dedup_params=None, store_params=None)
        or extract_params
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
    gpus = cluster.total_gpu_count()
    executor._preflight_resources(nodes, cluster.total_cpu_count(), gpus)
    overrides = executor._node_overrides
    return [
        StagePlan(
            name=node.name,
            operator_class=node.operator_class,
            operator_kwargs=node.operator_kwargs,
            actors=_concurrency_target(overrides.get(node.name, {}).get("concurrency", 1)),
            num_cpus=float(overrides.get(node.name, {}).get("num_cpus", 1)),
            num_gpus=executor._scheduled_num_gpus(node, overrides.get(node.name, {}), gpus),
            batch_rows=int(overrides.get(node.name, {}).get("batch_size", 1)),
            threads=int(getattr(node.operator_class, "UDF_THREADS", 1)),
        )
        for node in nodes
    ]


def _log_stop(task: asyncio.Task[None]) -> None:
    if not task.cancelled() and (error := task.exception()):
        LOG.error("stage worker stopped; /health now returns 503", exc_info=error)
