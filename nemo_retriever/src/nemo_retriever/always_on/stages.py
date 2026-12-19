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
from collections.abc import Awaitable, Callable
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, cast, get_args

import numpy as np
import pandas as pd
import ray
import torch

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
from nemo_retriever.models.inference.embedding_input import (
    EmbeddingInputPolicy,
    configure_embedding_input_policy,
)

if TYPE_CHECKING:
    from ray.actor import ActorHandle

REQ = "_req"
Embedding = Literal["passages", "queries"]
type Slot[Input, Output] = Callable[[list[Input]], Awaitable[list[Output]]]
type Batch[Input, Output] = list[tuple[Input, asyncio.Future[Output]]]
LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class StagePlan:
    """One graph stage: ``actors`` copies of ``operator_class``, each running ``threads`` calls of ``batch_rows``."""

    name: str
    operator_class: type
    operator_kwargs: dict[str, object]
    actors: int
    num_cpus: float
    num_gpus: float
    batch_rows: int
    threads: int = 1


class _Actor:
    def __init__(self, cls: type, kwargs: dict[str, object]) -> None:
        self._operator = cls(**kwargs)
        self._policies: dict[Embedding, EmbeddingInputPolicy] = {}

    def run(self, frames: list[pd.DataFrame]) -> list[pd.DataFrame]:
        frame = pd.concat([part.assign(**{REQ: i}) for i, part in enumerate(frames)], ignore_index=True)
        out: object = self._operator(frame)
        # NRL's PDF extractor returns error records when it fails; its split returns a bare empty frame for no pages.
        if not isinstance(out, pd.DataFrame) or (REQ not in out and not out.empty):
            msg = f"{type(self._operator).__name__} returned {out!r:.1000}, not rows tagged with {REQ}"
            raise TypeError(msg)
        tags = out.get(REQ, pd.Series(dtype=int))
        parts = [cast("pd.DataFrame", out[tags == i]) for i in range(len(frames))]
        return [part.drop(columns=REQ, errors="ignore").reset_index(drop=True) for part in parts]

    def embed(self, texts: list[str], kind: Embedding) -> list[np.ndarray | None]:
        """One vector per text, or None for a text over the model's input limit, which the model would truncate."""
        if kind not in self._policies:  # the embed operator's own input limits, per input type
            kwargs = {**self._operator._kwargs, "input_type": "passage" if kind == "passages" else "query"}
            self._policies[kind] = configure_embedding_input_policy(kwargs)
        whole = [not plan.requires_split for plan in self._policies[kind].plan(texts)]
        fits = [text for text, ok in zip(texts, whole, strict=True) if ok]
        model = self._operator._model  # NRL's embed operator has no public model
        vectors = model.embed if kind == "passages" else model.embed_queries
        # The operator's own lock, unless its model takes concurrent calls, as the operator's process() does.
        concurrent = getattr(model, "supports_concurrent_calls", False)
        with nullcontext() if concurrent else cast("AbstractContextManager[object]", self._operator._serial):
            out = iter(torch.as_tensor(vectors(fits)).float().cpu().numpy() if fits else [])
        return [next(out) if ok else None for ok in whole]

    def identity(self) -> str:
        kwargs = self._operator._kwargs
        return f"{kwargs['embed_model_name']}@{kwargs['embed_model_revision']}"


class Stage[Input: (pd.DataFrame, str), Output]:
    """Batches items from many requests into calls on ``slots``; each call returns one result per item, in order."""

    def __init__(self, name: str, slots: list[Slot[Input, Output]], batch_rows: int) -> None:
        self.batch_rows = batch_rows
        self.calls = 0
        self._name = name
        self._slots = slots
        self._waiting: dict[object, deque[tuple[Input, asyncio.Future[Output]]]] = {}
        self._changed = asyncio.Condition()
        self._isolating = asyncio.Lock()
        self._workers: list[asyncio.Task[None]] = []

    async def __call__(self, item: Input, request: object) -> Output:
        if not self._workers:  # started here, on the server's event loop
            self._workers = [asyncio.create_task(self._serve(slot)) for slot in self._slots]
        future = asyncio.get_running_loop().create_future()
        async with self._changed:
            self._waiting.setdefault(request, deque()).append((item, future))
            self._changed.notify()
        return await future

    async def _serve(self, slot: Slot[Input, Output]) -> None:
        while True:
            async with self._changed:
                await self._changed.wait_for(lambda: bool(self._waiting))
                batch = self._take()
            if batch:  # empty when every waiting caller was cancelled
                await self._call(slot, batch)

    def _take(self) -> Batch[Input, Output]:
        """Round-robin over requests, longest waiting first, up to batch_rows; cancelled callers' items are skipped."""
        batch: Batch[Input, Output] = []
        rows = 0
        while self._waiting:
            request, queue = next(iter(self._waiting.items()))
            size = 1 if isinstance(queue[0][0], str) else len(queue[0][0])
            if batch and rows + size > self.batch_rows:
                break
            del self._waiting[request]
            item, future = queue.popleft()
            if not future.done():
                batch.append((item, future))
                rows += size
            if queue:
                self._waiting[request] = queue  # back of the line
        return batch

    async def _call(self, slot: Slot[Input, Output], batch: Batch[Input, Output]) -> None:
        out = await self._attempt(slot, batch)
        if isinstance(out, Exception):
            async with self._isolating:  # each request alone, one at a time, so a bad one fails only itself
                for one in batch:
                    _settle([one], await self._attempt(slot, [one]))
        else:
            _settle(batch, out)

    async def _attempt(self, slot: Slot[Input, Output], batch: Batch[Input, Output]) -> list[Output] | Exception:
        self.calls += 1
        try:
            out = await slot([item for item, _ in batch])
        except Exception as error:  # every failure goes back to the requests in the call
            LOG.warning("%s call of %d items failed", self._name, len(batch), exc_info=error)
            return error
        return out if len(out) == len(batch) else ValueError(f"{self._name}: expected one result per item.")


def _settle[Input, Output](batch: Batch[Input, Output], out: list[Output] | Exception) -> None:
    for i, (_, future) in enumerate(batch):
        if future.done():  # its caller was cancelled
            continue
        if isinstance(out, Exception):
            future.set_exception(out)
        else:
            future.set_result(out[i])


class Live:
    """A linear NRL graph on resident actors, plus text embedding on the graph's last stage."""

    def __init__(self, plans: list[StagePlan]) -> None:
        """Start every stage's actors and load their models; the last stage must be NRL's embed operator."""
        pools = [_start(plan) for plan in plans]
        self._actors = [actor for pool in pools for actor in pool]
        try:
            ray.get([actor.__ray_ready__.remote() for actor in self._actors])  # the models load here
        except BaseException:
            self.close()
            raise

        def slots(pool: list[ActorHandle[_Actor]], threads: int) -> list[ActorHandle[_Actor]]:
            # One call queued on each actor beyond those it runs, so it never waits for the driver. Actors
            # alternate, so the slot that serves first is on an idle actor when there is one.
            return [actor for _ in range(threads + 1) for actor in pool]

        self.stages = [
            Stage[pd.DataFrame, pd.DataFrame](
                plan.name, [a.run.remote for a in slots(pool, plan.threads)], plan.batch_rows
            )
            for plan, pool in zip(plans, pools, strict=True)
        ]
        embedders = slots(pools[-1], plans[-1].threads)
        self._embed = {
            kind: Stage[str, np.ndarray | None](kind, [_bind(a, kind) for a in embedders], plans[-1].batch_rows)
            for kind in get_args(Embedding)
        }
        (warm,) = ray.get(embedders[0].embed.remote(["warm up"], "passages"))
        self.dim = len(cast("np.ndarray", warm))
        self.model = cast("str", ray.get(embedders[0].identity.remote()))  # name@revision; stores reject other models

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

    async def embed(self, texts: list[str], kind: Embedding) -> list[np.ndarray | None]:
        """One float32 vector per text, in order, or None for one over the model's input limit.

        Texts from other requests share its calls.
        """
        request = object()
        return await asyncio.gather(*(self._embed[kind](text, request) for text in texts))

    def close(self) -> None:
        """Kill every actor, which frees their GPU memory; calls still waiting fail."""
        for actor in self._actors:
            ray.kill(actor, no_restart=True)


def _bind(actor: ActorHandle[_Actor], kind: Embedding) -> Slot[str, np.ndarray | None]:
    return lambda texts: actor.embed.remote(texts, kind)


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


def plan_pdf_stages(
    extract_params: ExtractParams, embed_params: EmbedParams, embed_only: bool = False
) -> list[StagePlan]:
    """The default PDF graph, sized by batch mode's planner; with ``embed_only``, just its last stage, the embedder."""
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
    nodes = nodes[-1:] if embed_only else nodes  # checked alone, so a host too small for extraction still serves text
    gpus = cluster.total_gpu_count()
    executor._preflight_resources(nodes, cluster.total_cpu_count(), gpus)
    overrides = {node.name: executor._node_overrides.get(node.name, {}) for node in nodes}
    return [
        StagePlan(
            name=node.name,
            operator_class=node.operator_class,
            operator_kwargs=node.operator_kwargs,
            actors=_concurrency_target(overrides[node.name].get("concurrency", 1)),
            num_cpus=float(overrides[node.name].get("num_cpus", 1)),
            num_gpus=executor._scheduled_num_gpus(node, overrides[node.name], gpus),
            batch_rows=int(overrides[node.name].get("batch_size", 1)),
            threads=int(getattr(node.operator_class, "UDF_THREADS", 1)),
        )
        for node in nodes
    ]
