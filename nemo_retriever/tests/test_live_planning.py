# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Live actor planning and admission without starting a Ray cluster."""

from concurrent.futures import ThreadPoolExecutor
from functools import partial
from threading import Barrier, Event
from unittest.mock import Mock, call

import pandas as pd
import pytest
import ray

from nemo_retriever.common.params import BatchTuningParams, EmbedParams, ExtractParams
from nemo_retriever.common.ray_resource_hueristics import ClusterResources, Resources
from nemo_retriever.graph.executor import RayDataExecutor
from nemo_retriever.graph.ingestor_runtime import batch_tuning_to_node_overrides
from nemo_retriever.graph.live_executor import _LiveActorPools, _LiveExecutor, _run_stage
from nemo_retriever.graph.operator_resolution import resolve_graph
from nemo_retriever.graph.pipeline_graph import Graph, Node
from nemo_retriever.ingestor.branch_extraction import merge_node_overrides
from nemo_retriever.operators.embed.operators import _BatchEmbedActor
from nemo_retriever.operators.extract.parse.nemotron_parse import NemotronParseActor
from nemo_retriever.operators.graph_ops.custom_operator import UDFOperator


def _plan(pools, overrides, *, auto=None):
    resources = Resources(cpu_count=4, gpu_count=0)
    cluster = ClusterResources(total_resources=resources, available_resources=resources)
    graph = Graph()
    for name in overrides:
        graph >> Node(UDFOperator(str), name=name)
    executor = _LiveExecutor(graph, pools=pools, node_overrides=overrides, auto_concurrency_nodes=auto)
    nodes = executor._linearize(graph)
    return list(zip(executor._specs(nodes, cluster), nodes, strict=True))


@pytest.mark.parametrize("tuned, override, expected", [(None, {}, 64), (11, {}, 11), (11, {"batch_size": 7}, 7)])
def test_live_and_batch_honor_parse_tuning_and_node_overrides(tuned, override, expected):
    resources = Resources(cpu_count=4, gpu_count=1)
    cluster = ClusterResources(total_resources=resources, available_resources=resources)
    graph = Graph() >> NemotronParseActor()
    params = ExtractParams(method="nemotron_parse", batch_tuning=BatchTuningParams(nemotron_parse_batch_size=tuned))
    derived = batch_tuning_to_node_overrides(params, None, cluster_resources=cluster, extraction_mode="pdf")
    settings = merge_node_overrides(derived, {"NemotronParseActor": override})
    live = _LiveExecutor(graph, pools=_LiveActorPools(), batch_size=6, node_overrides=settings)
    batch = RayDataExecutor(graph, batch_size=6, node_overrides=settings)
    [node] = live._linearize(resolve_graph(graph, cluster))
    [stage] = live._specs([node], cluster)
    assert batch._node_batch_size(node, settings[node.name]) == stage.batch_size == expected


def test_shared_embedding_cannot_drift_to_a_new_revision(monkeypatch):
    resources = Resources(cpu_count=4, gpu_count=1)
    cluster = ClusterResources(total_resources=resources, available_resources=resources)
    pools = _LiveActorPools()
    graph = Graph() >> _BatchEmbedActor(params=EmbedParams(embed_model_name="custom/embed"))
    revisions = Mock(side_effect=["a" * 40, "a" * 40, "b" * 40])
    monkeypatch.setattr("nemo_retriever.models.embed_model_spec.resolve_embed_model_revision", revisions)

    def plan(mode):
        executor = _LiveExecutor(graph, pools=pools, extraction_mode=mode)
        [spec] = executor._specs(executor._linearize(resolve_graph(graph, cluster)), cluster)
        return spec.key

    assert plan("pdf") == plan("text")
    with pytest.raises(ValueError, match="pinned revision"):
        plan("text")


@pytest.mark.parametrize("concurrency", [(1, 2), (1, 2, 1)])
def test_live_reserves_the_explicit_maximum_before_sizing_auto_stages(concurrency):
    overrides = {"fixed": {"concurrency": concurrency}, "auto": {"concurrency": 4}}

    plan = _plan(_LiveActorPools(), overrides, auto={"auto"})

    assert [spec.actors for spec, _ in plan] == [2, 2]
    assert overrides == {"fixed": {"concurrency": concurrency}, "auto": {"concurrency": 4}}


@pytest.mark.parametrize(
    "failure, expected",
    [("submission", RuntimeError), ("constructor", ray.exceptions.RayActorError), ("timeout", TimeoutError)],
)
def test_failed_start_releases_only_new_actors_and_leaves_warm_stage_usable(failure, expected):
    runtime = Mock(exceptions=ray.exceptions)
    runtime.available_resources.return_value = {"CPU": 4}
    warm, first, second = Mock(), Mock(), Mock()
    create = runtime.remote.return_value.options.return_value.remote
    create.side_effect = [warm, first, RuntimeError("submission failed") if failure == "submission" else second]
    pools = _LiveActorPools()
    original = _plan(pools, {"warm": {}})
    _shared_call(pools, runtime, original)
    runtime.get.reset_mock()

    if failure == "timeout":
        runtime.get.side_effect = ray.exceptions.GetTimeoutError("actor pending")
    elif failure == "constructor":
        runtime.get.side_effect = ray.exceptions.RayActorError(error_msg="constructor failed", actor_init_failed=True)
    expanded = _plan(pools, {"warm": {}, "new": {"concurrency": 2}})
    with pytest.raises(expected, match=failure):
        _shared_call(pools, runtime, expanded)

    created = [first] if failure == "submission" else [first, second]
    runtime.kill.assert_has_calls([call(actor, no_restart=True) for actor in created], any_order=True)
    assert runtime.kill.call_count == len(created)
    if failure != "submission":
        assert runtime.get.call_args.args[0] == [actor.ready.remote.return_value for actor in created]
        assert runtime.get.call_args.kwargs["timeout"] > 0
    runtime.get.reset_mock()
    assert [stage.spec.name for stage in pools.stages] == ["warm"]
    assert _shared_call(pools, runtime, original)[0].actors == [warm]
    runtime.get.assert_not_called()


@pytest.fixture
def workers(monkeypatch):
    runtime = Mock(exceptions=ray.exceptions)
    runtime.available_resources.return_value = {"CPU": 4}
    runtime.remote.return_value.options.return_value.remote.side_effect = lambda *args: Mock()
    monkeypatch.setattr(ray, "kill", runtime.kill)
    pools = _LiveActorPools()
    # Observe a real wait before checking that the operation has not completed.
    waiting = Event()
    wait = pools.lock.wait

    def observed_wait(timeout=None):
        waiting.set()
        return wait(timeout)

    monkeypatch.setattr(pools.lock, "wait", observed_wait)
    return pools, runtime, waiting


def _shared_call(pools, runtime, plan):
    with pools._request(shared=True), pools._lease(runtime, plan) as stages:
        return stages


def test_new_stage_can_start_while_an_existing_request_finishes(workers):
    pools, runtime, _ = workers
    original = _plan(pools, {"embed": {}})
    expanded = _plan(pools, {"split": {}, "embed": {}})
    running, starting, ready = Event(), Event(), Event()

    def finish_first():
        with pools._request(shared=True), pools._lease(runtime, original) as stages:
            running.set()
            assert starting.wait(timeout=5)
            return stages

    def delay_start(*args, **kwargs):
        starting.set()
        assert ready.wait(timeout=10)

    with ThreadPoolExecutor(max_workers=2) as threads:
        first = threads.submit(finish_first)
        assert running.wait(timeout=5)
        runtime.get.side_effect = delay_start
        second = threads.submit(_shared_call, pools, runtime, expanded)
        try:
            warm = first.result(timeout=5)
            assert not second.done()
        finally:
            ready.set()
        assert second.result(timeout=5)[1:] == warm
        runtime.kill.assert_not_called()


@pytest.mark.parametrize("change", ["capacity", "dead"])
def test_changing_the_pool_waits_for_the_last_active_lease(workers, change):
    pools, runtime, waiting = workers
    plan = _plan(pools, {"extract": {}})
    with ThreadPoolExecutor() as threads:
        with pools._request(shared=True), pools._lease(runtime, plan) as active:
            if change == "dead":
                with pytest.raises(ray.exceptions.RayActorError), pools._lease(runtime, plan):
                    raise ray.exceptions.RayActorError(error_msg="dead")
            else:
                plan = _plan(pools, {"extract": {}, "embed": {}})
                runtime.available_resources.return_value = {"CPU": 0}
            next_call = threads.submit(_shared_call, pools, runtime, plan)
            assert waiting.wait(timeout=5)
            assert not next_call.done()
            runtime.kill.assert_not_called()
            runtime.available_resources.return_value = {"CPU": 4}
        loaded = next_call.result(timeout=5)
        if change == "capacity":
            assert loaded[:1] == active and len(loaded) == 2
            runtime.kill.assert_not_called()
        else:
            assert loaded != active
            runtime.kill.assert_called_once_with(active[0].actors[0], no_restart=True)
        assert _shared_call(pools, runtime, plan) == loaded


def test_new_input_type_can_reclaim_idle_workers(workers):
    pools, runtime, _ = workers
    [warm] = _shared_call(pools, runtime, _plan(pools, {"embed": {"concurrency": 4}}))
    combined = _plan(pools, {"extract": {"concurrency": 2}, "embed": {"concurrency": 2}})
    runtime.available_resources.side_effect = [{"CPU": 0}, {"CPU": 4}]
    assert [len(stage.actors) for stage in _shared_call(pools, runtime, combined)] == [2, 2]
    runtime.kill.assert_has_calls([call(actor, no_restart=True) for actor in warm.actors])


def test_close_waits_for_result_handling_after_actor_work_finishes(workers):
    pools, runtime, waiting = workers
    plan = _plan(pools, {"extract": {}})
    with ThreadPoolExecutor() as threads:
        with pools._request(shared=True):
            with pools._lease(runtime, plan) as active:
                actor = active[0].actors[0]
            closed = threads.submit(pools.close)
            assert waiting.wait(timeout=5)
            runtime.kill.assert_not_called()
        closed.result(timeout=5)
        runtime.kill.assert_called_once_with(actor, no_restart=True)
        assert _shared_call(pools, runtime, plan) != active


def test_overlapping_groups_use_idle_actors_and_release_load_after_failure(workers):
    pools, runtime, _ = workers
    plan = _plan(pools, {"extract": {"concurrency": 4}})
    actors = [Mock() for _ in range(4)]
    runtime.remote.return_value.options.return_value.remote.side_effect = actors
    [stage] = _shared_call(pools, runtime, plan)
    frames = [pd.DataFrame({"text": ["example"]})]

    arrived = Barrier(len(actors))

    def submit(i, frame):
        arrived.wait(timeout=5)
        return i

    for i, actor in enumerate(actors):
        actor.run.remote.side_effect = partial(submit, i)
    runtime.wait.side_effect = lambda refs, **kw: (refs, [])
    runtime.get.side_effect = lambda ref: ref

    with ThreadPoolExecutor(max_workers=4) as pool:
        groups = [pool.submit(list, _run_stage(runtime, stage, frames, 1)) for _ in actors]
        assert sorted(result.result()[0] for result in groups) == [0, 1, 2, 3]
    assert not any(stage.pending.values())

    actors[0].run.remote.side_effect = RuntimeError("submission failed")
    with pytest.raises(RuntimeError, match="submission failed"):
        list(_run_stage(runtime, stage, frames, 1))
    assert not any(stage.pending.values())
