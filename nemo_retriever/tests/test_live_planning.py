# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Live actor planning and admission without starting a Ray cluster."""

from unittest.mock import Mock, call

import pytest
import ray

from nemo_retriever.common.ray_resource_hueristics import ClusterResources, Resources
from nemo_retriever.graph.live_executor import LiveActorPools, LiveExecutor
from nemo_retriever.graph.operator_resolution import resolve_graph
from nemo_retriever.graph.pipeline_graph import Graph, Node
from nemo_retriever.operators.extract.parse.nemotron_parse import NemotronParseActor
from nemo_retriever.operators.graph_ops.custom_operator import UDFOperator


def _plan(pools, overrides, *, auto=None):
    resources = Resources(cpu_count=4, gpu_count=0)
    cluster = ClusterResources(total_resources=resources, available_resources=resources)
    graph = Graph()
    for name in overrides:
        graph >> Node(UDFOperator(str), name=name)
    executor = LiveExecutor(graph, pools=pools, node_overrides=overrides, auto_concurrency_nodes=auto)
    nodes = executor._linearize(graph)
    return list(zip(executor._specs(nodes, cluster), nodes, strict=True))


@pytest.mark.parametrize("override, expected", [({}, 64), ({"batch_size": 7}, 7)])
def test_live_parse_uses_stage_size_before_general_batch_default(override, expected):
    resources = Resources(cpu_count=4, gpu_count=1)
    cluster = ClusterResources(total_resources=resources, available_resources=resources)
    graph = Graph() >> NemotronParseActor()
    executor = LiveExecutor(
        graph, pools=LiveActorPools(), batch_size=6, node_overrides={"NemotronParseActor": override}
    )
    [stage] = executor._specs(executor._linearize(resolve_graph(graph, cluster)), cluster)
    assert stage.batch_size == expected


@pytest.mark.parametrize("concurrency", [(1, 2), (1, 2, 1)])
def test_live_reserves_the_explicit_maximum_before_sizing_auto_stages(concurrency):
    overrides = {"fixed": {"concurrency": concurrency}, "auto": {"concurrency": 4}}

    plan = _plan(LiveActorPools(), overrides, auto={"auto"})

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
    pools = LiveActorPools()
    original = _plan(pools, {"warm": {}})
    pools.acquire(runtime, original)
    runtime.get.reset_mock()

    if failure == "timeout":
        runtime.get.side_effect = ray.exceptions.GetTimeoutError("actor pending")
    elif failure == "constructor":
        runtime.get.side_effect = ray.exceptions.RayActorError(error_msg="constructor failed", actor_init_failed=True)
    expanded = _plan(pools, {"warm": {}, "new": {"concurrency": 2}})
    with pytest.raises(expected, match=failure):
        pools.acquire(runtime, expanded)

    created = [first] if failure == "submission" else [first, second]
    runtime.kill.assert_has_calls([call(actor, no_restart=True) for actor in created], any_order=True)
    assert runtime.kill.call_count == len(created)
    if failure != "submission":
        assert runtime.get.call_args.args[0] == [actor.ready.remote.return_value for actor in created]
        assert runtime.get.call_args.kwargs["timeout"] > 0
    runtime.get.reset_mock()
    assert [stage.spec.name for stage in pools.stages] == ["warm"]
    assert pools.acquire(runtime, original)[0].actors == [warm]
    runtime.get.assert_not_called()
