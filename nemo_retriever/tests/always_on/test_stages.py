# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import ray

from nemo_retriever.always_on import stages
from nemo_retriever.always_on.stages import Live, StagePlan
from tests.always_on.fake_ops import Empty, Split, Upper

PROJECT = Path(__file__).resolve().parents[2]  # actors import nemo_retriever and the fake operators from here


@pytest.fixture(scope="module")
def cluster():
    ray.init(
        num_cpus=4, include_dashboard=False, runtime_env={"env_vars": {"PYTHONPATH": f"{PROJECT / 'src'}:{PROJECT}"}}
    )
    yield ray
    ray.shutdown()


def plan(cls, batch_rows, actors=1):
    return StagePlan(cls.__name__, cls, {}, actors, 0.5, 0, batch_rows)


def rows(*texts):
    return pd.DataFrame({"text": list(texts)})


def run_all(live, *frames):
    async def main():
        return await asyncio.gather(*(live.run(f) for f in frames), return_exceptions=True)

    return asyncio.run(main())


def test_concurrent_requests_share_calls_and_get_their_own_rows(cluster):
    live = Live([plan(Split, 64), plan(Upper, 64)])
    outs = run_all(live, *(rows(f"a{i} b{i}") for i in range(32)))
    assert [o["text"].tolist() for o in outs] == [[f"A{i}", f"B{i}"] for i in range(32)]
    assert live.stages[1].calls < 32


def test_one_request_is_chunked_through_the_stages_in_order(cluster):
    live = Live([plan(Split, 1), plan(Upper, 2)])
    assert asyncio.run(live.run(rows("a b c d e f g h")))["text"].tolist() == list("ABCDEFGH")
    assert live.stages[1].calls == 4


def test_an_idle_pipeline_spreads_one_request_over_every_actor(cluster):
    live = Live([plan(Upper, 1, actors=2)])
    assert asyncio.run(live.run(rows("pid", "pid")))["text"].nunique() == 2


def test_a_call_never_merges_past_the_stage_batch_size(cluster):
    live = Live([plan(Upper, 4)])
    assert all(out["text"].tolist() == list("ABC") for out in run_all(live, *[rows(*"abc")] * 3))
    assert live.stages[0].calls == 3  # 3 + 3 rows would pass 4


@pytest.mark.parametrize("bad", ["boom", "exit"])  # raises; kills the actor process
def test_a_bad_request_fails_alone_when_batched_with_others(cluster, bad):
    live = Live([plan(Upper, 8)])
    ok, failed, fine = run_all(live, rows("ok"), rows(bad), rows("fine"))
    assert ok["text"].tolist() == ["OK"] and fine["text"].tolist() == ["FINE"]
    assert isinstance(failed, Exception) and live.healthy()
    assert live.stages[0].calls == 4  # one merged call, then each request alone


def test_a_request_queued_behind_a_crashing_call_on_the_same_actor_succeeds(cluster):
    crashed, ok = run_all(Live([plan(Upper, 1)]), rows("exit"), rows("ok"))
    assert isinstance(crashed, Exception) and ok["text"].tolist() == ["OK"]


def test_text_is_embedded_on_the_last_stage_as_float32(cluster):
    live = Live([plan(Split, 8), plan(Upper, 8)])
    assert live.dim == 2

    async def main():
        return await asyncio.gather(
            live.embed(["a" * n for n in range(1, 13)], "passages"),
            live.embed(["concurrent request"], "passages"),
            live.embed(["abcd"], "queries"),
            live.embed([], "queries"),
        )

    passages, (other,), (query,), none = asyncio.run(main())
    assert all(v.dtype == np.float32 for v in passages)
    assert [v.tolist() for v in passages] == [[n, 0.0] for n in range(1, 13)]
    assert other.tolist() == [18.0, 0.0] and query.tolist() == [4.0, 1.0] and none == []
    assert live._embed["passages"].calls == 2  # 13 strings in two batches of at most eight


def test_a_small_request_is_not_held_behind_a_large_one(cluster):
    live = Live([plan(Upper, 1)])

    async def main():
        done = []

        async def timed(name, frame, delay):
            await asyncio.sleep(delay)
            await live.run(frame)
            done.append(name)

        await asyncio.gather(timed("big", rows(*(f"w{i}" for i in range(40))), 0), timed("small", rows("s"), 0.05))
        return done

    assert asyncio.run(main()) == ["small", "big"]


def test_empty_and_untagged_outputs_and_cancelled_callers_keep_every_slot_serving(cluster):
    live = Live([plan(Upper, 1)])
    empty = Live([plan(Empty, 1), plan(Upper, 1)])

    async def main():
        for _ in range(3):  # more than the stage's slots
            assert (await empty.run(rows("zero pages"))).empty
            call = asyncio.create_task(live.run(rows("slow")))
            await asyncio.sleep(0.005)
            call.cancel()
            await asyncio.sleep(0.05)
        with pytest.raises(TypeError, match="_req"):
            await asyncio.wait_for(empty.run(rows("untagged")), 5)
        assert (await asyncio.wait_for(live.run(rows("still")), 5))["text"].tolist() == ["STILL"]
        assert (await asyncio.wait_for(empty.run(rows("again")), 5)).empty

    asyncio.run(main())


def test_a_cancelled_request_leaves_its_queued_chunks_unrun(cluster):
    live = Live([plan(Upper, 1)])

    async def main():
        call = asyncio.create_task(live.run(rows(*(f"w{i}" for i in range(40)))))
        await asyncio.sleep(0.05)
        call.cancel()
        await asyncio.sleep(0.5)
        assert (await asyncio.wait_for(live.run(rows("next")), 5))["text"].tolist() == ["NEXT"]

    asyncio.run(main())
    assert live.stages[0].calls < 20


def test_a_stuck_call_fails_its_request_and_marks_the_stage_unhealthy(cluster, monkeypatch):
    live = Live([plan(Upper, 1)])
    monkeypatch.setattr(stages, "CALL_TIMEOUT_S", 0.001)
    with pytest.raises(TimeoutError):
        asyncio.run(live.run(rows("slow")))
    assert not live.healthy()
