# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import ray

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


def test_concurrent_requests_share_calls_and_get_their_own_rows(cluster):
    live = Live(cluster, [plan(Split, 64), plan(Upper, 64)])

    async def main():
        return await asyncio.gather(*(live.run(pd.DataFrame({"text": [f"a{i} b{i}"]})) for i in range(32)))

    outs = asyncio.run(main())
    assert [o["text"].tolist() for o in outs] == [[f"A{i}", f"B{i}"] for i in range(32)]
    calls, rows = live.stats()["Upper"]
    assert rows == 64 and calls < 32


def test_one_request_is_chunked_through_the_stages_in_order(cluster):
    live = Live(cluster, [plan(Split, 1), plan(Upper, 2)])
    out = asyncio.run(live.run(pd.DataFrame({"text": ["a b c d e f g h"]})))
    assert out["text"].tolist() == list("ABCDEFGH")
    assert live.stats()["Upper"][0] >= 4


def test_a_bad_request_fails_alone_when_batched_with_others(cluster):
    live = Live(cluster, [plan(Upper, 8)])

    async def main():
        frames = [pd.DataFrame({"text": [t]}) for t in ("ok", "boom", "fine")]
        return await asyncio.gather(*(live.run(f) for f in frames), return_exceptions=True)

    ok, boom, fine = asyncio.run(main())
    assert ok["text"].tolist() == ["OK"] and fine["text"].tolist() == ["FINE"]
    assert "boom" in str(boom)
    assert live.stats()["Upper"] == (4, 6)  # one merged call of 3 rows, then each request alone


def test_a_call_never_merges_past_the_stage_batch_size(cluster):
    live = Live(cluster, [plan(Upper, 4)])

    async def main():
        return await asyncio.gather(*(live.run(pd.DataFrame({"text": list("abc")})) for _ in range(3)))

    assert all(out["text"].tolist() == list("ABC") for out in asyncio.run(main()))
    assert live.stats()["Upper"] == (3, 9)  # 3 + 3 rows would pass 4


def test_a_request_that_crashes_its_actor_fails_alone_and_the_actor_restarts(cluster):
    live = Live(cluster, [plan(Upper, 8)])

    async def main():
        frames = [pd.DataFrame({"text": [t]}) for t in ("ok", "exit", "fine")]
        out = await asyncio.gather(*(live.run(f) for f in frames), return_exceptions=True)
        return out, live.healthy()

    (ok, crashed, fine), healthy = asyncio.run(main())
    assert ok["text"].tolist() == ["OK"] and fine["text"].tolist() == ["FINE"]
    assert isinstance(crashed, Exception) and healthy
    assert live.stats()["Upper"] == (4, 6)


def test_a_request_queued_behind_a_crashing_call_on_the_same_actor_succeeds(cluster):
    live = Live(cluster, [plan(Upper, 1)])

    async def main():
        frames = [pd.DataFrame({"text": [t]}) for t in ("exit", "ok")]
        return await asyncio.gather(*(live.run(f) for f in frames), return_exceptions=True)

    crashed, ok = asyncio.run(main())
    assert isinstance(crashed, Exception) and ok["text"].tolist() == ["OK"]


def test_text_uses_the_embed_actors_for_passages_and_queries(cluster):
    live = Live(cluster, [plan(Split, 8), plan(Upper, 8)])

    async def main():
        passage = await live.passages(pd.DataFrame({"text": ["abc"]}))
        query = await live.queries(pd.DataFrame({"text": ["abcd"]}))
        assert passage["vector"][0].dtype == np.float32
        return passage["vector"][0].tolist(), query["vector"][0].tolist()

    assert asyncio.run(main()) == ([3.0, 0.0], [4.0, 1.0])


def test_requests_from_a_later_event_loop_after_warmup(cluster):
    live = Live(cluster, [plan(Upper, 8)])
    assert live.embedding_dim(cluster) == 2
    out = asyncio.run(live.passages(pd.DataFrame({"text": ["abc"]})))
    assert out["vector"][0].tolist() == [3.0, 0.0]


def test_a_small_request_is_not_held_behind_a_large_one(cluster):
    live = Live(cluster, [plan(Upper, 1)])

    async def main():
        done = []

        async def timed(name, frame, delay):
            await asyncio.sleep(delay)
            await live.run(frame)
            done.append(name)

        big = pd.DataFrame({"text": [f"w{i}" for i in range(40)]})
        await asyncio.gather(timed("big", big, 0), timed("small", pd.DataFrame({"text": ["s"]}), 0.05))
        return done

    assert asyncio.run(main()) == ["small", "big"]


def test_an_empty_stage_output_and_cancelled_callers_keep_every_slot_serving(cluster):
    live = Live(cluster, [plan(Upper, 1)])
    empty = Live(cluster, [plan(Empty, 1), plan(Upper, 1)])

    async def main():
        for _ in range(3):  # more than the stage's slots
            assert (await empty.run(pd.DataFrame({"text": ["zero pages"]}))).empty
            call = asyncio.create_task(live.run(pd.DataFrame({"text": ["slow"]})))
            await asyncio.sleep(0.005)
            call.cancel()
            await asyncio.sleep(0.05)
        untagged = empty.run(pd.DataFrame({"text": ["untagged"]}))
        with pytest.raises(RuntimeError, match="_req"):
            await asyncio.wait_for(untagged, 5)
        out = await asyncio.wait_for(live.run(pd.DataFrame({"text": ["still"]})), 5)
        tail = await asyncio.wait_for(empty.run(pd.DataFrame({"text": ["again"]})), 5)
        assert live.healthy() and empty.healthy()  # inside the loop: closing it ends every stage task
        return out, tail

    out, tail = asyncio.run(main())
    assert out["text"].tolist() == ["STILL"] and tail.empty
