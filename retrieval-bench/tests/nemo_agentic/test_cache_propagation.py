# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for :class:`PropagationPacer` adaptive sleep behaviour.

The pacer's contract: between two ``mark()`` events, ``await_propagation``
should sleep just long enough that at least ``target_s`` seconds have
elapsed since the last mark. If the natural gap already meets or exceeds
the target, no sleep is needed. ``target_s = 0`` disables pacing entirely.
"""

from __future__ import annotations

import asyncio
from typing import List

import pytest

from retrieval_bench.nemo_agentic.cache_propagation import PropagationPacer


class _FakeClock:
    """A monotonic clock substitute the tests can advance manually."""

    def __init__(self) -> None:
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t

    def advance(self, dt: float) -> None:
        self.t += dt


class _SleepRecorder:
    """A drop-in for ``asyncio.sleep`` that records all requested durations.

    Also advances the fake clock so subsequent timestamp reads reflect the
    sleep duration, matching real ``asyncio.sleep`` behaviour.
    """

    def __init__(self, clock: _FakeClock) -> None:
        self.clock = clock
        self.calls: List[float] = []

    async def __call__(self, seconds: float) -> None:
        self.calls.append(seconds)
        self.clock.advance(seconds)


def _make(target_s: float):
    clock = _FakeClock()
    sleeper = _SleepRecorder(clock)
    pacer = PropagationPacer(target_s=target_s, now=clock, sleep=sleeper)
    return pacer, clock, sleeper


def test_first_call_is_no_op() -> None:
    """Before any ``mark()`` the pacer is not primed; first call sleeps 0."""
    pacer, _, sleeper = _make(target_s=10.0)
    slept = asyncio.run(pacer.await_propagation())
    assert slept == 0.0
    assert sleeper.calls == []
    assert not pacer.primed


def test_zero_target_disables_pacing() -> None:
    """``target_s == 0`` means the pacer never sleeps and ``mark`` is a no-op."""
    pacer, clock, sleeper = _make(target_s=0.0)
    pacer.mark()
    clock.advance(0.001)
    slept = asyncio.run(pacer.await_propagation())
    assert slept == 0.0
    assert sleeper.calls == []
    # mark() is a no-op when pacing is disabled, so primed stays False.
    assert not pacer.primed


def test_sleep_only_remaining_when_gap_is_short() -> None:
    """If only 7s have passed since the last mark and target=30, sleep 23."""
    pacer, clock, sleeper = _make(target_s=30.0)
    pacer.mark()
    clock.advance(7.0)
    slept = asyncio.run(pacer.await_propagation())
    assert slept == pytest.approx(23.0)
    assert sleeper.calls == [pytest.approx(23.0)]


def test_no_sleep_when_natural_gap_exceeds_target() -> None:
    """When the natural gap is already ≥ target, sleep 0 (the whole point)."""
    pacer, clock, sleeper = _make(target_s=10.0)
    pacer.mark()
    clock.advance(45.0)
    slept = asyncio.run(pacer.await_propagation())
    assert slept == 0.0
    assert sleeper.calls == []


def test_no_sleep_when_natural_gap_exactly_meets_target() -> None:
    """Exactly meeting the target is treated as "already propagated"."""
    pacer, clock, sleeper = _make(target_s=10.0)
    pacer.mark()
    clock.advance(10.0)
    slept = asyncio.run(pacer.await_propagation())
    assert slept == 0.0
    assert sleeper.calls == []


def test_reset_clears_primed_state() -> None:
    pacer, _, sleeper = _make(target_s=10.0)
    pacer.mark()
    assert pacer.primed
    pacer.reset()
    assert not pacer.primed
    slept = asyncio.run(pacer.await_propagation())
    assert slept == 0.0
    assert sleeper.calls == []


def test_sequence_first_call_skipped_subsequent_paced() -> None:
    """End-to-end: 3 marked calls with varying inter-call latencies.

    Simulates the select-agent loop: first call doesn't wait, second waits
    only the remainder it needs, third meets the target naturally.
    """
    pacer, clock, sleeper = _make(target_s=30.0)

    async def driver() -> tuple[float, float, float]:
        # First call: no prior mark -> no wait.
        s1 = await pacer.await_propagation()
        clock.advance(5.0)  # the call itself took 5s
        pacer.mark()

        # Second call fires immediately (0s natural gap from mark).
        s2 = await pacer.await_propagation()
        clock.advance(7.0)
        pacer.mark()

        # Third call fires 35s after the previous mark -- exceeds target.
        clock.advance(35.0)
        s3 = await pacer.await_propagation()
        return s1, s2, s3

    s1, s2, s3 = asyncio.run(driver())
    assert s1 == 0.0
    assert s2 == pytest.approx(30.0)
    assert s3 == 0.0
    assert sleeper.calls == [pytest.approx(30.0)]


def test_negative_target_clamped_to_zero() -> None:
    """Negative targets are clamped to zero (treated as disabled)."""
    pacer, _, sleeper = _make(target_s=-5.0)
    assert pacer.target_s == 0.0
    pacer.mark()
    slept = asyncio.run(pacer.await_propagation())
    assert slept == 0.0
    assert sleeper.calls == []


def test_mark_after_reset_re_primes_pacer() -> None:
    pacer, clock, sleeper = _make(target_s=10.0)
    pacer.mark()
    pacer.reset()
    pacer.mark()
    clock.advance(2.0)
    slept = asyncio.run(pacer.await_propagation())
    assert slept == pytest.approx(8.0)
    assert sleeper.calls == [pytest.approx(8.0)]
