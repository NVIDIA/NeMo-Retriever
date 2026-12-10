# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

from retrieval_bench.singletons.hybrid_retriever import _HybridState


class _LegacyArm:
    def __init__(self) -> None:
        self.calls = 0

    def retrieve(self, query: str, *, return_markdown: bool = False):
        self.calls += 1
        if return_markdown:
            return {"doc1": 1.0}, {"doc1": str(query)}
        return {"doc1": 1.0}


def _state() -> _HybridState:
    return _HybridState(dataset_name="bright/biology", top_k=10, bm25_arm=None, dense_arm=None, rrf_k=60)


@pytest.mark.parametrize("excluded_ids", [None, [], ["N/A"]])
def test_hybrid_legacy_arm_fallback_allowed_without_effective_exclusions(excluded_ids):
    arm = _LegacyArm()

    scores, markdowns = _state()._retrieve_arm(
        arm,
        "query",
        return_markdown=False,
        excluded_ids=excluded_ids,
    )

    assert scores == {"doc1": 1.0}
    assert markdowns is None
    assert arm.calls == 1


def test_hybrid_legacy_arm_fallback_rejects_effective_exclusions():
    arm = _LegacyArm()

    with pytest.raises(RuntimeError, match="refusing to ignore exclusions"):
        _state()._retrieve_arm(
            arm,
            "query",
            return_markdown=False,
            excluded_ids=["doc1"],
        )

    assert arm.calls == 0


def test_hybrid_unload_unloads_both_arms_and_clears_state():
    from retrieval_bench.singletons.hybrid_retriever import HybridSingletonRetriever

    class _RecordingArm:
        def __init__(self) -> None:
            self.unloaded = False

        def unload(self) -> None:
            self.unloaded = True

    bm25 = _RecordingArm()
    dense = _RecordingArm()
    hybrid = HybridSingletonRetriever()
    hybrid.init(
        dataset_name="bright/biology",
        corpus_ids=[],
        corpus=[],
        bm25_arm=bm25,
        dense_arm=dense,
    )

    hybrid.unload()

    assert dense.unloaded is True
    assert bm25.unloaded is True
    assert hybrid._state is None
    with pytest.raises(RuntimeError, match="not initialized"):
        hybrid.retrieve("query")


def test_hybrid_unload_propagates_dense_error_after_unloading_bm25_and_clearing_state():
    from retrieval_bench.singletons.hybrid_retriever import HybridSingletonRetriever

    class _FailingArm:
        def unload(self) -> None:
            raise RuntimeError("boom")

    class _RecordingArm:
        def __init__(self) -> None:
            self.unloaded = False

        def unload(self) -> None:
            self.unloaded = True

    bm25 = _RecordingArm()
    hybrid = HybridSingletonRetriever()
    hybrid.init(
        dataset_name="bright/biology",
        corpus_ids=[],
        corpus=[],
        bm25_arm=bm25,
        dense_arm=_FailingArm(),
    )

    with pytest.raises(RuntimeError, match="boom"):
        hybrid.unload()

    assert bm25.unloaded is True
    assert hybrid._state is None
    with pytest.raises(RuntimeError, match="not initialized"):
        hybrid.retrieve("query")


def test_iter_with_progress_surfaces_unexpected_tqdm_errors(monkeypatch):
    import sys
    import types

    from retrieval_bench.singletons._shared import iter_with_progress

    def _boom(*args, **kwargs):
        raise RuntimeError("unexpected tqdm bug")

    fake_tqdm_auto = types.ModuleType("tqdm.auto")
    fake_tqdm_auto.tqdm = _boom  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "tqdm.auto", fake_tqdm_auto)

    with pytest.raises(RuntimeError, match="unexpected tqdm bug"):
        iter_with_progress([1, 2, 3])
