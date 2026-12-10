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
