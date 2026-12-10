# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Tests for :func:`retrieval_bench.rerankers.init_reranker`'s ``instruction``
routing.

Only the Qwen3-Reranker family exposes an ``<Instruct>:`` surface in its
prompt template. ``init_reranker`` must:

  1. Forward ``instruction`` to the singleton's ``init(...)`` for the Qwen3
     family.
  2. Reject ``instruction`` for backends with no Instruct surface
     (e.g. Nemotron-rerank) with a clear, actionable error.
  3. Surface the effective ``instruction`` in the returned ``init_info``
     dict so the trace records exactly what the reranker was loaded with.
"""

from __future__ import annotations

from typing import Any, Dict, List

import pytest

from retrieval_bench import rerankers as rerankers_mod
from retrieval_bench.rerankers import init_reranker


class _RecordingRerankerSingleton:
    """Stand-in for any reranker singleton; just records ``init`` kwargs."""

    def __init__(self) -> None:
        self.init_calls: List[Dict[str, Any]] = []

    def init(self, **kwargs: Any) -> None:
        self.init_calls.append(dict(kwargs))


@pytest.fixture
def fake_singleton(monkeypatch: pytest.MonkeyPatch) -> _RecordingRerankerSingleton:
    """Monkeypatch ``_import_reranker`` so we never touch a real model.

    The same singleton instance is returned for every backend, so tests can
    inspect what ``reranker.init(...)`` was called with regardless of family.
    """
    inst = _RecordingRerankerSingleton()

    def _fake_import(backend: str) -> Any:  # noqa: ARG001
        return inst

    monkeypatch.setattr(rerankers_mod, "_import_reranker", _fake_import)
    return inst


# ---------------------------------------------------------------------------
# Qwen3 family: instruction is forwarded and surfaces in init_info
# ---------------------------------------------------------------------------


class TestQwenInstructionForwarding:
    def test_instruction_forwarded_to_qwen(self, fake_singleton: _RecordingRerankerSingleton) -> None:
        custom = "Given a Math problem, retrieve relevant theorems"
        _, _, info = init_reranker(
            "qwen3-reranker-4b",
            overrides={"instruction": custom},
        )
        assert len(fake_singleton.init_calls) == 1
        assert fake_singleton.init_calls[0]["instruction"] == custom
        assert info["instruction"] == custom
        assert info["family"] == "qwen3"

    def test_no_instruction_means_no_kwarg(self, fake_singleton: _RecordingRerankerSingleton) -> None:
        """When the caller doesn't pass ``instruction``, the singleton's
        default kicks in: we MUST NOT pass ``instruction=None`` because that
        would silently clobber the singleton's own default fallback logic."""
        _, _, info = init_reranker("qwen3-reranker-0.6b")
        assert "instruction" not in fake_singleton.init_calls[0]
        assert "instruction" not in info

    def test_default_query_field_caps_forwarded_to_qwen(self, fake_singleton: _RecordingRerankerSingleton) -> None:
        _, _, info = init_reranker("qwen3-reranker-4b")

        assert fake_singleton.init_calls[0]["global_query_max_length"] == 2048
        assert fake_singleton.init_calls[0]["sub_query_max_length"] == 256
        assert fake_singleton.init_calls[0]["reasoning_max_length"] == 512
        assert info["global_query_max_length"] == 2048
        assert info["sub_query_max_length"] == 256
        assert info["reasoning_max_length"] == 512


# ---------------------------------------------------------------------------
# Non-qwen families: instruction overrides are rejected
# ---------------------------------------------------------------------------


class TestNonQwenInstructionRejected:
    @pytest.mark.parametrize(
        "backend, family_hint",
        [
            ("llama-nemotron-rerank-1b-v2", "llama-nemotron-rerank"),
        ],
    )
    def test_instruction_rejected_for_non_qwen_backends(
        self,
        fake_singleton: _RecordingRerankerSingleton,
        backend: str,
        family_hint: str,
    ) -> None:
        with pytest.raises(ValueError) as exc:
            init_reranker(backend, overrides={"instruction": "anything"})

        msg = str(exc.value).lower()
        # The error must say *what* failed (no Instruct surface) and tell the
        # caller *how* to fix it (drop the kwarg or switch backend).
        assert "instruct" in msg or "instruction" in msg
        assert family_hint in msg or backend in msg
        # The fake singleton must not have been initialised: we want this
        # error before any model load happens.
        assert fake_singleton.init_calls == []


# ---------------------------------------------------------------------------
# Validation surface
# ---------------------------------------------------------------------------


class TestInstructionValidation:
    @pytest.mark.parametrize("bad", ["", "   ", 42, []])
    def test_non_string_or_blank_instruction_rejected(
        self,
        fake_singleton: _RecordingRerankerSingleton,
        bad: object,
    ) -> None:
        with pytest.raises(ValueError):
            init_reranker(
                "qwen3-reranker-0.6b",
                overrides={"instruction": bad},
            )
        # Reject before init: singleton untouched.
        assert fake_singleton.init_calls == []

    def test_engine_override_rejected(self, fake_singleton: _RecordingRerankerSingleton) -> None:
        with pytest.raises(ValueError) as exc:
            init_reranker("qwen3-reranker-0.6b", overrides={"engine": "hf"})

        msg = str(exc.value)
        assert "engine" in msg
        assert "always use vLLM" in msg
        assert fake_singleton.init_calls == []

    def test_query_field_caps_rejected_for_non_qwen(self, fake_singleton: _RecordingRerankerSingleton) -> None:
        with pytest.raises(ValueError) as exc:
            init_reranker(
                "llama-nemotron-rerank-1b-v2",
                overrides={"sub_query_max_length": 64},
            )

        msg = str(exc.value)
        assert "query-field truncation" in msg
        assert "qwen3-reranker" in msg
        assert fake_singleton.init_calls == []

    @pytest.mark.parametrize(
        "arg_name",
        ["global_query_max_length", "sub_query_max_length", "reasoning_max_length"],
    )
    @pytest.mark.parametrize("bad", [0, -1, 1.5, 256.0, "-8", "64", "abc", True, False])
    def test_query_field_caps_must_be_positive_ints(
        self,
        fake_singleton: _RecordingRerankerSingleton,
        arg_name: str,
        bad: object,
    ) -> None:
        with pytest.raises(ValueError) as exc:
            init_reranker(
                "qwen3-reranker-0.6b",
                overrides={arg_name: bad},
            )

        msg = str(exc.value)
        assert arg_name in msg
        assert "positive integer" in msg
        assert fake_singleton.init_calls == []


def test_init_reranker_redacts_hf_token_from_init_info_only(fake_singleton: _RecordingRerankerSingleton) -> None:
    _, _, info = init_reranker(
        "qwen3-reranker-4b",
        overrides={"hf_token": "hf_secret_token", "enforce_eager": True},
    )
    assert fake_singleton.init_calls[0]["hf_token"] == "hf_secret_token"
    assert info["vllm_kwargs"]["hf_token"] == "<redacted>"
    assert info["vllm_kwargs"]["enforce_eager"] is True
