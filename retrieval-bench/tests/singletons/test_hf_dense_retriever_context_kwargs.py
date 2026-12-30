# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import pytest

from retrieval_bench.nemo_agentic.context import (
    RerankerContextMode,
    RetrieverContextConfig,
    RetrieverContextFormatter,
    RetrieverContextMode,
    default_instruction,
)
from retrieval_bench.singletons import hf_dense_retriever as mod


@dataclass
class _RecordedCall:
    query: str
    return_markdown: bool
    excluded_ids: Optional[Sequence[str]]
    task_description_override: Optional[str]


class _FakeState:
    def __init__(self) -> None:
        self.calls: List[_RecordedCall] = []
        self.task_description = "original task"

    def retrieve_one(
        self,
        query: str,
        *,
        return_markdown: bool = False,
        excluded_ids: Optional[Sequence[str]] = None,
        task_description_override: Optional[str] = None,
    ) -> Tuple[Dict[str, float], Dict[str, str]]:
        self.calls.append(
            _RecordedCall(
                query=str(query),
                return_markdown=bool(return_markdown),
                excluded_ids=excluded_ids,
                task_description_override=task_description_override,
            )
        )
        return {"doc-1": 1.0}, {"doc-1": "markdown-1"}


class _ReusableFakeState(_FakeState):
    def __init__(self, *, dataset_name: str, corpus_ids: Sequence[str]) -> None:
        super().__init__()
        self.model_id = "fake/model"
        self.device = "cpu"
        self.max_length = 8192
        self.pooling = "mean"
        self.doc_prefix = ""
        self.use_sdpa_mask = False
        self.quantization = "none"
        self.embedding_dim = None
        self.ann_backend = "none"
        self.dataset_name = str(dataset_name)
        self.corpus_ids = [str(x) for x in corpus_ids]
        self.corpus_embeddings_cpu = object()
        self.corpus_embeddings_gpu = object()
        self.max_scoring_batch_size = 4096
        self.task_description = "original task"


def _install_state(
    singleton: mod.HfDenseSingletonRetriever,
    *,
    formatter: Optional[RetrieverContextFormatter] = None,
) -> _FakeState:
    fake = _FakeState()
    singleton._state = fake  # type: ignore[assignment]
    singleton._context_formatter = formatter
    return fake


def _install_reusable_state(
    singleton: mod.HfDenseSingletonRetriever,
    *,
    dataset_name: str = "bright/biology",
    corpus_ids: Sequence[str] = ("doc-1",),
    formatter: Optional[RetrieverContextFormatter] = None,
) -> _ReusableFakeState:
    fake = _ReusableFakeState(dataset_name=dataset_name, corpus_ids=corpus_ids)
    singleton._state = fake  # type: ignore[assignment]
    singleton._context_formatter = formatter
    return fake


def test_retrieve_without_context_passes_raw_query():
    s = mod.HfDenseSingletonRetriever()
    fake = _install_state(s, formatter=None)

    scores, md = s.retrieve("plain query")

    assert scores == {"doc-1": 1.0}
    assert md == {"doc-1": "markdown-1"}
    assert len(fake.calls) == 1
    assert fake.calls[0].query == "plain query"
    assert fake.calls[0].return_markdown is False
    assert fake.calls[0].excluded_ids is None
    assert fake.calls[0].task_description_override is None


def test_retrieve_silently_accepts_context_kwargs_when_no_formatter_installed():
    s = mod.HfDenseSingletonRetriever()
    fake = _install_state(s, formatter=None)

    s.retrieve("q", reasoning="ignored", global_query="ignored")

    assert fake.calls[0].query == "q"


def test_retrieve_forwards_excluded_ids_and_return_markdown():
    s = mod.HfDenseSingletonRetriever()
    fake = _install_state(s, formatter=None)

    s.retrieve("q", return_markdown=True, excluded_ids=["a", "b"])

    assert fake.calls[0].return_markdown is True
    assert list(fake.calls[0].excluded_ids or []) == ["a", "b"]


def test_reasoning_mode_augments_query_body():
    s = mod.HfDenseSingletonRetriever()
    fake = _install_state(
        s, formatter=RetrieverContextFormatter(RetrieverContextConfig(mode=RetrieverContextMode.REASONING))
    )

    s.retrieve("sub-q", reasoning="because I said so")

    assert fake.calls[0].query == "Reasoning: because I said so\n\nQuery: sub-q"
    assert fake.calls[0].task_description_override == default_instruction(RetrieverContextMode.REASONING)


def test_oneshot_no_context_path_uses_raw_query_and_baseline_instruction():
    s = mod.HfDenseSingletonRetriever()
    fake = _install_state(
        s,
        formatter=RetrieverContextFormatter(RetrieverContextConfig(mode=RetrieverContextMode.REASONING)),
    )
    s.retrieve(
        "sub-q",
        reasoning="ignored",
        _force_context_none=True,
    )

    assert fake.calls[0].query == "sub-q"
    assert fake.calls[0].task_description_override is None


def test_reasoning_mode_substitutes_placeholder_for_missing_reasoning():
    s = mod.HfDenseSingletonRetriever()
    fake = _install_state(
        s, formatter=RetrieverContextFormatter(RetrieverContextConfig(mode=RetrieverContextMode.REASONING))
    )

    s.retrieve("sub-q")

    assert fake.calls[0].query == "Reasoning: Empty\n\nQuery: sub-q"


def test_reasoning_mode_skip_policy_falls_back_to_raw_query():
    s = mod.HfDenseSingletonRetriever()
    fake = _install_state(
        s,
        formatter=RetrieverContextFormatter(
            RetrieverContextConfig(mode=RetrieverContextMode.REASONING, empty_reasoning_policy="skip")
        ),
    )

    s.retrieve("sub-q")

    assert fake.calls[0].query == "sub-q"


def test_none_mode_via_formatter_is_a_passthrough_even_with_context():
    s = mod.HfDenseSingletonRetriever()
    fake = _install_state(
        s,
        formatter=RetrieverContextFormatter(RetrieverContextConfig(mode=RetrieverContextMode.NONE)),
    )

    s.retrieve("sub-q", reasoning="ignored", global_query="ignored")

    assert fake.calls[0].query == "sub-q"


def test_oneshot_preserves_explicit_none_mode_instruction_and_template():
    s = mod.HfDenseSingletonRetriever()
    fake = _install_reusable_state(s, formatter=None)

    s.init(
        dataset_name="bright/biology",
        corpus_ids=["doc-1"],
        corpus=[{"markdown": "m1"}],
        model_id="fake/model",
        device="cpu",
        task_description="dataset baseline",
        context_config=RetrieverContextConfig(
            mode=RetrieverContextMode.NONE,
            instruction="custom none instruction",
            body_template="custom query: {query}",
        ),
    )
    s.retrieve("sub-q", reasoning="ignored", _force_context_none=True)

    assert s._state is fake
    assert fake.task_description == "dataset baseline"
    assert fake.calls[0].query == "custom query: sub-q"
    assert fake.calls[0].task_description_override == "custom none instruction"


def test_none_mode_body_template_preserves_dataset_task_description():
    s = mod.HfDenseSingletonRetriever()
    fake = _install_reusable_state(s, formatter=None)

    s.init(
        dataset_name="bright/biology",
        corpus_ids=["doc-1"],
        corpus=[{"markdown": "m1"}],
        model_id="fake/model",
        device="cpu",
        task_description="dataset baseline",
        context_config=RetrieverContextConfig(
            mode=RetrieverContextMode.NONE,
            body_template="custom query: {query}",
        ),
    )
    s.retrieve("sub-q", _force_context_none=True)

    assert fake.task_description == "dataset baseline"
    assert fake.calls[0].query == "custom query: sub-q"
    assert fake.calls[0].task_description_override is None


def test_same_corpus_reinit_installs_context_before_reuse_return():
    s = mod.HfDenseSingletonRetriever()
    fake = _install_reusable_state(s, formatter=None)

    s.init(
        dataset_name="bright/biology",
        corpus_ids=["doc-1"],
        corpus=[{"markdown": "m1"}],
        model_id="fake/model",
        device="cpu",
        task_description="dataset baseline",
        context_config=RetrieverContextConfig(mode=RetrieverContextMode.REASONING),
    )

    assert s._state is fake
    assert fake.task_description == "dataset baseline"
    s.retrieve("sub-q", reasoning="because I said so")
    assert fake.calls[0].query == "Reasoning: because I said so\n\nQuery: sub-q"


@pytest.mark.parametrize("mode", [RerankerContextMode.GLOBAL_QUERY, RerankerContextMode.BOTH])
def test_reinit_rejects_unsupported_retriever_context_modes(mode: RerankerContextMode):
    s = mod.HfDenseSingletonRetriever()
    _install_reusable_state(s, formatter=None)

    with pytest.raises(ValueError, match="Unsupported retriever context mode"):
        s.init(
            dataset_name="bright/biology",
            corpus_ids=["doc-1"],
            corpus=[{"markdown": "m1"}],
            model_id="fake/model",
            device="cpu",
            context_config=RetrieverContextConfig(mode=mode, instruction="custom"),
        )


def test_same_corpus_reinit_clears_context_before_reuse_return():
    s = mod.HfDenseSingletonRetriever()
    fake = _install_reusable_state(
        s,
        formatter=RetrieverContextFormatter(RetrieverContextConfig(mode=RetrieverContextMode.REASONING)),
    )

    s.init(
        dataset_name="bright/biology",
        corpus_ids=["doc-1"],
        corpus=[{"markdown": "m1"}],
        model_id="fake/model",
        device="cpu",
        context_config=None,
    )

    assert s._state is fake
    s.retrieve("sub-q", reasoning="ignored")
    assert fake.calls[0].query == "sub-q"


def test_unload_clears_formatter():
    s = mod.HfDenseSingletonRetriever()
    s._context_formatter = RetrieverContextFormatter(RetrieverContextConfig(mode=RetrieverContextMode.REASONING))
    s._state = type(
        "_Stub",
        (),
        {
            "corpus_embeddings_gpu": None,
            "corpus_embeddings_cpu": None,
            "corpus_markdown": None,
            "ann_index_obj": None,
            "model": None,
            "tokenizer": None,
        },
    )()

    s.unload()

    assert s._state is None
    assert s._context_formatter is None


def test_retrieve_raises_when_state_not_initialized():
    s = mod.HfDenseSingletonRetriever()
    with pytest.raises(RuntimeError, match="not initialized"):
        s.retrieve("q")
