# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
import sys
from types import ModuleType, SimpleNamespace

import pytest

from retrieval_bench.nemo_agentic.context import (
    RerankerContextConfig,
    RerankerContextFormatter,
    RerankerContextMode,
)
from retrieval_bench.singletons.qwen_reranker_vllm import (
    _PREFIX,
    _SAMPLE_HEADROOM_TOKENS,
    _SUFFIX,
    QwenRerankerVLLMSingleton,
    _encode_and_truncate_right,
    _format_pair,
    _single_token_id,
    _State,
    _truncate_text_tokens,
)


class _ToyTokenizer:
    def encode(self, text: str, add_special_tokens: bool = False):  # noqa: ARG002
        return str(text).split()

    def decode(self, ids):
        return " ".join(str(x) for x in ids)

    def batch_decode(self, rows, **kwargs):  # noqa: ARG002
        return [self.decode(row) for row in rows]


class _IdToyTokenizer:
    def __init__(self):
        self._vocab = {}

    def encode(self, text: str, add_special_tokens: bool = False):  # noqa: ARG002
        ids = []
        for token in str(text).split():
            if token not in self._vocab:
                self._vocab[token] = len(self._vocab) + 10
            ids.append(self._vocab[token])
        return ids

    def decode(self, ids):
        reverse = {v: k for k, v in self._vocab.items()}
        return " ".join(reverse.get(int(i), str(i)) for i in ids)

    def batch_decode(self, rows, **kwargs):  # noqa: ARG002
        return [self.decode(row) for row in rows]


class _CallableTokenIdTokenizer:
    def __init__(self, ids):
        self.ids = ids
        self.calls = []

    def __call__(self, text: str, *, add_special_tokens: bool):
        self.calls.append((text, add_special_tokens))
        return SimpleNamespace(input_ids=list(self.ids[text]))


class _FakeAsyncLLM:
    def __init__(self, *, expected_requests: int):
        self.expected_requests = int(expected_requests)
        self.started = 0
        self.active = 0
        self.max_active = 0
        self.prompts = []
        self.shutdown_called = False
        self._all_started = None

    async def generate(self, prompt, *, sampling_params, request_id: str):  # noqa: ARG002
        if self._all_started is None:
            self._all_started = asyncio.Event()
        index = int(str(request_id).split("-")[-2])
        assert isinstance(prompt, dict)
        prompt_token_ids = prompt["prompt_token_ids"]
        self.prompts.append(prompt)
        self.started += 1
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        if self.started >= self.expected_requests:
            self._all_started.set()
        try:
            await asyncio.wait_for(self._all_started.wait(), timeout=1.0)
            yield SimpleNamespace(
                prompt_token_ids=prompt_token_ids,
                outputs=[
                    SimpleNamespace(
                        token_ids=[1],
                        logprobs=[{1: float(index), 2: 0.0}],
                    )
                ],
            )
        finally:
            self.active -= 1

    def shutdown(self):
        self.shutdown_called = True


def _fake_state(llm: _FakeAsyncLLM) -> _State:
    return _State(
        model_id="model",
        max_length=128,
        batch_size=8,
        family="qwen3",
        instruction="inst",
        global_query_max_length=2048,
        sub_query_max_length=256,
        reasoning_max_length=512,
        device="cuda:0",
        llm=llm,
        tokenizer=_IdToyTokenizer(),
        token_true_id=1,
        token_false_id=2,
        sampling_params=object(),
        tokens_prompt_cls=lambda **kwargs: dict(kwargs),
        extra_init_kwargs={},
        prefix_token_ids=[],
        suffix_token_ids=[],
        envelope_token_count=0,
    )


def test_qwen_reranker_nested_pair_preserves_model_card_shape():
    assert (
        _format_pair("inst", "#Reasoning Trace: r\n#Query: q", "doc")
        == "<Instruct>: inst\n<Query>: #Reasoning Trace: r\n#Query: q\n<Document>: doc"
    )


def test_qwen_reranker_context_prompts_match_training_pairs():
    values = {
        "query": "SUB_QUERY",
        "reasoning": "REASONING",
        "global_query": "GLOBAL_QUERY",
    }
    doc = "DOCUMENT_TEXT"

    expected = {
        RerankerContextMode.NONE: (
            "<Instruct>: Given a web search query, retrieve relevant passages that answer the query\n"
            "<Query>: SUB_QUERY\n"
            "<Document>: DOCUMENT_TEXT"
        ),
        RerankerContextMode.REASONING: (
            "<Instruct>: Given a user generated web search query and the user's reasoning trace that motivated "
            "the query (when available), retrieve relevant passages that answer the query in light of the "
            "reasoning context\n"
            "<Query>: #Reasoning Trace: REASONING\n"
            "#Query: SUB_QUERY\n"
            "<Document>: DOCUMENT_TEXT"
        ),
        RerankerContextMode.GLOBAL_QUERY: (
            "<Instruct>: Given a user generated query issued during an iterative research session and the original "
            "question (global query) that motivated the session, retrieve relevant passages that answer the query "
            "in light of the original question\n"
            "<Query>: #Original Question (global query): GLOBAL_QUERY\n"
            "#Query: SUB_QUERY\n"
            "<Document>: DOCUMENT_TEXT"
        ),
        RerankerContextMode.BOTH: (
            "<Instruct>: Given a user generated query, the original question (global query), and the user's "
            "reasoning trace (when available) that motivated the query, retrieve relevant passages that answer "
            "the query in light of the original question and reasoning context\n"
            "<Query>: #Original Question (global query): GLOBAL_QUERY\n"
            "#Reasoning Trace: REASONING\n"
            "#Query: SUB_QUERY\n"
            "<Document>: DOCUMENT_TEXT"
        ),
    }

    for mode, expected_pair in expected.items():
        formatter = RerankerContextFormatter(RerankerContextConfig(mode=mode))
        assert (
            _format_pair(
                formatter.resolved_rerank_instruction(),
                formatter.format_rerank_body(**values),
                doc,
            )
            == expected_pair
        )


def test_truncate_text_tokens_matches_training_style_decode():
    tok = _ToyTokenizer()
    assert _truncate_text_tokens(tok, "a b c d", 2) == "a b"
    assert _truncate_text_tokens(tok, "a b", 2) == "a b"
    assert _truncate_text_tokens(tok, "a b", None) == "a b"


def test_single_token_id_matches_qwen_model_card_tokenization():
    tok = _CallableTokenIdTokenizer({"yes": [11], "no": [12], "bad": [1, 2]})

    assert _single_token_id(tok, "yes", model_id="model") == 11
    assert _single_token_id(tok, "no", model_id="model") == 12
    assert tok.calls == [("yes", False), ("no", False)]
    with pytest.raises(RuntimeError, match="exactly one token"):
        _single_token_id(tok, "bad", model_id="model")


def test_init_passes_deterministic_seed_to_vllm(monkeypatch):
    captured = {}

    class FakeTokenizer:
        def __call__(self, text: str, *, add_special_tokens: bool):  # noqa: ARG002
            return SimpleNamespace(input_ids=[1 if text == "yes" else 2])

        def encode(self, text: str, add_special_tokens: bool = False):  # noqa: ARG002
            return list(range(len(text.split())))

    class FakeEngine:
        def get_tokenizer(self):
            return FakeTokenizer()

        def shutdown(self):
            pass

    class FakeAsyncEngineArgs:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    class FakeAsyncLLMEngine:
        @classmethod
        def from_engine_args(cls, engine_args):  # noqa: ARG003
            return FakeEngine()

    vllm = ModuleType("vllm")
    vllm.AsyncEngineArgs = FakeAsyncEngineArgs
    vllm.AsyncLLMEngine = FakeAsyncLLMEngine
    vllm.SamplingParams = lambda **kwargs: kwargs
    vllm_inputs = ModuleType("vllm.inputs")
    vllm_inputs.TokensPrompt = lambda **kwargs: kwargs
    monkeypatch.setitem(sys.modules, "vllm", vllm)
    monkeypatch.setitem(sys.modules, "vllm.inputs", vllm_inputs)

    reranker = QwenRerankerVLLMSingleton()
    reranker.init(model_id="model", device="cpu")

    assert captured["seed"] == 42
    reranker.unload()


def test_body_truncation_drops_tail_even_if_tokenizer_defaults_left():
    tok = _ToyTokenizer()
    tok.truncation_side = "left"

    ids, truncated = _encode_and_truncate_right(tok, ["query doc0 doc1 doc2"], 3)

    assert ids == [["query", "doc0", "doc1"]]
    assert truncated == 1


def test_prepare_prompts_leaves_sampling_headroom():
    reranker = QwenRerankerVLLMSingleton()
    state = _fake_state(_FakeAsyncLLM(expected_requests=0))
    state.prefix_token_ids = state.tokenizer.encode(_PREFIX, add_special_tokens=False)
    state.suffix_token_ids = state.tokenizer.encode(_SUFFIX, add_special_tokens=False)
    state.envelope_token_count = len(state.prefix_token_ids) + len(state.suffix_token_ids)
    state.max_length = state.envelope_token_count + _SAMPLE_HEADROOM_TOKENS + 3

    prompts, truncated = reranker._prepare_prompts(
        state,
        "query",
        ["doc0 doc1 doc2 doc3 doc4 doc5"],
    )

    assert len(prompts) == 1
    prompt_ids = prompts[0]["prompt_token_ids"]
    assert len(prompt_ids) <= state.max_length - _SAMPLE_HEADROOM_TOKENS
    assert prompt_ids[: len(state.prefix_token_ids)] == state.prefix_token_ids
    assert prompt_ids[-len(state.suffix_token_ids) :] == state.suffix_token_ids
    assert truncated == 1


def test_arerank_uses_call_local_instruction_without_mutating_state():
    reranker = QwenRerankerVLLMSingleton()
    state = _fake_state(_FakeAsyncLLM(expected_requests=0))
    state.instruction = "configured contextual instruction"
    reranker._state = state
    captured = []

    async def capture_score_pairs(state, query, docs, *, instruction=None):  # noqa: ARG001
        captured.append((instruction, query, list(docs)))
        return [0.5], {
            "prompt_tokens": 1,
            "completion_tokens": 1,
            "total_tokens": 2,
            "pairs_scored": 1,
            "truncated_pairs": 0,
        }

    reranker._score_pairs = capture_score_pairs  # type: ignore[method-assign]
    candidates = [{"id": "d1", "text": "doc", "score": 0.0}]

    async def run():
        await reranker.arerank(
            "raw query",
            [dict(candidates[0])],
            depth=1,
            instruction_override="base instruction",
        )

    asyncio.run(run())

    assert captured[0] == (
        "base instruction",
        "raw query",
        ["doc"],
    )
    assert state.instruction == "configured contextual instruction"


def test_arerank_submits_current_subquery_pairs_concurrently():
    fake_llm = _FakeAsyncLLM(expected_requests=5)
    reranker = QwenRerankerVLLMSingleton()
    reranker._state = _fake_state(fake_llm)

    candidates = [{"id": str(i), "score": 0.0, "text": f"doc {i}"} for i in range(5)]
    reranked, stats = asyncio.run(reranker.arerank("query", candidates, depth=5))

    assert fake_llm.started == 5
    assert fake_llm.max_active == 5
    assert [item["id"] for item in reranked] == ["4", "3", "2", "1", "0"]
    assert stats["pairs_scored"] == 5
    assert stats["token_usage"]["completion_tokens"] == 5
    assert stats["token_usage"]["pairs_scored"] == 5
    assert all(isinstance(prompt, dict) for prompt in fake_llm.prompts)
    assert reranker._active_calls == 0


def test_arerank_allows_different_queries_to_overlap():
    fake_llm = _FakeAsyncLLM(expected_requests=4)
    reranker = QwenRerankerVLLMSingleton()
    reranker._state = _fake_state(fake_llm)

    async def run_two_queries():
        candidates_a = [
            {"id": "a0", "score": 0.0, "text": "doc"},
            {"id": "a1", "score": 0.0, "text": "doc"},
        ]
        candidates_b = [
            {"id": "b0", "score": 0.0, "text": "doc"},
            {"id": "b1", "score": 0.0, "text": "doc"},
        ]
        await asyncio.gather(
            reranker.arerank("query a", candidates_a, depth=2),
            reranker.arerank("query b", candidates_b, depth=2),
        )

    asyncio.run(run_two_queries())

    assert fake_llm.started == 4
    assert fake_llm.max_active == 4
    assert reranker._active_calls == 0


def test_runner_only_required_for_sync_reranking(monkeypatch):
    monkeypatch.delattr(asyncio, "Runner", raising=False)
    reranker = QwenRerankerVLLMSingleton()
    reranker._state = _fake_state(_FakeAsyncLLM(expected_requests=0))
    assert asyncio.run(reranker.arerank("query", [], depth=0))[0] == []
    with pytest.raises(RuntimeError, match="Python 3.11"):
        reranker.rerank("query", [], depth=0)


@pytest.mark.skipif(sys.version_info < (3, 11), reason="asyncio.Runner requires Python 3.11")
def test_rerank_sync_wrapper_works_outside_event_loop():
    fake_llm = _FakeAsyncLLM(expected_requests=3)
    reranker = QwenRerankerVLLMSingleton()
    reranker._state = _fake_state(fake_llm)

    candidates = [{"id": str(i), "score": 0.0, "text": f"doc {i}"} for i in range(3)]
    reranked, stats = reranker.rerank("query", candidates, depth=3)

    assert fake_llm.started == 3
    assert [item["id"] for item in reranked] == ["2", "1", "0"]
    assert stats["pairs_scored"] == 3
    reranker.unload()


@pytest.mark.skipif(sys.version_info < (3, 11), reason="asyncio.Runner requires Python 3.11")
def test_rerank_sync_wrapper_reuses_event_loop_across_calls():
    fake_llm = _FakeAsyncLLM(expected_requests=1)
    reranker = QwenRerankerVLLMSingleton()
    reranker._state = _fake_state(fake_llm)

    candidates = [{"id": "0", "score": 0.0, "text": "doc"}]
    first, _ = reranker.rerank("query 1", candidates, depth=1)
    runner = reranker._sync_runner
    assert runner is not None

    second, _ = reranker.rerank("query 2", candidates, depth=1)

    assert fake_llm.started == 2
    assert [item["id"] for item in first] == ["0"]
    assert [item["id"] for item in second] == ["0"]
    assert reranker._sync_runner is runner

    reranker.unload()
    assert fake_llm.shutdown_called
    assert reranker._sync_runner is None


def test_rerank_sync_wrapper_rejects_running_event_loop():
    fake_llm = _FakeAsyncLLM(expected_requests=0)
    reranker = QwenRerankerVLLMSingleton()
    reranker._state = _fake_state(fake_llm)

    async def call_sync_rerank():
        with pytest.raises(RuntimeError, match="await arerank"):
            reranker.rerank("query", [], depth=0)

    asyncio.run(call_sync_rerank())


def test_qwen_singleton_rejects_config_changing_reinit():
    reranker = QwenRerankerVLLMSingleton()
    reranker._state = _fake_state(_FakeAsyncLLM(expected_requests=0))

    reranker.init(
        model_id="model",
        max_length=128,
        batch_size=8,
        family="qwen3",
        instruction="inst",
        global_query_max_length=2048,
        sub_query_max_length=256,
        reasoning_max_length=512,
        device="cuda:0",
    )

    with pytest.raises(RuntimeError, match="already initialized"):
        reranker.init(
            model_id="different-model",
            max_length=128,
            batch_size=8,
            family="qwen3",
            instruction="inst",
            global_query_max_length=2048,
            sub_query_max_length=256,
            reasoning_max_length=512,
            device="cuda:0",
        )


def test_qwen_singleton_refuses_unload_with_active_calls():
    fake_llm = _FakeAsyncLLM(expected_requests=0)
    reranker = QwenRerankerVLLMSingleton()
    reranker._state = _fake_state(fake_llm)
    reranker._active_calls = 1

    with pytest.raises(RuntimeError, match="async rerank calls are active"):
        reranker.unload()

    reranker._active_calls = 0
    reranker.unload()
    assert fake_llm.shutdown_called


def test_qwen_reranker_maps_explicit_device_through_existing_cuda_visible_devices(monkeypatch):
    observed_cvd = []

    class FakeTokenizer:
        def __call__(self, text: str, *, add_special_tokens: bool):  # noqa: ARG002
            return SimpleNamespace(input_ids=[1 if text == "yes" else 2])

        def encode(self, text: str, add_special_tokens: bool = False):  # noqa: ARG002
            return list(range(len(text.split())))

    class FakeEngine:
        def get_tokenizer(self):
            return FakeTokenizer()

        def shutdown(self):
            pass

    class FakeAsyncEngineArgs:
        def __init__(self, **kwargs):  # noqa: ARG002
            import os

            observed_cvd.append(os.environ.get("CUDA_VISIBLE_DEVICES"))

    class FakeAsyncLLMEngine:
        @classmethod
        def from_engine_args(cls, engine_args):  # noqa: ARG003
            return FakeEngine()

    vllm = ModuleType("vllm")
    vllm.AsyncEngineArgs = FakeAsyncEngineArgs
    vllm.AsyncLLMEngine = FakeAsyncLLMEngine
    vllm.SamplingParams = lambda **kwargs: kwargs
    vllm_inputs = ModuleType("vllm.inputs")
    vllm_inputs.TokensPrompt = lambda **kwargs: kwargs
    monkeypatch.setitem(sys.modules, "vllm", vllm)
    monkeypatch.setitem(sys.modules, "vllm.inputs", vllm_inputs)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,3")

    reranker = QwenRerankerVLLMSingleton()
    reranker.init(model_id="model", device="cuda:1")
    try:
        import os

        assert observed_cvd == ["3"]
        assert os.environ.get("CUDA_VISIBLE_DEVICES") == "2,3"
    finally:
        reranker.unload()
