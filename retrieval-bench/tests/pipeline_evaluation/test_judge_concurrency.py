# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Tests for the concurrent (async) LLM-judge path.

These verify that making the judge concurrent is purely an execution change:
the async judge returns the same structure/values as the sync judge, the
semaphore bounds in-flight requests, and the evaluator's concurrent judging
produces the same per-query scores and summary as a sequential loop.
"""

import asyncio
import uuid
from typing import Any, Dict, List, Optional

import litellm
import pytest

from retrieval_bench.pipeline_evaluation import BasePipeline, llm_judge
from retrieval_bench.pipeline_evaluation.evaluator import evaluate_retrieval


# Marker that distinguishes the two order-swapped accuracy prompts. The second
# template ("_TEMPLATE_ACCURACY_2") is the only one containing "I will rate".
def _rating_for_prompt(prompt: str) -> str:
    """Return a deterministic per-prompt rating so sync and async agree."""
    return "2" if "I will rate" in prompt else "4"


@pytest.fixture(autouse=True)
def _judge_env(monkeypatch):
    """The judge asserts base-url/api-key env vars are set before each call."""
    monkeypatch.setenv("OPENAI_BASE_URL", "http://test.invalid/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")


def _install_deterministic_litellm(monkeypatch):
    """Patch litellm.completion / acompletion to return canned, prompt-keyed ratings."""

    def fake_completion(**kwargs):
        prompt = kwargs["messages"][0]["content"]
        return {"content": _rating_for_prompt(prompt)}

    async def fake_acompletion(**kwargs):
        prompt = kwargs["messages"][0]["content"]
        return {"content": _rating_for_prompt(prompt)}

    monkeypatch.setattr(litellm, "completion", fake_completion)
    monkeypatch.setattr(litellm, "acompletion", fake_acompletion)


class TestSyncAsyncEquivalence:
    def test_async_matches_sync_output(self, monkeypatch):
        _install_deterministic_litellm(monkeypatch)

        kwargs = dict(
            query_id="q1",
            query="What is the capital of France?",
            generated_answer="Paris is the capital.",
            ground_truth_answer="Paris.",
            dataset_name="unit_test",
        )

        out_sync = llm_judge.evaluate_answer_generation(**kwargs)
        out_async = asyncio.run(llm_judge.aevaluate_answer_generation(**kwargs))

        # Byte-for-byte identical result: same score, status, rationale, raw payload.
        assert out_sync == out_async
        # Sanity: prompt_1 -> "4" (1.0), prompt_2 -> "2" (0.5); averaged to 0.75.
        assert out_async["answer_acc"] == pytest.approx(0.75)
        assert out_async["status"] == "judged"

    def test_async_judge_error_matches_sync(self, monkeypatch):
        # Both calls always raise -> no parseable score -> judge_error, acc 0.0.
        def boom_completion(**kwargs):
            raise RuntimeError("judge down")

        async def boom_acompletion(**kwargs):
            raise RuntimeError("judge down")

        monkeypatch.setattr(litellm, "completion", boom_completion)
        monkeypatch.setattr(litellm, "acompletion", boom_acompletion)

        kwargs = dict(
            query_id="q1",
            query="Q",
            generated_answer="A",
            ground_truth_answer="B",
            dataset_name="unit_test",
            judge_kwargs={"max_retries": 2},
        )
        out_sync = llm_judge.evaluate_answer_generation(**kwargs)
        out_async = asyncio.run(llm_judge.aevaluate_answer_generation(**kwargs))

        assert out_sync == out_async
        assert out_async["status"] == "judge_error"
        assert out_async["answer_acc"] == 0.0
        # Retry budget honored on the async path too.
        assert out_async["raw_judge_response"]["attempts_user_answer_vs_reference"] == 2


class TestSemaphoreBoundsConcurrency:
    def test_semaphore_limits_in_flight_requests(self, monkeypatch):
        state = {"current": 0, "max": 0}

        async def tracking_acompletion(**kwargs):
            state["current"] += 1
            state["max"] = max(state["max"], state["current"])
            try:
                # Yield control so other tasks can interleave under the semaphore.
                await asyncio.sleep(0.01)
                prompt = kwargs["messages"][0]["content"]
                return {"content": _rating_for_prompt(prompt)}
            finally:
                state["current"] -= 1

        monkeypatch.setattr(litellm, "acompletion", tracking_acompletion)

        limit = 3

        async def _run():
            sem = asyncio.Semaphore(limit)
            # 8 queries * 2 prompts = 16 potential concurrent calls, capped at `limit`.
            coros = [
                llm_judge.aevaluate_answer_generation(
                    query_id=str(i),
                    query=f"q{i}",
                    generated_answer=f"gen{i}",
                    ground_truth_answer=f"gt{i}",
                    semaphore=sem,
                )
                for i in range(8)
            ]
            return await asyncio.gather(*coros)

        results = asyncio.run(_run())

        assert len(results) == 8
        assert all(r["answer_acc"] == pytest.approx(0.75) for r in results)
        assert state["max"] <= limit
        # With 16 calls and a tiny sleep, we should actually reach the cap.
        assert state["max"] == limit


class _AnswerMockPipeline(BasePipeline):
    """Mock pipeline that surfaces a generated answer per query via infos."""

    def __init__(
        self,
        results: Dict[str, Dict[str, float]],
        generated_answers: Dict[str, str],
        num_concurrent: int = 4,
    ):
        self.results = results
        self.generated_answers = generated_answers
        self.num_concurrent = num_concurrent
        self.model_id = f"mock-{uuid.uuid4().hex}"

    def index(
        self,
        corpus_ids: List[str],
        corpus_images: List[Any],
        corpus_texts: List[str],
        dataset_name: Optional[str] = None,
    ) -> None:
        # Accept the dataset_name kwarg the local evaluator passes through.
        return None

    def search(self, query_ids: List[str], queries: List[str]):
        per_query_trace = {qid: {"generated_answer": self.generated_answers.get(qid)} for qid in query_ids}
        return self.results, {"per_query_trace": per_query_trace}


class TestEvaluatorConcurrentJudging:
    @pytest.fixture
    def sample(self):
        return {
            "query_ids": ["q1", "q2", "q3"],
            "queries": ["Query 1", "Query 2", "Query 3"],
            "corpus_ids": ["doc1", "doc2", "doc3"],
            "corpus_images": [None, None, None],
            "corpus_texts": ["t1", "t2", "t3"],
            "qrels": {"q1": {"doc1": 1}, "q2": {"doc2": 1}, "q3": {"doc3": 1}},
            "results": {"q1": {"doc1": 0.9}, "q2": {"doc2": 0.9}, "q3": {"doc3": 0.9}},
        }

    def test_concurrent_answer_eval_scores_and_summary(self, monkeypatch, tmp_path, sample):
        _install_deterministic_litellm(monkeypatch)

        gen = {"q1": "ans1", "q2": "ans2", "q3": "ans3"}
        pipeline = _AnswerMockPipeline(sample["results"], gen, num_concurrent=2)

        results = evaluate_retrieval(
            pipeline,
            sample["query_ids"],
            sample["queries"],
            sample["corpus_ids"],
            sample["corpus_images"],
            sample["corpus_texts"],
            sample["qrels"],
            traces_dir=str(tmp_path / "traces"),
            query_answers={"q1": "gt1", "q2": "gt2", "q3": "gt3"},
            answer_judge_concurrency=2,
        )

        for qid in sample["query_ids"]:
            assert results[qid]["answer_acc"] == pytest.approx(0.75)

        summary = results["_infos"]["answer_evaluation"]
        assert summary["num_answer_evaluations"] == 3
        assert summary["num_answer_evaluations_judged"] == 3
        assert summary["num_answer_evaluation_judge_errors"] == 0
        assert summary["num_answer_evaluations_loaded_from_trace"] == 0

    def test_missing_generated_answer_short_circuits_without_judge(self, monkeypatch, tmp_path, sample):
        # If the judge were ever called for a missing answer, this would raise.
        def must_not_call(**kwargs):
            raise AssertionError("judge should not run for missing generated answers")

        async def must_not_acall(**kwargs):
            raise AssertionError("judge should not run for missing generated answers")

        monkeypatch.setattr(litellm, "completion", must_not_call)
        monkeypatch.setattr(litellm, "acompletion", must_not_acall)

        gen = {"q1": None, "q2": None, "q3": None}
        pipeline = _AnswerMockPipeline(sample["results"], gen, num_concurrent=4)

        results = evaluate_retrieval(
            pipeline,
            sample["query_ids"],
            sample["queries"],
            sample["corpus_ids"],
            sample["corpus_images"],
            sample["corpus_texts"],
            sample["qrels"],
            traces_dir=str(tmp_path / "traces"),
            query_answers={"q1": "gt1", "q2": "gt2", "q3": "gt3"},
        )

        for qid in sample["query_ids"]:
            assert results[qid]["answer_acc"] == 0.0
        summary = results["_infos"]["answer_evaluation"]
        assert summary["missing_generated_answer_query_ids"] == ["q1", "q2", "q3"]
        assert summary["num_answer_evaluations_judged"] == 0

    def test_answer_evaluation_loaded_from_trace_on_rerun(self, monkeypatch, tmp_path, sample):
        # First run judges every query; the second run must reuse the cached
        # answer_evaluation from the trace files and never call the judge.
        _install_deterministic_litellm(monkeypatch)

        gen = {"q1": "ans1", "q2": "ans2", "q3": "ans3"}
        gt = {"q1": "gt1", "q2": "gt2", "q3": "gt3"}
        first = _AnswerMockPipeline(sample["results"], gen, num_concurrent=2)

        evaluate_retrieval(
            first,
            sample["query_ids"],
            sample["queries"],
            sample["corpus_ids"],
            sample["corpus_images"],
            sample["corpus_texts"],
            sample["qrels"],
            traces_dir=str(tmp_path / "traces"),
            query_answers=dict(gt),
        )

        def must_not_call(**kwargs):
            raise AssertionError("judge must not run when the trace cache matches")

        async def must_not_acall(**kwargs):
            raise AssertionError("judge must not run when the trace cache matches")

        monkeypatch.setattr(litellm, "completion", must_not_call)
        monkeypatch.setattr(litellm, "acompletion", must_not_acall)

        second = _AnswerMockPipeline(sample["results"], gen, num_concurrent=2)
        second.model_id = first.model_id  # same trace run name -> same trace files

        results = evaluate_retrieval(
            second,
            sample["query_ids"],
            sample["queries"],
            sample["corpus_ids"],
            sample["corpus_images"],
            sample["corpus_texts"],
            sample["qrels"],
            traces_dir=str(tmp_path / "traces"),
            query_answers=dict(gt),
        )

        for qid in sample["query_ids"]:
            assert results[qid]["answer_acc"] == pytest.approx(0.75)
        summary = results["_infos"]["answer_evaluation"]
        assert summary["num_answer_evaluations_loaded_from_trace"] == 3
        assert summary["num_answer_evaluations_judged"] == 0

    def test_judge_errors_are_not_cached_and_get_rejudged_on_rerun(self, monkeypatch, tmp_path, sample):
        # A judge outage must not poison the trace cache: the first run records
        # judge_error placeholders (answer_acc=0.0), and a rerun with a working
        # judge must re-judge those queries instead of reusing the placeholders.
        def boom_completion(**kwargs):
            raise RuntimeError("judge down")

        async def boom_acompletion(**kwargs):
            raise RuntimeError("judge down")

        monkeypatch.setattr(litellm, "completion", boom_completion)
        monkeypatch.setattr(litellm, "acompletion", boom_acompletion)

        gen = {"q1": "ans1", "q2": "ans2", "q3": "ans3"}
        gt = {"q1": "gt1", "q2": "gt2", "q3": "gt3"}
        first = _AnswerMockPipeline(sample["results"], gen, num_concurrent=2)

        broken = evaluate_retrieval(
            first,
            sample["query_ids"],
            sample["queries"],
            sample["corpus_ids"],
            sample["corpus_images"],
            sample["corpus_texts"],
            sample["qrels"],
            traces_dir=str(tmp_path / "traces"),
            query_answers=dict(gt),
            answer_judge_kwargs={"max_retries": 1},
        )
        assert broken["_infos"]["answer_evaluation"]["num_answer_evaluation_judge_errors"] == 3
        for qid in sample["query_ids"]:
            assert broken[qid]["answer_acc"] == 0.0

        # Judge recovers.
        _install_deterministic_litellm(monkeypatch)

        second = _AnswerMockPipeline(sample["results"], gen, num_concurrent=2)
        second.model_id = first.model_id  # same trace run name -> same trace files

        recovered = evaluate_retrieval(
            second,
            sample["query_ids"],
            sample["queries"],
            sample["corpus_ids"],
            sample["corpus_images"],
            sample["corpus_texts"],
            sample["qrels"],
            traces_dir=str(tmp_path / "traces"),
            query_answers=dict(gt),
            answer_judge_kwargs={"max_retries": 1},
        )

        for qid in sample["query_ids"]:
            assert recovered[qid]["answer_acc"] == pytest.approx(0.75)
        summary = recovered["_infos"]["answer_evaluation"]
        assert summary["num_answer_evaluations_loaded_from_trace"] == 0
        assert summary["num_answer_evaluations_judged"] == 3
        assert summary["num_answer_evaluation_judge_errors"] == 0

    def test_judge_concurrency_defaults_to_pipeline_num_concurrent(self, monkeypatch, tmp_path):
        # With no explicit answer_judge_concurrency, the evaluator must inherit the
        # pipeline's num_concurrent as the in-flight judge-request bound.
        state = {"current": 0, "max": 0}

        async def tracking_acompletion(**kwargs):
            state["current"] += 1
            state["max"] = max(state["max"], state["current"])
            try:
                await asyncio.sleep(0.01)
                return {"content": _rating_for_prompt(kwargs["messages"][0]["content"])}
            finally:
                state["current"] -= 1

        monkeypatch.setattr(litellm, "acompletion", tracking_acompletion)

        qids = [f"q{i}" for i in range(6)]
        results_data = {qid: {f"doc{i}": 0.9} for i, qid in enumerate(qids)}
        qrels = {qid: {f"doc{i}": 1} for i, qid in enumerate(qids)}
        pipeline = _AnswerMockPipeline(results_data, {qid: f"ans{qid}" for qid in qids}, num_concurrent=2)

        evaluate_retrieval(
            pipeline,
            qids,
            [f"query {i}" for i in range(6)],
            [f"doc{i}" for i in range(6)],
            [None] * 6,
            [f"text{i}" for i in range(6)],
            qrels,
            traces_dir=str(tmp_path / "traces"),
            query_answers={qid: f"gt{qid}" for qid in qids},
            # No explicit answer_judge_concurrency -> inherit pipeline.num_concurrent (2).
        )

        # 6 queries * 2 prompts = 12 candidate calls; inherited bound caps them at 2.
        assert state["max"] <= 2
        assert state["max"] == 2
