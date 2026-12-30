# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Tests for pipeline evaluation evaluator functions.
"""

import asyncio
import json
import uuid
from typing import Any, Dict, List, Optional

import pytest

from retrieval_bench.nemo_agentic.configs import AgentConfig, LLMConfig
from retrieval_bench.pipeline_evaluation import BasePipeline
from retrieval_bench.pipeline_evaluation.evaluator import aggregate_results, evaluate_retrieval
from retrieval_bench.pipeline_evaluation.tracing import dataset_trace_dir, trace_path, write_trace_file


class MockPipeline(BasePipeline):
    """Mock pipeline that returns predefined results."""

    def __init__(
        self,
        results: Dict[str, Dict[str, float]],
        infos: Optional[Dict[str, Any]] = None,
        model_id: Optional[str] = None,
    ):
        self.results = results
        self.infos = infos
        self.search_calls = 0
        # Make trace run names unique per test instance to avoid cross-test cache reuse.
        self.model_id = model_id or f"mock-{uuid.uuid4().hex}"

    def index(
        self,
        corpus_ids: List[str],
        corpus_images: List[Any],
        corpus_texts: List[str],
        dataset_name: Optional[str] = None,
    ) -> None:
        # Accept the dataset_name kwarg the local evaluator passes through;
        # mock has no real index to build.
        return None

    def search(self, query_ids: List[str], queries: List[str]):
        self.search_calls += 1
        if self.infos is not None:
            return self.results, self.infos
        return self.results


class TestEvaluateRetrieval:
    """Tests for evaluate_retrieval function."""

    @pytest.fixture
    def simple_qrels(self):
        """Simple qrels for testing."""
        return {
            "q1": {"doc1": 1, "doc2": 1},
            "q2": {"doc2": 1, "doc3": 1},
        }

    @pytest.fixture
    def perfect_results(self):
        """Results that should achieve perfect NDCG."""
        return {
            "q1": {"doc1": 0.95, "doc2": 0.90},
            "q2": {"doc2": 0.95, "doc3": 0.90},
        }

    @pytest.fixture
    def sample_inputs(self):
        """Standard inputs for testing."""
        return {
            "query_ids": ["q1", "q2"],
            "queries": ["Query 1", "Query 2"],
            "corpus_ids": ["doc1", "doc2", "doc3"],
            "corpus_images": [None, None, None],
            "corpus_texts": ["Text 1", "Text 2", "Text 3"],
        }

    def test_evaluate_retrieval_returns_dict(self, simple_qrels, perfect_results, sample_inputs):
        """Test that evaluate_retrieval returns a dictionary."""
        pipeline = MockPipeline(perfect_results)

        results = evaluate_retrieval(
            pipeline,
            sample_inputs["query_ids"],
            sample_inputs["queries"],
            sample_inputs["corpus_ids"],
            sample_inputs["corpus_images"],
            sample_inputs["corpus_texts"],
            simple_qrels,
        )

        assert isinstance(results, dict)

    def test_evaluate_retrieval_contains_query_results(self, simple_qrels, perfect_results, sample_inputs):
        """Test that results contain entries for each query."""
        pipeline = MockPipeline(perfect_results)

        results = evaluate_retrieval(
            pipeline,
            sample_inputs["query_ids"],
            sample_inputs["queries"],
            sample_inputs["corpus_ids"],
            sample_inputs["corpus_images"],
            sample_inputs["corpus_texts"],
            simple_qrels,
        )

        # Should have results for each query (excluding special keys like _timing)
        query_results = {k: v for k, v in results.items() if not k.startswith("_")}
        assert "q1" in query_results
        assert "q2" in query_results

    def test_default_metric_is_ndcg_cut_10(self, simple_qrels, perfect_results, sample_inputs):
        """Test that default metric is ndcg_cut_10."""
        pipeline = MockPipeline(perfect_results)

        results = evaluate_retrieval(
            pipeline,
            sample_inputs["query_ids"],
            sample_inputs["queries"],
            sample_inputs["corpus_ids"],
            sample_inputs["corpus_images"],
            sample_inputs["corpus_texts"],
            simple_qrels,
        )

        assert "ndcg_cut_10" in results["q1"]
        assert "ndcg_cut_10" in results["q2"]

    def test_custom_metrics(self, simple_qrels, perfect_results, sample_inputs):
        """Test using custom metrics."""
        pipeline = MockPipeline(perfect_results)

        results = evaluate_retrieval(
            pipeline,
            sample_inputs["query_ids"],
            sample_inputs["queries"],
            sample_inputs["corpus_ids"],
            sample_inputs["corpus_images"],
            sample_inputs["corpus_texts"],
            simple_qrels,
            metrics=["ndcg_cut_5", "map"],
        )

        assert "ndcg_cut_5" in results["q1"]
        assert "map" in results["q1"]

    def test_timing_information_included_by_default(self, simple_qrels, perfect_results, sample_inputs):
        """Test that timing information is included by default."""
        pipeline = MockPipeline(perfect_results)

        results = evaluate_retrieval(
            pipeline,
            sample_inputs["query_ids"],
            sample_inputs["queries"],
            sample_inputs["corpus_ids"],
            sample_inputs["corpus_images"],
            sample_inputs["corpus_texts"],
            simple_qrels,
        )

        assert "_timing" in results
        timing = results["_timing"]
        assert "total_retrieval_time_milliseconds" in timing
        assert "num_queries" in timing
        assert "queries_per_second" in timing
        assert timing["num_queries"] == 2

    def test_timing_can_be_disabled(self, simple_qrels, perfect_results, sample_inputs):
        """Test that timing can be disabled."""
        pipeline = MockPipeline(perfect_results)

        results = evaluate_retrieval(
            pipeline,
            sample_inputs["query_ids"],
            sample_inputs["queries"],
            sample_inputs["corpus_ids"],
            sample_inputs["corpus_images"],
            sample_inputs["corpus_texts"],
            simple_qrels,
            track_time=False,
        )

        assert "_timing" not in results

    def test_pipeline_infos_included(self, simple_qrels, sample_inputs):
        """Test that pipeline infos are included when returned."""
        results_data = {"q1": {"doc1": 0.9}, "q2": {"doc2": 0.9}}
        infos = {"cost": 0.50, "num_gpus": 2}
        pipeline = MockPipeline(results_data, infos=infos)

        results = evaluate_retrieval(
            pipeline,
            sample_inputs["query_ids"],
            sample_inputs["queries"],
            sample_inputs["corpus_ids"],
            sample_inputs["corpus_images"],
            sample_inputs["corpus_texts"],
            simple_qrels,
        )

        assert "_infos" in results
        assert "pipeline_infos" in results["_infos"]
        assert results["_infos"]["pipeline_infos"]["cost"] == 0.50
        assert results["_infos"]["pipeline_infos"]["num_gpus"] == 2

    def test_token_usage_aggregated_from_per_query_trace(self, simple_qrels, perfect_results, sample_inputs):
        """Detailed per-agent LLM usage is aggregated into pipeline infos."""
        infos = {
            "per_query_trace": {
                "q1": {
                    "token_usage": {
                        "main_agent": {
                            "prompt_tokens": 10,
                            "completion_tokens": 2,
                            "total_tokens": 12,
                            "prompt_tokens_details": {"cached_tokens": 3},
                        }
                    },
                    "reranker_token_usage": {
                        "prompt_tokens": 11,
                        "completion_tokens": 1,
                        "total_tokens": 12,
                        "pairs_scored": 3,
                        "truncated_pairs": 0,
                    },
                },
                "q2": {
                    "token_usage": {
                        "main_agent": {
                            "prompt_tokens": 7,
                            "completion_tokens": 1,
                            "total_tokens": 8,
                            "prompt_tokens_details": {"cached_tokens": 4},
                        },
                        "top5_agent": {
                            "prompt_tokens": 5,
                            "completion_tokens": 0,
                            "total_tokens": 5,
                        },
                    },
                    "reranker_token_usage": {
                        "prompt_tokens": 13,
                        "completion_tokens": 2,
                        "total_tokens": 15,
                        "pairs_scored": 4,
                        "truncated_pairs": 1,
                    },
                },
            }
        }
        pipeline = MockPipeline(perfect_results, infos=infos)

        results = evaluate_retrieval(
            pipeline,
            sample_inputs["query_ids"],
            sample_inputs["queries"],
            sample_inputs["corpus_ids"],
            sample_inputs["corpus_images"],
            sample_inputs["corpus_texts"],
            simple_qrels,
        )

        pipeline_infos = results["_infos"]["pipeline_infos"]
        usage_breakdown = pipeline_infos["token_usage"]
        assert usage_breakdown["main_agent"]["prompt_tokens"] == 17
        assert usage_breakdown["main_agent"]["completion_tokens"] == 3
        assert usage_breakdown["main_agent"]["total_tokens"] == 20
        assert usage_breakdown["main_agent"]["prompt_tokens_details"]["cached_tokens"] == 7
        assert usage_breakdown["top5_agent"]["prompt_tokens"] == 5
        reranker_usage = pipeline_infos["reranker_total_token_usage"]
        assert reranker_usage["prompt_tokens"] == 24
        assert reranker_usage["completion_tokens"] == 3
        assert reranker_usage["total_tokens"] == 27
        assert reranker_usage["pairs_scored"] == 7
        assert reranker_usage["truncated_pairs"] == 1
        assert "llm_total_prompt_tokens" not in pipeline_infos
        assert "per_query_trace" not in pipeline_infos

    def test_token_usage_not_aggregated_when_trace_usage_missing(self, simple_qrels, perfect_results, sample_inputs):
        """Mixed current/old LLM traces are marked incomplete instead of partially aggregated."""
        infos = {
            "per_query_trace": {
                "q1": {
                    "trajectory_steps": 2,
                    "token_usage": {
                        "main_agent": {
                            "prompt_tokens": 10,
                            "completion_tokens": 2,
                            "total_tokens": 12,
                        }
                    },
                },
                "q2": {
                    "trajectory_steps": 1,
                },
            }
        }
        pipeline = MockPipeline(perfect_results, infos=infos)

        results = evaluate_retrieval(
            pipeline,
            sample_inputs["query_ids"],
            sample_inputs["queries"],
            sample_inputs["corpus_ids"],
            sample_inputs["corpus_images"],
            sample_inputs["corpus_texts"],
            simple_qrels,
        )

        pipeline_infos = results["_infos"]["pipeline_infos"]
        assert "token_usage" not in pipeline_infos
        assert pipeline_infos["token_usage_incomplete"] is True
        assert pipeline_infos["token_usage_expected_query_count"] == 2
        assert pipeline_infos["token_usage_present_query_count"] == 1
        assert pipeline_infos["token_usage_missing_query_ids"] == ["q2"]
        assert "not aggregated" in pipeline_infos["token_usage_warning"]

    def test_aggregates_keyword_search_calls_separately(self, tmp_path, simple_qrels, perfect_results, sample_inputs):
        """BM25 primary traces keep keyword_search separate from retrieve."""
        infos = {
            "per_query_trace": {
                "q1": {
                    "retrieval_calls": 0,
                    "keyword_search_calls": 2,
                    "num_retrieval_and_keyword_search_calls": 2,
                },
                "q2": {
                    "retrieval_calls": 0,
                    "keyword_search_calls": 1,
                    "num_retrieval_and_keyword_search_calls": 1,
                },
            }
        }
        pipeline = MockPipeline(perfect_results, infos=infos)

        results = evaluate_retrieval(
            pipeline,
            sample_inputs["query_ids"],
            sample_inputs["queries"],
            sample_inputs["corpus_ids"],
            sample_inputs["corpus_images"],
            sample_inputs["corpus_texts"],
            simple_qrels,
            traces_dir=str(tmp_path),
            dataset_name="bright/biology",
        )

        pipeline_infos = results["_infos"]["pipeline_infos"]
        assert pipeline_infos["avg_retrieval_calls"] == 0.0
        assert pipeline_infos["avg_keyword_search_calls"] == 1.5

    def test_missing_query_results_are_reported(self, simple_qrels, sample_inputs):
        """Test that missing query results are reported in timing metadata."""
        # Pipeline only returns results for q1, not q2
        partial_results = {"q1": {"doc1": 0.9}}
        pipeline = MockPipeline(partial_results)

        results = evaluate_retrieval(
            pipeline,
            sample_inputs["query_ids"],
            sample_inputs["queries"],
            sample_inputs["corpus_ids"],
            sample_inputs["corpus_images"],
            sample_inputs["corpus_texts"],
            simple_qrels,
        )

        # Evaluator scores only returned queries and reports missing ones in timing.
        assert "q2" not in results
        assert "_timing" in results
        assert results["_timing"]["missing_num_queries"] == 1

    def test_invalid_pipeline_return_raises_error(self, simple_qrels, sample_inputs):
        """Test that invalid pipeline return type raises ValueError."""

        class InvalidReturnPipeline(BasePipeline):
            def index(
                self,
                corpus_ids: List[str],
                corpus_images: List[Any],
                corpus_texts: List[str],
                dataset_name: Optional[str] = None,
            ) -> None:
                return None

            def search(self, query_ids: List[str], queries: List[str]):
                return "not_a_dict"

        pipeline = InvalidReturnPipeline()

        with pytest.raises(ValueError) as exc_info:
            evaluate_retrieval(
                pipeline,
                sample_inputs["query_ids"],
                sample_inputs["queries"],
                sample_inputs["corpus_ids"],
                sample_inputs["corpus_images"],
                sample_inputs["corpus_texts"],
                simple_qrels,
            )

        assert "dict" in str(exc_info.value).lower()

    def test_perfect_retrieval_gets_high_ndcg(self, simple_qrels, perfect_results, sample_inputs):
        """Test that perfect retrieval gets high NDCG score."""
        pipeline = MockPipeline(perfect_results)

        results = evaluate_retrieval(
            pipeline,
            sample_inputs["query_ids"],
            sample_inputs["queries"],
            sample_inputs["corpus_ids"],
            sample_inputs["corpus_images"],
            sample_inputs["corpus_texts"],
            simple_qrels,
        )

        # Perfect NDCG should be 1.0
        assert abs(results["q1"]["ndcg_cut_10"] - 1.0) < 1e-7
        assert abs(results["q2"]["ndcg_cut_10"] - 1.0) < 1e-7

    def test_matching_trace_config_reuses_cached_run(
        self,
        tmp_path,
        simple_qrels,
        perfect_results,
        sample_inputs,
    ):
        """A same-name trace is reused only when its config hash matches."""
        first = MockPipeline(perfect_results, model_id="fixed-model")
        first.top_k = 10

        evaluate_retrieval(
            first,
            sample_inputs["query_ids"],
            sample_inputs["queries"],
            sample_inputs["corpus_ids"],
            sample_inputs["corpus_images"],
            sample_inputs["corpus_texts"],
            simple_qrels,
            traces_dir=str(tmp_path),
            trace_run_name="fixed-run",
            dataset_name="bright/biology",
        )

        second = MockPipeline({"q1": {"doc3": 0.1}, "q2": {"doc1": 0.1}}, model_id="fixed-model")
        second.top_k = 10
        results = evaluate_retrieval(
            second,
            sample_inputs["query_ids"],
            sample_inputs["queries"],
            sample_inputs["corpus_ids"],
            sample_inputs["corpus_images"],
            sample_inputs["corpus_texts"],
            simple_qrels,
            traces_dir=str(tmp_path),
            trace_run_name="fixed-run",
            dataset_name="bright/biology",
        )

        assert second.search_calls == 0
        assert results["_timing"]["num_queries_loaded_from_trace"] == 2
        assert results["_timing"]["num_queries_executed"] == 0
        assert results["_timing"]["num_queries_rejected_from_trace_config"] == 0
        assert abs(results["q1"]["ndcg_cut_10"] - 1.0) < 1e-7

    def test_changed_dense_candidate_top_k_rejects_trace_config(
        self,
        tmp_path,
        simple_qrels,
        perfect_results,
        sample_inputs,
    ):
        """Changing dense-style top_k rejects same-name cached traces."""
        first = MockPipeline(perfect_results, model_id="fixed-model")
        first.top_k = 10

        evaluate_retrieval(
            first,
            sample_inputs["query_ids"],
            sample_inputs["queries"],
            sample_inputs["corpus_ids"],
            sample_inputs["corpus_images"],
            sample_inputs["corpus_texts"],
            simple_qrels,
            traces_dir=str(tmp_path),
            trace_run_name="fixed-run",
            dataset_name="bright/biology",
        )

        changed = MockPipeline(
            {"q1": {"doc2": 0.95, "doc1": 0.90}, "q2": {"doc3": 0.95, "doc2": 0.90}},
            model_id="fixed-model",
        )
        changed.top_k = 20
        results = evaluate_retrieval(
            changed,
            sample_inputs["query_ids"],
            sample_inputs["queries"],
            sample_inputs["corpus_ids"],
            sample_inputs["corpus_images"],
            sample_inputs["corpus_texts"],
            simple_qrels,
            traces_dir=str(tmp_path),
            trace_run_name="fixed-run",
            dataset_name="bright/biology",
        )

        assert changed.search_calls == 1
        assert results["_timing"]["num_queries_loaded_from_trace"] == 0
        assert results["_timing"]["num_queries_executed"] == 2
        assert results["_timing"]["num_queries_rejected_from_trace_config"] == 2
        assert results["_timing"]["trace_config_rejection_reasons"] == {"trace_output_config_hash_mismatch": 2}

    def test_changed_excluded_ids_rejects_affected_query_trace(
        self,
        tmp_path,
        simple_qrels,
        perfect_results,
        sample_inputs,
    ):
        """Changing per-query excluded doc IDs rejects only affected cached traces."""
        first = MockPipeline(perfect_results, model_id="fixed-model")
        first.top_k = 10

        evaluate_retrieval(
            first,
            sample_inputs["query_ids"],
            sample_inputs["queries"],
            sample_inputs["corpus_ids"],
            sample_inputs["corpus_images"],
            sample_inputs["corpus_texts"],
            simple_qrels,
            traces_dir=str(tmp_path),
            trace_run_name="fixed-run",
            dataset_name="bright/biology",
            excluded_ids_by_query={"q1": ["doc3", "N/A"], "q2": ["N/A"]},
        )

        changed = MockPipeline(
            {"q1": {"doc1": 0.95, "doc2": 0.90}},
            model_id="fixed-model",
        )
        changed.top_k = 10
        results = evaluate_retrieval(
            changed,
            sample_inputs["query_ids"],
            sample_inputs["queries"],
            sample_inputs["corpus_ids"],
            sample_inputs["corpus_images"],
            sample_inputs["corpus_texts"],
            simple_qrels,
            traces_dir=str(tmp_path),
            trace_run_name="fixed-run",
            dataset_name="bright/biology",
            excluded_ids_by_query={"q1": ["doc2"], "q2": ["N/A"]},
        )

        assert changed.search_calls == 1
        assert results["_timing"]["num_queries_loaded_from_trace"] == 1
        assert results["_timing"]["num_queries_executed"] == 1
        assert results["_timing"]["num_queries_rejected_from_trace_config"] == 1
        assert results["_timing"]["trace_config_rejection_reasons"] == {"trace_output_config_hash_mismatch": 1}

    def test_legacy_trace_without_config_is_rejected_and_overwritten(
        self,
        tmp_path,
        simple_qrels,
        perfect_results,
        sample_inputs,
    ):
        """Legacy traces with run/timing but no config hash are not reused."""
        dataset_dir = dataset_trace_dir("bright/biology")
        p = trace_path(str(tmp_path), "fixed-run", dataset_dir, "q1")
        write_trace_file(
            p,
            {
                "query_id": "q1",
                "dataset": "bright/biology",
                "dataset_dir": dataset_dir,
                "split": "test",
                "language": None,
                "trace_run_name": "fixed-run",
                "pipeline_class": "MockPipeline",
                "model_id": "fixed-model",
                "retrieval_time_milliseconds": 1.0,
                "run": {"doc3": 1.0},
            },
        )

        pipeline = MockPipeline({"q1": {"doc1": 0.95, "doc2": 0.90}}, model_id="fixed-model")
        pipeline.top_k = 10
        results = evaluate_retrieval(
            pipeline,
            ["q1"],
            ["Query 1"],
            sample_inputs["corpus_ids"],
            sample_inputs["corpus_images"],
            sample_inputs["corpus_texts"],
            {"q1": simple_qrels["q1"]},
            traces_dir=str(tmp_path),
            trace_run_name="fixed-run",
            dataset_name="bright/biology",
        )

        assert pipeline.search_calls == 1
        assert results["_timing"]["num_queries_rejected_from_trace_config"] == 1
        assert results["_timing"]["trace_config_rejection_reasons"] == {"missing_trace_output_config_hash": 1}
        with open(p, "r") as f:
            trace_obj = json.load(f)
        assert trace_obj["run"] == {"doc1": 0.95, "doc2": 0.90}
        assert isinstance(trace_obj.get("trace_output_config_hash"), str)

    def test_changed_agentic_llm_config_rejects_trace_config(
        self,
        tmp_path,
        simple_qrels,
        perfect_results,
        sample_inputs,
    ):
        """Agentic-specific LLM and target-top-k config participates in validation."""
        first = MockPipeline(perfect_results, model_id="fixed-model")
        first.retriever_top_k = 500
        first._agent_config = AgentConfig(target_top_k=10, max_steps=20)
        first._llm_config = LLMConfig(model="llm-a", reasoning_effort="high")
        first.llm_model = "llm-a"

        evaluate_retrieval(
            first,
            sample_inputs["query_ids"],
            sample_inputs["queries"],
            sample_inputs["corpus_ids"],
            sample_inputs["corpus_images"],
            sample_inputs["corpus_texts"],
            simple_qrels,
            traces_dir=str(tmp_path),
            trace_run_name="agentic-run",
            dataset_name="bright/biology",
        )

        changed = MockPipeline(perfect_results, model_id="fixed-model")
        changed.retriever_top_k = 500
        changed._agent_config = AgentConfig(target_top_k=20, max_steps=20)
        changed._llm_config = LLMConfig(model="llm-b", reasoning_effort="high")
        changed.llm_model = "llm-b"
        results = evaluate_retrieval(
            changed,
            sample_inputs["query_ids"],
            sample_inputs["queries"],
            sample_inputs["corpus_ids"],
            sample_inputs["corpus_images"],
            sample_inputs["corpus_texts"],
            simple_qrels,
            traces_dir=str(tmp_path),
            trace_run_name="agentic-run",
            dataset_name="bright/biology",
        )

        assert changed.search_calls == 1
        assert results["_timing"]["num_queries_loaded_from_trace"] == 0
        assert results["_timing"]["num_queries_executed"] == 2
        assert results["_timing"]["num_queries_rejected_from_trace_config"] == 2

    def test_changed_agentic_passage_max_tokens_rejects_trace_config(
        self,
        tmp_path,
        simple_qrels,
        perfect_results,
        sample_inputs,
    ):
        """Agentic passage token cap participates in trace validation."""
        first = MockPipeline(perfect_results, model_id="fixed-model")
        first.retriever_top_k = 500
        first._agent_config = AgentConfig(target_top_k=10, max_steps=20)
        first._llm_config = LLMConfig(model="llm-a", reasoning_effort="high")
        first.llm_model = "llm-a"
        first._max_passage_tokens = 4096

        evaluate_retrieval(
            first,
            sample_inputs["query_ids"],
            sample_inputs["queries"],
            sample_inputs["corpus_ids"],
            sample_inputs["corpus_images"],
            sample_inputs["corpus_texts"],
            simple_qrels,
            traces_dir=str(tmp_path),
            trace_run_name="agentic-run",
            dataset_name="bright/biology",
        )

        changed = MockPipeline(perfect_results, model_id="fixed-model")
        changed.retriever_top_k = 500
        changed._agent_config = AgentConfig(target_top_k=10, max_steps=20)
        changed._llm_config = LLMConfig(model="llm-a", reasoning_effort="high")
        changed.llm_model = "llm-a"
        changed._max_passage_tokens = 2048
        results = evaluate_retrieval(
            changed,
            sample_inputs["query_ids"],
            sample_inputs["queries"],
            sample_inputs["corpus_ids"],
            sample_inputs["corpus_images"],
            sample_inputs["corpus_texts"],
            simple_qrels,
            traces_dir=str(tmp_path),
            trace_run_name="agentic-run",
            dataset_name="bright/biology",
        )

        assert changed.search_calls == 1
        assert results["_timing"]["num_queries_loaded_from_trace"] == 0
        assert results["_timing"]["num_queries_executed"] == 2
        assert results["_timing"]["num_queries_rejected_from_trace_config"] == 2

    def test_agentic_incremental_trace_writer_forwards_config_hash(self, monkeypatch, tmp_path):
        """Agentic per-query traces written during search include evaluator cache keys."""
        from retrieval_bench.pipelines import agentic as agentic_mod

        captured: List[Dict[str, Any]] = []

        class FakeAgent:
            def __init__(self, *args, **kwargs) -> None:
                self.llm = kwargs["llm"]

            async def run_for_input(self, **kwargs) -> Dict[str, Any]:
                self.llm._per_query_usage_breakdown["q1"] = {
                    "main_agent": {
                        "prompt_tokens": 3,
                        "completion_tokens": 1,
                        "total_tokens": 4,
                        "prompt_tokens_details": {"cached_tokens": 2},
                    }
                }
                return {
                    "agent_trajectories": [
                        {
                            "role": "assistant",
                            "tool_calls": [
                                {
                                    "function": {
                                        "name": "final_results",
                                        "arguments": json.dumps({"doc_ids": ["doc1"]}),
                                    }
                                }
                            ],
                        }
                    ],
                    "retrieval_log": [],
                    "token_usage": self.llm._per_query_usage_breakdown["q1"],
                }

        def fake_write_query_trace(**kwargs):
            captured.append(kwargs)
            return tmp_path / "trace.json"

        monkeypatch.setattr(agentic_mod, "Agent", FakeAgent)
        monkeypatch.setattr(agentic_mod, "write_query_trace", fake_write_query_trace)

        pipeline = agentic_mod.AgenticRetrievalPipeline.__new__(agentic_mod.AgenticRetrievalPipeline)
        pipeline.backend = "qwen3-embedding-0.6b"
        pipeline._agent_config = AgentConfig(target_top_k=1, max_steps=2)
        pipeline._llm_config = LLMConfig(model="llm-a", reasoning_effort="high")
        pipeline._active_retriever = object()
        pipeline._dataset_name = "bright/biology"
        pipeline.num_concurrent = 1
        pipeline.verbose_log_pardir = None
        pipeline._max_passage_tokens = None
        pipeline._reranker = None
        pipeline._reranker_init_info = None
        pipeline.rerank_depth = 100
        pipeline._reranker_formatter = None
        pipeline._keyword_retriever = None

        trace_cfg = {"query_id": "q1", "pipeline": {"model_id": "fixed-model"}}
        tracing_context = {
            "traces_dir": str(tmp_path),
            "trace_run_name": "agentic-run",
            "dataset": "bright/biology",
            "dataset_dir": "biology",
            "split": "test",
            "language": "english",
            "query_ids_selector": "sample:n=1,seed=7",
            "pipeline_class": "AgenticRetrievalPipeline",
            "model_id": "fixed-model",
            "trace_output_config_by_query": {"q1": trace_cfg},
            "trace_output_config_hash_by_query": {"q1": "hash-q1"},
        }
        fake_llm = type("FakeLLM", (), {"_per_query_usage_breakdown": {}})()

        results, _per_query_trace, _per_query_ms = asyncio.run(
            pipeline._run_all_queries(
                query_ids=["q1"],
                queries=["Query 1"],
                llm=fake_llm,
                excluded_ids_by_query={},
                tracing_context=tracing_context,
            )
        )

        assert results == {"q1": {"doc1": 1.0}}
        assert len(captured) == 1
        assert captured[0]["trace_output_config"] == trace_cfg
        assert captured[0]["trace_output_config_hash"] == "hash-q1"
        assert captured[0]["pipeline_trace"]["token_usage"]["main_agent"]["prompt_tokens"] == 3
        assert captured[0]["pipeline_trace"]["token_usage"]["main_agent"]["prompt_tokens_details"]["cached_tokens"] == 2


class TestAggregateResults:
    """Tests for aggregate_results function."""

    def test_aggregate_empty_results_returns_empty(self):
        """Test that empty results return empty aggregation."""
        assert aggregate_results({}) == {}

    def test_simple_aggregation_without_languages(self):
        """Test simple aggregation without language information."""
        results = {
            "q1": {"ndcg_cut_10": 0.8, "map": 0.7},
            "q2": {"ndcg_cut_10": 0.6, "map": 0.5},
        }

        aggregated = aggregate_results(results)

        assert abs(aggregated["ndcg_cut_10"] - 0.7) < 1e-7  # (0.8 + 0.6) / 2
        assert abs(aggregated["map"] - 0.6) < 1e-7  # (0.7 + 0.5) / 2

    def test_aggregation_with_timing_info(self):
        """Test that timing info is preserved in aggregation."""
        results = {
            "q1": {"ndcg_cut_10": 0.8},
            "q2": {"ndcg_cut_10": 0.6},
            "_timing": {
                "total_retrieval_time_milliseconds": 1000,
                "num_queries": 2,
                "queries_per_second": 2.0,
            },
        }

        aggregated = aggregate_results(results)

        assert "total_retrieval_time_milliseconds" in aggregated
        assert aggregated["total_retrieval_time_milliseconds"] == 1000

    def test_aggregation_with_language_info(self):
        """Test aggregation with language breakdown."""
        results = {
            "q1": {"ndcg_cut_10": 0.9},
            "q2": {"ndcg_cut_10": 0.8},
            "q3": {"ndcg_cut_10": 0.7},
            "q4": {"ndcg_cut_10": 0.6},
        }
        query_languages = {
            "q1": "english",
            "q2": "english",
            "q3": "french",
            "q4": "french",
        }

        aggregated = aggregate_results(results, query_languages)

        assert "overall" in aggregated
        assert "by_language" in aggregated
        assert "english" in aggregated["by_language"]
        assert "french" in aggregated["by_language"]

        # Overall average
        assert abs(aggregated["overall"]["ndcg_cut_10"] - (0.9 + 0.8 + 0.7 + 0.6) / 4) < 1e-7

        # English average: (0.9 + 0.8) / 2 = 0.85
        assert abs(aggregated["by_language"]["english"]["ndcg_cut_10"] - (0.9 + 0.8) / 2) < 1e-7
        # French average: (0.7 + 0.6) / 2 = 0.65
        assert abs(aggregated["by_language"]["french"]["ndcg_cut_10"] - (0.7 + 0.6) / 2) < 1e-7

    def test_language_aggregation_includes_query_counts(self):
        """Test that language aggregation includes query counts."""
        results = {
            "q1": {"ndcg_cut_10": 0.9},
            "q2": {"ndcg_cut_10": 0.8},
            "q3": {"ndcg_cut_10": 0.7},
        }
        query_languages = {
            "q1": "english",
            "q2": "english",
            "q3": "french",
        }

        aggregated = aggregate_results(results, query_languages)

        assert aggregated["by_language"]["english"]["num_queries"] == 2
        assert aggregated["by_language"]["french"]["num_queries"] == 1

    def test_unknown_language_handling(self):
        """Test that queries without language mapping are labeled 'unknown'."""
        results = {
            "q1": {"ndcg_cut_10": 0.9},
            "q2": {"ndcg_cut_10": 0.8},
        }
        query_languages = {
            "q1": "english",
            # q2 is missing from language mapping
        }

        aggregated = aggregate_results(results, query_languages)

        assert "unknown" in aggregated["by_language"]
        assert abs(aggregated["by_language"]["unknown"]["ndcg_cut_10"] - 0.8) < 1e-7

    def test_timing_info_in_language_aggregation(self):
        """Test that timing info is included in language aggregation."""
        results = {
            "q1": {"ndcg_cut_10": 0.9},
            "_timing": {
                "total_retrieval_time_milliseconds": 500,
                "num_queries": 1,
                "queries_per_second": 2.0,
            },
        }
        query_languages = {"q1": "english"}

        aggregated = aggregate_results(results, query_languages)

        assert "timing" in aggregated
        assert aggregated["timing"]["total_retrieval_time_milliseconds"] == 500

    def test_single_query_aggregation(self):
        """Test aggregation with a single query."""
        results = {"q1": {"ndcg_cut_10": 0.85}}

        aggregated = aggregate_results(results)

        assert abs(aggregated["ndcg_cut_10"] - 0.85) < 1e-7

    def test_multiple_metrics_aggregation(self):
        """Test aggregation with multiple metrics."""
        results = {
            "q1": {"ndcg_cut_5": 0.9, "ndcg_cut_10": 0.95, "map": 0.8},
            "q2": {"ndcg_cut_5": 0.7, "ndcg_cut_10": 0.75, "map": 0.6},
        }

        aggregated = aggregate_results(results)

        assert abs(aggregated["ndcg_cut_5"] - (0.9 + 0.7) / 2) < 1e-7
        assert abs(aggregated["ndcg_cut_10"] - (0.95 + 0.75) / 2) < 1e-7
        assert abs(aggregated["map"] - (0.8 + 0.6) / 2) < 1e-7

    def test_timing_only_results(self):
        """Test results that only contain timing info."""
        results = {
            "_timing": {
                "total_retrieval_time_milliseconds": 1000,
                "num_queries": 5,
                "queries_per_second": 5.0,
            }
        }

        aggregated = aggregate_results(results)

        assert "timing" in aggregated
        assert aggregated["timing"]["num_queries"] == 5
