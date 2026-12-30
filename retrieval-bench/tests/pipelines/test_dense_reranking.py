# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json

from retrieval_bench.pipeline_evaluation._preempt import reset_for_tests
from retrieval_bench.pipelines import dense as dense_mod
from retrieval_bench.pipelines.dense import DenseRetrievalPipeline


class _FakeRetriever:
    def __init__(self):
        self.calls = []
        self.unloaded = False

    def retrieve(self, query, *, return_markdown=False, excluded_ids=None):
        self.calls.append(
            {
                "query": query,
                "return_markdown": return_markdown,
                "excluded_ids": list(excluded_ids or []),
            }
        )
        scores = {"doc-low": 0.1, "doc-high": 0.9}
        markdowns = {"doc-low": "low body", "doc-high": "high body"}
        if return_markdown:
            return scores, markdowns
        return scores

    def unload(self):
        self.unloaded = True


class _FakeReranker:
    def __init__(self):
        self.calls = []
        self.unloaded = False

    def rerank(self, query, candidates, *, depth):
        self.calls.append(
            {
                "query": query,
                "candidate_ids": [item["id"] for item in candidates],
                "depth": depth,
            }
        )
        return [{"id": "doc-high", "score": 7.0, "text": "high body"}], {
            "pairs_scored": len(candidates),
            "token_usage": {
                "prompt_tokens": 11,
                "completion_tokens": 0,
                "total_tokens": 11,
                "pairs_scored": len(candidates),
                "truncated_pairs": 0,
            },
        }

    def unload(self):
        self.unloaded = True


def test_dense_pipeline_reranks_sorted_truncated_candidates_and_reports_usage(monkeypatch, tmp_path):
    reset_for_tests()
    monkeypatch.setenv("RETRIEVAL_BENCH_DISABLE_PREEMPT_HANDLERS", "1")
    monkeypatch.setattr(dense_mod.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(dense_mod.torch.cuda, "synchronize", lambda: None)

    pipeline = DenseRetrievalPipeline(
        backend="bm25",
        top_k=2,
        reranker_backend="qwen3-reranker-0.6b",
        rerank_depth=1,
    )
    retriever = _FakeRetriever()
    reranker = _FakeReranker()
    pipeline._active_retriever = retriever
    pipeline._reranker = reranker
    pipeline._init_info = {"reranker": {"model_id": "fake-reranker"}}
    pipeline._reranker_init_info = {"backend": "qwen3-reranker-0.6b", "model_id": "fake-reranker"}
    pipeline._retriever_init_ms = 3.0
    pipeline.excluded_ids_by_query = {"q1": ["doc-excluded", "N/A"]}
    pipeline.tracing_context = {
        "traces_dir": str(tmp_path),
        "trace_run_name": "dense-rerank-run",
        "dataset": "bright/biology",
        "dataset_dir": "bright__biology",
        "split": "test",
        "language": "english",
        "query_ids_selector": "q1",
        "pipeline_class": "DenseRetrievalPipeline",
        "trace_output_config_by_query": {"q1": {"query": {"id": "q1"}}},
        "trace_output_config_hash_by_query": {"q1": "hash-q1"},
    }

    results, infos = pipeline.search(["q1"], ["query text"])

    assert retriever.calls == [
        {
            "query": "query text",
            "return_markdown": True,
            "excluded_ids": ["doc-excluded"],
        }
    ]
    assert reranker.calls == [
        {
            "query": "query text",
            "candidate_ids": ["doc-high"],
            "depth": 1,
        }
    ]
    assert results == {"q1": {"doc-high": 7.0}}
    assert infos["per_query_rerank_pairs_scored"] == {"q1": 1}
    assert infos["per_query_reranker_token_usage"]["q1"]["prompt_tokens"] == 11
    assert infos["reranker_total_token_usage"]["prompt_tokens"] == 11
    assert retriever.unloaded is True
    assert reranker.unloaded is True

    trace_path = tmp_path / "dense-rerank-run" / "bright__biology" / "q1.json"
    trace = json.loads(trace_path.read_text())
    assert trace["run"] == {"doc-high": 7.0}
    assert trace["retrieval_time_milliseconds"] >= 0
    assert trace["trace_output_config_hash"] == "hash-q1"
    assert trace["trace_output_config"] == {"query": {"id": "q1"}}
    assert trace["pipeline_trace"]["rerank_pairs_scored"] == 1
    assert trace["pipeline_trace"]["reranker_token_usage"]["prompt_tokens"] == 11
    assert trace["reranker"] == {"backend": "qwen3-reranker-0.6b", "model_id": "fake-reranker"}
    reset_for_tests()
