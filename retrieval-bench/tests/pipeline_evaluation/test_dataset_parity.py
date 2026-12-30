# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from typing import Any, Dict, List, Optional

import pyarrow as pa

import retrieval_bench.pipeline_evaluation.dataset_loader as loader
from retrieval_bench.cli.pipeline_evaluation import (
    _extract_aggregated_metric_values,
    _extract_aggregated_timing,
    _format_aggregated_metric_values,
    _result_dataset_shorts,
)
from retrieval_bench.pipeline_evaluation import BasePipeline
from retrieval_bench.pipeline_evaluation.evaluator import aggregate_results, evaluate_retrieval
from retrieval_bench.pipeline_evaluation.tracing import dataset_trace_dir
from retrieval_bench.utils.hf_obfuscation import BCP_CANARY, TRQA_CANARY, encrypt_string


class _ListDataset(list):
    """Tiny list-backed stand-in for a Hugging Face Dataset."""


class _ArrowBackedListDataset(_ListDataset):
    """List-backed test dataset with the Arrow table surface HF exposes."""

    def __init__(self, rows: List[Dict[str, Any]]):
        super().__init__(rows)
        self.data = type("_DatasetData", (), {"table": pa.Table.from_pylist(rows)})()


def _enc_bcp(value: Any) -> Any:
    if isinstance(value, str):
        return encrypt_string(value, BCP_CANARY)
    if isinstance(value, list):
        return [_enc_bcp(v) for v in value]
    if isinstance(value, dict):
        return {k: _enc_bcp(v) for k, v in value.items()}
    return value


def _enc_trqa(value: Any) -> Any:
    if isinstance(value, str):
        return encrypt_string(value, TRQA_CANARY)
    if isinstance(value, list):
        return [_enc_trqa(v) for v in value]
    if isinstance(value, dict):
        return {k: _enc_trqa(v) for k, v in value.items()}
    return value


def test_browsecomp_plus_loader_decrypts_and_selects_qrels(monkeypatch):
    query_row = _enc_bcp(
        {
            "query": "Which page answers the question?",
            "answer": "doc one",
            "gold_docs": [{"docid": "d1", "text": "gold", "url": "https://example.test/gold"}],
            "evidence_docs": [{"docid": "d2", "text": "evidence", "url": "https://example.test/evidence"}],
            "negative_docs": [],
        }
    )
    query_row["query_id"] = "q1"
    corpus_rows = _ListDataset(
        [
            {"docid": "d1", "text": "gold text"},
            {"docid": "d2", "text": "evidence text"},
        ]
    )

    def fake_load_dataset(name, *args, **kwargs):
        if name == "Tevatron/browsecomp-plus":
            return _ListDataset([query_row])
        if name == "Tevatron/browsecomp-plus-corpus":
            return corpus_rows
        raise AssertionError(f"unexpected dataset {name!r}")

    monkeypatch.setattr(loader, "load_dataset", fake_load_dataset)

    query_ids, queries, corpus_ids, _, corpus_texts, qrels, query_languages, excluded = loader.load_vidore_dataset(
        "browsecomp_plus/evidence", split="test", language="english"
    )

    assert query_ids == ["q1"]
    assert queries == ["Which page answers the question?"]
    assert corpus_ids == ["d1", "d2"]
    assert corpus_texts == ["gold text", "evidence text"]
    assert qrels == {"q1": {"d2": 1}}
    assert query_languages == {"q1": "english"}
    assert excluded == {"q1": ["N/A"]}

    dual = loader.load_additional_qrels("browsecomp_plus/gold", split="test")
    assert dual == {"gold": {"q1": {"d1": 1}}, "evidence": {"q1": {"d2": 1}}}


def test_trqa_test_split_decrypts_queries_and_qrels(monkeypatch):
    query_row = {
        "id": "q_alpha",
        "question": encrypt_string("What is alpha?", TRQA_CANARY),
        "answer": encrypt_string("Alpha", TRQA_CANARY),
        "canary": TRQA_CANARY,
    }
    qrel_row = {
        "query_id": "q_alpha",
        "doc_id": encrypt_string("doc_alpha", TRQA_CANARY),
        "iteration": 0,
        "relevance": 1,
        "canary": TRQA_CANARY,
    }
    corpus_rows = _ArrowBackedListDataset([{"id": "doc_alpha", "title": "T", "section": "S", "contents": "Alpha body"}])

    def fake_load_dataset(name, config=None, split=None, **kwargs):
        assert name == "mahtaa/trqa"
        if config == "queries" and split == "wiki1_test":
            return _ListDataset([query_row])
        if config == "qrels" and split == "wiki1_test":
            return _ListDataset([qrel_row])
        if config == "corpus" and split == "wiki_partial":
            return corpus_rows
        raise AssertionError(f"unexpected call config={config!r} split={split!r}")

    monkeypatch.setattr(loader, "load_dataset", fake_load_dataset)

    query_ids, queries, corpus_ids, _, corpus_texts, qrels, _, _ = loader.load_vidore_dataset(
        "trqa/wiki1", split="test", language="english"
    )

    assert query_ids == ["q_alpha"]
    assert queries == ["What is alpha?"]
    assert corpus_ids == ["doc_alpha"]
    assert corpus_texts == ["T\nS\nAlpha body"]
    assert qrels == {"q_alpha": {"doc_alpha": 1}}


class _StaticPipeline(BasePipeline):
    def __init__(self, run: Dict[str, Dict[str, float]]):
        self.run = run
        self.model_id = "static"

    def index(
        self,
        corpus_ids: List[str],
        corpus_images: List[Any],
        corpus_texts: List[str],
        dataset_name: Optional[str] = None,
    ) -> None:
        return None

    def search(self, query_ids: List[str], queries: List[str]):
        return self.run


def test_evaluator_scores_additional_qrels_by_qrels_only(tmp_path):
    """BCP one-shot shape: gold + evidence are equal siblings, no primary."""
    results = evaluate_retrieval(
        pipeline=_StaticPipeline({"q1": {"gold": 2.0, "evidence": 1.0}}),
        query_ids=["q1"],
        queries=["query"],
        corpus_ids=["gold", "evidence"],
        corpus_images=[None, None],
        corpus_texts=["gold text", "evidence text"],
        qrels={"q1": {"gold": 1}},
        metrics=["recall_1", "ndcg_cut_1"],
        traces_dir=str(tmp_path),
        trace_run_name="dual",
        dataset_name="browsecomp_plus",
        additional_qrels={
            "gold": {"q1": {"gold": 1}},
            "evidence": {"q1": {"evidence": 1}},
        },
        aggregate_only_additional=True,
    )

    assert "_additional_qrels" in results
    assert results.get("_aggregate_only_additional") is True

    aggregated = aggregate_results(results, {"q1": "english"})
    # by_qrels_only shape: no primary overall/by_language at the top level.
    assert "by_qrels" in aggregated
    assert "overall" not in aggregated
    assert "by_language" not in aggregated
    assert aggregated["by_qrels"]["gold"]["overall"]["recall_1"] == 1.0
    assert aggregated["by_qrels"]["evidence"]["overall"]["recall_1"] == 0.0
    # Per-language breakdown still propagates inside each variant.
    assert aggregated["by_qrels"]["gold"]["by_language"]["english"]["num_queries"] == 1


def test_evaluator_scores_additional_qrels_alongside_primary(tmp_path):
    """Without aggregate_only_additional, primary + by_qrels coexist."""
    results = evaluate_retrieval(
        pipeline=_StaticPipeline({"q1": {"gold": 2.0, "evidence": 1.0}}),
        query_ids=["q1"],
        queries=["query"],
        corpus_ids=["gold", "evidence"],
        corpus_images=[None, None],
        corpus_texts=["gold text", "evidence text"],
        qrels={"q1": {"gold": 1}},
        metrics=["recall_1"],
        traces_dir=str(tmp_path),
        trace_run_name="dual-plus-primary",
        dataset_name="browsecomp_plus",
        additional_qrels={
            "gold": {"q1": {"gold": 1}},
            "evidence": {"q1": {"evidence": 1}},
        },
    )

    assert "_additional_qrels" in results
    assert "_aggregate_only_additional" not in results

    aggregated = aggregate_results(results, {"q1": "english"})
    # Both primary and by_qrels coexist.
    assert "overall" in aggregated
    assert "by_language" in aggregated
    assert "by_qrels" in aggregated
    assert aggregated["overall"]["recall_1"] == 1.0
    assert aggregated["by_qrels"]["gold"]["overall"]["recall_1"] == 1.0
    assert aggregated["by_qrels"]["evidence"]["overall"]["recall_1"] == 0.0


def test_evaluator_legacy_single_qrels_shape_unchanged(tmp_path):
    """No additional_qrels -> legacy aggregated shape is unaffected."""
    results = evaluate_retrieval(
        pipeline=_StaticPipeline({"q1": {"gold": 2.0, "evidence": 1.0}}),
        query_ids=["q1"],
        queries=["query"],
        corpus_ids=["gold", "evidence"],
        corpus_images=[None, None],
        corpus_texts=["gold text", "evidence text"],
        qrels={"q1": {"gold": 1}},
        metrics=["recall_1"],
        traces_dir=str(tmp_path),
        trace_run_name="legacy",
        dataset_name="bright/biology",
    )

    assert "_additional_qrels" not in results
    aggregated = aggregate_results(results, {"q1": "english"})
    assert "overall" in aggregated
    assert "by_language" in aggregated
    assert "by_qrels" not in aggregated
    assert aggregated["overall"]["recall_1"] == 1.0


def test_reporting_metric_helpers_support_by_qrels_only_results():
    obj = {
        "aggregated_metrics": {
            "by_qrels": {
                "gold": {"overall": {"ndcg_cut_10": 1.0}},
                "evidence": {"overall": {"ndcg_cut_10": 0.0}},
            },
            "timing": {"expected_num_queries": 1, "num_queries": 1},
        }
    }

    values = _extract_aggregated_metric_values(obj, "ndcg_cut_10")

    assert values == {"gold": 1.0, "evidence": 0.0}
    assert _format_aggregated_metric_values(values) == "gold=1.0000 evidence=0.0000"
    assert _extract_aggregated_timing(obj["aggregated_metrics"]) == {"expected_num_queries": 1, "num_queries": 1}


def test_trqa_trace_dir_includes_split():
    assert dataset_trace_dir("trqa/wiki1") == "trqa__wiki1__test"
    assert dataset_trace_dir("trqa/wiki1", split="test") == "trqa__wiki1__test"
    assert dataset_trace_dir("trqa/wiki1", split="validation") == "trqa__wiki1__validation"
    assert dataset_trace_dir("bright/biology", split="validation") == "bright__biology"


def test_reporting_dataset_shorts_discovers_split_specific_results(tmp_path):
    (tmp_path / "trqa__wiki1__validation.json").write_text("{}", encoding="utf-8")

    shorts = _result_dataset_shorts([tmp_path])

    assert "trqa__wiki1__test" in shorts
    assert "trqa__wiki1__validation" in shorts
