# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json

import pytest

from retrieval_bench.cli.evaluate import _apply_ann_overrides, _display_results
from retrieval_bench.cli.pipeline_evaluation import _compute_llm_summary_from_traces, report_token_usage


def test_display_results_handles_nested_timing_diagnostics(capsys):
    aggregated = {
        "overall": {
            "ndcg_cut_10": 0.5,
            "map": 0.25,
        },
        "by_language": {
            "english": {
                "num_queries": 2,
                "ndcg_cut_10": 0.5,
                "map": 0.25,
            },
        },
        "timing": {
            "total_retrieval_time_milliseconds": 100.0,
            "num_queries": 2,
            "trace_config_rejection_reasons": {"missing_trace_output_config_hash": 1},
        },
    }

    _display_results(aggregated, timing_info={})

    out = capsys.readouterr().out
    assert "total_retrieval_time_milliseconds" in out
    assert "100.00ms" in out
    assert "trace_config_rejection_reasons" in out
    assert '{"missing_trace_output_config_hash": 1}' in out


def test_apply_ann_overrides_uses_backend_neutral_config():
    overrides, ann_backend = _apply_ann_overrides(
        {},
        backend="qwen3-embedding-0.6b",
        ann_backend="faiss",
    )

    assert ann_backend == "faiss"
    assert overrides == {"ann_backend": "faiss"}


def test_apply_ann_overrides_moves_hybrid_ann_config_to_dense_args():
    overrides, ann_backend = _apply_ann_overrides(
        {"dense_backend": "qwen3-embedding-0.6b"},
        backend="hybrid",
        ann_backend="faiss",
    )

    assert ann_backend == "faiss"
    assert overrides == {
        "dense_backend": "qwen3-embedding-0.6b",
        "dense_args": {"ann_backend": "faiss"},
    }


def test_apply_ann_overrides_rejects_unsupported_backend():
    with pytest.raises(ValueError, match="supported only for pooled dense backends"):
        _apply_ann_overrides(
            {},
            backend="bm25",
            ann_backend="faiss",
        )


def test_report_token_usage_marks_trace_usage_incomplete(tmp_path, capsys):
    trace_root = tmp_path / "traces" / "agent-run" / "bright__biology"
    trace_root.mkdir(parents=True)
    (trace_root / "q1.json").write_text(
        json.dumps(
            {
                "pipeline_trace": {
                    "trajectory_steps": 2,
                    "token_usage": {
                        "main_agent": {
                            "prompt_tokens": 10,
                            "completion_tokens": 2,
                            "total_tokens": 12,
                            "prompt_tokens_details": {
                                "cached_tokens": 5,
                            },
                        }
                    },
                }
            }
        )
    )
    (trace_root / "q2.json").write_text(json.dumps({"pipeline_trace": {"trajectory_steps": 1}}))

    summary = _compute_llm_summary_from_traces(str(tmp_path / "traces"), "agent-run", "bright__biology")
    assert summary is not None
    assert summary.usage_complete is False
    assert summary.usage_breakdown is None
    assert summary.usage_missing_count == 1

    results_root = tmp_path / "results" / "agent-run"
    results_root.mkdir(parents=True)
    (results_root / "bright__biology.json").write_text(
        json.dumps(
            {
                "trace_run_name": "agent-run",
                "traces_dir": str(tmp_path / "traces"),
                "aggregated_metrics": {
                    "timing": {
                        "num_queries": 2,
                    }
                },
            }
        )
    )

    report_token_usage(
        results_dir=str(results_root),
        all_datasets=False,
        datasets="bright__biology",
        traces_dir=str(tmp_path / "traces"),
        list_errors=False,
        max_error_len=0,
    )

    out = capsys.readouterr().out
    assert "TRACES-INCOMPLETE" in out
    assert "n/a" in out
    assert "WARNING: LLM usage token totals are incomplete" in out


def test_trace_usage_summary_merges_nested_usage_breakdown(tmp_path):
    trace_root = tmp_path / "traces" / "agent-run" / "bright__biology"
    trace_root.mkdir(parents=True)
    for qid, prompt_tokens, cached_tokens in [("q1", 10, 5), ("q2", 7, 3)]:
        (trace_root / f"{qid}.json").write_text(
            json.dumps(
                {
                    "pipeline_trace": {
                        "trajectory_steps": 2,
                        "token_usage": {
                            "main_agent": {
                                "prompt_tokens": prompt_tokens,
                                "completion_tokens": 1,
                                "total_tokens": prompt_tokens + 1,
                                "prompt_tokens_details": {
                                    "cached_tokens": cached_tokens,
                                },
                            }
                        },
                    }
                }
            )
        )

    summary = _compute_llm_summary_from_traces(str(tmp_path / "traces"), "agent-run", "bright__biology")

    assert summary is not None
    assert summary.usage_complete is True
    assert summary.usage_breakdown == {
        "main_agent": {
            "prompt_tokens": 17,
            "completion_tokens": 2,
            "total_tokens": 19,
            "prompt_tokens_details": {
                "cached_tokens": 8,
            },
        }
    }
