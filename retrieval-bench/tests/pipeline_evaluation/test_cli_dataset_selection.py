# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Dataset filters must agree across result reports and trace cleanup."""

import json

import pytest
from typer.testing import CliRunner

from retrieval_bench.cli import pipeline_evaluation as cli

_DATASETS = ("bright__biology", "beir_custom", "beir_other")
_COMMANDS = ("compare-results", "report-token-usage", "purge-llm-error-traces")


@pytest.fixture
def saved_run(tmp_path, monkeypatch):
    """Create canonical/custom results and successful/failed traces for each."""
    monkeypatch.setattr(cli, "get_available_datasets", lambda: ["bright/biology"])
    results = tmp_path / "results" / "saved-run"
    results.mkdir(parents=True)
    traces = tmp_path / "trace-output"
    for name in _DATASETS:
        (results / f"{name}.json").write_text(
            json.dumps(
                {
                    "trace_run_name": "saved-run",
                    "traces_dir": str(traces),
                    "aggregated_metrics": {"ndcg_cut_10": 0.5},
                }
            )
        )
        trace_dir = traces / "saved-run" / name
        trace_dir.mkdir(parents=True)
        (trace_dir / "failed.json").write_text(
            json.dumps({"query_id": "failed", "pipeline_trace": {"llm_error": "test failure"}})
        )
        (trace_dir / "ok.json").write_text(
            json.dumps(
                {
                    "query_id": "ok",
                    "pipeline_trace": {
                        "token_usage": {"main_agent": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12}}
                    },
                }
            )
        )
    return results, traces / "saved-run"


def _invoke(command, results, options):
    flag = "--results-dirs" if command == "compare-results" else "--results-dir"
    if command == "purge-llm-error-traces":
        options = ["--traces-dir", str(results.parent.parent / "trace-output"), *options]
    return CliRunner().invoke(cli.app, [command, flag, str(results), *options])


@pytest.mark.parametrize("command", _COMMANDS)
@pytest.mark.parametrize(
    ("options", "expected"),
    [
        ([], _DATASETS),
        (["--datasets", "bright/biology"], ("bright__biology",)),
        (["--datasets", "bright__biology"], ("bright__biology",)),
        (["--datasets", "beir_custom"], ("beir_custom",)),
        (["--datasets", "bright/biology,beir_custom"], ("bright__biology", "beir_custom")),
        (["--all-datasets", "--datasets", "beir_custom"], _DATASETS),
    ],
)
def test_result_commands_apply_filter_after_discovery(saved_run, command, options, expected):
    """All commands honor canonical, short, custom, mixed, and all selections."""
    results, traces = saved_run
    result = _invoke(command, results, options)
    assert result.exit_code == 0, result.output
    for name in _DATASETS:
        assert (name in result.output) == (name in expected), result.output
        assert (traces / name / "failed.json").exists()
        assert (traces / name / "ok.json").exists()


@pytest.mark.parametrize("command", _COMMANDS)
@pytest.mark.parametrize("selector", ["missing-dataset", " , "])
def test_result_commands_reject_invalid_filters(saved_run, command, selector):
    """Unknown and whitespace-only filters must not fall back to all datasets."""
    results, traces = saved_run
    result = _invoke(command, results, ["--datasets", selector])
    assert result.exit_code == 2, result.output
    for name in _DATASETS:
        assert (traces / name / "failed.json").exists()


def test_compare_results_discovers_custom_names_across_directories(saved_run, tmp_path):
    """A custom result in the second run is selectable and appears once."""
    results, _ = saved_run
    other = tmp_path / "other-results"
    other.mkdir()
    (other / "beir_second.json").write_text(json.dumps({"aggregated_metrics": {"ndcg_cut_10": 0.75}}))
    (other / "beir_custom.json").write_text(json.dumps({"aggregated_metrics": {"ndcg_cut_10": 0.25}}))
    result = _invoke(
        "compare-results",
        results,
        ["--results-dirs", str(other), "--datasets", "beir_second,beir_custom", "--csv"],
    )
    assert result.exit_code == 0, result.output
    assert result.output.splitlines()[1:] == ["beir_second,MISSING,0.7500", "beir_custom,0.5000,0.2500"]


def test_purge_custom_filter_deletes_only_selected_failed_traces(saved_run):
    """Confirmed deletion preserves successful traces and unselected datasets."""
    results, traces = saved_run
    result = _invoke("purge-llm-error-traces", results, ["--datasets", "beir_custom", "--no-dry-run", "--yes"])
    assert result.exit_code == 0, result.output
    assert "TOTAL deleted: 1/1" in result.output
    for name in _DATASETS:
        assert (traces / name / "failed.json").exists() == (name != "beir_custom")
        assert (traces / name / "ok.json").exists()


def test_purge_all_discovers_custom_failed_traces(saved_run):
    """Confirmed all-dataset cleanup includes custom results and keeps valid traces."""
    results, traces = saved_run
    result = _invoke("purge-llm-error-traces", results, ["--all-datasets", "--no-dry-run", "--yes"])
    assert result.exit_code == 0, result.output
    assert "TOTAL deleted: 3/3" in result.output
    for name in _DATASETS:
        assert not (traces / name / "failed.json").exists()
        assert (traces / name / "ok.json").exists()


def test_purge_still_requires_confirmation(saved_run):
    """Disabling dry-run alone must never delete a trace."""
    results, traces = saved_run
    result = _invoke("purge-llm-error-traces", results, ["--datasets", "beir_custom", "--no-dry-run"])
    assert result.exit_code == 2, result.output
    assert "Refusing to delete traces without --yes" in result.output
    for name in _DATASETS:
        assert (traces / name / "failed.json").exists()


@pytest.mark.parametrize("redirect", ["root", "run", "sibling", "symlink"])
def test_purge_rejects_redirected_traces(saved_run, tmp_path, redirect):
    results, traces = saved_run
    result_path = results / "beir_custom.json"
    saved = json.loads(result_path.read_text())
    outside = tmp_path / "outside"
    target = outside / "saved-run" / "beir_custom"
    target.mkdir(parents=True)
    failed = target / "failed.json"
    failed.write_text((traces / "beir_custom" / "failed.json").read_text())
    if redirect == "root":
        saved["traces_dir"] = str(outside)
    elif redirect == "run":
        saved["trace_run_name"] = "../outside/saved-run"
    elif redirect == "sibling":
        saved["trace_run_name"] = "other-run"
        sibling = traces.parent / "other-run"
        target.parent.rename(sibling)
        failed = sibling / "beir_custom" / "failed.json"
    else:
        traces.rename(traces.parent / "original")
        traces.symlink_to(target.parent, target_is_directory=True)
    result_path.write_text(json.dumps(saved))
    result = _invoke("purge-llm-error-traces", results, ["--datasets", "beir_custom", "--no-dry-run", "--yes"])
    assert result.exit_code == 2, result.output
    assert failed.exists()


def test_purge_accepts_explicit_run_for_renamed_results(saved_run):
    results, traces = saved_run
    renamed = results.rename(results.parent / "renamed")
    result = _invoke(
        "purge-llm-error-traces",
        renamed,
        ["--trace-run-name", "saved-run", "--datasets", "beir_custom", "--no-dry-run", "--yes"],
    )
    assert result.exit_code == 0, result.output
    assert not (traces / "beir_custom" / "failed.json").exists()
