# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the cost estimator engine + CLI.

Anchors against the worked-example numbers in Anthropic's public pricing
documentation (https://platform.claude.com/docs/en/about-claude/pricing).
The doc's "1-hour coding session" example uses Opus 4.7 ($5/$25); we use the
same multipliers against Opus 4.5 (also $5/$25 base) for our anchored sanity
check.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
import typer.testing as typer_testing

from retrieval_bench.cli.cost import app as cost_app
from retrieval_bench.pipelines.cost import (
    ModelRate,
    compute_cost,
    load_rate_map,
    resolve_rate,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _opus_4_5_rate() -> ModelRate:
    """Hand-coded rate for claude-opus-4-5 mirroring cost_config.json."""
    return ModelRate(
        input_per_mtok=5.0,
        cache_5m_write_per_mtok=6.25,
        cache_1h_write_per_mtok=10.0,
        cache_read_per_mtok=0.5,
        output_per_mtok=25.0,
    )


def _haiku_3_5_rate() -> ModelRate:
    return ModelRate(
        input_per_mtok=0.8,
        cache_5m_write_per_mtok=1.0,
        cache_1h_write_per_mtok=1.6,
        cache_read_per_mtok=0.08,
        output_per_mtok=4.0,
    )


# ---------------------------------------------------------------------------
# compute_cost: pricing-doc worked-example anchors
# ---------------------------------------------------------------------------


def test_pricing_doc_worked_example_uncached():
    """50k input + 15k output (no cache) -> $0.25 + $0.375 = $0.625.

    Matches the public Anthropic pricing documentation worked example 1, with
    Opus 4.5 ($5/$25) substituted for Opus 4.7 (same rates).
    """
    rate = _opus_4_5_rate()
    usage = {
        "prompt_tokens": 50_000,
        "completion_tokens": 15_000,
        "total_tokens": 65_000,
    }
    bd = compute_cost(usage, rate, cache_ttl="5m")

    assert bd.source == "usage"
    assert bd.input_tokens == 50_000
    assert bd.cache_write_tokens == 0
    assert bd.cache_read_tokens == 0
    assert bd.output_tokens == 15_000
    assert math.isclose(bd.input_usd, 0.25, abs_tol=1e-9)
    assert math.isclose(bd.output_usd, 0.375, abs_tol=1e-9)
    assert math.isclose(bd.total_usd, 0.625, abs_tol=1e-9)


def test_pricing_doc_worked_example_with_cache_reads():
    """40k cache reads + 10k uncached input + 15k output -> $0.05 + $0.02 + $0.375 = $0.445.

    Matches the public Anthropic pricing documentation worked example 2 (minus
    the session-runtime line, which the cost CLI does not bill).
    """
    rate = _opus_4_5_rate()
    usage = {
        "prompt_tokens": 50_000,
        "completion_tokens": 15_000,
        "total_tokens": 65_000,
        "cache_creation_input_tokens": 0,
        "cache_read_input_tokens": 40_000,
    }
    bd = compute_cost(usage, rate, cache_ttl="5m")

    assert bd.source == "usage"
    # 50,000 prompt - 0 cache writes - 40,000 cache reads = 10,000 truly uncached.
    assert bd.input_tokens == 10_000
    assert bd.cache_read_tokens == 40_000
    assert bd.cache_write_tokens == 0
    assert math.isclose(bd.input_usd, 0.05, abs_tol=1e-9)  # 10,000 * $5 / 1M
    assert math.isclose(bd.cache_read_usd, 0.02, abs_tol=1e-9)  # 40,000 * $0.5 / 1M
    assert math.isclose(bd.output_usd, 0.375, abs_tol=1e-9)
    assert math.isclose(bd.total_usd, 0.445, abs_tol=1e-9)


def test_cache_ttl_5m_vs_1h_changes_only_cache_write_charge():
    """5m write multiplier 1.25x vs 1h multiplier 2x against the same rate.

    Sanity-anchored against the multipliers in Anthropic's public pricing
    documentation (5m = 1.25x base, 1h = 2x base).
    """
    rate = _opus_4_5_rate()
    usage = {
        "prompt_tokens": 100_000,
        "completion_tokens": 0,
        "cache_creation_input_tokens": 100_000,
        "cache_read_input_tokens": 0,
    }
    bd_5m = compute_cost(usage, rate, cache_ttl="5m")
    bd_1h = compute_cost(usage, rate, cache_ttl="1h")

    # 100,000 * $6.25 / 1M = $0.625
    assert math.isclose(bd_5m.cache_write_usd, 0.625, abs_tol=1e-9)
    # 100,000 * $10.00 / 1M = $1.000
    assert math.isclose(bd_1h.cache_write_usd, 1.000, abs_tol=1e-9)
    # All other categories identical.
    assert bd_5m.input_usd == bd_1h.input_usd
    assert bd_5m.cache_read_usd == bd_1h.cache_read_usd
    assert bd_5m.output_usd == bd_1h.output_usd


def test_none_usage_returns_zeroes():
    bd = compute_cost(None, _opus_4_5_rate(), cache_ttl="5m")
    assert bd.total_usd == 0.0
    assert bd.source == "none"


# ---------------------------------------------------------------------------
# resolve_rate: provider-prefix stripping & dot/dash equivalence
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "model_id",
    [
        "claude-opus-4-5",
        "claude-opus-4.5",  # dot form should canonicalize to dash
        "anthropic/claude-opus-4-5",
        "aws/anthropic/claude-opus-4-5",
        "bedrock/anthropic/claude-opus-4-5",
        "openrouter/aws/anthropic/claude-opus-4-5",
        "nvidia_nim/anthropic/claude-opus-4.5",  # mixed prefix + dot form
        "claude-opus-4-5-bedrock",  # region suffix stripped
        "claude-opus-4-5-global",
    ],
)
def test_resolve_rate_strips_prefixes_and_normalizes_punctuation(model_id):
    rate_map = {"claude-opus-4-5": _opus_4_5_rate()}
    out = resolve_rate(model_id, rate_map)
    assert out is not None, f"expected to resolve {model_id!r}"
    canonical, rate = out
    assert canonical == "claude-opus-4-5"
    assert rate.input_per_mtok == 5.0
    assert rate.output_per_mtok == 25.0


def test_resolve_rate_handles_dot_form_in_rate_map_keys():
    """Authors should be free to write 'claude-opus-4.5' in the JSON; we
    canonicalize on lookup so a query in dash form still resolves."""
    rate_map = {"claude-opus-4.5": _opus_4_5_rate()}
    out = resolve_rate("claude-opus-4-5", rate_map)
    assert out is not None
    assert out[1].input_per_mtok == 5.0


def test_resolve_rate_unknown_model_returns_none():
    rate_map = {"claude-opus-4-5": _opus_4_5_rate()}
    assert resolve_rate("nvidia_nim/nvidia/nemotron-3-ultra-nvfp4", rate_map) is None


# ---------------------------------------------------------------------------
# load_rate_map: default config + comment skipping
# ---------------------------------------------------------------------------


def test_default_rate_map_has_all_nine_claude_models():
    """The shipped default config should include the documented Claude rate table."""
    rate_map = load_rate_map()
    expected = {
        "claude-opus-4-7",
        "claude-opus-4-6",
        "claude-opus-4-5",
        "claude-opus-4-1",
        "claude-opus-4",
        "claude-sonnet-4-6",
        "claude-sonnet-4-5",
        "claude-sonnet-4",
        "claude-haiku-4-5",
        "claude-haiku-3-5",
    }
    assert expected.issubset(rate_map.keys())
    # Spot-check the Opus 4.5 row matches the doc.
    opus = rate_map["claude-opus-4-5"]
    assert opus.input_per_mtok == 5.0
    assert opus.cache_5m_write_per_mtok == 6.25
    assert opus.cache_1h_write_per_mtok == 10.0
    assert opus.cache_read_per_mtok == 0.5
    assert opus.output_per_mtok == 25.0


def test_load_rate_map_skips_underscore_pseudo_comments(tmp_path):
    """``_comment``-style metadata keys must not be coerced into ModelRate."""
    cfg = tmp_path / "rate.json"
    cfg.write_text(
        json.dumps(
            {
                "_comment": "this is a free-form note, not a model row",
                "_source": "https://example.com",
                "claude-haiku-3-5": {
                    "input_per_mtok": 0.8,
                    "cache_5m_write_per_mtok": 1.0,
                    "cache_1h_write_per_mtok": 1.6,
                    "cache_read_per_mtok": 0.08,
                    "output_per_mtok": 4.0,
                },
            }
        )
    )
    rate_map = load_rate_map(cfg)
    assert "_comment" not in rate_map
    assert "_source" not in rate_map
    assert rate_map["claude-haiku-3-5"] == _haiku_3_5_rate()


# ---------------------------------------------------------------------------
# CLI integration
# ---------------------------------------------------------------------------


def _write_results_json(
    path: Path,
    *,
    model: str,
    main_usage: dict,
    selection_usage: dict | None = None,
    num_queries: int = 1,
    dataset: str = "bright/biology",
    trace_run_name: str | None = None,
) -> None:
    usage_breakdown = {"main_agent": main_usage}
    if selection_usage is not None:
        usage_breakdown["top5_agent"] = selection_usage
    payload = {
        "dataset": dataset,
        "split": "test",
        "language": "english",
        "pipeline_args": {"llm_model": model},
        "aggregated_metrics": {
            "timing": {"num_queries": num_queries},
            "infos": {"pipeline_infos": {"token_usage": usage_breakdown}},
        },
    }
    if trace_run_name is not None:
        payload["trace_run_name"] = trace_run_name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload))


def test_cli_from_results_prices_a_single_file(tmp_path):
    """End-to-end: a synthetic results.json produces the expected $ in the
    output and a non-zero exit-code free run."""
    results = tmp_path / "run" / "ds" / "results.json"
    _write_results_json(
        results,
        model="bedrock/anthropic/claude-opus-4-5",
        main_usage={
            "prompt_tokens": 50_000,
            "completion_tokens": 15_000,
            "total_tokens": 65_000,
            "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": 40_000,
        },
        num_queries=1,
    )

    runner = typer_testing.CliRunner()
    save_path = tmp_path / "summary.json"
    result = runner.invoke(
        cost_app,
        [
            "from-results",
            str(results),
            "--cache-ttl",
            "5m",
            "--save",
            str(save_path),
            "--no-rich",
        ],
    )

    assert result.exit_code == 0, result.stdout + (result.stderr if result.stderr else "")
    # Total = $0.445 from the worked example.
    assert "$0.4450" in result.stdout
    assert save_path.exists()
    saved = json.loads(save_path.read_text())
    assert math.isclose(saved["totals"]["total_usd"], 0.445, abs_tol=1e-9)
    assert math.isclose(saved["totals"]["agent_totals"]["main_agent"]["total_usd"], 0.445, abs_tol=1e-9)
    assert saved["rows"][0]["canonical_model"] == "claude-opus-4-5"
    assert math.isclose(saved["rows"][0]["agent_breakdowns"]["main_agent"]["total_usd"], 0.445, abs_tol=1e-9)


def test_cli_from_results_warns_and_skips_unknown_model(tmp_path):
    """Unpriced models aren't in the default rate card -> row is reported as SKIP and
    exit code is 2 (every-row-skipped guard)."""
    results = tmp_path / "run" / "ds" / "results.json"
    _write_results_json(
        results,
        model="nvidia_nim/nvidia/nemotron-3-ultra-nvfp4",
        main_usage={"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110},
    )

    # ``mix_stderr`` was removed in newer click/typer; the runner separates
    # stderr from stdout by default. We accept the warning being on either
    # stream to stay compatible across versions.
    runner = typer_testing.CliRunner()
    result = runner.invoke(cost_app, ["from-results", str(results), "--no-rich"])

    assert result.exit_code == 2
    combined = (result.stdout or "") + (getattr(result, "stderr", "") or "")
    assert "no rate for model" in combined
    assert "SKIP" in result.stdout


def test_cli_from_results_prices_per_agent_breakdowns(tmp_path):
    """Cost output should keep per-agent pricing in addition to the summed total."""
    results = tmp_path / "run" / "ds" / "results.json"
    _write_results_json(
        results,
        model="claude-opus-4-5",
        main_usage={"prompt_tokens": 1_000_000, "completion_tokens": 0, "total_tokens": 1_000_000},
        selection_usage={"prompt_tokens": 0, "completion_tokens": 1_000_000, "total_tokens": 1_000_000},
    )

    runner = typer_testing.CliRunner()
    save_path = tmp_path / "summary.json"
    result = runner.invoke(
        cost_app,
        [
            "from-results",
            str(results),
            "--cache-ttl",
            "5m",
            "--save",
            str(save_path),
            "--no-rich",
        ],
    )

    assert result.exit_code == 0, result.stdout
    assert "PER-AGENT TOTALS" in result.stdout
    assert "main_agent" in result.stdout
    assert "top5_agent" in result.stdout

    saved = json.loads(save_path.read_text())
    row_agents = saved["rows"][0]["agent_breakdowns"]
    total_agents = saved["totals"]["agent_totals"]
    assert math.isclose(saved["rows"][0]["breakdown"]["total_usd"], 30.0, abs_tol=1e-9)
    assert math.isclose(row_agents["main_agent"]["total_usd"], 5.0, abs_tol=1e-9)
    assert math.isclose(row_agents["top5_agent"]["total_usd"], 25.0, abs_tol=1e-9)
    assert math.isclose(total_agents["main_agent"]["total_usd"], 5.0, abs_tol=1e-9)
    assert math.isclose(total_agents["top5_agent"]["total_usd"], 25.0, abs_tol=1e-9)


def test_cli_from_results_globs_directories_and_aggregates(tmp_path):
    """Pointing at a directory should pick up every nested results.json and
    sum the totals."""
    a = tmp_path / "run_a" / "ds" / "results.json"
    b = tmp_path / "run_b" / "ds" / "results.json"
    _write_results_json(
        a,
        model="claude-opus-4-5",
        main_usage={"prompt_tokens": 1_000_000, "completion_tokens": 0, "total_tokens": 1_000_000},
    )
    _write_results_json(
        b,
        model="claude-opus-4-5",
        main_usage={"prompt_tokens": 0, "completion_tokens": 1_000_000, "total_tokens": 1_000_000},
    )

    runner = typer_testing.CliRunner()
    save_path = tmp_path / "summary.json"
    result = runner.invoke(
        cost_app,
        [
            "from-results",
            str(tmp_path),
            "--cache-ttl",
            "5m",
            "--save",
            str(save_path),
            "--no-rich",
        ],
    )

    assert result.exit_code == 0, result.stdout
    saved = json.loads(save_path.read_text())
    # 1M input @ $5/MTok = $5; 1M output @ $25/MTok = $25; total = $30.
    assert math.isclose(saved["totals"]["total_usd"], 30.0, abs_tol=1e-9)
    assert saved["totals"]["num_priced_rows"] == 2
    assert math.isclose(saved["totals"]["agent_totals"]["main_agent"]["total_usd"], 30.0, abs_tol=1e-9)


def test_cli_from_results_globs_current_and_nested_layouts(tmp_path):
    """Directory inputs should find both evaluator default JSONs and nested results.json files."""
    current = tmp_path / "current-run" / "bright__biology.json"
    nested = tmp_path / "nested-run" / "bright__leetcode" / "results.json"
    ignored = tmp_path / "current-run" / "cost-summary.json"
    _write_results_json(
        current,
        model="claude-opus-4-5",
        main_usage={"prompt_tokens": 1_000_000, "completion_tokens": 0, "total_tokens": 1_000_000},
        trace_run_name="current-run-from-json",
    )
    _write_results_json(
        nested,
        model="claude-opus-4-5",
        main_usage={"prompt_tokens": 0, "completion_tokens": 1_000_000, "total_tokens": 1_000_000},
        dataset="bright/leetcode",
    )
    ignored.write_text(json.dumps({"rows": [], "totals": {}}))

    runner = typer_testing.CliRunner()
    save_path = tmp_path / "summary.json"
    result = runner.invoke(
        cost_app,
        [
            "from-results",
            str(tmp_path),
            "--cache-ttl",
            "5m",
            "--save",
            str(save_path),
            "--no-rich",
        ],
    )

    assert result.exit_code == 0, result.stdout
    saved = json.loads(save_path.read_text())
    assert math.isclose(saved["totals"]["total_usd"], 30.0, abs_tol=1e-9)
    assert saved["totals"]["num_priced_rows"] == 2
    assert {row["mode_tag"] for row in saved["rows"]} == {
        "current-run-from-json",
        "nested-run",
    }
    assert {Path(row["results_path"]).name for row in saved["rows"]} == {
        "bright__biology.json",
        "results.json",
    }
