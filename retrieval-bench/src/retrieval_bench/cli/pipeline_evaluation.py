# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Pipeline utility CLI commands (report-results, compare-results, etc.).

The evaluation commands (dense-retrieval, agentic-retrieval) live in
``retrieval_bench.cli.evaluate``.  This module retains the utility /
reporting commands that operate on saved results and traces.
"""

import importlib.util
import json
import logging
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Iterable, Optional, Set, Tuple

import typer
from vidore_benchmark.utils.logging_utils import setup_logging

from retrieval_bench.cli import query_selection as _query_selection
from retrieval_bench.pipeline_evaluation import (
    BasePipeline,
    get_available_datasets,
)
from retrieval_bench.pipeline_evaluation.tracing import dataset_trace_dir
from retrieval_bench.usage_utils import deep_merge_usage_breakdown, sum_usage_breakdown

logger = logging.getLogger(__name__)

_LLM_TRACE_MARKER_KEYS = frozenset(
    {
        "token_usage",
        "llm_error",
        "trajectory_steps",
        "agent_steps",
        "llm_turns",
        "num_agent_steps",
        "num_retrieval_and_keyword_search_calls",
        "retrieval_calls",
        "keyword_search_calls",
        "num_retrieval_steps",
    }
)


@dataclass(frozen=True)
class _LLMTraceSummary:
    llm_error_count: int
    usage_breakdown: Optional[dict[str, Any]]
    avg_trajectory_steps: Optional[float]
    num_traces: int
    usage_complete: bool
    usage_missing_count: int


app = typer.Typer(
    help="""
    CLI for evaluating abstract pipelines on ViDoRe v3 and BRIGHT datasets.

    Evaluate custom retrieval pipelines that inherit from BasePipeline.
    Supports built-in pipelines (random, file-based) and custom Python implementations.
    """,
    no_args_is_help=True,
)


@app.callback()
def main(log_level: Annotated[str, typer.Option("--log", help="Logging level")] = "warning"):
    """Initialize logging configuration."""
    setup_logging(log_level)
    logger.info("Logging level set to `%s`", log_level)


_parse_query_ids_selector = _query_selection._parse_query_ids_selector
_parse_index_selector = _query_selection._parse_index_selector
_query_ids_are_numeric = _query_selection._query_ids_are_numeric
_filter_queries_by_ids = _query_selection._filter_queries_by_ids
_filter_queries_by_positions = _query_selection._filter_queries_by_positions


def _extract_aggregated_metric_values(obj: Any, metric: str) -> dict[str, float]:
    """
    Extract metric values from a pipeline results JSON object.

    Supports both formats:
    - language-split: aggregated_metrics.overall.<metric>
    - flat: aggregated_metrics.<metric>
    - dual-qrels: aggregated_metrics.by_qrels.<name>.overall.<metric>
    """
    if not isinstance(obj, dict):
        return {}
    aggregated = obj.get("aggregated_metrics", None)
    if not isinstance(aggregated, dict):
        return {}

    values: dict[str, float] = {}
    if "overall" in aggregated and isinstance(aggregated.get("overall"), dict):
        val = aggregated["overall"].get(metric, None)
    else:
        val = aggregated.get(metric, None)

    if isinstance(val, (int, float)):
        values["primary"] = float(val)

    by_qrels = aggregated.get("by_qrels", None)
    if isinstance(by_qrels, dict):
        for qrels_name, qrels_metrics in by_qrels.items():
            if not isinstance(qrels_metrics, dict):
                continue
            overall = qrels_metrics.get("overall", None)
            if isinstance(overall, dict):
                qrels_val = overall.get(metric, None)
            else:
                qrels_val = qrels_metrics.get(metric, None)
            if isinstance(qrels_val, (int, float)):
                values[str(qrels_name)] = float(qrels_val)

    return values


def _format_aggregated_metric_values(values: dict[str, float]) -> str:
    if not values:
        return "-"
    if set(values) == {"primary"}:
        return f"{values['primary']:.4f}"
    return " ".join(f"{name}={value:.4f}" for name, value in values.items())


def _extract_aggregated_metric(obj: Any, metric: str) -> Optional[float]:
    values = _extract_aggregated_metric_values(obj, metric)
    if "primary" in values:
        return values["primary"]
    if len(values) == 1:
        return next(iter(values.values()))
    return None


def _extract_aggregated_timing(aggregated: Any) -> dict[str, Any]:
    if not isinstance(aggregated, dict):
        return {}
    timing = aggregated.get("timing", None)
    if isinstance(timing, dict):
        return timing
    return aggregated


def _result_dataset_shorts(result_roots: list[Path]) -> list[str]:
    dataset_shorts: list[str] = []
    seen: Set[str] = set()

    for dataset_name in get_available_datasets():
        ds_short = dataset_trace_dir(dataset_name)
        if ds_short not in seen:
            dataset_shorts.append(ds_short)
            seen.add(ds_short)

    for root in result_roots:
        for path in sorted(root.glob("*.json")):
            ds_short = path.stem
            if ds_short not in seen:
                dataset_shorts.append(ds_short)
                seen.add(ds_short)

    return dataset_shorts


def _extract_pipeline_infos(obj: Any) -> Optional[dict]:
    """
    Extract the pipeline_infos object from a results JSON payload (if present).

    Expected location:
      aggregated_metrics._infos.pipeline_infos
    """
    if not isinstance(obj, dict):
        return None
    aggregated = obj.get("aggregated_metrics", None)
    if not isinstance(aggregated, dict):
        return None
    infos = aggregated.get("infos", None) or aggregated.get("_infos", None)
    if not isinstance(infos, dict):
        return None
    pipeline_infos = infos.get("pipeline_infos", None)
    if not isinstance(pipeline_infos, dict):
        return None
    return pipeline_infos


def _is_nested_token_usage(value: Any) -> bool:
    """Return True for the agent-keyed nested usage shape written in traces/results."""
    if not isinstance(value, dict) or not value:
        return False
    return all(
        isinstance(agent_name, str) and bool(agent_name) and isinstance(agent_usage, dict) and bool(agent_usage)
        for agent_name, agent_usage in value.items()
    )


def _try_extract_llm_summary_from_results(obj: Any) -> Optional[Tuple[int, int, int, int, Optional[float]]]:
    """
    Return (llm_error_count, prompt_tokens, completion_tokens, total_tokens, avg_trajectory_steps)
    if present and valid. Otherwise return None.

    """
    pi = _extract_pipeline_infos(obj)
    if not isinstance(pi, dict):
        return None

    err_ids = pi.get("llm_error_query_ids", None)
    usage_breakdown = pi.get("token_usage", None)

    if not isinstance(err_ids, list) or not all(isinstance(x, str) for x in err_ids):
        return None
    if not _is_nested_token_usage(usage_breakdown):
        return None
    usage = sum_usage_breakdown(usage_breakdown)
    pt = usage.get("prompt_tokens", None)
    ct = usage.get("completion_tokens", None)
    tt = usage.get("total_tokens", None)
    if not isinstance(pt, int) or not isinstance(ct, int) or not isinstance(tt, int):
        return None

    avg_traj = pi.get("avg_trajectory_steps", None)
    avg_traj_f = float(avg_traj) if isinstance(avg_traj, (int, float)) else None

    return (len(err_ids), int(pt), int(ct), int(tt), avg_traj_f)


def _looks_like_llm_pipeline_trace(pipeline_trace: dict[str, Any]) -> bool:
    return any(key in pipeline_trace for key in _LLM_TRACE_MARKER_KEYS)


def _extract_wall_time_and_nq(obj: Any) -> Tuple[Optional[float], Optional[int]]:
    """
    Return (total_wall_time_milliseconds, num_queries) from a results JSON object.

    Handles both flat (BRIGHT) and language-split (vidore v3) aggregated_metrics layouts.
    Returns (None, None) when the fields are unavailable.
    """
    if not isinstance(obj, dict):
        return None, None
    aggregated = obj.get("aggregated_metrics", None)
    if not isinstance(aggregated, dict):
        return None, None

    if "overall" in aggregated and isinstance(aggregated.get("overall"), dict):
        timing = aggregated.get("timing", {})
    else:
        timing = aggregated

    if not isinstance(timing, dict):
        return None, None

    wall_ms = timing.get("total_wall_time_milliseconds", None)
    nq = timing.get("num_queries", None)
    if not isinstance(wall_ms, (int, float)) or not isinstance(nq, (int, float)):
        return None, None
    return float(wall_ms), int(nq)


def _compute_llm_summary_from_traces(
    traces_dir: str, trace_run_name: str, dataset_short: str
) -> Optional[_LLMTraceSummary]:
    """
    Return an LLM usage summary by scanning per-query trace files.

    Each LLM trace must contain the same agent-keyed nested
    ``token_usage`` shape that the evaluator writes into results. If any
    trace lacks that shape, usage is marked incomplete instead of reported as a
    partial aggregate.

    """
    trace_root = Path(traces_dir) / trace_run_name / dataset_short
    if not trace_root.exists() or not trace_root.is_dir():
        return None

    llm_error_count = 0
    usage_breakdown_total: dict[str, Any] = {}
    trajectory_steps_vals: list[int] = []
    num_traces = 0
    llm_trace_count = 0
    usage_missing_count = 0

    for p in sorted(trace_root.glob("*.json")):
        try:
            with open(p, "r") as f:
                obj = json.load(f)
        except Exception:
            continue
        if not isinstance(obj, dict):
            continue
        num_traces += 1

        pipeline_trace = obj.get("pipeline_trace", None)
        if not isinstance(pipeline_trace, dict):
            continue
        if not _looks_like_llm_pipeline_trace(pipeline_trace):
            continue
        llm_trace_count += 1

        if isinstance(pipeline_trace.get("llm_error", None), str):
            llm_error_count += 1

        usage_breakdown = pipeline_trace.get("token_usage", None)
        if _is_nested_token_usage(usage_breakdown):
            deep_merge_usage_breakdown(usage_breakdown_total, usage_breakdown)
        else:
            usage_missing_count += 1

        ts = pipeline_trace.get("trajectory_steps", None)
        if isinstance(ts, int):
            trajectory_steps_vals.append(ts)

    if llm_trace_count == 0:
        return None

    avg_traj = (sum(trajectory_steps_vals) / len(trajectory_steps_vals)) if trajectory_steps_vals else None
    if usage_missing_count:
        return _LLMTraceSummary(
            llm_error_count=llm_error_count,
            usage_breakdown=None,
            avg_trajectory_steps=avg_traj,
            num_traces=llm_trace_count,
            usage_complete=False,
            usage_missing_count=usage_missing_count,
        )

    return _LLMTraceSummary(
        llm_error_count=llm_error_count,
        usage_breakdown=usage_breakdown_total,
        avg_trajectory_steps=avg_traj,
        num_traces=llm_trace_count,
        usage_complete=True,
        usage_missing_count=0,
    )


def _compute_llm_errors_from_traces(
    traces_dir: str, trace_run_name: str, dataset_short: str, *, max_error_len: int = 500
) -> Optional[list[tuple[str, str]]]:
    """
    Return a list of (query_id, llm_error) by scanning per-query trace files.
    Returns None if the trace directory does not exist.
    """
    trace_root = Path(traces_dir) / trace_run_name / dataset_short
    if not trace_root.exists() or not trace_root.is_dir():
        return None

    out: list[tuple[str, str]] = []
    for p in sorted(trace_root.glob("*.json")):
        try:
            with open(p, "r") as f:
                obj = json.load(f)
        except Exception:
            continue
        if not isinstance(obj, dict):
            continue

        pipeline_trace = obj.get("pipeline_trace", None)
        if not isinstance(pipeline_trace, dict):
            continue

        err = pipeline_trace.get("llm_error", None)
        if not isinstance(err, str):
            continue

        qid = obj.get("query_id", None)
        qid_s = str(qid) if qid is not None else p.stem
        if max_error_len <= 0:
            err_s = err
        else:
            err_s = (
                err
                if len(err) <= max_error_len
                else (err[:max_error_len] + f"... [truncated, original_len={len(err)}]")
            )
        out.append((qid_s, err_s))

    # Sort numerically when possible (query ids are usually numeric strings).
    out.sort(key=lambda x: int(x[0]) if x[0].isdigit() else x[0])
    return out


def _resolve_selected_datasets(
    *, all_datasets: bool, datasets: Optional[str], extra_short_names: Iterable[str] = ()
) -> tuple[list[str], dict[str, str]]:
    """
    Resolve dataset filters after registering canonical and discovered result names.

    Returns:
        (selected_dataset_names, short_by_full), using result-file stems for custom datasets.
    """
    ds_full = get_available_datasets()
    short_by_full = {ds: dataset_trace_dir(ds) for ds in ds_full}
    full_by_short = {v: k for k, v in short_by_full.items()}

    for ds_short in extra_short_names:
        if ds_short not in full_by_short:
            short_by_full[ds_short] = ds_short
            full_by_short[ds_short] = ds_short

    selected = list(short_by_full)
    if not all_datasets and datasets:
        toks = [t.strip() for t in datasets.split(",") if t.strip()]
        if not toks:
            raise typer.BadParameter("--datasets was provided but empty.")
        selected = []
        for tok in toks:
            if tok in short_by_full:
                selected.append(tok)
            elif tok in full_by_short:
                selected.append(full_by_short[tok])
            else:
                raise typer.BadParameter(
                    f"Unknown dataset '{tok}'. Expected one of: {', '.join(short_by_full.values())}"
                )

    return selected, short_by_full


def _load_pipeline_from_module(module_path: str, class_name: str, **kwargs) -> BasePipeline:
    """
    Dynamically load a pipeline class from a Python file.

    Args:
        module_path: Path to the Python file containing the pipeline class
        class_name: Name of the pipeline class to instantiate
        **kwargs: Arguments to pass to the pipeline constructor

    Returns:
        Instantiated pipeline object
    """
    module_path = Path(module_path).resolve()

    if not module_path.exists():
        raise FileNotFoundError(f"Module file not found: {module_path}")

    # Load the module
    spec = importlib.util.spec_from_file_location("custom_pipeline", module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load module from {module_path}")

    module = importlib.util.module_from_spec(spec)
    sys.modules["custom_pipeline"] = module
    spec.loader.exec_module(module)

    # Get the class
    if not hasattr(module, class_name):
        raise AttributeError(f"Class '{class_name}' not found in {module_path}")

    pipeline_class = getattr(module, class_name)

    # Verify it's a BasePipeline subclass
    if not issubclass(pipeline_class, BasePipeline):
        raise TypeError(f"Class '{class_name}' must inherit from BasePipeline")

    # Instantiate the pipeline
    return pipeline_class(**kwargs)


@app.command()
def list_datasets():
    """
    List all available benchmark datasets.

    Example:
        retrieval-bench evaluate utils list-datasets
    """
    datasets = get_available_datasets()

    print("\n" + "=" * 70)
    print("Available Benchmark Datasets")
    print("=" * 70)
    for i, dataset_name in enumerate(datasets, 1):
        print(f"{i:2d}. {dataset_name}")
    print("=" * 70)
    print(f"\nTotal: {len(datasets)} datasets\n")


@app.command()
def list_backends():
    """
    List available dense retrieval backends.

    Example:
        retrieval-bench evaluate utils list-backends
    """
    from retrieval_bench.pipelines.backends import VALID_BACKENDS

    print("\n" + "=" * 70)
    print("Available Dense Retrieval Backends")
    print("=" * 70)
    for i, b in enumerate(sorted(VALID_BACKENDS), 1):
        print(f"  {i}. {b}")
    print("=" * 70)
    print("\nUsage:")
    print("  retrieval-bench evaluate dense-retrieval --backend <backend> --dataset-name <dataset>")
    print("  retrieval-bench evaluate agentic-retrieval --backend <backend> --dataset-name <dataset>\n")


@app.command()
def report_results(
    results_dir: Annotated[
        str,
        typer.Option(
            "--results-dir",
            help="Directory containing per-dataset result JSON files (e.g. results/ColEmbedPipeline).",
        ),
    ],
):
    """
    Report NDCG@10 and query-coverage per dataset for a results directory.

    This command expects the JSON structure produced by `retrieval-bench evaluate dense-retrieval`
    and `retrieval-bench evaluate agentic-retrieval`, i.e. each file contains:
      - aggregated_metrics (including ndcg_cut_10)
      - timing info (including expected_num_queries / num_queries / missing_num_queries) when available

    We intentionally do not require per-id lists (evaluated/missing ids); coverage is computed
    from counts stored in the result file.
    """
    root = Path(results_dir)
    if not root.exists() or not root.is_dir():
        raise typer.BadParameter(f"--results-dir must be an existing directory: {root}")

    dataset_shorts = _result_dataset_shorts([root])

    metric_col_w = 30
    rule_width = 28 + 2 + metric_col_w + 2 + 12 + 2 + 8
    print("\n" + "=" * rule_width)
    print(f"Results report: {root}")
    print("=" * rule_width)
    print(f"{'dataset':28s}  {'ndcg@10':>{metric_col_w}s}  {'coverage':>12s}  {'status':>8s}")
    print("-" * rule_width)

    for ds_short in dataset_shorts:
        path = root / f"{ds_short}.json"
        if not path.exists():
            print(f"{ds_short:28s}  {'-':>{metric_col_w}s}  {'-':>12s}  {'MISSING':>8s}")
            continue

        try:
            with open(path, "r") as f:
                obj = json.load(f)
        except Exception:
            print(f"{ds_short:28s}  {'-':>{metric_col_w}s}  {'-':>12s}  {'ERROR':>8s}")
            continue

        aggregated: Any = obj.get("aggregated_metrics", {}) if isinstance(obj, dict) else {}
        if not isinstance(aggregated, dict):
            aggregated = {}

        # Extract NDCG@10 (handle flat, language-split, and by-qrels formats).
        ndcg_str = _format_aggregated_metric_values(_extract_aggregated_metric_values(obj, "ndcg_cut_10"))
        timing = _extract_aggregated_timing(aggregated)

        expected = timing.get("expected_num_queries", None) if isinstance(timing, dict) else None
        num = timing.get("num_queries", None) if isinstance(timing, dict) else None
        missing = timing.get("missing_num_queries", None) if isinstance(timing, dict) else None

        coverage = "-"
        status = "UNKNOWN"
        if isinstance(expected, (int, float)) and isinstance(num, (int, float)):
            expected_i = int(expected)
            num_i = int(num)
            coverage = f"{num_i}/{expected_i}"
            status = "FULL" if expected_i == num_i else "PARTIAL"
        elif isinstance(expected, (int, float)) and isinstance(missing, (int, float)):
            expected_i = int(expected)
            missing_i = int(missing)
            num_i = max(0, expected_i - missing_i)
            coverage = f"{num_i}/{expected_i}"
            status = "FULL" if missing_i == 0 else "PARTIAL"

        print(f"{ds_short:28s}  {ndcg_str:>{metric_col_w}s}  {coverage:>12s}  {status:>8s}")

    print("-" * rule_width + "\n")


@app.command()
def compare_results(
    results_dirs: Annotated[
        list[str],
        typer.Option(
            "--results-dirs",
            help="One or more pipeline results directories (e.g. results/ColEmbedPipeline__...). "
            "Accepts the flag repeated (--results-dirs A --results-dirs B), a comma-separated list "
            '(--results-dirs A,B,C), or a whitespace-separated quoted list (--results-dirs "A B C"). '
            "These forms can be mixed.",
        ),
    ],
    all_datasets: Annotated[
        bool,
        typer.Option(
            "--all-datasets",
            "--all",
            help="Report across all available benchmark datasets (overrides --datasets).",
        ),
    ] = False,
    datasets: Annotated[
        Optional[str],
        typer.Option(
            "--datasets",
            help="Optional comma-separated dataset filter (accepts full names like 'bright/biology' "
            "or 'vidore/vidore_v3_hr', plus shorts like 'bright__biology' or 'vidore_v3_hr'). "
            "Defaults to all datasets.",
        ),
    ] = None,
    metric: Annotated[
        str,
        typer.Option("--metric", help="Aggregated metric key to report (default: ndcg_cut_10)."),
    ] = "ndcg_cut_10",
    csv: Annotated[
        bool,
        typer.Option(
            "--csv",
            help="Print only a comma-separated header + one row per dataset (easy to paste into Google Docs/Sheets).",
        ),
    ] = False,
):
    """
    Compare aggregated metrics (default: NDCG@10) across multiple pipeline results directories.
    """
    if not results_dirs:
        raise typer.BadParameter("--results-dirs must include at least one directory.")

    # Allow each --results-dirs value to itself be a comma- or whitespace-separated list,
    # so that all of these work (and can be mixed):
    #   --results-dirs A --results-dirs B --results-dirs C
    #   --results-dirs A,B,C
    #   --results-dirs "A B C"          (e.g. --results-dirs "$(recent_dirs results)")
    expanded_results_dirs: list[str] = []
    seen: Set[str] = set()
    for raw in results_dirs:
        for tok in raw.replace(",", " ").split():
            if tok and tok not in seen:
                seen.add(tok)
                expanded_results_dirs.append(tok)
    if not expanded_results_dirs:
        raise typer.BadParameter("--results-dirs must include at least one directory.")
    results_dirs = expanded_results_dirs

    # Canonical dataset list, plus split-specific or custom result files already on disk.
    dirs: list[Path] = [Path(d) for d in results_dirs]
    labels: list[str] = [p.name or str(p) for p in dirs]
    selected, short_by_full = _resolve_selected_datasets(
        all_datasets=all_datasets, datasets=datasets, extra_short_names=_result_dataset_shorts(dirs)
    )
    # Build matrix: dataset_short -> label -> (status, value)
    rows: list[tuple[str, dict[str, str]]] = []
    coverage_by_label: dict[str, int] = {lab: 0 for lab in labels}

    for ds in selected:
        ds_short = short_by_full[ds]
        per_label: dict[str, str] = {}
        for lab, root in zip(labels, dirs):
            path = root / f"{ds_short}.json"
            if not path.exists():
                per_label[lab] = "MISSING"
                continue
            try:
                with open(path, "r") as f:
                    obj = json.load(f)
            except Exception:
                per_label[lab] = "ERROR"
                continue

            metric_values = _extract_aggregated_metric_values(obj, metric)
            if not metric_values:
                per_label[lab] = "-"
            else:
                per_label[lab] = _format_aggregated_metric_values(metric_values)
                coverage_by_label[lab] += 1

        rows.append((ds_short, per_label))

    def _csv_escape(s: str) -> str:
        s = "" if s is None else str(s)
        if any(ch in s for ch in [",", '"', "\n", "\r"]):
            s = s.replace('"', '""')
            return f'"{s}"'
        return s

    if csv:
        header_cells = ["dataset"] + labels
        print(",".join(_csv_escape(x) for x in header_cells))
        for ds_short, per_label in rows:
            row_cells = [ds_short] + [per_label.get(lab, "") for lab in labels]
            print(",".join(_csv_escape(x) for x in row_cells))
        return

    # Pretty print aligned table.
    dataset_col_w = max(len("dataset"), max((len(ds_short) for ds_short, _ in rows), default=0))
    col_widths: dict[str, int] = {}
    for lab in labels:
        max_cell = max((len(r[lab]) for _, r in rows), default=0)
        col_widths[lab] = max(len(lab), max_cell, 8)

    print("\n" + "=" * 70)
    print(f"Compare results ({metric})")
    print("=" * 70)
    header = ["dataset".ljust(dataset_col_w)]
    header += [lab.rjust(col_widths[lab]) for lab in labels]
    print("  ".join(header))
    print("-" * (dataset_col_w + sum(col_widths[lab] for lab in labels) + 2 * len(labels)))

    for ds_short, per_label in rows:
        line = [ds_short.ljust(dataset_col_w)]
        line += [per_label[lab].rjust(col_widths[lab]) for lab in labels]
        print("  ".join(line))

    # Optional coverage summary.
    print("-" * (dataset_col_w + sum(col_widths[lab] for lab in labels) + 2 * len(labels)))
    cov_line = ["coverage".ljust(dataset_col_w)]
    for lab in labels:
        cov_line.append(f"{coverage_by_label[lab]}/{len(rows)}".rjust(col_widths[lab]))
    print("  ".join(cov_line))
    print("=" * 70 + "\n")


@app.command()
def report_token_usage(
    results_dir: Annotated[
        str,
        typer.Option(
            "--results-dir",
            help="Pipeline results directory (e.g. results/AgenticPipelineV1__...).",
        ),
    ],
    all_datasets: Annotated[
        bool,
        typer.Option(
            "--all-datasets",
            "--all",
            help="Report across all available benchmark datasets (overrides --datasets).",
        ),
    ] = False,
    datasets: Annotated[
        Optional[str],
        typer.Option(
            "--datasets",
            help="Optional comma-separated dataset filter (accepts full names like 'bright/biology' "
            "or 'vidore/vidore_v3_hr', plus shorts like 'bright__biology' or 'vidore_v3_hr'). "
            "Defaults to all datasets.",
        ),
    ] = None,
    traces_dir: Annotated[
        str,
        typer.Option(
            "--traces-dir",
            help="Default traces root directory to use when results JSON does not specify traces_dir.",
        ),
    ] = "traces",
    list_errors: Annotated[
        bool,
        typer.Option(
            "--list-errors",
            help="After the summary table, list all encountered LLM errors per dataset (query id + error string).",
        ),
    ] = False,
    max_error_len: Annotated[
        int,
        typer.Option(
            "--max-error-len",
            help=(
                "Maximum number of characters to print per error string"
                " when using --list-errors. Use 0 for no truncation."
            ),
        ),
    ] = 0,
):
    """
    Report LLM error counts and token usage per dataset for a pipeline results directory.

    Uses results JSON summary fields when present; otherwise falls back to scanning per-query traces.
    """
    results_root = Path(results_dir)
    if not results_root.exists() or not results_root.is_dir():
        raise typer.BadParameter(f"--results-dir must be an existing directory: {results_root}")

    selected, short_by_full = _resolve_selected_datasets(
        all_datasets=all_datasets, datasets=datasets, extra_short_names=_result_dataset_shorts([results_root])
    )

    # Table rows: (dataset_short, nq, err_count, pt, ct, tt, wall_ms_q, avg_traj, source)
    rows: list[tuple[str, str, str, str, str, str, str, str, str]] = []
    tot_err = 0
    tot_pt = 0
    tot_ct = 0
    tot_tt = 0
    tot_wall_ms = 0.0
    tot_nq = 0
    tot_traj_steps_sum = 0.0
    tot_traj_steps_count = 0
    incomplete_usage_datasets: list[tuple[str, int]] = []

    inferred_trace_run_name = results_root.name
    trace_ctx_by_dataset: dict[str, tuple[str, str]] = {}
    results_obj_by_dataset: dict[str, Any] = {}

    for ds in selected:
        ds_short = short_by_full[ds]
        result_path = results_root / f"{ds_short}.json"

        # Prefer results JSON summary fields.
        if result_path.exists():
            try:
                with open(result_path, "r") as f:
                    obj = json.load(f)
            except Exception:
                obj = None
            results_obj_by_dataset[ds_short] = obj

            # Determine effective trace location (used for fallback and optional error listing).
            trace_run_name_eff = inferred_trace_run_name
            traces_dir_eff = traces_dir
            if isinstance(obj, dict):
                trn = obj.get("trace_run_name", None)
                tdir = obj.get("traces_dir", None)
                if isinstance(trn, str) and trn:
                    trace_run_name_eff = trn
                if isinstance(tdir, str) and tdir:
                    traces_dir_eff = tdir
            trace_ctx_by_dataset[ds_short] = (traces_dir_eff, trace_run_name_eff)

            summary = _try_extract_llm_summary_from_results(obj)
            if summary is not None:
                err_c, pt, ct, tt, avg_traj = summary
                wall_ms, nq = _extract_wall_time_and_nq(obj)
                nq_str = str(nq) if nq is not None else "-"
                wms_str = f"{wall_ms / nq:.1f}" if wall_ms is not None and nq else "-"
                if wall_ms is not None and nq:
                    tot_wall_ms += wall_ms
                if nq is not None:
                    tot_nq += nq
                traj_str = f"{avg_traj:.1f}" if avg_traj is not None else "-"
                if avg_traj is not None and nq:
                    tot_traj_steps_sum += avg_traj * nq
                    tot_traj_steps_count += nq
                rows.append((ds_short, nq_str, str(err_c), str(pt), str(ct), str(tt), wms_str, traj_str, "RESULTS"))
                tot_err += err_c
                tot_pt += pt
                tot_ct += ct
                tot_tt += tt
                continue

            # Fallback to traces using trace_run_name/traces_dir from the results file if available.
            traces_dir_eff, trace_run_name_eff = trace_ctx_by_dataset[ds_short]
            trace_summary = _compute_llm_summary_from_traces(traces_dir_eff, trace_run_name_eff, ds_short)
            if trace_summary is not None:
                err_c = trace_summary.llm_error_count
                avg_traj = trace_summary.avg_trajectory_steps
                num_traces = trace_summary.num_traces
                wall_ms, nq = _extract_wall_time_and_nq(obj)
                nq_eff = nq if nq is not None else num_traces
                nq_str = str(nq_eff)
                wms_str = f"{wall_ms / nq_eff:.1f}" if wall_ms is not None and nq_eff else "-"
                if wall_ms is not None and nq_eff:
                    tot_wall_ms += wall_ms
                tot_nq += nq_eff
                traj_str = f"{avg_traj:.1f}" if avg_traj is not None else "-"
                if avg_traj is not None and nq_eff:
                    tot_traj_steps_sum += avg_traj * nq_eff
                    tot_traj_steps_count += nq_eff
                tot_err += err_c
                if trace_summary.usage_complete:
                    total_usage = sum_usage_breakdown(trace_summary.usage_breakdown)
                    pt = int(total_usage.get("prompt_tokens", 0))
                    ct = int(total_usage.get("completion_tokens", 0))
                    tt = int(total_usage.get("total_tokens", 0))
                    rows.append((ds_short, nq_str, str(err_c), str(pt), str(ct), str(tt), wms_str, traj_str, "TRACES"))
                    tot_pt += pt
                    tot_ct += ct
                    tot_tt += tt
                else:
                    incomplete_usage_datasets.append((ds_short, trace_summary.usage_missing_count))
                    rows.append(
                        (
                            ds_short,
                            nq_str,
                            str(err_c),
                            "n/a",
                            "n/a",
                            "n/a",
                            wms_str,
                            traj_str,
                            "TRACES-INCOMPLETE",
                        )
                    )
            else:
                rows.append((ds_short, "-", "-", "-", "-", "-", "-", "-", "MISSING"))
            continue

        # Results JSON missing: try traces with inferred run name.
        trace_ctx_by_dataset[ds_short] = (traces_dir, inferred_trace_run_name)
        trace_summary = _compute_llm_summary_from_traces(traces_dir, inferred_trace_run_name, ds_short)
        if trace_summary is not None:
            err_c = trace_summary.llm_error_count
            avg_traj = trace_summary.avg_trajectory_steps
            num_traces = trace_summary.num_traces
            traj_str = f"{avg_traj:.1f}" if avg_traj is not None else "-"
            tot_nq += num_traces
            tot_err += err_c
            if trace_summary.usage_complete:
                total_usage = sum_usage_breakdown(trace_summary.usage_breakdown)
                pt = int(total_usage.get("prompt_tokens", 0))
                ct = int(total_usage.get("completion_tokens", 0))
                tt = int(total_usage.get("total_tokens", 0))
                rows.append((ds_short, str(num_traces), str(err_c), str(pt), str(ct), str(tt), "-", traj_str, "TRACES"))
                tot_pt += pt
                tot_ct += ct
                tot_tt += tt
            else:
                incomplete_usage_datasets.append((ds_short, trace_summary.usage_missing_count))
                rows.append(
                    (
                        ds_short,
                        str(num_traces),
                        str(err_c),
                        "n/a",
                        "n/a",
                        "n/a",
                        "-",
                        traj_str,
                        "TRACES-INCOMPLETE",
                    )
                )
        else:
            rows.append((ds_short, "-", "-", "-", "-", "-", "-", "-", "MISSING"))

    # Drop datasets with no data.
    rows = [r for r in rows if r[-1] != "MISSING"]

    if not rows:
        print(f"\nNo datasets with results found in {results_root}\n")
        return

    # Pretty print.
    headers = (
        "dataset",
        "num_queries",
        "llm_errors",
        "prompt_tokens",
        "completion_tokens",
        "total_tokens",
        "wall_ms/q",
        "avg_traj_steps",
        "source",
    )
    col_w = [max(len(headers[i]), max((len(r[i]) for r in rows), default=0)) for i in range(len(headers))]
    table_width = sum(col_w) + 2 * (len(col_w) - 1)
    title = f"LLM usage report: {results_root}"
    rule_width = max(70, len(title), table_width)

    print("\n" + "=" * rule_width)
    print(title)
    print("=" * rule_width)
    print(
        "  ".join(
            [
                headers[0].ljust(col_w[0]),
                headers[1].rjust(col_w[1]),
                headers[2].rjust(col_w[2]),
                headers[3].rjust(col_w[3]),
                headers[4].rjust(col_w[4]),
                headers[5].rjust(col_w[5]),
                headers[6].rjust(col_w[6]),
                headers[7].rjust(col_w[7]),
                headers[8].ljust(col_w[8]),
            ]
        )
    )
    print("-" * rule_width)

    for ds_short, nq_s, err_s, pt_s, ct_s, tt_s, wms_s, traj_s, src in rows:
        print(
            "  ".join(
                [
                    ds_short.ljust(col_w[0]),
                    nq_s.rjust(col_w[1]),
                    err_s.rjust(col_w[2]),
                    pt_s.rjust(col_w[3]),
                    ct_s.rjust(col_w[4]),
                    tt_s.rjust(col_w[5]),
                    wms_s.rjust(col_w[6]),
                    traj_s.rjust(col_w[7]),
                    src.ljust(col_w[8]),
                ]
            )
        )

    avg_wall_str = f"{tot_wall_ms / tot_nq:.1f}" if tot_nq > 0 else "-"
    avg_traj_str = f"{tot_traj_steps_sum / tot_traj_steps_count:.1f}" if tot_traj_steps_count > 0 else "-"
    if incomplete_usage_datasets:
        total_pt_s = total_ct_s = total_tt_s = "n/a"
    else:
        total_pt_s = str(tot_pt)
        total_ct_s = str(tot_ct)
        total_tt_s = str(tot_tt)
    print("-" * rule_width)
    print(
        "  ".join(
            [
                "TOTAL".ljust(col_w[0]),
                str(tot_nq).rjust(col_w[1]),
                str(tot_err).rjust(col_w[2]),
                total_pt_s.rjust(col_w[3]),
                total_ct_s.rjust(col_w[4]),
                total_tt_s.rjust(col_w[5]),
                avg_wall_str.rjust(col_w[6]),
                avg_traj_str.rjust(col_w[7]),
                "".ljust(col_w[8]),
            ]
        )
    )
    print("=" * rule_width + "\n")
    if incomplete_usage_datasets:
        details = ", ".join(f"{ds} ({missing} traces missing usage)" for ds, missing in incomplete_usage_datasets)
        print(
            "WARNING: LLM usage token totals are incomplete and were not aggregated for: "
            f"{details}. Rebuild those traces with current tracing before reporting usage totals.\n"
        )

    if list_errors:
        print("=" * rule_width)
        print("LLM errors (query id -> error)")
        print("=" * rule_width)
        any_errs = False
        for ds in selected:
            ds_short = short_by_full[ds]
            traces_dir_eff, trace_run_name_eff = trace_ctx_by_dataset.get(
                ds_short, (traces_dir, inferred_trace_run_name)
            )
            errs_from_traces = _compute_llm_errors_from_traces(
                traces_dir_eff, trace_run_name_eff, ds_short, max_error_len=max_error_len
            )
            err_map = {qid: err for qid, err in (errs_from_traces or [])}

            # Also include any error ids recorded in the results JSON summary (even if the trace was deleted later).
            err_ids_from_results: list[str] = []
            pi = _extract_pipeline_infos(results_obj_by_dataset.get(ds_short, None))
            if isinstance(pi, dict):
                ids = pi.get("llm_error_query_ids", None)
                if isinstance(ids, list) and all(isinstance(x, str) for x in ids):
                    err_ids_from_results = ids

            all_ids = set(err_map.keys()) | set(err_ids_from_results)
            if not all_ids:
                continue

            def _qid_key(x: str):
                return int(x) if x.isdigit() else x

            any_errs = True
            sorted_ids = sorted(all_ids, key=_qid_key)
            print(f"{ds_short}: {len(sorted_ids)}")
            for qid in sorted_ids:
                err = err_map.get(qid, None)
                if err is None:
                    err = "(trace missing or llm_error not present in trace file)"
                print(f"  {qid}: {err}")
        if not any_errs:
            print("(no llm_error entries found in traces)")
        print("=" * rule_width + "\n")


@app.command()
def purge_llm_error_traces(
    results_dir: Annotated[
        str,
        typer.Option(
            "--results-dir",
            help="Pipeline results directory (e.g. results/AgenticPipelineV1__...). Used to locate trace_run_name.",
        ),
    ],
    all_datasets: Annotated[
        bool,
        typer.Option(
            "--all-datasets",
            "--all",
            help="Purge across all available benchmark datasets (overrides --datasets).",
        ),
    ] = False,
    datasets: Annotated[
        Optional[str],
        typer.Option(
            "--datasets",
            help="Optional comma-separated dataset filter (accepts full names like 'bright/biology' "
            "or 'vidore/vidore_v3_hr', plus shorts like 'bright__biology' or 'vidore_v3_hr'). "
            "Defaults to all datasets.",
        ),
    ] = None,
    traces_dir: Annotated[
        str,
        typer.Option(
            "--traces-dir",
            help="Trusted traces root. Set this explicitly for runs saved outside the default traces directory.",
        ),
    ] = "traces",
    trace_run_name: Annotated[
        Optional[str],
        typer.Option("--trace-run-name", help="Trusted trace run name. Defaults to the results directory name."),
    ] = None,
    dry_run: Annotated[
        bool,
        typer.Option(
            "--dry-run/--no-dry-run",
            help="If enabled (default), print what would be deleted without deleting anything.",
        ),
    ] = True,
    yes: Annotated[
        bool,
        typer.Option(
            "--yes",
            help="Required to actually delete files when using --no-dry-run.",
        ),
    ] = False,
    print_query_ids: Annotated[
        bool,
        typer.Option(
            "--print-query-ids",
            help="Print the query ids that would be purged per dataset (useful for logging).",
        ),
    ] = False,
):
    """
    Delete per-query trace files where `pipeline_trace.llm_error` is present.

    This is a practical way to retrigger only queries that hit LLM failures, since evaluation
    uses per-query trace caching: missing traces are rerun, existing valid traces are skipped.
    """
    results_root = Path(results_dir)
    if not results_root.exists() or not results_root.is_dir():
        raise typer.BadParameter(f"--results-dir must be an existing directory: {results_root}")

    if (not dry_run) and (not yes):
        raise typer.BadParameter("Refusing to delete traces without --yes. Re-run with --no-dry-run --yes.")

    selected, short_by_full = _resolve_selected_datasets(
        all_datasets=all_datasets, datasets=datasets, extra_short_names=_result_dataset_shorts([results_root])
    )

    trace_run_name_eff = trace_run_name or results_root.resolve().name
    trusted_root = Path(traces_dir).resolve()
    total_marked = 0
    total_deleted = 0

    print("\n" + "=" * 70)
    mode = "DRY RUN (no deletions)" if dry_run else "DELETE"
    print(f"Purge LLM error traces: {results_root}  [{mode}]")
    print("=" * 70)

    for ds in selected:
        ds_short = short_by_full[ds]
        result_path = results_root / f"{ds_short}.json"

        if result_path.exists():
            try:
                with open(result_path, "r") as f:
                    obj = json.load(f)
            except Exception:
                obj = None
            if isinstance(obj, dict):
                trn = obj.get("trace_run_name", None)
                tdir = obj.get("traces_dir", None)
                if isinstance(trn, str) and trn and trn != trace_run_name_eff:
                    raise typer.BadParameter("Saved run differs from --trace-run-name. Verify the trace run.")
                if isinstance(tdir, str) and tdir and Path(tdir).resolve() != trusted_root:
                    raise typer.BadParameter("Saved trace root differs from --traces-dir. Verify the trace root.")

        if any(part in ("", ".", "..") or Path(part).name != part for part in (trace_run_name_eff, ds_short)):
            raise typer.BadParameter("Expected a single directory name for the trace run and dataset.")
        trace_root = trusted_root / trace_run_name_eff / ds_short
        if trace_root.resolve() != trace_root:
            raise typer.BadParameter("Refusing to purge traces through a symbolic link.")
        if not trace_root.exists() or not trace_root.is_dir():
            print(f"{ds_short}: no trace dir at {trace_root}")
            continue

        marked_paths: list[Path] = []
        marked_qids: list[str] = []

        for p in sorted(trace_root.glob("*.json")):
            if p.is_symlink():
                continue
            try:
                with open(p, "r") as f:
                    obj = json.load(f)
            except Exception:
                continue
            if not isinstance(obj, dict):
                continue
            pipeline_trace = obj.get("pipeline_trace", None)
            if not isinstance(pipeline_trace, dict):
                continue
            if not isinstance(pipeline_trace.get("llm_error", None), str):
                continue

            marked_paths.append(p)
            qid = obj.get("query_id", None)
            marked_qids.append(str(qid) if qid is not None else p.stem)

        if not marked_paths:
            print(f"{ds_short}: 0 traces with llm_error")
            continue

        total_marked += len(marked_paths)
        print(f"{ds_short}: {len(marked_paths)} traces with llm_error ({trace_root})")
        if print_query_ids:
            print(f"  query_ids: {', '.join(marked_qids)}")

        if not dry_run:
            deleted = 0
            for p in marked_paths:
                try:
                    p.unlink()
                    deleted += 1
                except Exception as e:
                    print(f"  WARNING: failed to delete {p}: {type(e).__name__}: {e}")
            total_deleted += deleted
            print(f"  deleted: {deleted}/{len(marked_paths)}")

    print("-" * 70)
    if dry_run:
        print(f"TOTAL marked for deletion: {total_marked}")
        print("Re-run with: --no-dry-run --yes  to delete.")
    else:
        print(f"TOTAL deleted: {total_deleted}/{total_marked}")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    app()
