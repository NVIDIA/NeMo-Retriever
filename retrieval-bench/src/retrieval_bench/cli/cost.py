# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``retrieval-bench cost`` -- estimate USD cost from result JSON files.

The math lives in :mod:`retrieval_bench.pipelines.cost`; this module is just
the I/O and presentation layer:

1. Take a list of paths (files or directories). Directories are globbed for
   ``**/*.json`` and filtered to evaluator result JSONs.
2. For each file, pull ``pipeline_args.llm_model``,
   ``aggregated_metrics.infos.pipeline_infos.token_usage``, and
   ``aggregated_metrics.timing.num_queries``.
3. Resolve the model against a rate card (default ships at
   ``pipelines/cost_config.json``; override with ``--cost-config``).
4. Compute total and per-agent cost via
   :func:`retrieval_bench.pipelines.cost.compute_cost`.
5. Print a per-file row + aggregate footer; optionally dump JSON via
   ``--save``.

Invocation: ``retrieval-bench cost from-results results/ --cache-ttl 5m``.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import typer

try:
    from rich.console import Console
    from rich.table import Table

    _HAVE_RICH = True
except ImportError:
    _HAVE_RICH = False

from retrieval_bench.pipelines.cost import (
    CacheTTL,
    CostBreakdown,
    ModelRate,
    compute_cost,
    load_rate_map,
    resolve_rate,
)
from retrieval_bench.usage_utils import sum_usage_breakdown

logger = logging.getLogger(__name__)

app = typer.Typer(
    help="Estimate LLM token cost from evaluator result JSON files.",
    no_args_is_help=True,
)


# ---------------------------------------------------------------------------
# Row dataclass
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _Row:
    """One row of the cost report. Mirrors a single result JSON."""

    results_path: Path
    dataset: str  # e.g. "bright/biology"
    mode_tag: str  # e.g. "agentic_retrieval__bm25...claude-opus-4-5__cache_on"
    raw_model: str  # original LiteLLM model string
    canonical_model: Optional[str]  # canonical key used in rate_map (or None)
    num_queries: Optional[int]
    breakdown: CostBreakdown
    agent_breakdowns: Dict[str, CostBreakdown]
    skipped_reason: Optional[str] = None  # set when the row is reported but not priced

    def to_json(self) -> Dict[str, Any]:
        return {
            "results_path": str(self.results_path),
            "dataset": self.dataset,
            "mode_tag": self.mode_tag,
            "raw_model": self.raw_model,
            "canonical_model": self.canonical_model,
            "num_queries": self.num_queries,
            "skipped_reason": self.skipped_reason,
            "breakdown": self.breakdown.to_dict(),
            "agent_breakdowns": {
                agent_name: breakdown.to_dict() for agent_name, breakdown in sorted(self.agent_breakdowns.items())
            },
        }


# ---------------------------------------------------------------------------
# Result JSON extraction
# ---------------------------------------------------------------------------


def _read_json_object(path: Path) -> Optional[Dict[str, Any]]:
    """Read a JSON object from disk, returning ``None`` for non-result candidates."""
    try:
        with open(path, "r") as f:
            obj = json.load(f)
    except Exception:
        return None
    return obj if isinstance(obj, dict) else None


def _is_result_schema(obj: Dict[str, Any]) -> bool:
    """Return True for evaluator outputs and False for cost summaries/configs."""
    pipeline_args = obj.get("pipeline_args")
    aggregated = obj.get("aggregated_metrics")
    return isinstance(pipeline_args, dict) and isinstance(aggregated, dict)


def _is_result_json_file(path: Path) -> bool:
    if path.suffix.lower() != ".json":
        return False
    obj = _read_json_object(path)
    return obj is not None and _is_result_schema(obj)


def _expand_paths(paths: List[Path]) -> List[Path]:
    """Expand directory entries into recursive evaluator result JSON matches."""
    out: List[Path] = []
    seen: set[Path] = set()
    for p in paths:
        if p.is_dir():
            for match in sorted(p.rglob("*.json")):
                if not _is_result_json_file(match):
                    continue
                rp = match.resolve()
                if rp not in seen:
                    seen.add(rp)
                    out.append(match)
        elif p.is_file():
            if not _is_result_json_file(p):
                typer.echo(f"warning: path is not an evaluator result JSON, skipping: {p}", err=True)
                continue
            rp = p.resolve()
            if rp not in seen:
                seen.add(rp)
                out.append(p)
        else:
            typer.echo(f"warning: path does not exist, skipping: {p}", err=True)
    return out


def _trace_run_name_from_json(obj: Dict[str, Any]) -> Optional[str]:
    """Prefer the trace run name embedded by the evaluator."""
    trace_run_name = obj.get("trace_run_name")
    if isinstance(trace_run_name, str) and trace_run_name:
        return trace_run_name

    infos = obj.get("_infos")
    if isinstance(infos, dict):
        tracing = infos.get("tracing")
        if isinstance(tracing, dict):
            trace_run_name = tracing.get("trace_run_name")
            if isinstance(trace_run_name, str) and trace_run_name:
                return trace_run_name

    aggregated = obj.get("aggregated_metrics")
    infos = aggregated.get("infos") if isinstance(aggregated, dict) else None
    tracing = infos.get("tracing") if isinstance(infos, dict) else None
    if isinstance(tracing, dict):
        trace_run_name = tracing.get("trace_run_name")
        if isinstance(trace_run_name, str) and trace_run_name:
            return trace_run_name

    return None


def _infer_mode_tag(results_path: Path, obj: Optional[Dict[str, Any]] = None) -> str:
    """Infer the trace run name from JSON first, then known path layouts.

    Supported layouts are ``results/<trace_run_name>/<dataset>.json`` and
    ``results/<trace_run_name>/<dataset_dir>/results.json``.
    """
    if obj is not None:
        trace_run_name = _trace_run_name_from_json(obj)
        if trace_run_name:
            return trace_run_name

    parts = results_path.resolve().parts
    if results_path.name == "results.json" and len(parts) >= 3:
        return parts[-3]
    return results_path.parent.name


def _extract_inputs(obj: Dict[str, Any]) -> Dict[str, Any]:
    """Pull the cost-relevant fields out of a parsed ``results.json``.

    Returns a dict with ``llm_model``, ``usage_breakdown``, ``num_queries``, ``dataset``.
    Any of those may be ``None`` if missing; the caller decides how to react.
    """
    pipeline_args = obj.get("pipeline_args") or {}
    llm_model = pipeline_args.get("llm_model") if isinstance(pipeline_args, dict) else None

    aggregated = obj.get("aggregated_metrics") or {}
    infos = aggregated.get("infos") if isinstance(aggregated, dict) else None
    pipeline_infos = infos.get("pipeline_infos") if isinstance(infos, dict) else None

    usage_breakdown: Optional[Dict[str, Any]] = None
    if isinstance(pipeline_infos, dict):
        candidate = pipeline_infos.get("token_usage")
        if isinstance(candidate, dict) and candidate:
            usage_breakdown = candidate

    timing = aggregated.get("timing") if isinstance(aggregated, dict) else None
    num_queries = (
        timing.get("num_queries") if isinstance(timing, dict) and isinstance(timing.get("num_queries"), int) else None
    )

    return {
        "llm_model": llm_model,
        "usage_breakdown": usage_breakdown,
        "num_queries": num_queries,
        "dataset": obj.get("dataset"),
    }


def _row_for_results(
    results_path: Path,
    rate_map: Dict[str, ModelRate],
    cache_ttl: CacheTTL,
) -> _Row:
    """Build a single ``_Row`` from a result JSON on disk."""
    try:
        with open(results_path, "r") as f:
            obj = json.load(f)
    except Exception as e:
        return _Row(
            results_path=results_path,
            dataset="",
            mode_tag=_infer_mode_tag(results_path),
            raw_model="",
            canonical_model=None,
            num_queries=None,
            breakdown=CostBreakdown(0, 0, 0, 0, 0.0, 0.0, 0.0, 0.0, 0.0, "none"),
            agent_breakdowns={},
            skipped_reason=f"parse error: {type(e).__name__}: {e}",
        )

    if not isinstance(obj, dict):
        return _Row(
            results_path=results_path,
            dataset="",
            mode_tag=_infer_mode_tag(results_path),
            raw_model="",
            canonical_model=None,
            num_queries=None,
            breakdown=CostBreakdown(0, 0, 0, 0, 0.0, 0.0, 0.0, 0.0, 0.0, "none"),
            agent_breakdowns={},
            skipped_reason="results.json top-level is not a dict",
        )

    pulled = _extract_inputs(obj)
    raw_model = str(pulled["llm_model"] or "")
    dataset = str(pulled["dataset"] or "")
    mode_tag = _infer_mode_tag(results_path, obj)
    num_queries = pulled["num_queries"]
    usage_breakdown = pulled["usage_breakdown"]

    if not raw_model:
        return _Row(
            results_path=results_path,
            dataset=dataset,
            mode_tag=mode_tag,
            raw_model="",
            canonical_model=None,
            num_queries=num_queries,
            breakdown=CostBreakdown(0, 0, 0, 0, 0.0, 0.0, 0.0, 0.0, 0.0, "none"),
            agent_breakdowns={},
            skipped_reason="pipeline_args.llm_model missing",
        )

    resolved = resolve_rate(raw_model, rate_map)
    if resolved is None:
        return _Row(
            results_path=results_path,
            dataset=dataset,
            mode_tag=mode_tag,
            raw_model=raw_model,
            canonical_model=None,
            num_queries=num_queries,
            breakdown=CostBreakdown(0, 0, 0, 0, 0.0, 0.0, 0.0, 0.0, 0.0, "none"),
            agent_breakdowns={},
            skipped_reason=f"no rate for model {raw_model!r}",
        )

    canonical_model, rate = resolved
    if not isinstance(usage_breakdown, dict) or not usage_breakdown:
        return _Row(
            results_path=results_path,
            dataset=dataset,
            mode_tag=mode_tag,
            raw_model=raw_model,
            canonical_model=canonical_model,
            num_queries=num_queries,
            breakdown=CostBreakdown(0, 0, 0, 0, 0.0, 0.0, 0.0, 0.0, 0.0, "none"),
            agent_breakdowns={},
            skipped_reason="no token_usage field",
        )

    total_usage = sum_usage_breakdown(usage_breakdown)
    breakdown = compute_cost(total_usage, rate, cache_ttl=cache_ttl)
    agent_breakdowns = {
        agent_name: compute_cost(agent_usage, rate, cache_ttl=cache_ttl)
        for agent_name, agent_usage in usage_breakdown.items()
        if isinstance(agent_name, str) and isinstance(agent_usage, dict) and agent_usage
    }
    return _Row(
        results_path=results_path,
        dataset=dataset,
        mode_tag=mode_tag,
        raw_model=raw_model,
        canonical_model=canonical_model,
        num_queries=num_queries,
        breakdown=breakdown,
        agent_breakdowns=agent_breakdowns,
    )


# ---------------------------------------------------------------------------
# Output formatting
# ---------------------------------------------------------------------------


def _fmt_int(n: int) -> str:
    return f"{n:,}"


def _fmt_usd(x: float) -> str:
    if x == 0:
        return "$0.00"
    if abs(x) < 0.01:
        return f"${x:.4f}"
    return f"${x:.4f}"


def _per_query(usd: float, nq: Optional[int]) -> str:
    if not nq:
        return "-"
    return _fmt_usd(usd / nq)


_HEADERS = (
    "dataset",
    "mode_tag",
    "model",
    "nq",
    "input_tok",
    "cache_w_tok",
    "cache_r_tok",
    "output_tok",
    "$input",
    "$cache_w",
    "$cache_r",
    "$output",
    "$total",
    "$/query",
    "source",
)


def _row_cells(r: _Row) -> List[str]:
    bd = r.breakdown
    if r.skipped_reason is not None:
        return [
            r.dataset or "-",
            r.mode_tag,
            r.raw_model or "-",
            "-" if r.num_queries is None else str(r.num_queries),
            "-",
            "-",
            "-",
            "-",
            "-",
            "-",
            "-",
            "-",
            "-",
            "-",
            f"SKIP: {r.skipped_reason}",
        ]
    return [
        r.dataset or "-",
        r.mode_tag,
        r.canonical_model or r.raw_model,
        "-" if r.num_queries is None else str(r.num_queries),
        _fmt_int(bd.input_tokens),
        _fmt_int(bd.cache_write_tokens),
        _fmt_int(bd.cache_read_tokens),
        _fmt_int(bd.output_tokens),
        _fmt_usd(bd.input_usd),
        _fmt_usd(bd.cache_write_usd),
        _fmt_usd(bd.cache_read_usd),
        _fmt_usd(bd.output_usd),
        _fmt_usd(bd.total_usd),
        _per_query(bd.total_usd, r.num_queries),
        bd.source.upper(),
    ]


def _aggregate(rows: List[_Row]) -> Dict[str, Any]:
    """Sum priced rows into a totals dict suitable for the footer + --save dump."""
    priced = [r for r in rows if r.skipped_reason is None]
    tot_input_tok = sum(r.breakdown.input_tokens for r in priced)
    tot_write_tok = sum(r.breakdown.cache_write_tokens for r in priced)
    tot_read_tok = sum(r.breakdown.cache_read_tokens for r in priced)
    tot_out_tok = sum(r.breakdown.output_tokens for r in priced)
    tot_input_usd = sum(r.breakdown.input_usd for r in priced)
    tot_write_usd = sum(r.breakdown.cache_write_usd for r in priced)
    tot_read_usd = sum(r.breakdown.cache_read_usd for r in priced)
    tot_out_usd = sum(r.breakdown.output_usd for r in priced)
    tot_total_usd = sum(r.breakdown.total_usd for r in priced)
    tot_nq = sum(r.num_queries for r in priced if isinstance(r.num_queries, int))
    agent_totals: Dict[str, Dict[str, Any]] = {}
    for r in priced:
        for agent_name, bd in r.agent_breakdowns.items():
            agent_total = agent_totals.setdefault(
                agent_name,
                {
                    "input_tokens": 0,
                    "cache_write_tokens": 0,
                    "cache_read_tokens": 0,
                    "output_tokens": 0,
                    "input_usd": 0.0,
                    "cache_write_usd": 0.0,
                    "cache_read_usd": 0.0,
                    "output_usd": 0.0,
                    "total_usd": 0.0,
                    "num_rows": 0,
                },
            )
            agent_total["input_tokens"] += bd.input_tokens
            agent_total["cache_write_tokens"] += bd.cache_write_tokens
            agent_total["cache_read_tokens"] += bd.cache_read_tokens
            agent_total["output_tokens"] += bd.output_tokens
            agent_total["input_usd"] += bd.input_usd
            agent_total["cache_write_usd"] += bd.cache_write_usd
            agent_total["cache_read_usd"] += bd.cache_read_usd
            agent_total["output_usd"] += bd.output_usd
            agent_total["total_usd"] += bd.total_usd
            agent_total["num_rows"] += 1
    return {
        "num_priced_rows": len(priced),
        "num_skipped_rows": len(rows) - len(priced),
        "input_tokens": tot_input_tok,
        "cache_write_tokens": tot_write_tok,
        "cache_read_tokens": tot_read_tok,
        "output_tokens": tot_out_tok,
        "input_usd": tot_input_usd,
        "cache_write_usd": tot_write_usd,
        "cache_read_usd": tot_read_usd,
        "output_usd": tot_out_usd,
        "total_usd": tot_total_usd,
        "num_queries": tot_nq,
        "agent_totals": {k: agent_totals[k] for k in sorted(agent_totals)},
    }


def _print_table(rows: List[_Row], totals: Dict[str, Any], cache_ttl: str, no_rich: bool) -> None:
    """Render the cost report -- rich.Table when available, plain text otherwise."""
    title = f"LLM cost report (cache_ttl={cache_ttl})"

    if _HAVE_RICH and not no_rich:
        console = Console()
        table = Table(title=title, show_lines=False, header_style="bold")
        for h in _HEADERS:
            justify = "left" if h in ("dataset", "mode_tag", "model", "source") else "right"
            table.add_column(h, justify=justify, no_wrap=(h in ("model", "mode_tag")))
        for r in rows:
            table.add_row(*_row_cells(r))
        # Totals footer row.
        footer = [
            "TOTAL",
            f"{totals['num_priced_rows']} rows priced"
            + (f", {totals['num_skipped_rows']} skipped" if totals["num_skipped_rows"] else ""),
            "-",
            str(totals["num_queries"]) if totals["num_queries"] else "-",
            _fmt_int(totals["input_tokens"]),
            _fmt_int(totals["cache_write_tokens"]),
            _fmt_int(totals["cache_read_tokens"]),
            _fmt_int(totals["output_tokens"]),
            _fmt_usd(totals["input_usd"]),
            _fmt_usd(totals["cache_write_usd"]),
            _fmt_usd(totals["cache_read_usd"]),
            _fmt_usd(totals["output_usd"]),
            _fmt_usd(totals["total_usd"]),
            _per_query(totals["total_usd"], totals["num_queries"] or None),
            "-",
        ]
        table.add_row(*footer, style="bold")
        console.print(table)
        if totals["agent_totals"]:
            agent_table = Table(title="Per-agent cost totals", show_lines=False, header_style="bold")
            agent_headers = (
                "agent",
                "input_tok",
                "cache_w_tok",
                "cache_r_tok",
                "output_tok",
                "$input",
                "$cache_w",
                "$cache_r",
                "$output",
                "$total",
            )
            for h in agent_headers:
                agent_table.add_column(h, justify="left" if h == "agent" else "right")
            for agent_name, data in totals["agent_totals"].items():
                agent_table.add_row(
                    agent_name,
                    _fmt_int(int(data["input_tokens"])),
                    _fmt_int(int(data["cache_write_tokens"])),
                    _fmt_int(int(data["cache_read_tokens"])),
                    _fmt_int(int(data["output_tokens"])),
                    _fmt_usd(float(data["input_usd"])),
                    _fmt_usd(float(data["cache_write_usd"])),
                    _fmt_usd(float(data["cache_read_usd"])),
                    _fmt_usd(float(data["output_usd"])),
                    _fmt_usd(float(data["total_usd"])),
                )
            console.print(agent_table)
        return

    # Plain text fallback.
    body = [list(_HEADERS)] + [_row_cells(r) for r in rows]
    widths = [max(len(row[i]) for row in body) for i in range(len(_HEADERS))]
    sep = " | "
    print(title)
    print("-" * (sum(widths) + len(sep) * (len(_HEADERS) - 1)))
    for row in body:
        print(sep.join(row[i].ljust(widths[i]) for i in range(len(_HEADERS))))
    print("-" * (sum(widths) + len(sep) * (len(_HEADERS) - 1)))
    print(
        f"TOTAL  rows_priced={totals['num_priced_rows']} skipped={totals['num_skipped_rows']}  "
        f"input_tok={_fmt_int(totals['input_tokens'])} cache_w={_fmt_int(totals['cache_write_tokens'])} "
        f"cache_r={_fmt_int(totals['cache_read_tokens'])} out={_fmt_int(totals['output_tokens'])}  "
        f"$input={_fmt_usd(totals['input_usd'])} $cache_w={_fmt_usd(totals['cache_write_usd'])} "
        f"$cache_r={_fmt_usd(totals['cache_read_usd'])} $output={_fmt_usd(totals['output_usd'])}  "
        f"$total={_fmt_usd(totals['total_usd'])}  $/q={_per_query(totals['total_usd'], totals['num_queries'] or None)}"
    )
    if totals["agent_totals"]:
        print("PER-AGENT TOTALS")
        for agent_name, data in totals["agent_totals"].items():
            print(
                f"{agent_name}  "
                f"input_tok={_fmt_int(int(data['input_tokens']))} "
                f"cache_w={_fmt_int(int(data['cache_write_tokens']))} "
                f"cache_r={_fmt_int(int(data['cache_read_tokens']))} "
                f"out={_fmt_int(int(data['output_tokens']))}  "
                f"$total={_fmt_usd(float(data['total_usd']))}"
            )


# ---------------------------------------------------------------------------
# Typer command
# ---------------------------------------------------------------------------


@app.command("from-results")
def from_results(
    paths: List[Path] = typer.Argument(
        ...,
        exists=False,
        help="One or more result JSON files, or directories that will be globbed for evaluator result JSONs.",
    ),
    cost_config: Optional[Path] = typer.Option(
        None,
        "--cost-config",
        help="Path to a rate-card JSON. Falls back to the default Claude rate card shipped at "
        "src/retrieval_bench/pipelines/cost_config.json (sourced from claude.com pricing).",
    ),
    cache_ttl: str = typer.Option(
        "5m",
        "--cache-ttl",
        help="Charge cache writes at the 5m (1.25x base input) or 1h (2x base input) rate. "
        "Cache reads always use the 0.1x flat rate. Default 5m matches cache_control={'type':'ephemeral'}.",
    ),
    save: Optional[Path] = typer.Option(
        None,
        "--save",
        help="If set, write the per-row + aggregate breakdown as JSON to this path.",
    ),
    no_rich: bool = typer.Option(
        False,
        "--no-rich",
        help="Disable the rich-formatted table (use plain text). Auto-disabled when rich isn't installed.",
    ),
) -> None:
    """Estimate cost for one or more evaluator result JSON files."""
    if cache_ttl not in ("5m", "1h"):
        raise typer.BadParameter(f"--cache-ttl must be '5m' or '1h' (got {cache_ttl!r})")

    rate_map = load_rate_map(cost_config)
    if not rate_map:
        raise typer.BadParameter("rate map is empty; check --cost-config or the default cost_config.json")

    expanded = _expand_paths(list(paths))
    if not expanded:
        typer.echo("no evaluator result JSON files found", err=True)
        raise typer.Exit(code=1)

    typed_ttl: CacheTTL = "5m" if cache_ttl == "5m" else "1h"
    rows = [_row_for_results(p, rate_map, typed_ttl) for p in expanded]
    totals = _aggregate(rows)

    _print_table(rows, totals, cache_ttl, no_rich=no_rich)

    if save is not None:
        payload = {
            "cache_ttl": cache_ttl,
            "cost_config": (
                str(cost_config) if cost_config else str(Path(__file__).parents[1] / "pipelines" / "cost_config.json")
            ),
            "rows": [r.to_json() for r in rows],
            "totals": totals,
        }
        save.parent.mkdir(parents=True, exist_ok=True)
        with open(save, "w") as f:
            json.dump(payload, f, indent=2, default=str)
        typer.echo(f"\nSaved JSON breakdown -> {save}", err=False)

    skipped = [r for r in rows if r.skipped_reason is not None]
    if skipped:
        # Skipped rows are surface-level only (warning to stderr); don't fail
        # the run unless every single row was unprice-able.
        for r in skipped:
            typer.echo(f"warning: skipped {r.results_path}: {r.skipped_reason}", err=True)
        if len(skipped) == len(rows):
            raise typer.Exit(code=2)


if __name__ == "__main__":
    app()
