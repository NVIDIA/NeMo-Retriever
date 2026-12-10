# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
CLI commands for ``retrieval-bench evaluate dense-retrieval`` and
``retrieval-bench evaluate agentic-retrieval``.
"""

import json
import logging
import os
import traceback
from pathlib import Path
from typing import Annotated, Any, Dict, Optional, Tuple

import typer
from vidore_benchmark.utils.logging_utils import setup_logging

# Import pipeline utility commands (report-results, compare-results, etc.)
from retrieval_bench.cli.pipeline_evaluation import app as _pipeline_utils_app
from retrieval_bench.cli.query_selection import (
    _filter_queries_by_ids,
    _filter_queries_by_positions,
    _parse_index_selector,
    _parse_query_ids_selector,
    _query_ids_are_numeric,
    _sample_queries,
)
from retrieval_bench.pipeline_evaluation import (
    BasePipeline,
    aggregate_results,
    evaluate_retrieval,
    load_additional_qrels,
    load_benchmark_dataset,
    print_dataset_info,
)
from retrieval_bench.pipeline_evaluation.llm_judge import resolve_judge_model
from retrieval_bench.pipeline_evaluation.tracing import dataset_trace_dir, default_trace_run_name
from retrieval_bench.pipelines.backends import (
    VALID_BACKEND_ADAPTERS,
    VALID_BACKENDS,
    backend_requires_cuda,
    resolve_local_rank_cuda_device,
    validate_backend_adapter,
)
from retrieval_bench.rerankers import VALID_RERANKERS
from retrieval_bench.utils.redaction import redact_sensitive_data as _redact_sensitive_data

logger = logging.getLogger(__name__)

app = typer.Typer(
    help="Evaluate retrieval pipelines on ViDoRe v3 / BRIGHT datasets.",
    no_args_is_help=True,
)

app.add_typer(
    _pipeline_utils_app,
    name="utils",
    help="Reporting & trace utilities (list-datasets, report-results, compare-results, ...)",
)


@app.callback()
def main(log_level: Annotated[str, typer.Option("--log", help="Logging level")] = "warning"):
    setup_logging(log_level)
    logger.info("Logging level set to `%s`", log_level)


# ---------------------------------------------------------------------------
# Shared evaluation runner
# ---------------------------------------------------------------------------

_METRICS = [
    "ndcg_cut_1",
    "ndcg_cut_5",
    "ndcg_cut_10",
    "ndcg_cut_20",
    "ndcg_cut_100",
    "recall_1",
    "recall_5",
    "recall_10",
    "recall_20",
    "recall_50",
    "recall_100",
    "recall_1000",
    "P_1",
    "P_5",
    "P_10",
    "P_20",
    "map",
    "map_cut_1",
    "map_cut_10",
    "map_cut_100",
    "recip_rank",
]


def _set_qwen_reranker_seed_from_evaluation(
    reranker_backend: Optional[str], reranker_overrides: Dict[str, Any], seed: int
) -> None:
    if reranker_backend and reranker_backend.startswith("qwen3-reranker-"):
        reranker_overrides.setdefault("seed", int(seed))


def _run_evaluation(
    *,
    pipeline: BasePipeline,
    dataset_name: str,
    split: str,
    language: Optional[str],
    query_ids_selector: Optional[str],
    trace_run_name: Optional[str],
    traces_dir: str,
    output_file: Optional[str],
    show_dataset_info: bool,
    pipeline_label: str,
    pipeline_args_for_output: Dict[str, Any],
    cache_only: bool = False,
    trec_output: bool = True,
    num_queries: Optional[int] = None,
    seed: int = 42,
    evaluate_answers: bool = False,
    answer_judge_model: Optional[str] = None,
    answer_judge_kwargs: Optional[Dict[str, Any]] = None,
    answer_judge_concurrency: Optional[int] = None,
) -> None:
    """Shared dataset-loading / evaluation / result-display logic."""
    query_answers: Optional[Dict[str, str]] = None

    # Load dataset
    try:
        ds_tuple = load_benchmark_dataset(
            dataset_name=dataset_name, split=split, language=language, load_answers=evaluate_answers
        )
        if evaluate_answers:
            (
                query_ids,
                queries,
                corpus_ids,
                corpus_images,
                corpus_texts,
                qrels,
                query_languages,
                excluded_ids_by_query,
                query_answers,
            ) = ds_tuple
        else:
            (
                query_ids,
                queries,
                corpus_ids,
                corpus_images,
                corpus_texts,
                qrels,
                query_languages,
                excluded_ids_by_query,
            ) = ds_tuple
    except Exception as e:
        print(f"\nError loading dataset: {e}\n")
        raise typer.Exit(code=1)

    # Datasets that ship multiple sets of relevance judgments (BCP today --
    # gold + evidence) return a dict here. We score the same retrieval run
    # against every variant in one shot, so the on-disk corpus/embeddings/
    # FAISS/BM25 cache is built once and the resulting results.json carries
    # an ``aggregated_metrics.by_qrels`` block per variant. ``None`` for
    # single-qrels datasets (BRIGHT/TRQA) -- the call below is a no-op there.
    try:
        additional_qrels = load_additional_qrels(dataset_name, split=split)
    except Exception as e:
        print(f"\nError loading additional qrels for {dataset_name!r}: {e}\n")
        raise typer.Exit(code=1)

    # Apply query-id filter
    if query_ids_selector:
        try:
            if _query_ids_are_numeric(query_ids):
                requested = _parse_query_ids_selector(query_ids_selector)
                query_ids, queries, qrels, query_languages = _filter_queries_by_ids(
                    query_ids,
                    queries,
                    qrels,
                    query_languages,
                    requested,
                )
            else:
                requested_pos = _parse_index_selector(query_ids_selector)
                query_ids, queries, qrels, query_languages = _filter_queries_by_positions(
                    query_ids,
                    queries,
                    qrels,
                    query_languages,
                    requested_pos,
                )
            if isinstance(additional_qrels, dict):
                # Keep variant qrels in lock-step with the filtered query set
                # so per-variant pytrec_eval only sees rows it'll actually
                # score.
                kept = set(query_ids)
                additional_qrels = {
                    name: {qid: row for qid, row in variant.items() if qid in kept}
                    for name, variant in additional_qrels.items()
                }
        except ValueError as e:
            print(f"\nError parsing/applying --query-ids: {e}\n")
            raise typer.Exit(code=1)
    elif num_queries is not None:
        # Random sampling path. Mutual exclusivity with --query-ids is
        # enforced at the CLI layer, so we never hit both branches.
        try:
            query_ids, queries, qrels, query_languages = _sample_queries(
                query_ids,
                queries,
                qrels,
                query_languages,
                num_queries=num_queries,
                seed=seed,
            )
            if isinstance(additional_qrels, dict):
                kept = set(query_ids)
                additional_qrels = {
                    name: {qid: row for qid, row in variant.items() if qid in kept}
                    for name, variant in additional_qrels.items()
                }
        except ValueError as e:
            print(f"\nError applying --num-queries: {e}\n")
            raise typer.Exit(code=1)
        # Synthesize a provenance selector so the sampled run is
        # self-describing in the results JSON and in every per-query
        # trace payload (``payload["query_ids_selector"]``).
        query_ids_selector = f"sample:n={num_queries},seed={seed}"

    if query_answers is not None:
        # Keep gold answers in lock-step with whatever query subset survived
        # --query-ids / --num-queries filtering above.
        kept_ids = set(query_ids)
        query_answers = {qid: ans for qid, ans in query_answers.items() if qid in kept_ids}

    if show_dataset_info:
        print_dataset_info(dataset_name, query_ids, queries, corpus_ids, corpus_images, corpus_texts, qrels)

    # Cache-only mode: build corpus embeddings and exit without running queries.
    if cache_only:
        pipeline.index(
            corpus_ids=corpus_ids, corpus_images=corpus_images, corpus_texts=corpus_texts, dataset_name=dataset_name
        )
        print("Corpus embeddings cached. Exiting (--cache-only).")
        return

    # Evaluate
    print("\nRunning evaluation...")
    try:
        # Resolve the judge model once so the results JSON records the concrete
        # model even when the default is used.
        answer_judge_model_eff = resolve_judge_model(answer_judge_model) if evaluate_answers else None
        # NOTE: do NOT pre-resolve ``trace_run_name`` here. Some backends
        # (hybrid, bm25) only finalize ``pipeline.model_id`` to the fully
        # qualified slug during ``pipeline.index()``, which runs inside
        # ``evaluate_retrieval``. Resolving the trace name early would key
        # traces by the bare backend name and collide unrelated runs into
        # the same directory. ``evaluate_retrieval`` resolves the name after
        # indexing and reports it back via ``_infos.tracing.trace_run_name``.
        results = evaluate_retrieval(
            pipeline=pipeline,
            query_ids=query_ids,
            queries=queries,
            corpus_ids=corpus_ids,
            corpus_images=corpus_images,
            corpus_texts=corpus_texts,
            qrels=qrels,
            traces_dir=traces_dir,
            trace_run_name=trace_run_name,
            dataset_name=dataset_name,
            split=split,
            language=language,
            query_ids_selector=query_ids_selector,
            excluded_ids_by_query=excluded_ids_by_query,
            metrics=_METRICS,
            include_run=bool(trec_output),
            query_answers=query_answers if evaluate_answers else None,
            answer_judge_model=answer_judge_model_eff,
            answer_judge_kwargs=answer_judge_kwargs if evaluate_answers else None,
            answer_judge_concurrency=answer_judge_concurrency if evaluate_answers else None,
            additional_qrels=additional_qrels,
            # When a dataset ships multiple qrels variants, treat them as
            # equal siblings under ``by_qrels`` and drop the misleading
            # top-level "primary" block (which is just gold by accident for
            # BCP). Single-qrels datasets are unaffected (additional_qrels
            # is None there).
            aggregate_only_additional=bool(additional_qrels),
        )
    except Exception as e:
        print(f"\nError during evaluation: {e}\n")
        traceback.print_exc()
        raise typer.Exit(code=1)

    # Recover the fully-qualified trace_run_name resolved by the evaluator
    # after pipeline.index() finalized the effective model_id. Fall back to
    # the same resolver used by the evaluator if (somehow) _infos was not
    # populated, so save paths still match traces.
    eval_infos = results.get("_infos", {}) if isinstance(results, dict) else {}
    tracing_info = eval_infos.get("tracing", {}) if isinstance(eval_infos, dict) else {}
    trace_run_name_eff = (
        (tracing_info.get("trace_run_name") if isinstance(tracing_info, dict) else None)
        or trace_run_name
        or default_trace_run_name(pipeline)
    )

    timing_info = results.get("_timing", {}) if isinstance(results, dict) else {}
    aggregated = aggregate_results(results, query_languages)

    # Display results
    _display_results(aggregated, timing_info)

    # Save results
    if output_file is None:
        pipeline_name = trace_run_name_eff
        dataset_short = dataset_trace_dir(dataset_name, split=split, language=language)
        os.makedirs(f"results/{pipeline_name}", exist_ok=True)
        output_file = f"results/{pipeline_name}/{dataset_short}.json"

    output_path = Path(output_file)
    wall_time_per_query_ms = None
    if (
        isinstance(timing_info, dict)
        and timing_info.get("total_wall_time_milliseconds") is not None
        and len(query_ids) > 0
    ):
        wall_time_per_query_ms = timing_info["total_wall_time_milliseconds"] / len(query_ids)

    reranker_block: Optional[Dict[str, Any]] = None
    reranker_info_pipeline = getattr(pipeline, "_reranker_init_info", None)
    if isinstance(reranker_info_pipeline, dict) and reranker_info_pipeline:
        reranker_block = dict(reranker_info_pipeline)

    sampling_block: Optional[Dict[str, Any]] = (
        {
            "num_queries": num_queries,
            "seed": seed,
            "sampled_query_ids": list(query_ids),
        }
        if num_queries is not None
        else None
    )

    output_data = {
        "dataset": dataset_name,
        "split": split,
        "language": language,
        "query_ids_selector": query_ids_selector,
        "sampling": sampling_block,
        "traces_dir": traces_dir,
        "trace_run_name": trace_run_name_eff,
        "trace_schema_version": tracing_info.get("trace_schema_version"),
        "trace_output_config_base": tracing_info.get("trace_output_config_base"),
        "trace_output_config_base_hash": tracing_info.get("trace_output_config_base_hash"),
        "pipeline_label": pipeline_label,
        "pipeline_args": pipeline_args_for_output,
        "reranker": reranker_block,
        "aggregated_metrics": aggregated,
        "wall_time_per_query_milliseconds": wall_time_per_query_ms,
    }
    if evaluate_answers:
        output_data["answer_judge_model"] = answer_judge_model_eff
        output_data["answer_judge_kwargs"] = answer_judge_kwargs
    output_data = _redact_sensitive_data(output_data)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(output_data, f, indent=2)

    print(f"Results saved to: {output_path}\n")

    if trec_output:
        _write_trec_artifacts(
            output_json_path=output_path,
            run=results.get("_run", {}) if isinstance(results, dict) else {},
            qrels=qrels,
            run_tag=trace_run_name_eff,
            additional_qrels=additional_qrels,
        )

    if isinstance(timing_info, dict):
        missing_num = timing_info.get("missing_num_queries", 0)
        expected_num = timing_info.get("expected_num_queries", len(query_ids))
        if isinstance(missing_num, int) and missing_num > 0:
            typer.secho(
                f"WARNING: {missing_num}/{expected_num} expected queries were not evaluated.",
                fg=typer.colors.RED,
                bold=True,
            )


def _write_trec_artifacts(
    *,
    output_json_path: Path,
    run: Dict[str, Dict[str, float]],
    qrels: Dict[str, Dict[str, int]],
    run_tag: str,
    additional_qrels: Optional[Dict[str, Dict[str, Dict[str, int]]]] = None,
) -> None:
    """Write TREC run/qrels files next to the main results JSON.

    For datasets that ship multiple qrels variants (BCP gold + evidence),
    one ``.qrels.<variant>`` file is written per variant in addition to the
    primary ``.qrels`` so trec_eval CLI re-scoring is straightforward.
    """
    if not isinstance(run, dict) or not run:
        return
    run_path = output_json_path.with_suffix(".trec.run")
    qrels_path = output_json_path.with_suffix(".qrels")

    with open(run_path, "w") as fh:
        for qid in sorted(run.keys()):
            docs = run.get(qid, {}) or {}
            ranked = sorted(docs.items(), key=lambda kv: float(kv[1]), reverse=True)
            for rank, (did, score) in enumerate(ranked, start=1):
                fh.write(f"{qid} Q0 {did} {rank} {float(score):.8f} {run_tag}\n")

    def _write_qrels(path: Path, qrels_map: Dict[str, Dict[str, int]]) -> None:
        with open(path, "w") as fh:
            for qid in sorted(qrels_map.keys()):
                docs = qrels_map.get(qid, {}) or {}
                for did, rel in sorted(docs.items()):
                    fh.write(f"{qid}\t0\t{did}\t{int(rel)}\n")

    _write_qrels(qrels_path, qrels)

    print(f"TREC run saved to: {run_path}")
    print(f"TREC qrels saved to: {qrels_path}")

    if isinstance(additional_qrels, dict) and additional_qrels:
        for variant_name, variant_qrels in additional_qrels.items():
            if not isinstance(variant_qrels, dict):
                continue
            variant_path = output_json_path.with_suffix(f".qrels.{variant_name}")
            _write_qrels(variant_path, variant_qrels)
            print(f"TREC qrels saved to: {variant_path}")
    print()


def _display_timing_metrics(timing_info: Dict[str, Any]) -> None:
    print("\n--- Timing Metrics ---")
    for metric, value in timing_info.items():
        if isinstance(value, (int, float)):
            if "milliseconds" in metric:
                print(f"  {metric:40s}: {value:.2f}ms")
            else:
                print(f"  {metric:40s}: {value:.2f}")
        elif isinstance(value, (dict, list)):
            print(f"  {metric:40s}: {json.dumps(value, sort_keys=True)}")
        else:
            print(f"  {metric:40s}: {value}")


def _display_results(aggregated: Dict[str, Any], timing_info: Any) -> None:
    print("\n" + "=" * 70)
    print("Evaluation Results")
    print("=" * 70)

    key_metrics = ["ndcg_cut_10", "ndcg_cut_5", "recall_10", "recall_5", "map", "recip_rank", "answer_acc"]

    by_qrels_block = aggregated.get("by_qrels") if isinstance(aggregated, dict) else None
    if isinstance(by_qrels_block, dict) and by_qrels_block:
        for variant_name, variant_metrics in by_qrels_block.items():
            print(f"\n--- {variant_name} qrels ---")
            v_overall = variant_metrics.get("overall", {}) if isinstance(variant_metrics, dict) else {}
            for metric in key_metrics:
                if metric in v_overall:
                    print(f"  {metric:25s}: {v_overall[metric]:.4f}")
            other_count = len(v_overall) - len([m for m in key_metrics if m in v_overall])
            if other_count > 0:
                print(f"  ({other_count} additional metrics saved to file)")

    if "overall" in aggregated and "by_language" in aggregated:
        overall_metrics = aggregated["overall"]
        timing_info = aggregated.get("timing", {})

        print("\n--- Overall Results ---")
        for metric in key_metrics:
            if metric in overall_metrics:
                print(f"  {metric:25s}: {overall_metrics[metric]:.4f}")

        print("\n--- Results by Language ---")
        for lang, lang_metrics in aggregated["by_language"].items():
            num_queries = lang_metrics.get("num_queries", 0)
            print(f"\n{lang.capitalize()} ({num_queries} queries):")
            for metric in key_metrics:
                if metric in lang_metrics:
                    print(f"  {metric:25s}: {lang_metrics[metric]:.4f}")

        other_count = len(overall_metrics) - len([m for m in key_metrics if m in overall_metrics])
        if other_count > 0:
            print(f"\n({other_count} additional metrics saved to file)")

        if timing_info:
            _display_timing_metrics(timing_info)
    elif isinstance(by_qrels_block, dict) and by_qrels_block:
        block_timing = aggregated.get("timing", {}) if isinstance(aggregated, dict) else {}
        if isinstance(block_timing, dict) and block_timing:
            _display_timing_metrics(block_timing)
    else:
        timing_metrics = {
            k: v for k, v in aggregated.items() if k.startswith(("total_", "average_", "queries_", "num_"))
        }
        retrieval_metrics = {k: v for k, v in aggregated.items() if k not in timing_metrics}

        if retrieval_metrics:
            print("\nKey Retrieval Metrics:")
            for metric in key_metrics:
                if metric in retrieval_metrics:
                    print(f"  {metric:25s}: {retrieval_metrics[metric]:.4f}")
            other_count = len(retrieval_metrics) - len([m for m in key_metrics if m in retrieval_metrics])
            if other_count > 0:
                print(f"\n  ({other_count} additional metrics saved to file)")

        if timing_metrics:
            _display_timing_metrics(timing_metrics)

    print("=" * 70 + "\n")


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------

_backend_help = "Dense retriever backend. One of: " + ", ".join(sorted(VALID_BACKENDS))
_backend_adapter_help = (
    "Execution adapter for the backend. One of: "
    + ", ".join(sorted(VALID_BACKEND_ADAPTERS))
    + ". 'hf' (default) runs the model locally from HuggingFace weights; "
    "'vllm' runs supported dense text models locally through vLLM; "
    "'nim-openai' calls an OpenAI-compatible NIM embedding endpoint "
    "(configure via EMBEDDING_OPENAI_BASE_URL and EMBEDDING_OPENAI_API_KEY; "
    "both required)."
)
_reranker_help = "Cross-encoder reranker backend (optional). One of: " + ", ".join(sorted(VALID_RERANKERS))
_ANN_BACKEND_NONE = "none"
_ANN_BACKEND_FAISS = "faiss"
_SUPPORTED_ANN_BACKENDS = {_ANN_BACKEND_NONE, _ANN_BACKEND_FAISS}
_ANN_CAPABLE_BACKENDS = {
    "llama-nv-embed-reasoning-3b",
    "llama-nemotron-embed-1b-v2",
    "ministral-embed",
    "qwen3-embedding-0.6b",
    "qwen3-embedding-4b",
    "qwen3-embedding-8b",
    "agent-ir-4b",
}


def _normalize_ann_backend(value: Any) -> str:
    ann_backend = str(value or _ANN_BACKEND_NONE).strip().lower()
    if ann_backend not in _SUPPORTED_ANN_BACKENDS:
        raise ValueError(
            f"Invalid ann_backend {value!r}. Must be one of: {', '.join(sorted(_SUPPORTED_ANN_BACKENDS))}."
        )
    return ann_backend


def _normalize_ann_config(config: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(config or {})
    if "ann_backend" in out:
        out["ann_backend"] = _normalize_ann_backend(out["ann_backend"])
    return out


def _apply_ann_overrides(
    overrides: Dict[str, Any],
    *,
    backend: str,
    ann_backend: str,
) -> Tuple[Dict[str, Any], str]:
    out = _normalize_ann_config(overrides)
    requested_ann_backend = out.pop("ann_backend", _ANN_BACKEND_NONE)
    cli_ann_backend = _normalize_ann_backend(ann_backend)
    if cli_ann_backend != _ANN_BACKEND_NONE:
        if requested_ann_backend != _ANN_BACKEND_NONE and requested_ann_backend != cli_ann_backend:
            raise ValueError("CLI ann_backend conflicts with pipeline_args ann_backend.")
        requested_ann_backend = cli_ann_backend

    if backend == "hybrid":
        dense_args = _normalize_ann_config(dict(out.get("dense_args") or {}))
        dense_requested_ann_backend = dense_args.get("ann_backend", _ANN_BACKEND_NONE)
        if requested_ann_backend != _ANN_BACKEND_NONE:
            if (
                dense_requested_ann_backend != _ANN_BACKEND_NONE
                and dense_requested_ann_backend != requested_ann_backend
            ):
                raise ValueError("Hybrid dense_args ann_backend conflicts with the top-level ann_backend.")
            dense_args["ann_backend"] = requested_ann_backend
        elif dense_requested_ann_backend != _ANN_BACKEND_NONE:
            requested_ann_backend = dense_requested_ann_backend

        if requested_ann_backend == _ANN_BACKEND_NONE:
            if "dense_args" in out:
                out["dense_args"] = dense_args
            return out, _ANN_BACKEND_NONE

        dense_backend = out.get("dense_backend", None)
        if dense_backend not in _ANN_CAPABLE_BACKENDS:
            raise ValueError(
                f"--ann-backend {requested_ann_backend} with --backend hybrid requires "
                "pipeline_args.dense_backend to be one of: " + ", ".join(sorted(_ANN_CAPABLE_BACKENDS))
            )
        out["dense_args"] = dense_args
        return out, requested_ann_backend

    if requested_ann_backend == _ANN_BACKEND_NONE:
        return out, _ANN_BACKEND_NONE
    if backend not in _ANN_CAPABLE_BACKENDS:
        raise ValueError(
            f"--ann-backend {requested_ann_backend} is supported only for pooled dense backends, got {backend!r}."
        )
    out["ann_backend"] = requested_ann_backend
    return out, requested_ann_backend


def _apply_adapter_overrides(
    overrides: Dict[str, Any],
    *,
    backend: str,
    backend_adapter: str,
) -> Tuple[Dict[str, Any], str]:
    """
    Fold ``--backend-adapter`` into the backend overrides channel.

    The dedicated CLI flag is the only user-facing way to select an adapter;
    a ``backend_adapter`` key in ``--pipeline-args`` is rejected so the two
    sources can never disagree. Internally the value still rides the
    overrides dict (the pipeline constructors forward it to ``init_backend``
    untouched), and it is injected only for non-``hf`` adapters so the
    default path's overrides (and therefore its init_info / trace config
    hashes) stay byte-identical. Also validates the (backend, adapter) pair
    up front so unsupported combos fail before the dataset loads. Must run
    AFTER ``_apply_ann_overrides`` so the ANN-compatibility check sees the
    resolved ``ann_backend`` key.
    """
    out = dict(overrides or {})
    if "backend_adapter" in out:
        raise ValueError("backend_adapter is not a valid --pipeline-args key.")
    effective = str(backend_adapter or "hf").strip().lower()
    if effective not in VALID_BACKEND_ADAPTERS:
        raise ValueError(
            f"Invalid --backend-adapter {effective!r}. Must be one of: {', '.join(sorted(VALID_BACKEND_ADAPTERS))}."
        )

    validate_backend_adapter(backend, effective)

    if effective == "nim-openai" and str(out.get("ann_backend", _ANN_BACKEND_NONE)) != _ANN_BACKEND_NONE:
        raise ValueError(
            f"--ann-backend {out['ann_backend']!r} requires a local adapter ('hf' or 'vllm'); "
            f"it cannot be combined with backend_adapter {effective!r} (ANN indexing "
            "runs inside the local dense retriever)."
        )

    if effective != "hf":
        out["backend_adapter"] = effective
    return out, effective


@app.command("smoke-dataset")
def smoke_dataset(
    dataset_name: Annotated[str, typer.Option(help="Dataset name, e.g. 'trqa/wiki1' or 'browsecomp_plus'")],
    split: Annotated[str, typer.Option(help="Dataset split")] = "test",
    language: Annotated[Optional[str], typer.Option(help="Language filter")] = "english",
):
    """Print the first query/qrels/doc for a dataset split."""
    try:
        query_ids, queries, corpus_ids, corpus_images, corpus_texts, qrels, _query_languages, _excluded = (
            load_benchmark_dataset(dataset_name=dataset_name, split=split, language=language)
        )
    except Exception as e:
        print(f"\nError loading dataset: {e}\n")
        raise typer.Exit(code=1)

    if not query_ids:
        print("No queries found.")
        raise typer.Exit(code=1)
    qid = str(query_ids[0])
    first_doc_id = str(corpus_ids[0]) if corpus_ids else ""
    first_doc_text = str(corpus_texts[0]) if corpus_texts else ""
    num_docs = len(corpus_ids)

    payload = {
        "dataset": dataset_name,
        "split": split,
        "num_queries": len(query_ids),
        "num_corpus_docs": num_docs,
        "first_query_id": qid,
        "first_query_text": queries[0],
        "qrels_for_first_query": qrels.get(qid, {}),
        "first_doc_id": first_doc_id,
        "first_doc_text_first_200_chars": first_doc_text[:200],
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))


@app.command("dense-retrieval")
def dense_retrieval(
    dataset_name: Annotated[str, typer.Option(help="Dataset name (e.g. 'bright/biology', 'vidore/vidore_v3_hr')")],
    backend: Annotated[str, typer.Option(help=_backend_help)],
    backend_adapter: Annotated[str, typer.Option("--backend-adapter", help=_backend_adapter_help)] = "hf",
    top_k: Annotated[int, typer.Option(help="Number of results per query")] = 100,
    language: Annotated[Optional[str], typer.Option(help="Language filter (e.g. 'english')")] = None,
    split: Annotated[str, typer.Option(help="Dataset split")] = "test",
    query_ids_selector: Annotated[
        Optional[str],
        typer.Option("--query-ids", help="Query-id selector, e.g. '0-99,120'"),
    ] = None,
    num_queries: Annotated[
        Optional[int],
        typer.Option(
            "--num-queries",
            help="Randomly sample N queries from the dataset. Mutually exclusive with --query-ids.",
        ),
    ] = None,
    seed: Annotated[
        int,
        typer.Option("--seed", help="Seed for query sampling and Qwen3 vLLM reranking."),
    ] = 42,
    output_file: Annotated[Optional[str], typer.Option(help="Path to save results JSON")] = None,
    trace_run_name: Annotated[Optional[str], typer.Option(help="Trace subdirectory name")] = None,
    traces_dir: Annotated[str, typer.Option(help="Traces root directory")] = "traces",
    show_dataset_info: Annotated[bool, typer.Option(help="Show dataset info")] = True,
    pipeline_args: Annotated[
        Optional[str],
        typer.Option(help="JSON string of additional backend overrides"),
    ] = None,
    reranker_backend: Annotated[
        Optional[str],
        typer.Option(help=_reranker_help + ". Omit to disable reranking."),
    ] = None,
    rerank_depth: Annotated[
        int,
        typer.Option(help="How many retriever candidates to rerank per query"),
    ] = 100,
    reranker_args: Annotated[
        Optional[str],
        typer.Option(
            help=(
                "JSON string of reranker overrides (e.g. max_length/batch_size). "
                "Qwen3 rerankers always use vLLM; vLLM kwargs such as tensor_parallel_size "
                "or gpu_memory_utilization can be included here."
            )
        ),
    ] = None,
    retriever_device: Annotated[
        str,
        typer.Option(
            help=(
                "CUDA device for the first-stage retriever (e.g. 'cuda', 'cuda:0'). "
                "Use a different device than --reranker-device to run the two stages on separate GPUs."
            ),
        ),
    ] = "cuda",
    reranker_device: Annotated[
        str,
        typer.Option(
            help=(
                "CUDA device for the cross-encoder reranker (e.g. 'cuda:1'). Defaults to --retriever-device when empty."
            ),
        ),
    ] = "",
    cache_only: Annotated[
        bool, typer.Option("--cache-only", help="Only build corpus embedding cache, skip evaluation")
    ] = False,
    trec_output: Annotated[
        bool,
        typer.Option("--trec-output/--no-trec-output", help="Write .trec.run and .qrels files next to results JSON"),
    ] = True,
    ann_backend: Annotated[
        str,
        typer.Option("--ann-backend", help="ANN backend for pooled dense search: none or faiss"),
    ] = _ANN_BACKEND_NONE,
):
    """
    Evaluate a dense retrieval backend on a dataset.

    Examples:

        retrieval-bench evaluate dense-retrieval \\
            --dataset-name bright/biology \\
            --backend llama-nv-embed-reasoning-3b

        retrieval-bench evaluate dense-retrieval \\
            --dataset-name vidore/vidore_v3_hr \\
            --backend llama-nemotron-embed-vl-1b-v2 \\
            --language english

        retrieval-bench evaluate dense-retrieval \\
            --dataset-name bright/biology \\
            --backend qwen3-embedding-4b \\
            --reranker-backend qwen3-reranker-4b \\
            --rerank-depth 100
    """
    if backend not in VALID_BACKENDS:
        print(f"\nUnknown backend: {backend!r}")
        print(f"Must be one of: {', '.join(sorted(VALID_BACKENDS))}")
        raise typer.Exit(code=1)

    if reranker_backend is not None and reranker_backend not in VALID_RERANKERS:
        print(f"\nUnknown reranker backend: {reranker_backend!r}")
        print(f"Must be one of: {', '.join(sorted(VALID_RERANKERS))}")
        raise typer.Exit(code=1)

    if query_ids_selector and num_queries is not None:
        print("\n--query-ids and --num-queries are mutually exclusive.\n")
        raise typer.Exit(code=1)

    overrides: Dict[str, Any] = {}
    if pipeline_args:
        try:
            overrides = json.loads(pipeline_args)
        except json.JSONDecodeError as e:
            print(f"\nError parsing --pipeline-args: {e}\n")
            raise typer.Exit(code=1)

    reranker_overrides: Dict[str, Any] = {}
    if reranker_args:
        try:
            reranker_overrides = json.loads(reranker_args)
        except json.JSONDecodeError as e:
            print(f"\nError parsing --reranker-args: {e}\n")
            raise typer.Exit(code=1)
        if not isinstance(reranker_overrides, dict):
            print(f"\n--reranker-args must be a JSON object, got {type(reranker_overrides).__name__}\n")
            raise typer.Exit(code=1)
    _set_qwen_reranker_seed_from_evaluation(reranker_backend, reranker_overrides, seed)

    effective_reranker_device = reranker_device or retriever_device
    try:
        overrides, ann_backend_for_output = _apply_ann_overrides(
            overrides,
            backend=backend,
            ann_backend=ann_backend,
        )
    except ValueError as e:
        print(f"\nError configuring ANN backend: {e}\n")
        raise typer.Exit(code=1)

    try:
        overrides, backend_adapter_for_output = _apply_adapter_overrides(
            overrides,
            backend=backend,
            backend_adapter=backend_adapter,
        )
    except ValueError as e:
        print(f"\nError configuring backend adapter: {e}\n")
        raise typer.Exit(code=1)

    from retrieval_bench.pipelines.dense import DenseRetrievalPipeline

    pipeline = DenseRetrievalPipeline(
        backend=backend,
        top_k=top_k,
        reranker_backend=reranker_backend,
        rerank_depth=rerank_depth,
        reranker_args=reranker_overrides or None,
        retriever_device=retriever_device,
        reranker_device=effective_reranker_device,
        **overrides,
    )

    _run_evaluation(
        pipeline=pipeline,
        dataset_name=dataset_name,
        split=split,
        language=language,
        query_ids_selector=query_ids_selector,
        num_queries=num_queries,
        seed=seed,
        trace_run_name=trace_run_name,
        traces_dir=traces_dir,
        output_file=output_file,
        show_dataset_info=show_dataset_info,
        pipeline_label=f"dense-retrieval/{backend}",
        pipeline_args_for_output={
            "backend": backend,
            "backend_adapter": backend_adapter_for_output,
            "top_k": top_k,
            "reranker_backend": reranker_backend,
            "rerank_depth": rerank_depth,
            "reranker_args": reranker_overrides or None,
            "retriever_device": retriever_device,
            "reranker_device": effective_reranker_device,
            "ann_backend": ann_backend_for_output,
            **overrides,
        },
        cache_only=cache_only,
        trec_output=trec_output,
    )


@app.command("agentic-retrieval")
def agentic_retrieval(
    dataset_name: Annotated[str, typer.Option(help="Dataset name (e.g. 'bright/biology', 'vidore/vidore_v3_hr')")],
    backend: Annotated[str, typer.Option(help=_backend_help)],
    llm_model: Annotated[str, typer.Option(help="LLM model identifier (e.g. 'gpt-4o', 'openai/my-model')")],
    backend_adapter: Annotated[str, typer.Option("--backend-adapter", help=_backend_adapter_help)] = "hf",
    num_concurrent: Annotated[int, typer.Option(help="Number of concurrent agent queries")] = 1,
    reasoning_effort: Annotated[str, typer.Option(help="Reasoning effort level")] = "high",
    target_top_k: Annotated[int, typer.Option(help="Target number of final results per query")] = 10,
    retriever_top_k: Annotated[int, typer.Option(help="Retriever top-k (overrides default 500)")] = 500,
    language: Annotated[Optional[str], typer.Option(help="Language filter (e.g. 'english')")] = None,
    split: Annotated[str, typer.Option(help="Dataset split")] = "test",
    query_ids_selector: Annotated[
        Optional[str],
        typer.Option("--query-ids", help="Query-id selector, e.g. '0-99,120'"),
    ] = None,
    num_queries: Annotated[
        Optional[int],
        typer.Option(
            "--num-queries",
            help="Randomly sample N queries from the dataset. Mutually exclusive with --query-ids.",
        ),
    ] = None,
    seed: Annotated[
        int,
        typer.Option("--seed", help="Seed for query sampling and Qwen3 vLLM reranking."),
    ] = 42,
    output_file: Annotated[Optional[str], typer.Option(help="Path to save results JSON")] = None,
    trace_run_name: Annotated[Optional[str], typer.Option(help="Trace subdirectory name")] = None,
    traces_dir: Annotated[str, typer.Option(help="Traces root directory")] = "traces",
    show_dataset_info: Annotated[bool, typer.Option(help="Show dataset info")] = True,
    pipeline_args: Annotated[
        Optional[str],
        typer.Option(help="JSON string of additional overrides (backend and agent)"),
    ] = None,
    reranker_backend: Annotated[
        Optional[str],
        typer.Option(help=_reranker_help + ". Omit to disable reranking."),
    ] = None,
    rerank_depth: Annotated[
        int,
        typer.Option(help="How many retriever candidates to rerank per retrieve tool call"),
    ] = 100,
    reranker_args: Annotated[
        Optional[str],
        typer.Option(
            help=(
                "JSON string of reranker overrides (for example batch_size or max_length). "
                "Qwen3 rerankers always use vLLM."
            )
        ),
    ] = None,
    max_passage_tokens: Annotated[
        Optional[int],
        typer.Option(
            "--max-passage-tokens",
            help=(
                "Per-passage token budget applied before reranking and before agent LLM consumption. "
                "Set 0 or omit to keep full passage text. Reranker prompt length is separate and "
                "is configured through --reranker-args max_length."
            ),
        ),
    ] = None,
    retriever_device: Annotated[
        str,
        typer.Option(
            help=(
                "CUDA device for the first-stage retriever (e.g. 'cuda', 'cuda:0'). "
                "Use a different device than --reranker-device to run the two stages on separate GPUs."
            ),
        ),
    ] = "cuda",
    reranker_device: Annotated[
        str,
        typer.Option(
            help=(
                "CUDA device for the cross-encoder reranker (e.g. 'cuda:1'). Defaults to --retriever-device when empty."
            ),
        ),
    ] = "",
    ann_backend: Annotated[
        str,
        typer.Option("--ann-backend", help="ANN backend for pooled dense search: none or faiss"),
    ] = _ANN_BACKEND_NONE,
    disable_think: Annotated[
        bool,
        typer.Option(
            "--disable-think/--enable-think",
            help="Disable the redundant think tool on both the main retrieve agent and selection sub-agent.",
        ),
    ] = False,
    enable_keyword_search: Annotated[
        bool,
        typer.Option(
            "--enable-keyword-search/--disable-keyword-search",
            help="Expose a second LLM-facing keyword_search tool backed by BM25 lexical retrieval.",
        ),
    ] = False,
    keyword_search_args: Annotated[
        Optional[str],
        typer.Option(
            "--keyword-search-args",
            help='JSON string of BM25 overrides for keyword_search, e.g. \'{"k1": 0.9, "b": 0.4}\'.',
        ),
    ] = None,
    retriever_context_mode: Annotated[
        str,
        typer.Option(
            "--retriever-context-mode",
            help="Retriever context mode: none or reasoning.",
        ),
    ] = "none",
    retriever_context_instruction: Annotated[
        Optional[str],
        typer.Option("--retriever-context-instruction", help="Override the retriever Instruct line."),
    ] = None,
    retriever_context_body_template: Annotated[
        Optional[str],
        typer.Option(
            "--retriever-context-body-template",
            help="Override the retriever query body template. Supports {query} and {reasoning}.",
        ),
    ] = None,
    retriever_empty_reasoning_policy: Annotated[
        str,
        typer.Option(
            "--retriever-empty-reasoning-policy",
            help="How to handle missing reasoning context: substitute or skip.",
        ),
    ] = "substitute",
    retriever_empty_reasoning_placeholder: Annotated[
        str,
        typer.Option("--retriever-empty-reasoning-placeholder", help="Placeholder used for missing reasoning."),
    ] = "Empty",
    reranker_context_mode: Annotated[
        str,
        typer.Option(
            "--reranker-context-mode",
            help="Reranker context mode: none, reasoning, global_query, or both.",
        ),
    ] = "none",
    reranker_context_instruction: Annotated[
        Optional[str],
        typer.Option("--reranker-context-instruction", help="Override the reranker Instruct line."),
    ] = None,
    reranker_context_body_template: Annotated[
        Optional[str],
        typer.Option(
            "--reranker-context-body-template",
            help="Override the reranker query body template. Supports {query}, {reasoning}, {global_query}.",
        ),
    ] = None,
    reranker_empty_reasoning_policy: Annotated[
        str,
        typer.Option(
            "--reranker-empty-reasoning-policy",
            help="How to handle missing reranker reasoning context: substitute or skip.",
        ),
    ] = "substitute",
    reranker_empty_reasoning_placeholder: Annotated[
        str,
        typer.Option("--reranker-empty-reasoning-placeholder", help="Placeholder used for missing reranker reasoning."),
    ] = "Empty",
    reranker_empty_global_query_placeholder: Annotated[
        str,
        typer.Option(
            "--reranker-empty-global-query-placeholder",
            help="Placeholder used for missing reranker global query.",
        ),
    ] = "",
    trec_output: Annotated[
        bool,
        typer.Option("--trec-output/--no-trec-output", help="Write .trec.run and .qrels files next to results JSON"),
    ] = True,
    evaluate_answers: Annotated[
        bool,
        typer.Option(
            "--evaluate-answers/--no-evaluate-answers",
            help=(
                "Evaluate generated answers with an LLM judge. Requires answer mode "
                '(--pipeline-args \'{"agent_mode": "answer"}\') so the agent produces answers.'
            ),
        ),
    ] = False,
    answer_judge_model: Annotated[
        Optional[str],
        typer.Option(help="LLM judge model identifier for --evaluate-answers"),
    ] = None,
    answer_judge_kwargs: Annotated[
        Optional[str],
        typer.Option(help="JSON object of additional LLM judge kwargs for --evaluate-answers"),
    ] = None,
    answer_judge_concurrency: Annotated[
        Optional[int],
        typer.Option(
            help="Max concurrent LLM judge requests for --evaluate-answers (default: inherit --num-concurrent)"
        ),
    ] = None,
):
    """
    Evaluate an agentic retrieval pipeline (dense retrieval + LLM agent).

    Examples:

        retrieval-bench evaluate agentic-retrieval \\
            --dataset-name bright/biology \\
            --backend llama-nv-embed-reasoning-3b \\
            --llm-model your-llm-model \\
            --num-concurrent 10

        retrieval-bench evaluate agentic-retrieval \\
            --dataset-name vidore/vidore_v3_hr \\
            --backend llama-nemotron-embed-vl-1b-v2 \\
            --llm-model your-llm-model
    """
    if backend not in VALID_BACKENDS:
        print(f"\nUnknown backend: {backend!r}")
        print(f"Must be one of: {', '.join(sorted(VALID_BACKENDS))}")
        raise typer.Exit(code=1)

    if reranker_backend is not None and reranker_backend not in VALID_RERANKERS:
        print(f"\nUnknown reranker backend: {reranker_backend!r}")
        print(f"Must be one of: {', '.join(sorted(VALID_RERANKERS))}")
        raise typer.Exit(code=1)

    if query_ids_selector and num_queries is not None:
        print("\n--query-ids and --num-queries are mutually exclusive.\n")
        raise typer.Exit(code=1)

    overrides: Dict[str, Any] = {}
    if pipeline_args:
        try:
            overrides = json.loads(pipeline_args)
        except json.JSONDecodeError as e:
            print(f"\nError parsing --pipeline-args: {e}\n")
            raise typer.Exit(code=1)

    parsed_answer_judge_kwargs: Optional[Dict[str, Any]] = None
    if answer_judge_kwargs:
        try:
            parsed = json.loads(answer_judge_kwargs)
        except json.JSONDecodeError as e:
            print(f"\nError parsing --answer-judge-kwargs: {e}\n")
            raise typer.Exit(code=1)
        if not isinstance(parsed, dict):
            print("\nError parsing --answer-judge-kwargs: expected a JSON object.\n")
            raise typer.Exit(code=1)
        parsed_answer_judge_kwargs = parsed

    if not evaluate_answers and (
        answer_judge_model is not None or parsed_answer_judge_kwargs is not None or answer_judge_concurrency is not None
    ):
        print(
            "\nError: --answer-judge-model/--answer-judge-kwargs/--answer-judge-concurrency "
            "require --evaluate-answers.\n"
        )
        raise typer.Exit(code=1)

    if evaluate_answers and str(overrides.get("agent_mode", "select")) != "answer":
        # Without answer mode the agent never produces a generated answer, so the
        # evaluator would re-run every query on every invocation (traces stay
        # answer-less) and judge everything as missing_generated_answer.
        print('\nError: --evaluate-answers requires answer mode. Pass --pipeline-args \'{"agent_mode": "answer"}\'.\n')
        raise typer.Exit(code=1)

    reranker_overrides: Dict[str, Any] = {}
    if reranker_args:
        try:
            reranker_overrides = json.loads(reranker_args)
        except json.JSONDecodeError as e:
            print(f"\nError parsing --reranker-args: {e}\n")
            raise typer.Exit(code=1)
        if not isinstance(reranker_overrides, dict):
            print(f"\n--reranker-args must be a JSON object, got {type(reranker_overrides).__name__}\n")
            raise typer.Exit(code=1)
    _set_qwen_reranker_seed_from_evaluation(reranker_backend, reranker_overrides, seed)

    if max_passage_tokens is not None and max_passage_tokens < 0:
        print(f"\n--max-passage-tokens must be >= 0; got {max_passage_tokens}\n")
        raise typer.Exit(code=1)

    effective_reranker_device = reranker_device or retriever_device
    try:
        overrides, ann_backend_for_output = _apply_ann_overrides(
            overrides,
            backend=backend,
            ann_backend=ann_backend,
        )
    except ValueError as e:
        print(f"\nError configuring ANN backend: {e}\n")
        raise typer.Exit(code=1)

    try:
        overrides, backend_adapter_for_output = _apply_adapter_overrides(
            overrides,
            backend=backend,
            backend_adapter=backend_adapter,
        )
    except ValueError as e:
        print(f"\nError configuring backend adapter: {e}\n")
        raise typer.Exit(code=1)

    effective_disable_think = bool(disable_think) or bool(overrides.pop("disable_think", False))

    keyword_overrides: Dict[str, Any] = {}
    if keyword_search_args:
        try:
            keyword_overrides = json.loads(keyword_search_args)
        except json.JSONDecodeError as e:
            print(f"\nError parsing --keyword-search-args: {e}\n")
            raise typer.Exit(code=1)
        if not isinstance(keyword_overrides, dict):
            print(f"\n--keyword-search-args must be a JSON object, got {type(keyword_overrides).__name__}\n")
            raise typer.Exit(code=1)

    effective_enable_keyword_search = bool(enable_keyword_search) or bool(overrides.pop("enable_keyword_search", False))
    if "keyword_search_args" in overrides and not keyword_overrides:
        override_keyword_args = overrides.pop("keyword_search_args", None)
        if isinstance(override_keyword_args, dict):
            keyword_overrides = dict(override_keyword_args)
        else:
            overrides["keyword_search_args"] = override_keyword_args

    if effective_enable_keyword_search and backend == "hybrid":
        typer.secho(
            f"ERROR: --enable-keyword-search is incompatible with --backend {backend!r}; "
            "hybrid already includes BM25 as part of the primary retrieve tool. "
            "You cannot use BM25 both inside hybrid and as a separate keyword_search tool.",
            fg=typer.colors.RED,
            bold=True,
            err=True,
        )
        raise typer.Exit(code=1)

    if backend == "bm25":
        effective_enable_keyword_search = True
        for key, value in keyword_overrides.items():
            overrides[key] = value
        keyword_overrides = {}

    from retrieval_bench.pipelines.agentic import AgenticRetrievalPipeline

    pipeline = AgenticRetrievalPipeline(
        backend=backend,
        retriever_top_k=retriever_top_k,
        num_concurrent=num_concurrent,
        llm_model=llm_model,
        reasoning_effort=reasoning_effort,
        target_top_k=target_top_k,
        reranker_backend=reranker_backend,
        rerank_depth=rerank_depth,
        reranker_args=reranker_overrides or None,
        max_passage_tokens=max_passage_tokens,
        retriever_device=retriever_device,
        reranker_device=effective_reranker_device,
        disable_think=effective_disable_think,
        retriever_context_mode=retriever_context_mode,
        retriever_context_instruction=retriever_context_instruction,
        retriever_context_body_template=retriever_context_body_template,
        retriever_empty_reasoning_policy=retriever_empty_reasoning_policy,
        retriever_empty_reasoning_placeholder=retriever_empty_reasoning_placeholder,
        reranker_context_mode=reranker_context_mode,
        reranker_context_instruction=reranker_context_instruction,
        reranker_context_body_template=reranker_context_body_template,
        reranker_empty_reasoning_policy=reranker_empty_reasoning_policy,
        reranker_empty_reasoning_placeholder=reranker_empty_reasoning_placeholder,
        reranker_empty_global_query_placeholder=reranker_empty_global_query_placeholder,
        enable_keyword_search=effective_enable_keyword_search,
        keyword_search_args=keyword_overrides or None,
        **overrides,
    )

    pipeline_args_for_output: Dict[str, Any] = {
        "backend": backend,
        "backend_adapter": backend_adapter_for_output,
        "llm_model": llm_model,
        "num_concurrent": num_concurrent,
        "reasoning_effort": reasoning_effort,
        "target_top_k": target_top_k,
        "retriever_top_k": retriever_top_k,
        "reranker_backend": reranker_backend,
        "rerank_depth": rerank_depth,
        "reranker_args": reranker_overrides or None,
        "max_passage_tokens": max_passage_tokens,
        "retriever_device": retriever_device,
        "reranker_device": effective_reranker_device,
        "ann_backend": ann_backend_for_output,
        "disable_think": effective_disable_think,
        "retriever_context_mode": retriever_context_mode,
        "retriever_context_instruction": retriever_context_instruction,
        "retriever_context_body_template": retriever_context_body_template,
        "retriever_empty_reasoning_policy": retriever_empty_reasoning_policy,
        "retriever_empty_reasoning_placeholder": retriever_empty_reasoning_placeholder,
        "reranker_context_mode": reranker_context_mode,
        "reranker_context_instruction": reranker_context_instruction,
        "reranker_context_body_template": reranker_context_body_template,
        "reranker_empty_reasoning_policy": reranker_empty_reasoning_policy,
        "reranker_empty_reasoning_placeholder": reranker_empty_reasoning_placeholder,
        "reranker_empty_global_query_placeholder": reranker_empty_global_query_placeholder,
        "enable_keyword_search": effective_enable_keyword_search,
        "keyword_search_args": (keyword_overrides or None) if effective_enable_keyword_search else None,
        **overrides,
    }

    _run_evaluation(
        pipeline=pipeline,
        dataset_name=dataset_name,
        split=split,
        language=language,
        query_ids_selector=query_ids_selector,
        num_queries=num_queries,
        seed=seed,
        trace_run_name=trace_run_name,
        traces_dir=traces_dir,
        output_file=output_file,
        show_dataset_info=show_dataset_info,
        pipeline_label=f"agentic-retrieval/{backend}",
        pipeline_args_for_output=pipeline_args_for_output,
        trec_output=trec_output,
        evaluate_answers=evaluate_answers,
        answer_judge_model=answer_judge_model,
        answer_judge_kwargs=parsed_answer_judge_kwargs,
        answer_judge_concurrency=answer_judge_concurrency,
    )


@app.command("cache-corpus")
def cache_corpus(
    dataset_name: Annotated[str, typer.Option(help="Dataset name (e.g. 'trqa/wiki1', 'browsecomp_plus/gold')")],
    backend: Annotated[str, typer.Option(help=_backend_help)],
    backend_adapter: Annotated[str, typer.Option("--backend-adapter", help=_backend_adapter_help)] = "hf",
    split: Annotated[str, typer.Option(help="Dataset split")] = "test",
    language: Annotated[Optional[str], typer.Option(help="Language filter (e.g. 'english')")] = None,
    pipeline_args: Annotated[
        Optional[str],
        typer.Option(help="JSON string of backend overrides"),
    ] = None,
    retriever_device: Annotated[
        str,
        typer.Option(help="CUDA device for retriever (e.g. 'cuda', 'cuda:0')"),
    ] = "cuda",
    show_dataset_info: Annotated[bool, typer.Option(help="Show dataset info")] = False,
    ann_backend: Annotated[
        str,
        typer.Option("--ann-backend", help="ANN backend for pooled dense search: none or faiss"),
    ] = _ANN_BACKEND_NONE,
):
    """
    Build and persist corpus embeddings/indexes, then exit without running query evaluation.

    This is intended for expensive corpus-indexing jobs (e.g. TRQA wiki_partial) and
    supports torchrun-style multi-rank env vars (RANK/WORLD_SIZE), which are
    forwarded to dense retriever backends via backend overrides.
    """
    if backend not in VALID_BACKENDS:
        print(f"\nUnknown backend: {backend!r}")
        print(f"Must be one of: {', '.join(sorted(VALID_BACKENDS))}")
        raise typer.Exit(code=1)

    overrides: Dict[str, Any] = {}
    if pipeline_args:
        try:
            overrides = json.loads(pipeline_args)
        except json.JSONDecodeError as e:
            print(f"\nError parsing --pipeline-args: {e}\n")
            raise typer.Exit(code=1)
    try:
        overrides, ann_backend_for_output = _apply_ann_overrides(
            overrides,
            backend=backend,
            ann_backend=ann_backend,
        )
    except ValueError as e:
        print(f"\nError configuring ANN backend: {e}\n")
        raise typer.Exit(code=1)

    try:
        overrides, backend_adapter_for_output = _apply_adapter_overrides(
            overrides,
            backend=backend,
            backend_adapter=backend_adapter,
        )
    except ValueError as e:
        print(f"\nError configuring backend adapter: {e}\n")
        raise typer.Exit(code=1)

    effective_retriever_device = retriever_device
    if backend_requires_cuda(backend, overrides):
        try:
            effective_world_size = int(overrides.get("embedding_world_size", os.environ.get("WORLD_SIZE", 1)))
        except (TypeError, ValueError):
            effective_world_size = 1
        try:
            effective_retriever_device = resolve_local_rank_cuda_device(
                retriever_device,
                embedding_world_size=effective_world_size,
            )
        except ValueError as e:
            print(f"\nError resolving retriever device: {e}\n")
            raise typer.Exit(code=1)

    from retrieval_bench.pipelines.dense import DenseRetrievalPipeline

    pipeline = DenseRetrievalPipeline(
        backend=backend,
        top_k=100,
        retriever_device=effective_retriever_device,
        **overrides,
    )

    pipeline_args_for_output: Dict[str, Any] = {
        "backend": backend,
        "backend_adapter": backend_adapter_for_output,
        "retriever_device": effective_retriever_device,
        "ann_backend": ann_backend_for_output,
        **overrides,
    }

    _run_evaluation(
        pipeline=pipeline,
        dataset_name=dataset_name,
        split=split,
        language=language,
        query_ids_selector=None,
        trace_run_name=None,
        traces_dir="traces",
        output_file=None,
        show_dataset_info=show_dataset_info,
        pipeline_label=f"cache-corpus/{backend}",
        pipeline_args_for_output=pipeline_args_for_output,
        cache_only=True,
        trec_output=False,
    )
