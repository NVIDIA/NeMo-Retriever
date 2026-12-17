# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Core evaluation orchestration using pytrec_eval.
"""

import asyncio
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pytrec_eval
from tqdm import tqdm
from vidore_benchmark.pipeline_evaluation.base_pipeline import BasePipeline

from retrieval_bench.pipeline_evaluation.llm_judge import aevaluate_answer_generation, build_judge_config
from retrieval_bench.pipeline_evaluation.tracing import (
    TRACE_SCHEMA_VERSION,
    build_trace_output_config_base,
    build_trace_output_config_for_query,
    dataset_trace_dir,
    default_trace_run_name,
    extract_run_and_time_ms,
    extract_valid_run_and_time_ms,
    load_trace_file,
    stable_config_hash,
    trace_path,
    write_trace_file,
)
from retrieval_bench.usage_utils import deep_merge_usage_breakdown, merge_reranker_token_usage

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

_TOKEN_USAGE_INCOMPLETE_WARNING = (
    "LLM usage breakdown was not aggregated because some evaluated LLM traces do not contain "
    "token_usage. Rebuild the missing traces with current tracing before reporting usage totals."
)


def _qid_sort_key(qid: str):
    return (0, int(qid)) if qid.isdigit() else (1, qid)


def _looks_like_llm_pipeline_trace(pipeline_trace: Dict[str, Any]) -> bool:
    return any(key in pipeline_trace for key in _LLM_TRACE_MARKER_KEYS)


def _is_nested_token_usage(value: Any) -> bool:
    if not isinstance(value, dict) or not value:
        return False
    return all(
        isinstance(agent_name, str) and bool(agent_name) and isinstance(agent_usage, dict) and bool(agent_usage)
        for agent_name, agent_usage in value.items()
    )


def _normalize_answer_evaluation(raw_eval: Dict[str, Any]) -> Dict[str, Any]:
    if not isinstance(raw_eval, dict):
        raise ValueError(f"LLM judge must return a dict, got {type(raw_eval)}")
    answer_acc = raw_eval.get("answer_acc", None)
    if not isinstance(answer_acc, (int, float)):
        raise ValueError("LLM judge result must include numeric 'answer_acc'.")
    answer_acc = float(answer_acc)
    if answer_acc < 0.0 or answer_acc > 1.0:
        raise ValueError(f"LLM judge 'answer_acc' must be in [0, 1], got {answer_acc}.")
    out = dict(raw_eval)
    out["answer_acc"] = answer_acc
    return out


def _run_answer_judges_concurrently(
    *,
    judge_jobs: List[Tuple[str, str, str, str]],
    dataset_name: str,
    judge_model: str,
    judge_kwargs: Dict[str, Any],
    judge_config: Dict[str, Any],
    concurrency: int,
) -> Dict[str, Tuple[Dict[str, Any], str]]:
    """Judge a batch of answers concurrently with the async LLM judge.

    Each job is a ``(query_id, query, generated_answer, ground_truth_answer)``
    tuple. Judge calls run concurrently, bounded by ``concurrency`` in-flight
    requests via a shared semaphore.

    Returns ``{query_id: (answer_eval, outcome)}`` where ``outcome`` is
    ``"judged"`` or ``"judge_error"``. The caller tallies summary counters in
    query order so per-run summaries stay deterministic regardless of the order
    in which judge calls complete.
    """

    async def _judge_one(
        qid: str, query_text: str, generated_answer: str, ground_truth_answer: str, sem: asyncio.Semaphore
    ) -> Tuple[str, Dict[str, Any], str]:
        try:
            raw_answer_eval = await aevaluate_answer_generation(
                query_id=qid,
                query=query_text,
                generated_answer=generated_answer,
                ground_truth_answer=ground_truth_answer,
                dataset_name=dataset_name,
                judge_model=judge_model,
                judge_kwargs=dict(judge_kwargs),
                semaphore=sem,
            )
            if raw_answer_eval.get("status", None) == "judge_error":
                answer_eval = {
                    "answer_acc": 0.0,
                    "status": "judge_error",
                    "judge_error_type": "Internal",
                    "judge_error": raw_answer_eval.get("judge_error", "LLM judge returned status='judge_error'."),
                    "judge_model": judge_model,
                    "judge_config": dict(judge_config),
                    "judge_raw_output": raw_answer_eval,
                }
                outcome = "judge_error"
            else:
                answer_eval = _normalize_answer_evaluation(raw_answer_eval)
                answer_eval["status"] = answer_eval.get("status", "judged")
                if answer_eval.get("judge_model", None) is None:
                    answer_eval["judge_model"] = judge_model
                if not isinstance(answer_eval.get("judge_config", None), dict):
                    answer_eval["judge_config"] = dict(judge_config)
                outcome = "judged"
        except Exception as e:
            answer_eval = {
                "answer_acc": 0.0,
                "status": "judge_error",
                "judge_error_type": e.__class__.__name__,
                "judge_error": str(e),
                "judge_model": judge_model,
                "judge_config": dict(judge_config),
            }
            outcome = "judge_error"
        answer_eval["generated_answer"] = generated_answer
        answer_eval["ground_truth_answer"] = ground_truth_answer
        return qid, answer_eval, outcome

    async def _run_all() -> Dict[str, Tuple[Dict[str, Any], str]]:
        out: Dict[str, Tuple[Dict[str, Any], str]] = {}
        # Python 3.9 binds the semaphore to the event loop at construction.
        sem = asyncio.Semaphore(max(1, int(concurrency)))
        coros = [_judge_one(qid, q, gen, gt, sem) for (qid, q, gen, gt) in judge_jobs]
        with tqdm(total=len(coros), desc="Evaluate Answers") as pbar:
            for fut in asyncio.as_completed(coros):
                qid, answer_eval, outcome = await fut
                out[qid] = (answer_eval, outcome)
                pbar.update(1)
        return out

    return asyncio.run(_run_all())


def evaluate_retrieval(
    pipeline: BasePipeline,
    query_ids: List[str],
    queries: List[str],
    corpus_ids: List[str],
    corpus_images: List[Any],
    corpus_texts: List[str],
    qrels: Dict[str, Dict[str, int]],
    metrics: List[str] = None,
    track_time: bool = True,
    traces_dir: str = "traces",
    trace_run_name: Optional[str] = None,
    dataset_name: Optional[str] = None,
    split: str = "test",
    language: Optional[str] = None,
    query_ids_selector: Optional[str] = None,
    excluded_ids_by_query: Optional[Dict[str, List[str]]] = None,
    include_run: bool = False,
    additional_qrels: Optional[Dict[str, Dict[str, Dict[str, int]]]] = None,
    aggregate_only_additional: bool = False,
    query_answers: Optional[Dict[str, str]] = None,
    answer_judge_model: Optional[str] = None,
    answer_judge_kwargs: Optional[Dict[str, Any]] = None,
    answer_judge_concurrency: Optional[int] = None,
) -> Dict[str, Dict[str, float]]:
    """
    Evaluate a pipeline using pytrec_eval, with optional answer-generation judging.

    Args:
        pipeline: Instance of BasePipeline with user's pipeline logic
        query_ids: List of query identifiers
        queries: List of query texts
        corpus_ids: List of corpus item identifiers
        corpus_images: List of corpus images (PIL.Image objects)
        corpus_texts: List of corpus texts (markdown strings)
        qrels: Ground truth relevance judgments in pytrec_eval format
               {query_id: {doc_id: relevance_score}}
        metrics: List of metrics to calculate (default: ['ndcg_cut_10'])
        track_time: Whether to track retrieval time (default: True)
        traces_dir: Directory for per-query trace files (default: 'traces')
        trace_run_name: Name for this trace run. If None, auto-generated from pipeline class and model ID.
        dataset_name: Dataset identifier used for trace directory layout.
        split: Data split (default: 'test')
        language: Optional language filter passed through to traces.
        query_ids_selector: Optional selector string recorded in traces for provenance.
        excluded_ids_by_query: Per-query doc IDs to exclude from scored results (BRIGHT semantics).
        additional_qrels: Optional secondary qrels to score the same run against.
            Shape is ``{variant_name: {query_id: {doc_id: rel}}}`` (the dict
            returned by :func:`load_additional_qrels` for BrowseComp-Plus is
            already in this format). When provided, the function runs
            pytrec_eval once per variant against the same retrieval ``run``
            and attaches the per-query metric dicts under the
            ``_additional_qrels`` sentinel in the returned results.
        aggregate_only_additional: If True (paired with ``additional_qrels``),
            ``aggregate_results`` will emit ONLY the ``by_qrels`` block and
            drop the top-level ``overall``/``by_language`` block. This is the
            shape used by BCP one-shot runs, where ``gold`` and ``evidence``
            are first-class siblings and there is no meaningful "primary".
        query_answers: Ground truth answers in format ``{query_id: answer}``.
            When provided, generated answers (read from fresh per-query pipeline
            traces or cached trace files) are judged with the LLM judge and an
            ``answer_acc`` metric is added to every evaluated query.
        answer_judge_model: Optional LLM judge model identifier passed through to
            :mod:`retrieval_bench.pipeline_evaluation.llm_judge`.
        answer_judge_kwargs: Optional implementation-specific LLM judge kwargs.
        answer_judge_concurrency: Max number of concurrent in-flight LLM judge
            requests when evaluating answers. If None, inherits the pipeline's
            ``num_concurrent`` (falling back to 1 = sequential). Execution-only:
            it does not affect scores or the judge cache key.

    Returns:
        Dictionary of evaluation results per query:
        {
            'q1': {'ndcg_cut_10': 0.85, ...},
            'q2': {'ndcg_cut_10': 0.72, ...},
            ...
        }
        If track_time=True, also includes timing information in a special '_timing' key.
        If query_answers is provided, each evaluated query also includes 'answer_acc'.
    """
    if metrics is None:
        metrics = ["ndcg_cut_10"]

    wall_start = time.perf_counter() if track_time else None

    def _filtered_run_for_query(qid: str, run_q: Any) -> Any:
        if not isinstance(run_q, dict):
            return run_q
        if not isinstance(excluded_ids_by_query, dict):
            return run_q
        excluded = excluded_ids_by_query.get(str(qid), None)
        if not isinstance(excluded, list):
            return run_q
        out = dict(run_q)
        for did in set(str(x) for x in excluded):
            if did != "N/A":
                out.pop(did, None)
        return out

    def _optional_text(value: Any) -> Optional[str]:
        if value is None:
            return None
        if isinstance(value, str):
            return value
        return str(value)

    def _generated_answer_from_trace(trace_obj: Any) -> Optional[str]:
        if not isinstance(trace_obj, dict):
            return None
        answer = _optional_text(trace_obj.get("generated_answer", None))
        if answer is not None:
            return answer
        pipeline_trace = trace_obj.get("pipeline_trace", None)
        if isinstance(pipeline_trace, dict):
            return _optional_text(pipeline_trace.get("generated_answer", None))
        return None

    def _cached_answer_evaluation(
        trace_obj: Any,
        *,
        generated_answer: Optional[str],
        ground_truth_answer: Optional[str],
        judge_model: Optional[str],
        judge_config: Dict[str, Any],
    ) -> Optional[Dict[str, Any]]:
        if not isinstance(trace_obj, dict):
            return None
        answer_eval = trace_obj.get("answer_evaluation", None)
        if not isinstance(answer_eval, dict):
            return None
        # Only successfully judged results are reusable. Cached judge_error
        # placeholders (endpoint down/misconfigured, unparseable rating) must be
        # re-judged on the next run, and cached missing_* placeholders fall
        # through to the pass-1 branches that recompute them for free.
        if answer_eval.get("status", None) != "judged":
            return None
        answer_acc = answer_eval.get("answer_acc", None)
        if not isinstance(answer_acc, (int, float)):
            return None
        if answer_eval.get("generated_answer", None) != generated_answer:
            return None
        if answer_eval.get("ground_truth_answer", None) != ground_truth_answer:
            return None
        if answer_eval.get("judge_model", None) != judge_model:
            return None
        cached_judge_config = answer_eval.get("judge_config", None)
        if not isinstance(cached_judge_config, dict):
            return None
        if cached_judge_config != judge_config:
            return None
        out = dict(answer_eval)
        out["answer_acc"] = float(answer_acc)
        return out

    # Dataset context (for trace directory layout).
    dataset_name_eff = dataset_name or "unknown_dataset"
    dataset_dir = dataset_trace_dir(dataset_name_eff, split=split, language=language)

    # Indexing step must run BEFORE we resolve trace_run_name_eff, because some
    # backends (notably hybrid and bm25) only finalize ``pipeline.model_id`` to
    # the fully-qualified slug (e.g. ``hybrid__bm25__stemmer_<lang>__k1_..__b_..
    # __<dense_backend>__rrf_k_..``) inside ``init_backend(...)``, which is
    # called from ``pipeline.index()``. If we resolved the trace name first
    # we'd key traces by the bare ``model_id`` (``"hybrid"`` / ``"bm25"``),
    # silently colliding all hybrid (or all bm25) runs on the same dataset
    # into a single trace directory and breaking alignment with logs/results.
    start_time_indexing = time.time()
    pipeline.index(
        corpus_ids=corpus_ids,
        corpus_images=corpus_images,
        corpus_texts=corpus_texts,
        dataset_name=dataset_name_eff,
    )
    indexing_time = time.time() - start_time_indexing

    if indexing_time < 1e-5:
        indexing_time = 0.0

    # Trace run name: always enabled; default is
    # <pipeline_kind>__<retriever_short>[__rerank_<reranker_short>][__<llm_short>].
    # Resolved AFTER pipeline.index() so backends that finalize ``model_id``
    # during indexing produce the correct fully-qualified trace path.
    trace_run_name_eff = trace_run_name or default_trace_run_name(pipeline)

    # Build a quick lookup for query text by id.
    query_by_id: Dict[str, str] = {qid: q for qid, q in zip(query_ids, queries)}
    trace_output_config_base = build_trace_output_config_base(
        pipeline=pipeline,
        dataset=dataset_name_eff,
        dataset_dir=dataset_dir,
        split=split,
        language=language,
    )
    trace_output_config_base_hash = stable_config_hash(trace_output_config_base)
    trace_output_config_by_query: Dict[str, Dict[str, Any]] = {}
    trace_output_config_hash_by_query: Dict[str, str] = {}
    for qid in query_ids:
        qcfg = build_trace_output_config_for_query(
            base_config=trace_output_config_base,
            query_id=qid,
            query_text=query_by_id.get(qid, ""),
            excluded_ids=excluded_ids_by_query.get(str(qid)) if isinstance(excluded_ids_by_query, dict) else None,
        )
        trace_output_config_by_query[qid] = qcfg
        trace_output_config_hash_by_query[qid] = stable_config_hash(qcfg)

    # Load cached per-query runs/timing if present; otherwise schedule query for execution.
    cached_run: Dict[str, Dict[str, float]] = {}
    per_query_time_ms: Dict[str, float] = {}
    to_run_ids: List[str] = []
    to_run_queries: List[str] = []
    rejected_trace_config_count = 0
    trace_rejection_reasons: Dict[str, int] = defaultdict(int)

    for qid in query_ids:
        p = trace_path(traces_dir, trace_run_name_eff, dataset_dir, qid)
        trace_obj = load_trace_file(p)
        extracted = None
        if trace_obj is not None:
            extracted, reason = extract_valid_run_and_time_ms(
                trace_obj,
                expected_trace_output_config_hash=trace_output_config_hash_by_query[qid],
            )
            if reason is not None and extract_run_and_time_ms(trace_obj) is not None:
                rejected_trace_config_count += 1
                trace_rejection_reasons[reason] += 1
        # When answers are being judged, a retrieval-only trace (no generated
        # answer) is incomplete: re-run the query so an answer gets generated.
        if extracted is None or (query_answers is not None and _generated_answer_from_trace(trace_obj) is None):
            to_run_ids.append(qid)
            to_run_queries.append(query_by_id.get(qid, ""))
        else:
            run_q, t_ms = extracted
            cached_run[qid] = run_q
            per_query_time_ms[qid] = t_ms

    # Execute only the missing queries (if any) and always write traces for executed queries.
    executed_run: Dict[str, Dict[str, float]] = {}
    pipeline_infos: Optional[Dict[str, Any]] = None
    pipeline_infos_public: Optional[Dict[str, Any]] = None
    per_query_trace: Dict[str, Any] = {}
    executed_call_wall_ms: Optional[float] = None

    if to_run_ids:
        # Provide tracing context to pipelines that want to write per-query traces incrementally.
        setattr(
            pipeline,
            "tracing_context",
            {
                "traces_dir": traces_dir,
                "trace_run_name": trace_run_name_eff,
                "dataset": dataset_name_eff,
                "dataset_dir": dataset_dir,
                "split": split,
                "language": language,
                "query_ids_selector": query_ids_selector,
                "pipeline_class": pipeline.__class__.__name__,
                "model_id": getattr(pipeline, "model_id", None),
                "llm_model": getattr(pipeline, "llm_model", None),
                "trace_schema_version": TRACE_SCHEMA_VERSION,
                "trace_output_config_base": trace_output_config_base,
                "trace_output_config_base_hash": trace_output_config_base_hash,
                "trace_output_config_by_query": trace_output_config_by_query,
                "trace_output_config_hash_by_query": trace_output_config_hash_by_query,
            },
        )
        setattr(pipeline, "excluded_ids_by_query", excluded_ids_by_query)

        call_start = time.perf_counter() if track_time else None
        result = pipeline.search(query_ids=to_run_ids, queries=to_run_queries)
        if isinstance(result, tuple):
            executed_run, pipeline_infos = result
        else:
            executed_run, pipeline_infos = result, None
        if track_time and call_start is not None:
            executed_call_wall_ms = (time.perf_counter() - call_start) * 1000.0

        if not isinstance(executed_run, dict):
            raise ValueError(f"Pipeline must return a dict, got {type(executed_run)}")

        # Pull per-query timing from pipeline infos if provided, else fall back to equal-split wall time.
        provided_times: Dict[str, Any] = {}
        if isinstance(pipeline_infos, dict):
            provided_times = pipeline_infos.get("per_query_retrieval_time_milliseconds", {}) or {}

        fallback_ms = None
        if track_time and executed_call_wall_ms is not None and to_run_ids:
            fallback_ms = executed_call_wall_ms / len(to_run_ids)

        for qid in to_run_ids:
            t_ms = provided_times.get(qid, None) if isinstance(provided_times, dict) else None
            if isinstance(t_ms, (int, float)):
                per_query_time_ms[qid] = float(t_ms)
            elif fallback_ms is not None:
                per_query_time_ms[qid] = float(fallback_ms)

        if isinstance(pipeline_infos, dict):
            pqt = pipeline_infos.get("per_query_trace", None)
            if isinstance(pqt, dict):
                per_query_trace = pqt

        if isinstance(pipeline_infos, dict):
            pipeline_infos_public = dict(pipeline_infos)
            pipeline_infos_public.pop("per_query_trace", None)

            llm_error_query_ids: List[str] = []
            token_usage: Dict[str, Any] = {}
            any_usage = False
            reranker_total_token_usage: Optional[Dict[str, int]] = None
            _agg_trajectory_steps: List[int] = []
            _agg_llm_turns: List[int] = []
            _agg_retrieval_calls: List[int] = []
            _agg_keyword_search_calls: List[int] = []
            for qid in to_run_ids:
                extra = per_query_trace.get(qid, None)
                if isinstance(extra, dict) and isinstance(extra.get("llm_error", None), str):
                    llm_error_query_ids.append(qid)
                if isinstance(extra, dict):
                    usage_breakdown = extra.get("token_usage", None)
                    if _is_nested_token_usage(usage_breakdown):
                        deep_merge_usage_breakdown(token_usage, usage_breakdown)
                        any_usage = True
                    reranker_total_token_usage = merge_reranker_token_usage(
                        reranker_total_token_usage,
                        extra.get("reranker_token_usage", None),
                    )
                    for _key, _lst in [
                        ("trajectory_steps", _agg_trajectory_steps),
                        ("llm_turns", _agg_llm_turns),
                        ("retrieval_calls", _agg_retrieval_calls),
                        ("keyword_search_calls", _agg_keyword_search_calls),
                    ]:
                        v = extra.get(_key, None)
                        if isinstance(v, int):
                            _lst.append(v)
            pipeline_infos_public["llm_error_query_ids"] = llm_error_query_ids
            if any_usage:
                pipeline_infos_public["token_usage"] = token_usage
            if reranker_total_token_usage is not None:
                pipeline_infos_public["reranker_total_token_usage"] = reranker_total_token_usage
            if _agg_trajectory_steps:
                pipeline_infos_public["avg_trajectory_steps"] = sum(_agg_trajectory_steps) / len(_agg_trajectory_steps)
            if _agg_llm_turns:
                pipeline_infos_public["avg_llm_turns"] = sum(_agg_llm_turns) / len(_agg_llm_turns)
            if _agg_retrieval_calls:
                pipeline_infos_public["avg_retrieval_calls"] = sum(_agg_retrieval_calls) / len(_agg_retrieval_calls)
            if _agg_keyword_search_calls:
                pipeline_infos_public["avg_keyword_search_calls"] = sum(_agg_keyword_search_calls) / len(
                    _agg_keyword_search_calls
                )

        for qid in to_run_ids:
            p = trace_path(traces_dir, trace_run_name_eff, dataset_dir, qid)
            existing = load_trace_file(p)
            if isinstance(existing, dict):
                valid_existing, _reason = extract_valid_run_and_time_ms(
                    existing,
                    expected_trace_output_config_hash=trace_output_config_hash_by_query[qid],
                )
                # Never overwrite a config-valid trace for a query that was not
                # actually executed (e.g. rescheduled for answer generation but
                # short-circuited by a preempt): the old run/telemetry stay
                # reusable and the query is rescheduled on resume anyway.
                if valid_existing is not None and (
                    query_answers is None
                    or _generated_answer_from_trace(existing) is not None
                    or qid not in executed_run
                ):
                    continue

            run_q = executed_run.get(qid, None)
            run_q = _filtered_run_for_query(qid, run_q)
            t_ms = per_query_time_ms.get(qid, None)
            payload: Dict[str, Any] = {
                "query_id": qid,
                "dataset": dataset_name_eff,
                "dataset_dir": dataset_dir,
                "split": split,
                "language": language,
                "query_ids_selector": query_ids_selector,
                "trace_run_name": trace_run_name_eff,
                "pipeline_class": pipeline.__class__.__name__,
                "model_id": getattr(pipeline, "model_id", None),
                "retrieval_time_milliseconds": t_ms,
                "run": run_q,
                "trace_schema_version": TRACE_SCHEMA_VERSION,
                "trace_output_config": trace_output_config_by_query[qid],
                "trace_output_config_hash": trace_output_config_hash_by_query[qid],
            }
            extra = per_query_trace.get(qid, None)
            if isinstance(extra, dict):
                payload["pipeline_trace"] = extra
                generated_answer = _optional_text(extra.get("generated_answer", None))
                if generated_answer is not None:
                    payload["generated_answer"] = generated_answer
            write_trace_file(p, payload)

    # Combined run (cached + executed). Executed wins on collisions.
    run: Dict[str, Dict[str, float]] = {}
    run.update(cached_run)
    run.update(executed_run)

    expected_query_ids = list(query_ids)
    returned_set = set(run.keys())

    evaluated_query_ids = [qid for qid in expected_query_ids if qid in returned_set]
    missing_query_ids = [qid for qid in expected_query_ids if qid not in returned_set]

    if not evaluated_query_ids:
        raise ValueError(
            "Pipeline returned no results for any expected query_ids. Refusing to compute metrics on an empty set."
        )

    # Restrict evaluation to only queries we have both run + qrels for.
    run_eval = {qid: _filtered_run_for_query(qid, run[qid]) for qid in evaluated_query_ids}
    qrels_eval = {qid: qrels[qid] for qid in evaluated_query_ids if qid in qrels}

    # Create pytrec_eval evaluator
    evaluator = pytrec_eval.RelevanceEvaluator(qrels_eval, set(metrics))

    # Evaluate
    results = evaluator.evaluate(run_eval)

    # Score the same retrieval run against any additional qrels variants
    # (e.g. BCP gold + evidence). Each variant runs an independent pytrec_eval
    # pass over ``run_eval`` so per-variant filtering matches the primary
    # filtering exactly. Per-query results are stashed under a sentinel that
    # ``aggregate_results`` reads to build a top-level ``by_qrels`` block.
    additional_qrels_results: Optional[Dict[str, Dict[str, Dict[str, float]]]] = None
    if additional_qrels:
        additional_qrels_results = {}
        for variant_name, variant_qrels in additional_qrels.items():
            if not isinstance(variant_qrels, dict):
                continue
            variant_qrels_eval = {qid: variant_qrels[qid] for qid in evaluated_query_ids if qid in variant_qrels}
            if not variant_qrels_eval:
                # No overlap with the evaluated queries -- emit an empty
                # variant so the downstream aggregator can still surface that
                # the variant was requested.
                additional_qrels_results[variant_name] = {}
                continue
            variant_evaluator = pytrec_eval.RelevanceEvaluator(variant_qrels_eval, set(metrics))
            additional_qrels_results[variant_name] = variant_evaluator.evaluate(run_eval)

    # Optionally evaluate answer generation with an LLM judge. Generated answers
    # are read from fresh per-query pipeline traces or cached trace files.
    answer_evaluations_by_query: Dict[str, Dict[str, Any]] = {}
    answer_eval_summary: Dict[str, Any] = {}
    if query_answers is not None:
        answer_judge_kwargs_eff = dict(answer_judge_kwargs or {})
        answer_judge_config_eff = build_judge_config(
            judge_model=answer_judge_model,
            judge_kwargs=answer_judge_kwargs_eff,
        )
        answer_judge_model_eff = str(answer_judge_config_eff["judge_model"])
        missing_generated_answer_ids: List[str] = []
        missing_ground_truth_answer_ids: List[str] = []
        judge_error_query_ids: List[str] = []
        num_loaded_answer_evaluations = 0
        num_judged_answer_evaluations = 0
        num_judge_error_answer_evaluations = 0

        # Judge concurrency: explicit arg wins; otherwise inherit the pipeline's
        # query-level concurrency (e.g. --num-concurrent), falling back to serial.
        if answer_judge_concurrency is not None:
            judge_concurrency = max(1, int(answer_judge_concurrency))
        else:
            judge_concurrency = max(1, int(getattr(pipeline, "num_concurrent", 1) or 1))

        # Pass 1 (cheap, no LLM calls): classify each query. Cache hits and
        # missing-input cases get a final answer_eval immediately; the rest are
        # queued for concurrent judging.
        precomputed_evals: Dict[str, Dict[str, Any]] = {}
        judge_jobs: List[Tuple[str, str, str, str]] = []
        for qid in evaluated_query_ids:
            trace_file = trace_path(traces_dir, trace_run_name_eff, dataset_dir, qid)
            trace_obj = load_trace_file(trace_file) or {}
            per_query_extra = per_query_trace.get(qid, None)

            generated_answer = None
            if isinstance(per_query_extra, dict):
                generated_answer = _optional_text(per_query_extra.get("generated_answer", None))
            if generated_answer is None:
                generated_answer = _generated_answer_from_trace(trace_obj)

            ground_truth_answer = _optional_text(query_answers.get(qid, None))

            cached_answer_eval = _cached_answer_evaluation(
                trace_obj,
                generated_answer=generated_answer,
                ground_truth_answer=ground_truth_answer,
                judge_model=answer_judge_model_eff,
                judge_config=answer_judge_config_eff,
            )
            if cached_answer_eval is not None:
                precomputed_evals[qid] = cached_answer_eval
                num_loaded_answer_evaluations += 1
            elif ground_truth_answer is None:
                precomputed_evals[qid] = {
                    "answer_acc": 0.0,
                    "status": "missing_ground_truth_answer",
                    "generated_answer": generated_answer,
                    "ground_truth_answer": None,
                    "judge_model": answer_judge_model_eff,
                    "judge_config": dict(answer_judge_config_eff),
                }
                missing_ground_truth_answer_ids.append(qid)
            elif generated_answer is None:
                precomputed_evals[qid] = {
                    "answer_acc": 0.0,
                    "status": "missing_generated_answer",
                    "generated_answer": None,
                    "ground_truth_answer": ground_truth_answer,
                    "judge_model": answer_judge_model_eff,
                    "judge_config": dict(answer_judge_config_eff),
                }
                missing_generated_answer_ids.append(qid)
            else:
                judge_jobs.append((qid, query_by_id.get(qid, ""), generated_answer, ground_truth_answer))

        # Pass 2 (concurrent): run the LLM judge for every queued query.
        judged_evals: Dict[str, Tuple[Dict[str, Any], str]] = {}
        if judge_jobs:
            judged_evals = _run_answer_judges_concurrently(
                judge_jobs=judge_jobs,
                dataset_name=dataset_name_eff,
                judge_model=answer_judge_model_eff,
                judge_kwargs=answer_judge_kwargs_eff,
                judge_config=answer_judge_config_eff,
                concurrency=judge_concurrency,
            )

        # Pass 3: assemble in query order so counters / ID lists are deterministic
        # regardless of the order in which judge calls complete.
        for qid in evaluated_query_ids:
            if qid in precomputed_evals:
                answer_eval = precomputed_evals[qid]
            else:
                answer_eval, outcome = judged_evals[qid]
                if outcome == "judged":
                    num_judged_answer_evaluations += 1
                else:
                    judge_error_query_ids.append(qid)
                    num_judge_error_answer_evaluations += 1
            answer_evaluations_by_query[qid] = answer_eval
            if qid in results:
                results[qid]["answer_acc"] = float(answer_eval["answer_acc"])

        answer_eval_summary = {
            "num_answer_evaluations": len(answer_evaluations_by_query),
            "num_answer_evaluations_loaded_from_trace": num_loaded_answer_evaluations,
            "num_answer_evaluations_judged": num_judged_answer_evaluations,
            "num_answer_evaluation_judge_errors": num_judge_error_answer_evaluations,
            "judge_error_query_ids": sorted(judge_error_query_ids, key=_qid_sort_key),
            "missing_generated_answer_query_ids": sorted(missing_generated_answer_ids, key=_qid_sort_key),
            "missing_ground_truth_answer_query_ids": sorted(missing_ground_truth_answer_ids, key=_qid_sort_key),
        }

    # Persist per-query evaluation metrics into trace files and aggregate pipeline-level
    # summaries from traces (e.g. LLM token usage), so fully-cached runs still get totals.
    llm_error_query_ids_from_traces: List[str] = []
    token_usage_from_traces: Dict[str, Any] = {}
    llm_any_usage = False
    reranker_total_token_usage_from_traces: Optional[Dict[str, int]] = None
    token_usage_expected_count = 0
    token_usage_present_count = 0
    token_usage_missing_query_ids: List[str] = []
    _trace_trajectory_steps: List[int] = []
    _trace_llm_turns: List[int] = []
    _trace_retrieval_calls: List[int] = []
    _trace_keyword_search_calls: List[int] = []
    for qid in evaluated_query_ids:
        p = trace_path(traces_dir, trace_run_name_eff, dataset_dir, qid)
        trace_obj = load_trace_file(p) or {}
        if not isinstance(trace_obj, dict):
            trace_obj = {}

        pipeline_trace = trace_obj.get("pipeline_trace", None)
        if isinstance(pipeline_trace, dict):
            if isinstance(pipeline_trace.get("llm_error", None), str):
                llm_error_query_ids_from_traces.append(qid)
            usage_breakdown = pipeline_trace.get("token_usage", None)
            reranker_total_token_usage_from_traces = merge_reranker_token_usage(
                reranker_total_token_usage_from_traces,
                pipeline_trace.get("reranker_token_usage", None),
            )
            if _looks_like_llm_pipeline_trace(pipeline_trace):
                token_usage_expected_count += 1
                if _is_nested_token_usage(usage_breakdown):
                    token_usage_present_count += 1
                    deep_merge_usage_breakdown(token_usage_from_traces, usage_breakdown)
                    llm_any_usage = True
                else:
                    token_usage_missing_query_ids.append(qid)
            for _keys, _lst in [
                (("trajectory_steps", "agent_steps"), _trace_trajectory_steps),
                (("llm_turns", "num_agent_steps"), _trace_llm_turns),
                (("retrieval_calls", "num_retrieval_steps"), _trace_retrieval_calls),
                (("keyword_search_calls",), _trace_keyword_search_calls),
            ]:
                for _key in _keys:
                    v = pipeline_trace.get(_key, None)
                    if isinstance(v, int):
                        _lst.append(v)
                        break

        trace_obj.update(
            {
                "query_id": qid,
                "dataset": dataset_name_eff,
                "dataset_dir": dataset_dir,
                "split": split,
                "language": language,
                "query_ids_selector": query_ids_selector,
                "trace_run_name": trace_run_name_eff,
                "pipeline_class": pipeline.__class__.__name__,
                "model_id": getattr(pipeline, "model_id", None),
                "trace_schema_version": TRACE_SCHEMA_VERSION,
                "trace_output_config": trace_output_config_by_query[qid],
                "trace_output_config_hash": trace_output_config_hash_by_query[qid],
                "per_query_metrics": results.get(qid, None),
            }
        )
        answer_eval = answer_evaluations_by_query.get(qid, None)
        if isinstance(answer_eval, dict):
            trace_obj["answer_evaluation"] = answer_eval
            if "generated_answer" in answer_eval and trace_obj.get("generated_answer", None) is None:
                trace_obj["generated_answer"] = answer_eval.get("generated_answer", None)
            if "ground_truth_answer" in answer_eval:
                trace_obj["ground_truth_answer"] = answer_eval.get("ground_truth_answer", None)
        write_trace_file(p, trace_obj)

    # Add timing information if tracking
    if track_time:
        num_queries = len(query_ids)
        num_corpus = len(corpus_ids)
        wall_ms = (time.perf_counter() - wall_start) * 1000.0 if wall_start is not None else None

        total_retrieval_ms = 0.0
        for qid in evaluated_query_ids:
            t_ms = per_query_time_ms.get(qid, None)
            if isinstance(t_ms, (int, float)):
                total_retrieval_ms += float(t_ms)

        avg_ms = (total_retrieval_ms / len(evaluated_query_ids)) if evaluated_query_ids else 0.0
        qps = (len(evaluated_query_ids) / (total_retrieval_ms / 1000.0)) if total_retrieval_ms > 0 else 0.0

        num_loaded = len([qid for qid in evaluated_query_ids if qid in cached_run])
        num_executed = len([qid for qid in evaluated_query_ids if qid in executed_run])

        executed_retrieval_ms = sum(
            float(per_query_time_ms[qid])
            for qid in evaluated_query_ids
            if qid in executed_run and isinstance(per_query_time_ms.get(qid, None), (int, float))
        )

        results["_timing"] = {
            "total_retrieval_time_milliseconds": total_retrieval_ms,
            "total_retrieval_time_milliseconds_executed": executed_retrieval_ms,
            "indexing_time_milliseconds": indexing_time * 1000,
            "average_time_per_query_milliseconds": avg_ms,
            "total_wall_time_milliseconds": wall_ms,
            "expected_num_queries": num_queries,
            "num_queries": len(evaluated_query_ids),
            "num_corpus": num_corpus,
            "missing_num_queries": len(missing_query_ids),
            "queries_per_second": qps,
            "num_queries_loaded_from_trace": num_loaded,
            "num_queries_executed": num_executed,
            "num_queries_rejected_from_trace_config": rejected_trace_config_count,
            "trace_config_rejection_reasons": dict(trace_rejection_reasons),
        }

    # Attach evaluation infos (and keep any pipeline-provided infos nested).
    eval_infos: Dict[str, Any] = {
        "tracing": {
            "traces_dir": str(Path(traces_dir)),
            "trace_run_name": trace_run_name_eff,
            "dataset_dir": dataset_dir,
            "trace_schema_version": TRACE_SCHEMA_VERSION,
            "trace_output_config_base": trace_output_config_base,
            "trace_output_config_base_hash": trace_output_config_base_hash,
        },
    }

    pipeline_infos_summary: Dict[str, Any] = {}
    if pipeline_infos_public is not None:
        pipeline_infos_summary.update(pipeline_infos_public)
    elif isinstance(pipeline_infos, dict):
        pipeline_infos_summary.update(pipeline_infos)
        pipeline_infos_summary.pop("per_query_trace", None)

    pipeline_infos_summary["llm_error_query_ids"] = sorted(llm_error_query_ids_from_traces, key=_qid_sort_key)
    if token_usage_expected_count:
        pipeline_infos_summary.pop("token_usage", None)
        if token_usage_missing_query_ids:
            pipeline_infos_summary["token_usage_incomplete"] = True
            pipeline_infos_summary["token_usage_warning"] = _TOKEN_USAGE_INCOMPLETE_WARNING
            pipeline_infos_summary["token_usage_expected_query_count"] = token_usage_expected_count
            pipeline_infos_summary["token_usage_present_query_count"] = token_usage_present_count
            pipeline_infos_summary["token_usage_missing_query_ids"] = sorted(
                token_usage_missing_query_ids, key=_qid_sort_key
            )
        elif llm_any_usage:
            pipeline_infos_summary["token_usage"] = token_usage_from_traces
    if reranker_total_token_usage_from_traces is not None:
        pipeline_infos_summary["reranker_total_token_usage"] = reranker_total_token_usage_from_traces
    if _trace_trajectory_steps:
        pipeline_infos_summary["avg_trajectory_steps"] = sum(_trace_trajectory_steps) / len(_trace_trajectory_steps)
    if _trace_llm_turns:
        pipeline_infos_summary["avg_llm_turns"] = sum(_trace_llm_turns) / len(_trace_llm_turns)
    if _trace_retrieval_calls:
        pipeline_infos_summary["avg_retrieval_calls"] = sum(_trace_retrieval_calls) / len(_trace_retrieval_calls)
    if _trace_keyword_search_calls:
        pipeline_infos_summary["avg_keyword_search_calls"] = sum(_trace_keyword_search_calls) / len(
            _trace_keyword_search_calls
        )

    if pipeline_infos_summary:
        eval_infos["pipeline_infos"] = pipeline_infos_summary
    if answer_eval_summary:
        eval_infos["answer_evaluation"] = answer_eval_summary
    results["_infos"] = eval_infos
    if include_run:
        # Raw run in pytrec_eval format: {qid: {doc_id: score}}.
        results["_run"] = run_eval

    if additional_qrels_results is not None:
        results["_additional_qrels"] = additional_qrels_results
        if aggregate_only_additional:
            results["_aggregate_only_additional"] = True

    return results


def _aggregate_per_query(
    per_query: Dict[str, Dict[str, float]],
    query_languages: Optional[Dict[str, str]],
) -> Optional[Dict[str, Any]]:
    """Aggregate a single per-query metrics dict into ``{overall, by_language}``.

    Returns ``None`` if ``per_query`` is empty. The returned shape matches the
    primary aggregation shape (a sub-tree of the larger aggregated dict), so
    callers can use it for both the primary qrels and any additional qrels
    variants.
    """
    if not per_query:
        return None

    metric_names = list(next(iter(per_query.values())).keys())

    if query_languages is None:
        return {metric: sum(per_query[qid][metric] for qid in per_query) / len(per_query) for metric in metric_names}

    results_by_language: Dict[str, Dict[str, Dict[str, float]]] = defaultdict(dict)
    for qid, qres in per_query.items():
        lang = query_languages.get(qid, "unknown")
        results_by_language[lang][qid] = qres

    overall = {metric: sum(per_query[qid][metric] for qid in per_query) / len(per_query) for metric in metric_names}
    by_language: Dict[str, Dict[str, float]] = {}
    for lang, lang_results in results_by_language.items():
        lang_aggregated: Dict[str, float] = {
            metric: sum(lang_results[qid][metric] for qid in lang_results) / len(lang_results)
            for metric in metric_names
        }
        lang_aggregated["num_queries"] = len(lang_results)
        by_language[lang] = lang_aggregated

    return {"overall": overall, "by_language": by_language}


def aggregate_results(
    results: Dict[str, Dict[str, float]], query_languages: Optional[Dict[str, str]] = None
) -> Dict[str, Any]:
    """
    Calculate aggregate statistics across all queries.

    If query_languages is provided, also computes per-language aggregates.

    Args:
        results: Per-query evaluation results from evaluate_retrieval()
        query_languages: Optional mapping of query_id to language

    Returns:
        Dictionary of aggregated metrics. If query_languages is provided:
        {
            'overall': {'ndcg_cut_10': 0.85, ...},
            'by_language': {
                'english': {'ndcg_cut_10': 0.87, ...},
                'french': {'ndcg_cut_10': 0.82, ...},
            },
            'timing': {...}  # if timing info present
            'infos': {...}  # if pipeline infos present
        }
        Otherwise, just returns flat aggregated metrics.

        If ``results`` carries a ``_additional_qrels`` sentinel (set by
        :func:`evaluate_retrieval` when ``additional_qrels`` is passed), the
        returned dict also contains a top-level ``by_qrels`` block keyed by
        variant name (e.g. ``"gold"``, ``"evidence"``), where each value is
        the same shape as the primary aggregated dict
        (``{"overall": ..., "by_language": ...}`` when ``query_languages`` is
        provided, or a flat metric dict otherwise).

        If ``_aggregate_only_additional`` is also set (BCP one-shot runs),
        the top-level ``overall``/``by_language`` block is omitted and only
        ``by_qrels`` carries metric information.
    """
    if not results:
        return {}

    # Extract meta information if present (without mutating input). All
    # sentinel keys start with ``_`` so the ``query_results`` comprehension
    # below skips them automatically.
    timing_info = results.get("_timing", None)
    infos = results.get("_infos", None)
    additional_qrels_per_query = results.get("_additional_qrels", None)
    aggregate_only_additional = bool(results.get("_aggregate_only_additional", False))

    # Filter to actual per-query metrics (ignore meta keys like _timing/_infos/_additional_qrels)
    query_results = {qid: qres for qid, qres in results.items() if not str(qid).startswith("_")}

    # Aggregate the primary (top-level) qrels block.
    primary_aggregated = _aggregate_per_query(query_results, query_languages)

    # Aggregate every additional qrels variant against its own per-query
    # metric dict (computed by ``evaluate_retrieval`` once per variant).
    by_qrels: Optional[Dict[str, Any]] = None
    if isinstance(additional_qrels_per_query, dict) and additional_qrels_per_query:
        by_qrels = {}
        for variant_name, variant_per_query in additional_qrels_per_query.items():
            if not isinstance(variant_per_query, dict):
                continue
            variant_agg = _aggregate_per_query(variant_per_query, query_languages)
            if variant_agg is None:
                # Preserve the variant key even if it had no scored queries
                # so callers can see that the variant was requested but empty.
                by_qrels[variant_name] = {"overall": {}, "by_language": {}} if query_languages is not None else {}
                continue
            # When ``query_languages is None`` the helper returns a flat
            # metric dict; wrap it into the same {overall, by_language=…}
            # envelope as the language-aware path so downstream consumers can
            # read ``by_qrels[name].overall.<metric>`` uniformly.
            if query_languages is None:
                by_qrels[variant_name] = {"overall": variant_agg, "by_language": {}}
            else:
                by_qrels[variant_name] = variant_agg

    # If there are no per-query metrics AND no variants, fall back to the
    # legacy "just timing/infos" shape to keep the original empty-result
    # contract intact.
    if primary_aggregated is None and not by_qrels:
        final = {"timing": timing_info} if timing_info else {}
        if infos is not None:
            final["infos"] = infos
        return final

    # ------------------------------------------------------------------
    # Backward-compat flat shape: no language splitting, no additional
    # qrels. Matches the pre-refactor behavior exactly (metric dict + inline
    # timing/infos at the top level).
    # ------------------------------------------------------------------
    if query_languages is None and not by_qrels:
        assert primary_aggregated is not None  # for type-checkers
        aggregated: Dict[str, Any] = dict(primary_aggregated)
        if timing_info:
            aggregated.update(timing_info)
        if infos is not None:
            aggregated["infos"] = infos
        return aggregated

    # ------------------------------------------------------------------
    # Modern shape: structured {overall, by_language, by_qrels?, timing?, infos?}.
    # When ``aggregate_only_additional`` is set, drop the primary block --
    # BCP one-shot runs have no "primary" qrels, only gold and evidence as
    # equal siblings under ``by_qrels``.
    # ------------------------------------------------------------------
    final_result: Dict[str, Any] = {}

    if primary_aggregated is not None and not aggregate_only_additional:
        if query_languages is None:
            # Mixed case: flat primary + nested by_qrels. Keep the primary
            # at the top level (matches the legacy flat shape) and add
            # ``by_qrels`` as a sibling.
            final_result.update(primary_aggregated)
        else:
            final_result["overall"] = primary_aggregated["overall"]
            final_result["by_language"] = primary_aggregated["by_language"]

    if by_qrels is not None:
        final_result["by_qrels"] = by_qrels

    if timing_info:
        # Embed timing inline for the flat-primary shape (preserves legacy
        # CSV readers); otherwise nest under a dedicated key.
        if query_languages is None and not aggregate_only_additional and by_qrels is None:
            final_result.update(timing_info)
        else:
            final_result["timing"] = timing_info
    if infos is not None:
        final_result["infos"] = infos

    return final_result
