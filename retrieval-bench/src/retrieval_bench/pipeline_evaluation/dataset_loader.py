# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Dataset loader for benchmark datasets.

Handles downloading and preparing ViDoRe v3 and BRIGHT datasets from HuggingFace,
including queries, corpus images, and ground truth relevance judgments.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional, Tuple, Union

from datasets import load_dataset
from vidore_benchmark.pipeline_evaluation.dataset_loader import (
    get_available_datasets as _upstream_get_available_datasets,
)
from vidore_benchmark.pipeline_evaluation.dataset_loader import (
    load_vidore_dataset as _upstream_load_vidore_dataset,
)

from retrieval_bench.utils.hf_obfuscation import BCP_CANARY, TRQA_CANARY, transform_decrypt

BRIGHT_TASKS: tuple[str, ...] = (
    "biology",
    "earth_science",
    "economics",
    "psychology",
    "robotics",
    "stackoverflow",
    "sustainable_living",
    "leetcode",
    "pony",
    "aops",
    "theoremqa_questions",
    "theoremqa_theorems",
)

TRQA_TASKS: tuple[str, ...] = ("wiki1", "wiki2", "ecommerce")
TRQA_SPLITS: tuple[str, ...] = ("test", "validation")
BROWSECOMP_PLUS_MODES: tuple[str, ...] = ("gold", "evidence")
BROWSECOMP_PLUS_DATASETS: tuple[str, ...] = ("browsecomp_plus", "browsecomp_plus/all") + tuple(
    f"browsecomp_plus/{mode}" for mode in BROWSECOMP_PLUS_MODES
)


class BenchmarkDatasetBundle(NamedTuple):
    query_ids: List[str]
    queries: List[str]
    corpus_ids: List[str]
    corpus_images: List[Any]
    corpus_texts: List[str]
    qrels: Dict[str, Dict[str, int]]
    query_languages: Dict[str, str]
    excluded_ids_by_query: Dict[str, List[str]]


def _repo_root() -> Path:
    # <repo>/src/retrieval_bench/pipeline_evaluation/dataset_loader.py
    return Path(__file__).resolve().parents[3]


def _preferred_bright_cache_dir() -> Optional[str]:
    """
    Prefer using the sibling BRIGHT repo cache if available.

    Workflow assumption: BRIGHT repo lives at ../BRIGHT relative to this repo root.
    """
    bright_cache = _repo_root().parent / "BRIGHT" / "cache"
    if bright_cache.exists() and bright_cache.is_dir():
        return str(bright_cache)
    return None


def _load_bright_split(
    *,
    task: str,
    split: str = "test",
    language: Optional[str] = None,
    load_answers: bool = False,
) -> Union[
    Tuple[
        List[str],
        List[str],
        List[str],
        List[Any],
        List[str],
        Dict[str, Dict[str, int]],
        Dict[str, str],
        Dict[str, List[str]],
    ],
    Tuple[
        List[str],
        List[str],
        List[str],
        List[Any],
        List[str],
        Dict[str, Dict[str, int]],
        Dict[str, str],
        Dict[str, List[str]],
        Dict[str, str],
    ],
]:
    """
    Load one BRIGHT task as a dataset compatible with our pipeline evaluator.

    Default setting only:
    - examples/config: 'examples'
    - corpus/config: 'documents'
    - qrels key: 'gold_ids'

    If load_answers is True, also returns the ground truth answer for each query
    (from the BRIGHT 'gold_answer' field) as a final {query_id: answer} dict.
    """
    if split != "test":
        raise ValueError("BRIGHT datasets only support split='test' in this integration.")

    if language and str(language).strip().lower() not in ("english", "en"):
        raise ValueError("BRIGHT datasets are English-only in this integration (use --language english or omit).")

    task = str(task).strip()
    if task not in BRIGHT_TASKS:
        raise ValueError(f"Unknown BRIGHT task '{task}'. Expected one of: {', '.join(BRIGHT_TASKS)}")

    cache_dir = _preferred_bright_cache_dir()

    last_err: Optional[Exception] = None
    examples_ds = None
    docs_ds = None
    for ds_name in ("xlangai/bright", "xlangai/BRIGHT"):
        try:
            examples_ds = load_dataset(ds_name, "examples", cache_dir=cache_dir)[task]
            docs_ds = load_dataset(ds_name, "documents", cache_dir=cache_dir)[task]
            last_err = None
            break
        except Exception as e:
            last_err = e
            examples_ds = None
            docs_ds = None
            continue

    if examples_ds is None or docs_ds is None:
        raise RuntimeError(f"Failed to load BRIGHT task '{task}' from HuggingFace: {last_err}") from last_err

    corpus_ids: List[str] = []
    corpus_images: List[Any] = []
    corpus_texts: List[str] = []
    for dp in docs_ds:
        did = str(dp.get("id", ""))
        corpus_ids.append(did)
        corpus_images.append(None)
        corpus_texts.append(str(dp.get("content", "")))

    query_ids: List[str] = []
    queries: List[str] = []
    qrels: Dict[str, Dict[str, int]] = {}
    query_languages: Dict[str, str] = {}
    excluded_ids_by_query: Dict[str, List[str]] = {}
    query_answers: Dict[str, str] = {}

    for e in examples_ds:
        qid = str(e.get("id", ""))
        q = str(e.get("query", ""))
        if load_answers:
            query_answers[qid] = e.get("gold_answer", "")
        excluded = e.get("excluded_ids", None)
        if not isinstance(excluded, list):
            excluded = ["N/A"]
        excluded_list = [str(x) for x in excluded]

        gold = e.get("gold_ids", None)
        if not isinstance(gold, list):
            gold = []
        gold_ids = [str(x) for x in gold]

        overlap = set(excluded_list).intersection(set(gold_ids))
        overlap.discard("N/A")
        if overlap:
            raise ValueError(f"BRIGHT data error: excluded_ids overlaps gold_ids for query_id={qid}: {sorted(overlap)}")

        query_ids.append(qid)
        queries.append(q)
        query_languages[qid] = "english"
        excluded_ids_by_query[qid] = excluded_list

        qrels[qid] = {gid: 1 for gid in gold_ids}

    if not queries:
        raise ValueError(f"No queries found in BRIGHT task '{task}'.")
    if not corpus_texts:
        raise ValueError(f"No corpus documents found in BRIGHT task '{task}'.")
    if not any(v for v in qrels.values()):
        raise ValueError(f"No relevance judgments found in BRIGHT task '{task}'.")
    if load_answers and not query_answers:
        raise ValueError(f"No ground truth answers found in BRIGHT task '{task}'.")

    if load_answers:
        return (
            query_ids,
            queries,
            corpus_ids,
            corpus_images,
            corpus_texts,
            qrels,
            query_languages,
            excluded_ids_by_query,
            query_answers,
        )
    return BenchmarkDatasetBundle(
        query_ids,
        queries,
        corpus_ids,
        corpus_images,
        corpus_texts,
        qrels,
        query_languages,
        excluded_ids_by_query,
    )


def _load_beir_dataset(
    *,
    path: str,
    split: str = "test",
) -> Tuple[
    List[str],
    List[str],
    List[str],
    List[Any],
    List[str],
    Dict[str, Dict[str, int]],
    Dict[str, str],
    Dict[str, List[str]],
]:
    """
    Load a local BEIR-formatted dataset.

    Expected directory layout::

        <path>/
            corpus.jsonl      # {"_id": "...", "title": "...", "text": "..."}
            queries.jsonl     # {"_id": "...", "text": "..."}
            qrels/
                <split>.tsv   # TSV: query-id  corpus-id  score
    """
    root = Path(path)
    corpus_file = root / "corpus.jsonl"
    queries_file = root / "queries.jsonl"
    qrels_file = root / "qrels" / f"{split}.tsv"

    for f, label in [
        (corpus_file, "corpus.jsonl"),
        (queries_file, "queries.jsonl"),
        (qrels_file, f"qrels/{split}.tsv"),
    ]:
        if not f.exists():
            raise FileNotFoundError(f"BEIR dataset at '{root}' is missing {label} (looked for {f})")

    # --- Corpus ---
    corpus_ids: List[str] = []
    corpus_images: List[Any] = []
    corpus_texts: List[str] = []
    with open(corpus_file, "r") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            did = str(obj.get("_id", ""))
            title = str(obj.get("title", "") or "")
            text = str(obj.get("text", "") or "")
            combined = f"{title}\n{text}".strip() if title else text
            corpus_ids.append(did)
            corpus_images.append(None)
            corpus_texts.append(combined)

    # --- Queries ---
    all_query_ids: List[str] = []
    all_queries: List[str] = []
    with open(queries_file, "r") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            qid = str(obj.get("_id", ""))
            text = str(obj.get("text", "") or "")
            all_query_ids.append(qid)
            all_queries.append(text)

    # --- Qrels ---
    qrels: Dict[str, Dict[str, int]] = {}
    with open(qrels_file, "r") as fh:
        reader = csv.reader(fh, delimiter="\t")
        header = next(reader, None)
        if header is None:
            raise ValueError(f"Empty qrels file: {qrels_file}")
        for row in reader:
            if len(row) < 3:
                continue
            qid, did, score = row[0], row[1], row[2]
            qrels.setdefault(qid, {})[did] = int(score)

    # Keep only queries that have relevance judgments.
    qrel_qids = set(qrels.keys())
    query_ids: List[str] = []
    queries: List[str] = []
    for qid, q in zip(all_query_ids, all_queries):
        if qid in qrel_qids:
            query_ids.append(qid)
            queries.append(q)

    query_languages: Dict[str, str] = {qid: "english" for qid in query_ids}
    excluded_ids_by_query: Dict[str, List[str]] = {qid: ["N/A"] for qid in query_ids}

    if not queries:
        raise ValueError(f"No queries with relevance judgments found in BEIR dataset at '{root}'.")
    if not corpus_texts:
        raise ValueError(f"No corpus documents found in BEIR dataset at '{root}'.")

    return BenchmarkDatasetBundle(
        query_ids=query_ids,
        queries=queries,
        corpus_ids=corpus_ids,
        corpus_images=corpus_images,
        corpus_texts=corpus_texts,
        qrels=qrels,
        query_languages=query_languages,
        excluded_ids_by_query=excluded_ids_by_query,
    )


def _load_browsecomp_plus(
    *,
    mode: str,
    split: str = "test",
) -> Tuple[
    List[str],
    List[str],
    List[str],
    List[Any],
    List[str],
    Dict[str, Dict[str, int]],
    Dict[str, str],
    Dict[str, List[str]],
]:
    if split != "test":
        raise ValueError("browsecomp_plus currently supports split='test' only.")
    mode = str(mode).strip().lower()
    if mode not in BROWSECOMP_PLUS_MODES:
        raise ValueError(f"Unknown browsecomp_plus mode '{mode}'. Expected one of: {', '.join(BROWSECOMP_PLUS_MODES)}")

    query_rows = load_dataset("Tevatron/browsecomp-plus", split="test")
    corpus_rows = load_dataset("Tevatron/browsecomp-plus-corpus", split="train")

    rel_field = "gold_docs" if mode == "gold" else "evidence_docs"

    query_ids: List[str] = []
    queries: List[str] = []
    qrels: Dict[str, Dict[str, int]] = {}
    query_languages: Dict[str, str] = {}
    excluded_ids_by_query: Dict[str, List[str]] = {}

    for row in query_rows:
        dec = transform_decrypt(row, BCP_CANARY, skip_keys={"query_id"})
        qid = str(dec.get("query_id", ""))
        qtext = str(dec.get("query", "") or "")
        rel_docs = dec.get(rel_field, []) or []
        if not isinstance(rel_docs, list):
            rel_docs = []
        rel_ids: List[str] = []
        for doc in rel_docs:
            if isinstance(doc, dict):
                did = str(doc.get("docid", "") or "")
                if did:
                    rel_ids.append(did)
        query_ids.append(qid)
        queries.append(qtext)
        query_languages[qid] = "english"
        excluded_ids_by_query[qid] = ["N/A"]
        qrels[qid] = {did: 1 for did in rel_ids}

    corpus_ids: List[str] = []
    corpus_images: List[Any] = []
    corpus_texts: List[str] = []
    for row in corpus_rows:
        did = str(row.get("docid", "") or "")
        text = str(row.get("text", "") or "")
        corpus_ids.append(did)
        corpus_images.append(None)
        corpus_texts.append(text)

    if not queries:
        raise ValueError("No queries found for browsecomp_plus.")
    if not corpus_texts:
        raise ValueError("No corpus docs found for browsecomp_plus.")
    if not any(v for v in qrels.values()):
        raise ValueError(f"No relevance judgments found for browsecomp_plus/{mode}.")

    return BenchmarkDatasetBundle(
        query_ids,
        queries,
        corpus_ids,
        corpus_images,
        corpus_texts,
        qrels,
        query_languages,
        excluded_ids_by_query,
    )


def _load_browsecomp_plus_dual_qrels(*, split: str = "test") -> Dict[str, Dict[str, Dict[str, int]]]:
    """Load BrowseComp-Plus gold and evidence qrels without loading the corpus."""
    if split != "test":
        raise ValueError("browsecomp_plus currently supports split='test' only.")

    qrels_by_name: Dict[str, Dict[str, Dict[str, int]]] = {"gold": {}, "evidence": {}}
    query_rows = load_dataset("Tevatron/browsecomp-plus", split="test")
    for row in query_rows:
        dec = transform_decrypt(row, BCP_CANARY, skip_keys={"query_id"})
        qid = str(dec.get("query_id", ""))
        for name, rel_field in (("gold", "gold_docs"), ("evidence", "evidence_docs")):
            rel_docs = dec.get(rel_field, []) or []
            if not isinstance(rel_docs, list):
                rel_docs = []
            rel_ids: List[str] = []
            for doc in rel_docs:
                if isinstance(doc, dict):
                    did = str(doc.get("docid", "") or "")
                    if did:
                        rel_ids.append(did)
            qrels_by_name[name][qid] = {did: 1 for did in rel_ids}
    return qrels_by_name


def load_additional_qrels(dataset_name: str, split: str = "test") -> Optional[Dict[str, Dict[str, Dict[str, int]]]]:
    """
    Return named qrels payloads for datasets that should be scored multiple ways.

    Currently this is used for BrowseComp-Plus so one retrieval run can be
    evaluated against both ``gold_docs`` and ``evidence_docs``.
    """
    ds = str(dataset_name or "").strip().lower()
    if ds in {"browsecomp_plus", "browsecomp_plus/all", "browsecomp_plus/gold", "browsecomp_plus/evidence"}:
        return _load_browsecomp_plus_dual_qrels(split=split)
    return None


def _trqa_split_is_encrypted(split: str) -> bool:
    return str(split).strip().lower() == "test"


def _load_trqa_dataset(
    *,
    task: str,
    split: str = "test",
) -> Tuple[
    List[str],
    List[str],
    List[str],
    List[Any],
    List[str],
    Dict[str, Dict[str, int]],
    Dict[str, str],
    Dict[str, List[str]],
]:
    task = str(task).strip().lower()
    split = str(split).strip().lower()
    if task not in TRQA_TASKS:
        raise ValueError(f"Unknown TRQA task '{task}'. Expected one of: {', '.join(TRQA_TASKS)}")
    if split not in TRQA_SPLITS:
        raise ValueError(f"Unknown TRQA split '{split}'. Expected one of: {', '.join(TRQA_SPLITS)}")

    split_name = f"{task}_{split}"
    queries_rows = load_dataset("mahtaa/trqa", "queries", split=split_name)
    qrels_rows = load_dataset("mahtaa/trqa", "qrels", split=split_name)

    decrypt_test = _trqa_split_is_encrypted(split)

    # --- Queries ---
    all_query_ids: List[str] = []
    all_queries: List[str] = []
    for row in queries_rows:
        if decrypt_test:
            canary = str(row.get("canary", "") or TRQA_CANARY)
            row_eff = transform_decrypt(row, canary, skip_keys={"id", "canary"})
        else:
            row_eff = row
        qid = str(row_eff.get("id", "") or "")
        q = str(row_eff.get("question", "") or "")
        all_query_ids.append(qid)
        all_queries.append(q)

    # --- Qrels ---
    qrels: Dict[str, Dict[str, int]] = {}
    for row in qrels_rows:
        if decrypt_test:
            canary = str(row.get("canary", "") or TRQA_CANARY)
            row_eff = transform_decrypt(row, canary, skip_keys={"query_id", "iteration", "relevance", "canary"})
        else:
            row_eff = row
        qid = str(row_eff.get("query_id", "") or "")
        did = str(row_eff.get("doc_id", "") or "")
        rel = int(row_eff.get("relevance", 0))
        qrels.setdefault(qid, {})[did] = rel

    # Keep only queries that have qrels.
    qrel_qids = set(qrels.keys())
    query_ids: List[str] = []
    queries: List[str] = []
    for qid, q in zip(all_query_ids, all_queries):
        if qid in qrel_qids:
            query_ids.append(qid)
            queries.append(q)

    # --- Corpus ---
    # wiki1/wiki2 intentionally use wiki_partial. Keeping one canonical corpus
    # lets the FAISS path stay CPU Flat only.
    corpus_split = "wiki_partial" if task in {"wiki1", "wiki2"} else "ecommerce"
    corpus_rows = load_dataset("mahtaa/trqa", "corpus", split=corpus_split)
    corpus_ids: List[str] = []
    corpus_texts: List[str] = []
    corpus_images: List[Any] = []
    arrow_tbl = corpus_rows.data.table.select(["id", "title", "section", "contents"])
    for batch in arrow_tbl.to_batches(max_chunksize=50_000):
        ids = batch.column(0).to_pylist()
        titles = batch.column(1).to_pylist()
        sections = batch.column(2).to_pylist()
        contents = batch.column(3).to_pylist()
        for did, title, section, body in zip(ids, titles, sections, contents):
            corpus_ids.append(str(did or ""))
            parts = [str(x) for x in (title, section, body) if x]
            corpus_texts.append("\n".join(parts).strip() if parts else "")
            # Match BRIGHT/BCP loaders: text-only datasets carry a parallel
            # list of None placeholders so downstream code paths (e.g.
            # vidore_benchmark.print_dataset_info) that assert
            # len(corpus_texts) == len(corpus_images) succeed.
            corpus_images.append(None)

    query_languages: Dict[str, str] = {qid: "english" for qid in query_ids}
    excluded_ids_by_query: Dict[str, List[str]] = {qid: ["N/A"] for qid in query_ids}

    if not queries:
        raise ValueError(f"No queries found in trqa/{task} split={split}.")
    if len(corpus_ids) <= 0:
        raise ValueError(f"No corpus docs found for trqa/{task}.")
    if not any(v for v in qrels.values()):
        raise ValueError(f"No relevance judgments found in trqa/{task} split={split}.")

    return BenchmarkDatasetBundle(
        query_ids,
        queries,
        corpus_ids,
        corpus_images,
        corpus_texts,
        qrels,
        query_languages,
        excluded_ids_by_query,
    )


def _load_vidore_query_answers(dataset_name: str, split: str = "test") -> Dict[str, str]:
    """
    Load ground truth answers for a ViDoRe v3 dataset.

    ViDoRe v3 datasets carry gold answers in the ``answer`` column of the
    ``queries`` split. Returns ``{query_id: answer}`` for every query in the
    split; callers restrict the mapping to the queries they evaluate.
    """
    try:
        queries_ds = load_dataset(dataset_name, data_dir="queries", split=split)
    except Exception as e:
        raise RuntimeError(f"Failed to load dataset '{dataset_name}' from HuggingFace: {e}") from e

    if "answer" not in queries_ds.column_names:
        raise ValueError(f"No ground truth answers found in dataset '{dataset_name}' (no 'answer' column).")

    return {str(qid): ans for qid, ans in zip(queries_ds["query_id"], queries_ds["answer"])}


def load_benchmark_dataset(
    dataset_name: str, split: str = "test", language: str = None, load_answers: bool = False
) -> Union[
    Tuple[
        List[str],
        List[str],
        List[str],
        List[Any],
        List[str],
        Dict[str, Dict[str, int]],
        Dict[str, str],
        Dict[str, List[str]],
    ],
    Tuple[
        List[str],
        List[str],
        List[str],
        List[Any],
        List[str],
        Dict[str, Dict[str, int]],
        Dict[str, str],
        Dict[str, List[str]],
        Dict[str, str],
    ],
]:
    """
    Load a dataset for the pipeline evaluator.

    ViDoRe datasets are delegated to upstream vidore-benchmark loader.
    BRIGHT tasks are handled locally and include excluded-ids semantics.

    If load_answers is True, a final {query_id: answer} dict of ground truth
    answers is appended to the returned tuple (ViDoRe: 'answer' column of the
    queries split; BRIGHT: 'gold_answer' field of examples). Dataset families
    without answer support raise NotImplementedError.
    """
    if str(dataset_name).startswith("beir:"):
        if load_answers:
            raise NotImplementedError("Loading answers is not supported for BEIR datasets.")
        beir_path = str(dataset_name).split(":", 1)[1]
        return _load_beir_dataset(path=beir_path, split=split)

    if str(dataset_name).startswith("bright/"):
        task = str(dataset_name).split("/", 1)[1]
        return _load_bright_split(task=task, split=split, language=language, load_answers=load_answers)

    if str(dataset_name).strip().lower() in {"browsecomp_plus", "browsecomp_plus/all"}:
        if load_answers:
            raise NotImplementedError("Loading answers is not supported for browsecomp_plus datasets.")
        if language and str(language).strip().lower() not in ("english", "en"):
            raise ValueError("browsecomp_plus is English-only in this integration (use --language english or omit).")
        return _load_browsecomp_plus(mode="gold", split=split)

    if str(dataset_name).startswith("browsecomp_plus/"):
        if load_answers:
            raise NotImplementedError("Loading answers is not supported for browsecomp_plus datasets.")
        mode = str(dataset_name).split("/", 1)[1]
        if language and str(language).strip().lower() not in ("english", "en"):
            raise ValueError("browsecomp_plus is English-only in this integration (use --language english or omit).")
        return _load_browsecomp_plus(mode=mode, split=split)

    if str(dataset_name).startswith("trqa/"):
        if load_answers:
            raise NotImplementedError("Loading answers is not supported for TRQA datasets.")
        task = str(dataset_name).split("/", 1)[1]
        if language and str(language).strip().lower() not in ("english", "en"):
            raise ValueError("TRQA is English-only in this integration (use --language english or omit).")
        return _load_trqa_dataset(task=task, split=split)

    query_ids, queries, corpus_ids, corpus_images, corpus_texts, qrels, query_languages = _upstream_load_vidore_dataset(
        dataset_name=dataset_name,
        split=split,
        language=language,
    )
    excluded_ids_by_query = {str(qid): ["N/A"] for qid in query_ids}

    if load_answers:
        all_answers = _load_vidore_query_answers(dataset_name=dataset_name, split=split)
        query_answers = {qid: all_answers[qid] for qid in query_ids if qid in all_answers}
        if not query_answers:
            lang_msg = f" with language='{language}'" if language else ""
            raise ValueError(f"No ground truth answers found in dataset '{dataset_name}'{lang_msg}")
        return (
            query_ids,
            queries,
            corpus_ids,
            corpus_images,
            corpus_texts,
            qrels,
            query_languages,
            excluded_ids_by_query,
            query_answers,
        )
    return BenchmarkDatasetBundle(
        query_ids,
        queries,
        corpus_ids,
        corpus_images,
        corpus_texts,
        qrels,
        query_languages,
        excluded_ids_by_query,
    )


def load_vidore_dataset(
    dataset_name: str, split: str = "test", language: Optional[str] = None, load_answers: bool = False
):
    """Backward-compatible alias for :func:`load_benchmark_dataset`."""
    return load_benchmark_dataset(dataset_name=dataset_name, split=split, language=language, load_answers=load_answers)


def get_available_datasets() -> List[str]:
    """
    Get list of available benchmark datasets.

    Returns:
        List of dataset names that can be used with load_benchmark_dataset()
    """
    datasets = list(_upstream_get_available_datasets())
    for name in (f"bright/{t}" for t in BRIGHT_TASKS):
        if name not in datasets:
            datasets.append(name)
    for name in BROWSECOMP_PLUS_DATASETS:
        if name not in datasets:
            datasets.append(name)
    for name in (f"trqa/{t}" for t in TRQA_TASKS):
        if name not in datasets:
            datasets.append(name)
    return datasets
