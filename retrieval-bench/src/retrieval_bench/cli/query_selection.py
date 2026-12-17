# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared query-id / query-index selector helpers for evaluation CLIs."""

from __future__ import annotations

import random
from typing import Any, Set


def _parse_query_ids_selector(selector: str) -> Set[str]:
    """
    Parse a comma-separated list of integer IDs and inclusive ranges.

    Examples:
      - "0-99,120,200-210" -> {"0","1",...,"99","120","200",...,"210"}
      - "5" -> {"5"}
    """
    selector = (selector or "").strip()
    if not selector:
        raise ValueError("Empty --query-ids selector.")

    ids: Set[str] = set()
    tokens = [t.strip() for t in selector.split(",") if t.strip()]
    if not tokens:
        raise ValueError("Empty --query-ids selector.")

    for tok in tokens:
        if "-" in tok:
            parts = [p.strip() for p in tok.split("-", 1)]
            if len(parts) != 2 or not parts[0] or not parts[1]:
                raise ValueError(f"Invalid range token '{tok}'. Expected format like '0-10'.")
            try:
                start = int(parts[0])
                end = int(parts[1])
            except ValueError:
                raise ValueError(f"Invalid range token '{tok}'. Range bounds must be integers.")
            if start < 0 or end < 0:
                raise ValueError(f"Invalid range token '{tok}'. Query IDs must be >= 0.")
            if start > end:
                raise ValueError(f"Invalid range token '{tok}'. Range start must be <= end.")
            for i in range(start, end + 1):
                ids.add(str(i))
        else:
            try:
                val = int(tok)
            except ValueError:
                raise ValueError(f"Invalid id token '{tok}'. Expected an integer or a range like '0-10'.")
            if val < 0:
                raise ValueError(f"Invalid id token '{tok}'. Query IDs must be >= 0.")
            ids.add(str(val))

    return ids


def _parse_index_selector(selector: str) -> Set[int]:
    """
    Parse a comma-separated list of integer indices and inclusive ranges.

    Examples:
      - "0-99,120,200-210" -> {0,1,...,99,120,200,...,210}
      - "5" -> {5}
    """
    selector = (selector or "").strip()
    if not selector:
        raise ValueError("Empty --query-ids selector.")

    ids: Set[int] = set()
    tokens = [t.strip() for t in selector.split(",") if t.strip()]
    if not tokens:
        raise ValueError("Empty --query-ids selector.")

    for tok in tokens:
        if "-" in tok:
            parts = [p.strip() for p in tok.split("-", 1)]
            if len(parts) != 2 or not parts[0] or not parts[1]:
                raise ValueError(f"Invalid range token '{tok}'. Expected format like '0-10'.")
            try:
                start = int(parts[0])
                end = int(parts[1])
            except ValueError:
                raise ValueError(f"Invalid range token '{tok}'. Range bounds must be integers.")
            if start < 0 or end < 0:
                raise ValueError(f"Invalid range token '{tok}'. Indices must be >= 0.")
            if start > end:
                raise ValueError(f"Invalid range token '{tok}'. Range start must be <= end.")
            for i in range(start, end + 1):
                ids.add(int(i))
        else:
            try:
                val = int(tok)
            except ValueError:
                raise ValueError(f"Invalid id token '{tok}'. Expected an integer or a range like '0-10'.")
            if val < 0:
                raise ValueError(f"Invalid id token '{tok}'. Indices must be >= 0.")
            ids.add(int(val))

    return ids


def _query_ids_are_numeric(query_ids: list[str]) -> bool:
    return all(str(qid).isdigit() for qid in query_ids)


def _filter_queries_by_ids(
    query_ids: list[str],
    queries: list[str],
    qrels: dict[str, Any],
    query_languages: dict[str, str],
    requested_ids: Set[str],
) -> tuple[list[str], list[str], dict[str, Any], dict[str, str]]:
    """Filter query_ids/queries/qrels/query_languages in sync, preserving original order."""
    available = set(query_ids)
    missing = sorted(requested_ids - available, key=lambda x: int(x) if x.isdigit() else x)
    if missing:
        raise ValueError(
            "Some requested query IDs are not available after filtering (e.g. language).\n"
            f"Missing IDs: {', '.join(missing[:50])}" + (" ..." if len(missing) > 50 else "")
        )

    filtered_query_ids: list[str] = []
    filtered_queries: list[str] = []
    for qid, q in zip(query_ids, queries):
        if qid in requested_ids:
            filtered_query_ids.append(qid)
            filtered_queries.append(q)

    if not filtered_query_ids:
        raise ValueError("After applying --query-ids, zero queries remain to evaluate.")

    filtered_qrels = {qid: qrels[qid] for qid in filtered_query_ids if qid in qrels}
    filtered_query_languages = {qid: query_languages.get(qid, "unknown") for qid in filtered_query_ids}

    return filtered_query_ids, filtered_queries, filtered_qrels, filtered_query_languages


def _filter_queries_by_positions(
    query_ids: list[str],
    queries: list[str],
    qrels: dict[str, Any],
    query_languages: dict[str, str],
    requested_positions: Set[int],
) -> tuple[list[str], list[str], dict[str, Any], dict[str, str]]:
    """
    Filter query_ids/queries/qrels/query_languages in sync by *position* (0-based index).

    This is used for datasets whose query IDs are non-numeric (e.g. BRIGHT aops),
    so we can still use compact numeric selectors like '0-99,120,200-210'.
    """
    if not requested_positions:
        raise ValueError("Empty --query-ids selector.")

    n = len(query_ids)
    bad = sorted([i for i in requested_positions if i < 0 or i >= n])
    if bad:
        raise ValueError(
            "Some requested query indices are out of range.\n"
            f"Valid range: 0..{max(0, n - 1)}\n"
            f"Bad indices (first 50): {bad[:50]}" + (" ..." if len(bad) > 50 else "")
        )

    filtered_query_ids: list[str] = []
    filtered_queries: list[str] = []
    for idx, (qid, q) in enumerate(zip(query_ids, queries)):
        if idx in requested_positions:
            filtered_query_ids.append(qid)
            filtered_queries.append(q)

    if not filtered_query_ids:
        raise ValueError("After applying --query-ids, zero queries remain to evaluate.")

    filtered_qrels = {qid: qrels[qid] for qid in filtered_query_ids if qid in qrels}
    filtered_query_languages = {qid: query_languages.get(qid, "unknown") for qid in filtered_query_ids}
    return filtered_query_ids, filtered_queries, filtered_qrels, filtered_query_languages


def _sample_queries(
    query_ids: list[str],
    queries: list[str],
    qrels: dict[str, Any],
    query_languages: dict[str, str],
    *,
    num_queries: int,
    seed: int,
) -> tuple[list[str], list[str], dict[str, Any], dict[str, str]]:
    """Uniformly sample ``num_queries`` queries from the dataset using ``seed``.

    Sampled positions are sorted so the returned lists preserve dataset
    order (keeps trace files / logs ordered the same way as a full run and
    keeps cache reuse predictable when qid order matters).

    When ``num_queries`` exceeds the dataset size we clamp to ``n_total``
    (returning every query, still ordered by dataset position) instead of
    erroring out. This is the contract sweeps depend on when a single
    ``--num-queries`` cap is applied across datasets of varying sizes
    (e.g. ``min(num_samples, total)`` budgeting for BCP+TRQA+BRIGHT in
    one shot). Without the clamp, callers would otherwise have to query
    every dataset's size up front just to apply the cap.
    """
    n_total = len(query_ids)
    if num_queries <= 0:
        raise ValueError(f"--num-queries must be > 0, got {num_queries}.")
    if num_queries > n_total:
        print(
            f"[INFO] --num-queries={num_queries} exceeds dataset size "
            f"{n_total}; clamping to all {n_total} queries (no sampling needed).",
            flush=True,
        )
        num_queries = n_total
    rng = random.Random(seed)
    sampled_positions = sorted(rng.sample(range(n_total), num_queries))
    filtered_query_ids = [query_ids[i] for i in sampled_positions]
    filtered_queries = [queries[i] for i in sampled_positions]
    filtered_qrels = {qid: qrels[qid] for qid in filtered_query_ids if qid in qrels}
    filtered_query_languages = {qid: query_languages.get(qid, "unknown") for qid in filtered_query_ids}
    return filtered_query_ids, filtered_queries, filtered_qrels, filtered_query_languages
