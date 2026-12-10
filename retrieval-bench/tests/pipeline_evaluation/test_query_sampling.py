# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Tests for the ``--num-queries`` / ``--seed`` random sampling helpers added to
``retrieval_bench.cli.query_selection``.

Covers:
  * deterministic sampling under a fixed seed,
  * different seeds picking different samples,
  * error paths (zero / negative N),
  * oversize-N clamping (N > dataset size returns all queries, no error),
  * dataset-order invariant (sampled IDs come back in dataset order),
  * CLI-level mutual exclusivity between ``--query-ids`` and ``--num-queries``.
"""

from __future__ import annotations

import pytest
from typer.testing import CliRunner

from retrieval_bench.cli import evaluate as evaluate_cli
from retrieval_bench.cli import pipeline_evaluation as pipeline_cli
from retrieval_bench.cli import query_selection
from retrieval_bench.cli.evaluate import app as evaluate_app
from retrieval_bench.cli.query_selection import (
    _filter_queries_by_ids,
    _filter_queries_by_positions,
    _parse_index_selector,
    _parse_query_ids_selector,
    _sample_queries,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def dataset():
    """A 10-element synthetic dataset, sized so collisions across seeds are unlikely."""
    n = 10
    query_ids = [f"q{i}" for i in range(n)]
    queries = [f"query text {i}" for i in range(n)]
    qrels = {qid: {f"doc_{qid}": 1} for qid in query_ids}
    query_languages = {qid: "english" for qid in query_ids}
    return query_ids, queries, qrels, query_languages


# ---------------------------------------------------------------------------
# Helper-level tests
# ---------------------------------------------------------------------------


class TestSharedSelectorWiring:
    def test_evaluate_cli_uses_shared_helpers(self):
        assert evaluate_cli._parse_query_ids_selector is query_selection._parse_query_ids_selector
        assert evaluate_cli._parse_index_selector is query_selection._parse_index_selector
        assert evaluate_cli._filter_queries_by_ids is query_selection._filter_queries_by_ids
        assert evaluate_cli._filter_queries_by_positions is query_selection._filter_queries_by_positions
        assert evaluate_cli._sample_queries is query_selection._sample_queries

    def test_pipeline_utils_cli_uses_shared_helpers(self):
        assert pipeline_cli._parse_query_ids_selector is query_selection._parse_query_ids_selector
        assert pipeline_cli._parse_index_selector is query_selection._parse_index_selector
        assert pipeline_cli._filter_queries_by_ids is query_selection._filter_queries_by_ids
        assert pipeline_cli._filter_queries_by_positions is query_selection._filter_queries_by_positions


class TestQuerySelectorValidation:
    def test_parse_query_ids_rejects_empty_and_malformed_tokens(self):
        with pytest.raises(ValueError, match="Empty --query-ids selector"):
            _parse_query_ids_selector(" , ")
        with pytest.raises(ValueError, match="Invalid id token 'abc'"):
            _parse_query_ids_selector("abc")
        with pytest.raises(ValueError, match="Invalid range token '0-'"):
            _parse_query_ids_selector("0-")

    def test_parse_query_ids_rejects_descending_and_negative_ranges(self):
        with pytest.raises(ValueError, match="Range start must be <= end"):
            _parse_query_ids_selector("4-2")
        with pytest.raises(ValueError, match="Query IDs must be >= 0"):
            _parse_query_ids_selector("1--2")

    def test_parse_index_selector_rejects_negative_and_descending_ranges(self):
        with pytest.raises(ValueError, match="Indices must be >= 0"):
            _parse_index_selector("1--2")
        with pytest.raises(ValueError, match="Range start must be <= end"):
            _parse_index_selector("4-2")

    def test_filter_by_ids_rejects_missing_requested_ids(self):
        with pytest.raises(ValueError, match="Missing IDs: 3"):
            _filter_queries_by_ids(
                ["1", "2"],
                ["q1", "q2"],
                {"1": {"d1": 1}, "2": {"d2": 1}},
                {"1": "english", "2": "english"},
                {"1", "3"},
            )

    def test_filter_by_positions_rejects_out_of_range_indices(self):
        with pytest.raises(ValueError, match="out of range"):
            _filter_queries_by_positions(
                ["q0", "q1"],
                ["query 0", "query 1"],
                {"q0": {"d0": 1}, "q1": {"d1": 1}},
                {"q0": "english", "q1": "english"},
                {0, 2},
            )


class TestSampleQueriesDeterminism:
    def test_same_seed_same_sample(self, dataset):
        query_ids, queries, qrels, query_languages = dataset

        ids_a, qs_a, qrels_a, lang_a = _sample_queries(
            query_ids,
            queries,
            qrels,
            query_languages,
            num_queries=5,
            seed=42,
        )
        ids_b, qs_b, qrels_b, lang_b = _sample_queries(
            query_ids,
            queries,
            qrels,
            query_languages,
            num_queries=5,
            seed=42,
        )

        assert ids_a == ids_b
        assert qs_a == qs_b
        assert qrels_a == qrels_b
        assert lang_a == lang_b

    def test_different_seeds_produce_different_samples(self, dataset):
        query_ids, queries, qrels, query_languages = dataset

        ids_a, *_ = _sample_queries(
            query_ids,
            queries,
            qrels,
            query_languages,
            num_queries=5,
            seed=1,
        )
        ids_b, *_ = _sample_queries(
            query_ids,
            queries,
            qrels,
            query_languages,
            num_queries=5,
            seed=2,
        )

        # With n=10 and k=5 there are C(10,5)=252 distinct unordered subsets,
        # so two arbitrary seeds collide ~0.4% of the time; seeds 1 and 2 do
        # produce different samples for ``random.Random.sample``.
        assert ids_a != ids_b

    def test_default_global_rng_is_not_used(self, dataset):
        """Calling the sampler must not depend on / mutate the global RNG."""
        import random

        random.seed(123)
        before = random.random()

        random.seed(123)
        _sample_queries(
            *dataset,
            num_queries=3,
            seed=999,
        )
        after = random.random()

        # If _sample_queries leaked into the global RNG, ``after`` would
        # differ from ``before``.
        assert before == after


class TestQwenRerankerSeed:
    def test_evaluation_seed_is_passed_to_qwen_reranker(self):
        overrides = {}

        evaluate_cli._set_qwen_reranker_seed_from_evaluation("qwen3-reranker-4b", overrides, 17)

        assert overrides["seed"] == 17

    def test_explicit_qwen_reranker_seed_takes_precedence(self):
        overrides = {"seed": 23}

        evaluate_cli._set_qwen_reranker_seed_from_evaluation("qwen3-reranker-4b", overrides, 17)

        assert overrides["seed"] == 23

    def test_non_qwen_reranker_does_not_receive_seed(self):
        overrides = {}

        evaluate_cli._set_qwen_reranker_seed_from_evaluation("llama-nemotron-rerank-1b-v2", overrides, 17)

        assert "seed" not in overrides


class TestSampleQueriesValidation:
    def test_zero_raises(self, dataset):
        with pytest.raises(ValueError, match="must be > 0"):
            _sample_queries(*dataset, num_queries=0, seed=42)

    def test_negative_raises(self, dataset):
        with pytest.raises(ValueError, match="must be > 0"):
            _sample_queries(*dataset, num_queries=-3, seed=42)

    def test_oversize_clamps_to_total(self, dataset, capfd):
        """``num_queries > n_total`` clamps to all queries instead of erroring.

        This is the contract sweeps depend on when they apply a single
        ``--num-queries`` cap (e.g. 200) across datasets of varying
        sizes -- a 103-query BRIGHT subset should return all 103, not
        crash.
        """
        query_ids, queries, qrels, query_languages = dataset
        n_total = len(query_ids)

        ids, qs, fqrels, lang = _sample_queries(
            query_ids,
            queries,
            qrels,
            query_languages,
            num_queries=n_total + 5,
            seed=42,
        )

        assert set(ids) == set(query_ids)
        assert len(ids) == n_total
        # Clamping should be loud so sweep logs surface that the cap
        # didn't fire on this dataset.
        captured = capfd.readouterr()
        assert "clamping" in captured.out.lower() or "clamping" in captured.err.lower()

    def test_exact_size_ok(self, dataset):
        query_ids, queries, qrels, query_languages = dataset
        n_total = len(query_ids)

        ids, *_ = _sample_queries(
            query_ids,
            queries,
            qrels,
            query_languages,
            num_queries=n_total,
            seed=42,
        )

        assert set(ids) == set(query_ids)
        assert len(ids) == n_total


class TestSampleQueriesOrdering:
    def test_returned_ids_are_in_dataset_order(self, dataset):
        query_ids, queries, qrels, query_languages = dataset
        ids, qs, _qrels, _lang = _sample_queries(
            query_ids,
            queries,
            qrels,
            query_languages,
            num_queries=6,
            seed=7,
        )

        # Original positions of returned ids must be strictly increasing.
        positions = [query_ids.index(qid) for qid in ids]
        assert positions == sorted(positions)
        # Query texts line up with ids 1:1.
        assert qs == [queries[p] for p in positions]


# ---------------------------------------------------------------------------
# CLI-level mutual-exclusivity test
# ---------------------------------------------------------------------------


class TestCliMutualExclusivity:
    """``--query-ids`` and ``--num-queries`` must not be combined."""

    def _assert_mutex_error(self, result):
        assert result.exit_code != 0
        combined = result.stdout + (result.stderr or "") if hasattr(result, "stderr") else result.stdout
        assert "mutually exclusive" in combined

    def test_dense_retrieval_rejects_both(self):
        runner = CliRunner()
        result = runner.invoke(
            evaluate_app,
            [
                "dense-retrieval",
                "--dataset-name",
                "bright/biology",
                "--backend",
                "llama-nv-embed-reasoning-3b",
                "--query-ids",
                "0-9",
                "--num-queries",
                "3",
            ],
        )
        self._assert_mutex_error(result)

    def test_agentic_retrieval_rejects_both(self):
        runner = CliRunner()
        result = runner.invoke(
            evaluate_app,
            [
                "agentic-retrieval",
                "--dataset-name",
                "bright/biology",
                "--backend",
                "llama-nv-embed-reasoning-3b",
                "--llm-model",
                "dummy/model",
                "--query-ids",
                "0-9",
                "--num-queries",
                "3",
            ],
        )
        self._assert_mutex_error(result)
