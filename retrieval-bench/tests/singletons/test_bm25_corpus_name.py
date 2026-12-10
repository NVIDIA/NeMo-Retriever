# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Tests for the BM25 retriever's corpus_name cache-key collapse.

These verify that ``trqa/wiki1`` and ``trqa/wiki2`` (which alias the same
on-disk corpus split) produce identical BM25 cache paths so they share the
expensive index build. For every other dataset where there is no alias,
``corpus_name == dataset_name`` and the cache path is unchanged.

The tests deliberately do not require bm25s/PyStemmer to be installed: we
construct ``_Bm25sState`` via ``__new__`` and only exercise the cache-key /
path helpers.
"""

from __future__ import annotations

from pathlib import Path

# Import path helpers from the BM25 module; importing the module itself does
# NOT require bm25s (bm25s is only imported lazily inside ``init``).
from retrieval_bench.pipeline_evaluation.corpus_source import corpus_name_for_dataset
from retrieval_bench.singletons import bm25s_retriever as bm25_mod


def test_corpus_name_for_dataset_collapses_wiki_aliases() -> None:
    assert corpus_name_for_dataset("trqa/wiki1") == "trqa__wiki_partial"
    assert corpus_name_for_dataset("trqa/wiki2") == "trqa__wiki_partial"
    # Identity for every non-aliased dataset.
    assert corpus_name_for_dataset("bright/biology") == "bright/biology"
    assert corpus_name_for_dataset("browsecomp_plus/gold") == "browsecomp_plus/gold"
    assert corpus_name_for_dataset("trqa/ecommerce") == "trqa/ecommerce"


def _make_eager_state(*, dataset_name: str, cache_dir: Path) -> bm25_mod._Bm25sState:
    """Build a _Bm25sState without invoking the actual BM25 build."""
    state = bm25_mod._Bm25sState.__new__(bm25_mod._Bm25sState)
    state.dataset_name = str(dataset_name)
    state.corpus_name = corpus_name_for_dataset(state.dataset_name)
    state.top_k = 10
    state.cache_dir = cache_dir
    state.k1 = 0.9
    state.b = 0.4
    state.corpus_ids = ["d0", "d1", "d2"]
    state.corpus_markdown = ["a", "b", "c"]
    state.stemmer_language = "english"
    state.stopwords_language = "en"
    # Deterministic hash so wiki1/wiki2 instances produce identical hashes.
    state.corpus_ids_hash10 = "0123456789"
    return state


def test_eager_bm25_index_dir_collapses_wiki_aliases(tmp_path) -> None:
    state1 = _make_eager_state(dataset_name="trqa/wiki1", cache_dir=tmp_path)
    state2 = _make_eager_state(dataset_name="trqa/wiki2", cache_dir=tmp_path)
    assert state1._index_dir() == state2._index_dir()
    assert "trqa__wiki_partial" in state1._index_dir().parts
    assert "trqa__wiki1" not in state1._index_dir().parts
    assert "trqa__wiki2" not in state1._index_dir().parts


def test_eager_bm25_index_dir_unchanged_for_non_aliased_datasets(tmp_path) -> None:
    state = _make_eager_state(dataset_name="bright/biology", cache_dir=tmp_path)
    assert "bright__biology" in state._index_dir().parts


def test_eager_bm25_meta_round_trip_uses_corpus_name(tmp_path) -> None:
    state = _make_eager_state(dataset_name="trqa/wiki1", cache_dir=tmp_path)
    meta = state._build_meta()
    assert meta.corpus_name == "trqa__wiki_partial"

    # Round-trip via to_json -> _load_meta. Write the meta file by hand
    # since the helper writes through _index_dir() which we keep empty.
    state._index_dir().mkdir(parents=True, exist_ok=True)
    state._write_meta_atomic(meta)
    loaded = state._load_meta()
    assert loaded is not None
    assert loaded.corpus_name == "trqa__wiki_partial"
    assert state._meta_matches(loaded)

    # Legacy meta files (pre-refactor) only carried "dataset_name" as the
    # cache-key field. Hand-write one and verify the loader promotes it.
    import json

    p = state._meta_path()
    legacy = {
        "dataset_name": "trqa__wiki_partial",
        "stemmer_language": "english",
        "num_docs": 3,
        "corpus_ids_hash10": "0123456789",
        "k1": 0.9,
        "b": 0.4,
    }
    p.write_text(json.dumps(legacy), encoding="utf-8")
    loaded_legacy = state._load_meta()
    assert loaded_legacy is not None
    assert loaded_legacy.corpus_name == "trqa__wiki_partial"
    assert state._meta_matches(loaded_legacy)
