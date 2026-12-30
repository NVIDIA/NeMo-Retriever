# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("faiss")

from retrieval_bench.singletons import hf_dense_retriever as mod  # noqa: E402


def _make_state(*, cache_dir: Path, ann_cache_dir: Path) -> mod._HfDenseState:
    state = mod._HfDenseState.__new__(mod._HfDenseState)
    state.model_id = "fake/model"
    state.device = "cpu"
    state.max_length = 16
    state.pooling = "mean"
    state.doc_prefix = ""
    state.query_prefix = None
    state.task_description = ""
    state.score_scale = 1.0
    state.batch_size = 1
    state.corpus_batch_size = 4
    state.max_scoring_batch_size = 4096
    state.top_k = 2
    state.cache_dir = cache_dir
    state.use_sdpa_mask = False
    state.quantization = "none"
    state.embedding_dim = None
    state.checkpoint_every_n_batches = 2
    state.embedding_rank = 0
    state.embedding_world_size = 1
    state.ann_backend = "faiss"
    state.ann_index = "Flat"
    state.ann_cache_dir = ann_cache_dir
    state.dataset_name = None
    state.corpus_ids = None
    state.corpus_id_to_idx = None
    state.corpus_markdown = None
    state.corpus_embeddings_cpu = None
    state.corpus_embeddings_gpu = None
    state.ann_index_obj = None
    state.ann_docids = None
    state.tokenizer = None
    state.model = None
    return state


def test_faiss_round_trip_uses_separate_cache_tree(tmp_path, monkeypatch):
    state = _make_state(cache_dir=tmp_path / "embeddings", ann_cache_dir=tmp_path / "faiss")
    corpus_ids = ["d0", "d1", "d2"]
    embeddings = torch.tensor(
        [
            [1.0, 0.0],
            [0.0, 1.0],
            [0.7, 0.7],
        ],
        dtype=torch.float16,
    )

    monkeypatch.setattr(state, "_load_or_build_corpus_embeddings", lambda **kwargs: embeddings)
    index = state._load_or_build_faiss_index(
        dataset_name="browsecomp_plus/gold",
        corpus_ids=corpus_ids,
        corpus_markdown=["a", "b", "c"],
    )

    assert index.ntotal == 3
    chash = mod._hash_corpus_ids10(corpus_ids)
    assert state._faiss_index_path("browsecomp_plus/gold", corpus_ids_hash10=chash).exists()
    assert state._faiss_meta_path("browsecomp_plus/gold", corpus_ids_hash10=chash).exists()
    assert state._faiss_docids_path("browsecomp_plus/gold", corpus_ids_hash10=chash).exists()
    assert state._faiss_index_path("browsecomp_plus/gold", corpus_ids_hash10=chash).name == "index.faiss"
    assert "index_flat__" in str(state._faiss_dir("browsecomp_plus/gold", corpus_ids_hash10=chash))
    meta = json.loads(state._faiss_meta_path("browsecomp_plus/gold", corpus_ids_hash10=chash).read_text())
    assert meta["ann_backend"] == "faiss"
    assert meta["ann_index"] == "Flat"


def test_faiss_cache_key_is_flat_only(tmp_path):
    state = _make_state(cache_dir=tmp_path / "embeddings", ann_cache_dir=tmp_path / "faiss")
    chash = mod._hash_corpus_ids10(["d0", "d1"])

    path = state._faiss_dir("browsecomp_plus/gold", corpus_ids_hash10=chash)

    assert "index_flat__" in str(path)
    assert "train" not in str(path)
    assert "nprobe" not in str(path)


def test_faiss_scores_apply_score_scale(tmp_path, monkeypatch):
    state = _make_state(cache_dir=tmp_path / "embeddings", ann_cache_dir=tmp_path / "faiss")
    state.score_scale = 100.0
    corpus_ids = ["d0", "d1"]
    embeddings = torch.tensor(
        [
            [1.0, 0.0],
            [0.0, 1.0],
        ],
        dtype=torch.float16,
    )

    monkeypatch.setattr(state, "_load_or_build_corpus_embeddings", lambda **kwargs: embeddings)
    state.ann_index_obj = state._load_or_build_faiss_index(
        dataset_name="browsecomp_plus/gold",
        corpus_ids=corpus_ids,
        corpus_markdown=["a", "b"],
    )

    indices, scores = state.search_faiss(torch.tensor([0.25, 0.75]), fetch_k=2)

    assert indices == [1, 0]
    assert scores == pytest.approx([75.0, 25.0])


def test_trqa_wiki_uses_wiki_partial_flat_faiss(tmp_path, monkeypatch):
    state = _make_state(cache_dir=tmp_path / "embeddings", ann_cache_dir=tmp_path / "faiss")
    monkeypatch.setattr(state, "_load_or_build_corpus_embeddings", lambda **kwargs: torch.ones((2, 2)))

    index = state._load_or_build_faiss_index(
        dataset_name="trqa/wiki1",
        corpus_ids=["d0", "d1"],
        corpus_markdown=["a", "b"],
    )

    assert index.ntotal == 2
    chash = mod._hash_corpus_ids10(["d0", "d1"])
    assert "trqa__wiki_partial" in state._faiss_dir("trqa__wiki_partial", corpus_ids_hash10=chash).parts
