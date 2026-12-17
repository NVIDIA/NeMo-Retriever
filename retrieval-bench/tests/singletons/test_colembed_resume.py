# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Tests for resumable corpus indexing in the ColEmbed retriever singleton.

We bypass model loading by constructing ``_ColEmbedState`` via ``__new__`` and
patching ``_embed_one_batch`` with a deterministic fake. This lets us exercise
the shard / progress checkpoint logic without a GPU or network.

Sizing knobs used below:
- corpus_batch_size = 4
- checkpoint_every_n_batches = 2  (each shard = 2 batches = 8 docs)
- num_docs = 12  -> 3 batches -> 2 chunks (chunk 0: 8 docs, chunk 1: 4 docs)

ColEmbed-specific note: the model emits ColBERT-style per-token tensors of
shape ``[B, seq_len, dim]`` (vs HF dense's pooled ``[B, dim]``), so the fake
below also returns 3-D tensors and the tests assert the consolidated shape
is ``[N, seq_len, dim]``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import pytest

torch = pytest.importorskip("torch")

from retrieval_bench.singletons import colembed_retriever as mod  # noqa: E402
from retrieval_bench.singletons._shared import hash_corpus_ids10  # noqa: E402

_FAKE_SEQ_LEN = 4
_FAKE_DIM = 3


def _make_state(*, cache_dir: Path, checkpoint_every_n_batches: int = 2) -> mod._ColEmbedState:
    """Construct a _ColEmbedState without invoking model loading."""
    state = mod._ColEmbedState.__new__(mod._ColEmbedState)
    state.model_id = "fake/colembed"
    state.device = "cpu"
    state.max_scoring_batch_size = 4096
    state.batch_size = 1
    state.corpus_batch_size = 4
    state.top_k = 10
    state.cache_dir = cache_dir
    state.checkpoint_every_n_batches = int(checkpoint_every_n_batches)
    state.dataset_name = None
    state.corpus_ids = None
    state.corpus_markdown = None
    state.corpus_embeddings_cpu = None
    state.corpus_embeddings_gpu = None
    state.model = None
    return state


def _fake_batch_embed(batch: Sequence[object]) -> torch.Tensor:
    """
    Deterministic fake colembed output: ``[B, seq_len, dim]`` where each row
    is filled with ``hash(item) % 97 + token_idx + dim_idx`` so equal inputs
    produce equal tensors and order changes are detectable.
    """
    rows = []
    for item in batch:
        h = float(hash(str(item)) % 97)
        per_doc = []
        for s in range(_FAKE_SEQ_LEN):
            per_doc.append([h + float(s) + float(d) * 0.1 for d in range(_FAKE_DIM)])
        rows.append(per_doc)
    return torch.tensor(rows, dtype=torch.float16)


def test_indexing_completes_and_writes_consolidated_cache(tmp_path, monkeypatch):
    state = _make_state(cache_dir=tmp_path)
    monkeypatch.setattr(state, "_embed_one_batch", _fake_batch_embed)

    corpus_ids = [f"d{i}" for i in range(12)]
    items = [f"img-{i}" for i in range(12)]

    emb = state._load_or_build_corpus_embeddings(
        dataset_name="bright/biology",
        corpus_ids=corpus_ids,
        corpus=items,
    )

    assert emb.shape == (12, _FAKE_SEQ_LEN, _FAKE_DIM)
    chash = hash_corpus_ids10(corpus_ids)
    assert state._emb_path("bright/biology", corpus_ids_hash10=chash).exists()
    assert state._meta_path("bright/biology", corpus_ids_hash10=chash).exists()
    # Shards should be cleaned up on success.
    shards_dir = state._shards_dir("bright/biology", corpus_ids_hash10=chash)
    assert not shards_dir.exists() or not list(shards_dir.glob("*.pt"))

    # Meta should pin the per-token shape so future re-runs catch model drift.
    meta = state._load_meta("bright/biology", corpus_ids_hash10=chash)
    assert meta is not None
    assert meta.num_docs == 12
    assert meta.seq_len == _FAKE_SEQ_LEN
    assert meta.dim == _FAKE_DIM


def test_consolidated_cache_fast_path_skips_embedding(tmp_path, monkeypatch):
    """A second init with matching meta should not call the embedder at all."""
    state = _make_state(cache_dir=tmp_path)
    monkeypatch.setattr(state, "_embed_one_batch", _fake_batch_embed)

    corpus_ids = [f"d{i}" for i in range(12)]
    items = [f"img-{i}" for i in range(12)]
    first = state._load_or_build_corpus_embeddings(dataset_name="bright/biology", corpus_ids=corpus_ids, corpus=items)

    # Second pass: a fresh state pointed at the same cache dir; the embedder
    # raises if invoked, so passing proves we hit the meta.json fast path.
    state2 = _make_state(cache_dir=tmp_path)

    def boom(batch):  # pragma: no cover - guard, expected unreachable
        raise AssertionError("embedder should not be called on cache hit")

    monkeypatch.setattr(state2, "_embed_one_batch", boom)
    second = state2._load_or_build_corpus_embeddings(dataset_name="bright/biology", corpus_ids=corpus_ids, corpus=items)
    assert torch.equal(first, second)


def test_indexing_resumes_at_checkpoint_chunk_boundary(tmp_path, monkeypatch):
    state = _make_state(cache_dir=tmp_path)

    corpus_ids = [f"d{i}" for i in range(12)]
    items = [f"img-{i}" for i in range(12)]
    # 3 batches, 2 chunks (chunk 0 = batches 0-1, chunk 1 = batch 2).
    # Interrupt mid-batch-3 (i.e. after the chunk-0 shard has been flushed).
    call_count = {"n": 0}

    def flaky_embed(chunk: Sequence[object]) -> torch.Tensor:
        call_count["n"] += 1
        if call_count["n"] == 3:
            raise RuntimeError("simulated preemption mid-batch 3")
        return _fake_batch_embed(chunk)

    monkeypatch.setattr(state, "_embed_one_batch", flaky_embed)
    with pytest.raises(RuntimeError, match="simulated preemption"):
        state._load_or_build_corpus_embeddings(
            dataset_name="bright/biology",
            corpus_ids=corpus_ids,
            corpus=items,
        )

    chash = hash_corpus_ids10(corpus_ids)
    shards_dir = state._shards_dir("bright/biology", corpus_ids_hash10=chash)
    assert (shards_dir / "c00000000.pt").exists()  # chunk 0 (batches 0-1) flushed
    assert not (shards_dir / "c00000001.pt").exists()  # chunk 1 not flushed yet
    progress_path = state._progress_path("bright/biology", corpus_ids_hash10=chash)
    assert progress_path.exists()

    # Second pass resumes; should only re-run batch 2 (the last chunk's batch).
    state2 = _make_state(cache_dir=tmp_path)
    second_calls = {"n": 0}

    def good_embed(chunk: Sequence[object]) -> torch.Tensor:
        second_calls["n"] += 1
        return _fake_batch_embed(chunk)

    monkeypatch.setattr(state2, "_embed_one_batch", good_embed)
    emb = state2._load_or_build_corpus_embeddings(
        dataset_name="bright/biology",
        corpus_ids=corpus_ids,
        corpus=items,
    )

    assert emb.shape == (12, _FAKE_SEQ_LEN, _FAKE_DIM)
    # Chunk 0 (batches 0-1) was already on disk; only batch 2 needed re-running.
    assert second_calls["n"] == 1

    # Compare against an unbroken oracle run.
    oracle_state = _make_state(cache_dir=tmp_path / "oracle")
    monkeypatch.setattr(oracle_state, "_embed_one_batch", _fake_batch_embed)
    oracle_emb = oracle_state._load_or_build_corpus_embeddings(
        dataset_name="bright/biology",
        corpus_ids=corpus_ids,
        corpus=items,
    )
    assert torch.equal(emb, oracle_emb)


def test_interruption_inside_first_chunk_loses_only_that_chunk(tmp_path, monkeypatch):
    """Interrupting before any chunk flushes means batch 0's work is lost."""
    state = _make_state(cache_dir=tmp_path)

    corpus_ids = [f"d{i}" for i in range(12)]
    items = [f"img-{i}" for i in range(12)]
    call_count = {"n": 0}

    def flaky_embed(chunk: Sequence[object]) -> torch.Tensor:
        call_count["n"] += 1
        if call_count["n"] == 2:  # fail mid-batch-2 within chunk 0
            raise RuntimeError("simulated preemption")
        return _fake_batch_embed(chunk)

    monkeypatch.setattr(state, "_embed_one_batch", flaky_embed)
    with pytest.raises(RuntimeError, match="simulated preemption"):
        state._load_or_build_corpus_embeddings(
            dataset_name="bright/biology",
            corpus_ids=corpus_ids,
            corpus=items,
        )

    chash = hash_corpus_ids10(corpus_ids)
    shards_dir = state._shards_dir("bright/biology", corpus_ids_hash10=chash)
    # Nothing was flushed yet because the chunk wasn't complete.
    assert not (shards_dir / "c00000000.pt").exists()


def test_indexing_resets_on_progress_param_mismatch(tmp_path, monkeypatch):
    state = _make_state(cache_dir=tmp_path)
    monkeypatch.setattr(state, "_embed_one_batch", _fake_batch_embed)

    corpus_ids = [f"d{i}" for i in range(12)]
    items = [f"img-{i}" for i in range(12)]
    chash = hash_corpus_ids10(corpus_ids)

    shards_dir = state._shards_dir("bright/biology", corpus_ids_hash10=chash)
    shards_dir.mkdir(parents=True, exist_ok=True)
    # Seed a stale shard with mismatching layout/params.
    torch.save(
        torch.zeros((99, _FAKE_SEQ_LEN, _FAKE_DIM), dtype=torch.float16),
        shards_dir / "c00000000.pt",
    )
    progress_path = state._progress_path("bright/biology", corpus_ids_hash10=chash)
    progress_path.write_text('{"batch_size": 99999, "num_batches": 1}', encoding="utf-8")

    emb = state._load_or_build_corpus_embeddings(
        dataset_name="bright/biology",
        corpus_ids=corpus_ids,
        corpus=items,
    )
    assert emb.shape == (12, _FAKE_SEQ_LEN, _FAKE_DIM)

    oracle_state = _make_state(cache_dir=tmp_path / "oracle")
    monkeypatch.setattr(oracle_state, "_embed_one_batch", _fake_batch_embed)
    oracle_emb = oracle_state._load_or_build_corpus_embeddings(
        dataset_name="bright/biology",
        corpus_ids=corpus_ids,
        corpus=items,
    )
    assert torch.equal(emb, oracle_emb)


def test_changing_checkpoint_every_n_batches_creates_new_cache(tmp_path, monkeypatch):
    """``cev`` is folded into the run_key, so changing it routes to a new dir."""
    state_a = _make_state(cache_dir=tmp_path, checkpoint_every_n_batches=2)
    monkeypatch.setattr(state_a, "_embed_one_batch", _fake_batch_embed)
    corpus_ids = [f"d{i}" for i in range(12)]
    items = [f"img-{i}" for i in range(12)]

    state_a._load_or_build_corpus_embeddings(dataset_name="bright/biology", corpus_ids=corpus_ids, corpus=items)
    chash = hash_corpus_ids10(corpus_ids)
    dir_a = state_a._index_dir("bright/biology", corpus_ids_hash10=chash)
    assert (dir_a / "embeddings.pt").exists()

    # Different cev -> different run_key -> different dir; the embedder must
    # be reinvoked (we'd raise if it weren't, since the prior cache is in a
    # sibling dir we never touch).
    state_b = _make_state(cache_dir=tmp_path, checkpoint_every_n_batches=3)
    monkeypatch.setattr(state_b, "_embed_one_batch", _fake_batch_embed)
    state_b._load_or_build_corpus_embeddings(dataset_name="bright/biology", corpus_ids=corpus_ids, corpus=items)
    dir_b = state_b._index_dir("bright/biology", corpus_ids_hash10=chash)
    assert dir_b != dir_a
    assert (dir_b / "embeddings.pt").exists()


def test_corpus_id_change_routes_to_new_cache(tmp_path, monkeypatch):
    """Changing corpus_ids changes the hash -> new dir, even with same dataset name."""
    state = _make_state(cache_dir=tmp_path)
    monkeypatch.setattr(state, "_embed_one_batch", _fake_batch_embed)

    ids_a = [f"d{i}" for i in range(8)]
    ids_b = [f"e{i}" for i in range(8)]
    items = [f"img-{i}" for i in range(8)]

    state._load_or_build_corpus_embeddings(dataset_name="bright/biology", corpus_ids=ids_a, corpus=items)
    state._load_or_build_corpus_embeddings(dataset_name="bright/biology", corpus_ids=ids_b, corpus=items)

    h_a = hash_corpus_ids10(ids_a)
    h_b = hash_corpus_ids10(ids_b)
    assert h_a != h_b
    assert state._emb_path("bright/biology", corpus_ids_hash10=h_a).exists()
    assert state._emb_path("bright/biology", corpus_ids_hash10=h_b).exists()
