# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Tests for resumable corpus indexing in the HF dense retriever singleton.

We bypass model loading by constructing ``_HfDenseState`` via ``__new__`` and
patching ``_embed_one_batch`` with a deterministic fake. This lets us exercise
the shard / progress checkpoint logic without a GPU or network.

Sizing knobs used below:
- corpus_batch_size = 4
- checkpoint_every_n_batches = 2  (each shard = 2 batches = 8 docs)
- num_docs = 12  -> 3 batches -> 2 chunks (chunk 0: 8 docs, chunk 1: 4 docs)
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import pytest

torch = pytest.importorskip("torch")

from retrieval_bench.singletons import hf_dense_retriever as mod  # noqa: E402


def _make_state(*, cache_dir: Path, checkpoint_every_n_batches: int = 2) -> mod._HfDenseState:
    """Construct an _HfDenseState without invoking model loading."""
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
    state.top_k = 10
    state.cache_dir = cache_dir
    state.use_sdpa_mask = False
    state.quantization = "none"
    state.embedding_dim = None
    state.checkpoint_every_n_batches = int(checkpoint_every_n_batches)
    state.embedding_rank = 0
    state.embedding_world_size = 1
    state.backend_adapter = "hf"
    state.dataset_name = None
    state.corpus_ids = None
    state.corpus_id_to_idx = None
    state.corpus_markdown = None
    state.corpus_embeddings_cpu = None
    state.corpus_embeddings_gpu = None
    state.tokenizer = None
    state.model = None
    return state


def test_backend_adapter_separates_non_hf_cache_key(tmp_path):
    hf_state = _make_state(cache_dir=tmp_path)
    vllm_state = _make_state(cache_dir=tmp_path)
    vllm_state.backend_adapter = "vllm"
    corpus_ids = ["d0", "d1"]
    corpus_ids_hash10 = mod._hash_corpus_ids10(corpus_ids)

    hf_path = hf_state._emb_path("bright/biology", corpus_ids_hash10=corpus_ids_hash10)
    vllm_path = vllm_state._emb_path("bright/biology", corpus_ids_hash10=corpus_ids_hash10)

    assert hf_path != vllm_path
    assert "adapter_vllm" in str(vllm_path)
    assert "adapter_hf" not in str(hf_path)
    assert "ns_unnamed" not in str(hf_path)
    assert (
        hf_state._build_meta(corpus_name="bright", corpus_ids_hash10=corpus_ids_hash10, num_docs=2).backend_adapter
        == "hf"
    )
    assert (
        vllm_state._build_meta(corpus_name="bright", corpus_ids_hash10=corpus_ids_hash10, num_docs=2).backend_adapter
        == "vllm"
    )
    assert (
        vllm_state._build_meta(
            corpus_name="bright",
            corpus_ids_hash10=corpus_ids_hash10,
            num_docs=2,
        ).adapter_config_fingerprint
        == ""
    )


def test_adapter_config_fingerprint_separates_non_hf_cache_key(tmp_path):
    vllm_default = _make_state(cache_dir=tmp_path)
    vllm_a = _make_state(cache_dir=tmp_path)
    vllm_b = _make_state(cache_dir=tmp_path)
    for state in (vllm_default, vllm_a, vllm_b):
        state.backend_adapter = "vllm"
    vllm_a.adapter_config_fingerprint = "abc123"
    vllm_b.adapter_config_fingerprint = "def456"
    corpus_ids_hash10 = mod._hash_corpus_ids10(["d0", "d1"])

    default_path = vllm_default._emb_path("bright/biology", corpus_ids_hash10=corpus_ids_hash10)
    path_a = vllm_a._emb_path("bright/biology", corpus_ids_hash10=corpus_ids_hash10)
    path_b = vllm_b._emb_path("bright/biology", corpus_ids_hash10=corpus_ids_hash10)

    assert default_path != path_a
    assert path_a != path_b
    assert "adapter_vllm__" in str(default_path)
    assert "adapter_vllm_cfg_abc123" in str(path_a)
    assert (
        vllm_a._build_meta(
            corpus_name="bright",
            corpus_ids_hash10=corpus_ids_hash10,
            num_docs=2,
        ).adapter_config_fingerprint
        == "abc123"
    )


def _fake_batch_embed(texts: Sequence[str]) -> torch.Tensor:
    """Deterministic fake: each row is [hash%97, len(text), index_in_chunk]."""
    rows = []
    for i, t in enumerate(texts):
        rows.append([float(hash(t) % 97), float(len(t)), float(i)])
    return torch.tensor(rows, dtype=torch.float16)


def test_indexing_completes_and_writes_consolidated_cache(tmp_path, monkeypatch):
    state = _make_state(cache_dir=tmp_path)
    monkeypatch.setattr(state, "_embed_one_batch", _fake_batch_embed)

    corpus_ids = [f"d{i}" for i in range(12)]
    texts = [f"text-{i}" for i in range(12)]

    emb = state._load_or_build_corpus_embeddings(
        dataset_name="bright/biology",
        corpus_ids=corpus_ids,
        corpus_markdown=texts,
    )

    assert emb.shape[0] == 12
    chash = mod._hash_corpus_ids10(corpus_ids)
    assert state._emb_path("bright/biology", corpus_ids_hash10=chash).exists()
    assert state._meta_path("bright/biology", corpus_ids_hash10=chash).exists()
    # Shards should be cleaned up on success.
    shards_dir = state._shards_dir("bright/biology", corpus_ids_hash10=chash)
    assert not shards_dir.exists() or not list(shards_dir.glob("*.pt"))


def test_nonzero_rank_exits_when_consolidated_cache_exists(tmp_path, monkeypatch):
    state = _make_state(cache_dir=tmp_path)
    monkeypatch.setattr(state, "_embed_one_batch", _fake_batch_embed)

    corpus_ids = [f"d{i}" for i in range(12)]
    texts = [f"text-{i}" for i in range(12)]

    emb = state._load_or_build_corpus_embeddings(
        dataset_name="bright/biology",
        corpus_ids=corpus_ids,
        corpus_markdown=texts,
    )
    assert emb.shape[0] == 12

    rank1 = _make_state(cache_dir=tmp_path)
    rank1.embedding_world_size = 2
    rank1.embedding_rank = 1

    def fail_torch_load(*args, **kwargs):
        raise AssertionError("nonzero rank should not load consolidated embeddings")

    def fail_embed(*args, **kwargs):
        raise AssertionError("nonzero rank should not embed after consolidated cache exists")

    monkeypatch.setattr(mod.torch, "load", fail_torch_load)
    monkeypatch.setattr(rank1, "_embed_one_batch", fail_embed)

    with pytest.raises(SystemExit) as exc:
        rank1._load_or_build_corpus_embeddings(
            dataset_name="bright/biology",
            corpus_ids=corpus_ids,
            corpus_markdown=texts,
        )

    assert exc.value.code == 0


def test_indexing_resumes_at_checkpoint_chunk_boundary(tmp_path, monkeypatch):
    state = _make_state(cache_dir=tmp_path)

    corpus_ids = [f"d{i}" for i in range(12)]
    texts = [f"text-{i}" for i in range(12)]
    # 3 batches, 2 chunks (chunk 0 = batches 0-1, chunk 1 = batch 2).
    # Interrupt mid-batch-3 (i.e. after the chunk-0 shard has been flushed).
    call_count = {"n": 0}

    def flaky_embed(chunk: Sequence[str]) -> torch.Tensor:
        call_count["n"] += 1
        if call_count["n"] == 3:
            raise RuntimeError("simulated preemption mid-batch 3")
        return _fake_batch_embed(chunk)

    monkeypatch.setattr(state, "_embed_one_batch", flaky_embed)
    with pytest.raises(RuntimeError, match="simulated preemption"):
        state._load_or_build_corpus_embeddings(
            dataset_name="bright/biology",
            corpus_ids=corpus_ids,
            corpus_markdown=texts,
        )

    chash = mod._hash_corpus_ids10(corpus_ids)
    shards_dir = state._shards_dir("bright/biology", corpus_ids_hash10=chash)
    assert (shards_dir / "c00000000.pt").exists()  # chunk 0 (batches 0-1) flushed
    assert not (shards_dir / "c00000001.pt").exists()  # chunk 1 not flushed yet
    progress_path = state._progress_path("bright/biology", corpus_ids_hash10=chash)
    assert progress_path.exists()

    # Second pass resumes; should only re-run batch 2 (the last chunk's batch).
    state2 = _make_state(cache_dir=tmp_path)
    second_calls = {"n": 0}

    def good_embed(chunk: Sequence[str]) -> torch.Tensor:
        second_calls["n"] += 1
        return _fake_batch_embed(chunk)

    monkeypatch.setattr(state2, "_embed_one_batch", good_embed)
    emb = state2._load_or_build_corpus_embeddings(
        dataset_name="bright/biology",
        corpus_ids=corpus_ids,
        corpus_markdown=texts,
    )

    assert emb.shape[0] == 12
    # Chunk 0 (batches 0-1) was already on disk; only batch 2 needed re-running.
    assert second_calls["n"] == 1

    # Compare against an unbroken oracle run.
    oracle_state = _make_state(cache_dir=tmp_path / "oracle")
    monkeypatch.setattr(oracle_state, "_embed_one_batch", _fake_batch_embed)
    oracle_emb = oracle_state._load_or_build_corpus_embeddings(
        dataset_name="bright/biology",
        corpus_ids=corpus_ids,
        corpus_markdown=texts,
    )
    assert torch.equal(emb, oracle_emb)


def test_interruption_inside_first_chunk_loses_only_that_chunk(tmp_path, monkeypatch):
    """Interrupting before any chunk flushes means batch 0's work is lost."""
    state = _make_state(cache_dir=tmp_path)

    corpus_ids = [f"d{i}" for i in range(12)]
    texts = [f"text-{i}" for i in range(12)]
    call_count = {"n": 0}

    def flaky_embed(chunk: Sequence[str]) -> torch.Tensor:
        call_count["n"] += 1
        if call_count["n"] == 2:  # fail mid-batch-2 within chunk 0
            raise RuntimeError("simulated preemption")
        return _fake_batch_embed(chunk)

    monkeypatch.setattr(state, "_embed_one_batch", flaky_embed)
    with pytest.raises(RuntimeError, match="simulated preemption"):
        state._load_or_build_corpus_embeddings(
            dataset_name="bright/biology",
            corpus_ids=corpus_ids,
            corpus_markdown=texts,
        )

    chash = mod._hash_corpus_ids10(corpus_ids)
    shards_dir = state._shards_dir("bright/biology", corpus_ids_hash10=chash)
    # Nothing was flushed yet because the chunk wasn't complete.
    assert not (shards_dir / "c00000000.pt").exists()


def test_indexing_resets_on_param_mismatch(tmp_path, monkeypatch):
    state = _make_state(cache_dir=tmp_path)
    monkeypatch.setattr(state, "_embed_one_batch", _fake_batch_embed)

    corpus_ids = [f"d{i}" for i in range(12)]
    texts = [f"text-{i}" for i in range(12)]
    chash = mod._hash_corpus_ids10(corpus_ids)

    shards_dir = state._shards_dir("bright/biology", corpus_ids_hash10=chash)
    shards_dir.mkdir(parents=True, exist_ok=True)
    # Seed a stale shard with mismatching layout/params.
    torch.save(torch.zeros((99, 3), dtype=torch.float16), shards_dir / "c00000000.pt")
    progress_path = state._progress_path("bright/biology", corpus_ids_hash10=chash)
    progress_path.write_text('{"batch_size": 99999, "num_batches": 1}', encoding="utf-8")

    emb = state._load_or_build_corpus_embeddings(
        dataset_name="bright/biology",
        corpus_ids=corpus_ids,
        corpus_markdown=texts,
    )
    assert emb.shape[0] == 12

    oracle_state = _make_state(cache_dir=tmp_path / "oracle")
    monkeypatch.setattr(oracle_state, "_embed_one_batch", _fake_batch_embed)
    oracle_emb = oracle_state._load_or_build_corpus_embeddings(
        dataset_name="bright/biology",
        corpus_ids=corpus_ids,
        corpus_markdown=texts,
    )
    assert torch.equal(emb, oracle_emb)


def test_changing_checkpoint_every_n_batches_invalidates_shards(tmp_path, monkeypatch):
    """progress.json captures checkpoint_every_n_batches; changing it forces rebuild."""
    state = _make_state(cache_dir=tmp_path, checkpoint_every_n_batches=2)
    monkeypatch.setattr(state, "_embed_one_batch", _fake_batch_embed)
    corpus_ids = [f"d{i}" for i in range(12)]
    texts = [f"text-{i}" for i in range(12)]

    # First pass: stop after chunk 0 has been flushed (batches 0-1 done, fail at batch 3).
    call_count = {"n": 0}

    def flaky_embed(chunk: Sequence[str]) -> torch.Tensor:
        call_count["n"] += 1
        if call_count["n"] == 3:
            raise RuntimeError("simulated preemption")
        return _fake_batch_embed(chunk)

    monkeypatch.setattr(state, "_embed_one_batch", flaky_embed)
    with pytest.raises(RuntimeError):
        state._load_or_build_corpus_embeddings(
            dataset_name="bright/biology",
            corpus_ids=corpus_ids,
            corpus_markdown=texts,
        )

    chash = mod._hash_corpus_ids10(corpus_ids)
    shards_dir = state._shards_dir("bright/biology", corpus_ids_hash10=chash)
    assert (shards_dir / "c00000000.pt").exists()

    # Second pass with a different checkpoint cadence -> stale shards discarded,
    # the run completes by re-embedding everything.
    state2 = _make_state(cache_dir=tmp_path, checkpoint_every_n_batches=3)
    second_calls = {"n": 0}

    def good_embed(chunk: Sequence[str]) -> torch.Tensor:
        second_calls["n"] += 1
        return _fake_batch_embed(chunk)

    monkeypatch.setattr(state2, "_embed_one_batch", good_embed)
    emb = state2._load_or_build_corpus_embeddings(
        dataset_name="bright/biology",
        corpus_ids=corpus_ids,
        corpus_markdown=texts,
    )
    assert emb.shape[0] == 12
    assert second_calls["n"] == 3  # all 3 batches re-embedded


def test_resume_preserves_completed_chunks_after_missing_gap(tmp_path, monkeypatch):
    """In multi-rank runs later chunks can finish before earlier chunks; resume must skip them."""
    corpus_ids = [f"d{i}" for i in range(12)]
    texts = [f"text-{i}" for i in range(12)]

    # First, peer rank 1 (of 2) finishes chunk 1 while chunk 0 has not been written yet.
    rank1 = _make_state(cache_dir=tmp_path)
    rank1.embedding_rank = 1
    rank1.embedding_world_size = 2
    monkeypatch.setattr(rank1, "_embed_one_batch", _fake_batch_embed)
    with pytest.raises(SystemExit) as exc:
        rank1._load_or_build_corpus_embeddings(
            dataset_name="bright/biology",
            corpus_ids=corpus_ids,
            corpus_markdown=texts,
        )
    assert exc.value.code == 0

    chash = mod._hash_corpus_ids10(corpus_ids)
    shards_dir = rank1._shards_dir("bright/biology", corpus_ids_hash10=chash)
    assert not (shards_dir / "c00000000.pt").exists()
    assert (shards_dir / "c00000001.pt").exists()
    chunk1_emb = torch.load(shards_dir / "c00000001.pt", map_location="cpu")

    # Now resume on rank 0 / single rank: chunk 1 must be preserved and NOT re-embedded.
    state = _make_state(cache_dir=tmp_path)
    embedded_batches = []

    def tracking_embed(chunk: Sequence[str]) -> torch.Tensor:
        embedded_batches.append(list(chunk))
        return _fake_batch_embed(chunk)

    monkeypatch.setattr(state, "_embed_one_batch", tracking_embed)
    emb = state._load_or_build_corpus_embeddings(
        dataset_name="bright/biology",
        corpus_ids=corpus_ids,
        corpus_markdown=texts,
    )

    assert emb.shape[0] == 12
    # Only chunk 0's two batches (0..3, 4..7) should be embedded; chunk 1 (8..11) was preserved.
    assert embedded_batches == [texts[0:4], texts[4:8]]
    assert torch.equal(emb[8:12], chunk1_emb)
