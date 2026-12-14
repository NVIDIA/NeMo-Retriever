# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Cache-key alias helper for dataset names that share a corpus.

Every dataset gets a per-dataset corpus cache key by default, so unrelated
corpora never collide. The one exception is ``trqa/wiki1`` and ``trqa/wiki2``,
which load the same TRQA ``wiki_partial`` HF split; aliasing both to
``trqa__wiki_partial`` makes the embedding / FAISS / BM25 caches build once
and be reused under a TRQA-scoped cache path.

TRQA is drained into plain Python lists at dataset-load time, the same as
BRIGHT / BCP, so retrievers only see list-shaped inputs.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence

# Cache-key aliases for dataset names that share a corpus on disk.
#
# Datasets that do not share a corpus with anything else stay keyed by their
# own ``dataset_name`` so we never accidentally collide unrelated corpora.
# ``trqa/wiki1`` and ``trqa/wiki2`` share the same wiki_partial corpus (only
# the query set differs), so we collapse them to ``trqa__wiki_partial`` for
# the on-disk cache key. ``dataset_name`` is still preserved everywhere else
# (results/traces/logs); only the corpus cache key is collapsed.
_CORPUS_NAME_OVERRIDES: dict[str, str] = {
    "trqa/wiki1": "trqa__wiki_partial",
    "trqa/wiki2": "trqa__wiki_partial",
}


def corpus_name_for_dataset(dataset_name: str) -> str:
    """Return the cache-key corpus name for a dataset.

    Identity for every dataset that does not share a corpus with another
    dataset. The only entries in ``_CORPUS_NAME_OVERRIDES`` are pairs of
    dataset_names that load the same on-disk corpus content; extending
    the mapping is a one-line change.
    """
    return _CORPUS_NAME_OVERRIDES.get(str(dataset_name), str(dataset_name))


def corpus_cache_key(dataset_name: str, corpus_ids: Sequence[str], corpus_texts: Sequence[str]) -> str:
    """Local BEIR corpora can change in place while retaining all document IDs."""
    if not str(dataset_name).startswith("beir:"):
        return dataset_name
    digest = hashlib.sha256()
    if len(corpus_ids) != len(corpus_texts):
        raise ValueError("BEIR corpus IDs and texts must have the same length.")
    for doc_id, text in zip(corpus_ids, corpus_texts):
        for value in (doc_id, text):
            data = value.encode("utf-8")
            digest.update(len(data).to_bytes(8, "big"))
            digest.update(data)
    return f"beir__{digest.hexdigest()}"
