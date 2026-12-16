# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import copy
import functools
import hashlib
import json
import logging
import os
import shutil
import tempfile
import threading
import time
from collections.abc import Iterable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import AbstractContextManager, contextmanager, nullcontext
from datetime import datetime, timezone
from itertools import chain
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Final, FrozenSet
from urllib.parse import urlparse
from urllib.request import url2pathname

import lancedb
import numpy as np
from lancedb.util import validate_table_name
import pyarrow as pa
import pyarrow.compute as pc
from filelock import FileLock
from lancedb.index import HnswFlat, HnswPq, HnswSq, IvfFlat, IvfPq, IvfSq

from nemo_retriever.common.schemas.collections import (
    CollectionCreateRequest,
    CollectionDeleteResult,
    CollectionInfo,
    CollectionPage,
    CollectionUpdateRequest,
    DocumentDeleteResult,
    DocumentInfo,
    DocumentPage,
)
from nemo_retriever.common.schemas.embedding import EMBEDDING_SPLIT_METADATA_KEY, embedding_split_content
from nemo_retriever.common.vdb._lancedb_stream import (
    _apply_bad_vector_policy,
    _apply_deferred_bad_vector_policy,
    _assert_lancedb_table_ready,
    _bounded_create_is_finalized,
    _bounded_record_batches,
    _estimated_prepared_row_bytes,
    _row_chunks,
    _checked_batches,
    _infer_vector_dim_with_spooled_prefix,
    _inspect_vector,
    _matches_create_identity,
    _PreparedColumns,
    _reject_empty_operation_bypass,
    _rows_at_version,
    _schemas_have_same_fields,
    _StreamStats,
    _table_content_identity,
    _validate_index_coverage,
    _vector_lengths,
    _with_create_identity,
    DataCommittedFinalizationError,
    VdbWriteNotFinalized,
)
from nemo_retriever.common.vdb._lancedb_stream_state import (
    CommitOutcomeUnknown,
    SinkOperationMarkers,
    VdbOperationConflict,
)
from nemo_retriever.common.vdb.adt_vdb import (
    VDB,
    CollectionWriteContext,
    CollectionWriteResult,
    UnsupportedVDBOperation,
)
from nemo_retriever.common.vdb.hybrid_fusion import (
    HybridFusionPolicy,
    WeightedRRFReranker,
)
from nemo_retriever.common.vdb.lancedb_capabilities import (
    _table_schema,
    inspect_lancedb_table_object,
    wait_for_column_index,
)
from nemo_retriever.common.vdb.lancedb_schema import (
    build_lancedb_row,
    infer_vector_dim,
    lancedb_schema,
    normalize_content_type,
)
from nemo_retriever.common.vdb.records import CanonicalRecordBatch

logger = logging.getLogger(__name__)


_DEFAULT_VECTOR_DIM: Final[int] = 2048
_DEFAULT_STREAM_BATCH_BYTES: Final[int] = 256 << 20
_DEFAULT_TARGET_PARTITION_SIZE: Final[int] = 1 << 20
_VALID_ON_BAD_VECTORS: Final[FrozenSet[str]] = frozenset({"drop", "fill", "null", "error"})
_RETRIEVAL_MODE_METADATA_KEY: Final[bytes] = b"retrieval_mode"
_NEMO_RETRIEVER_RETRIEVAL_MODE_METADATA_KEY: Final[bytes] = b"nemo_retriever.retrieval_mode"
_EMBEDDING_MODEL_METADATA_KEY: Final[bytes] = b"nemo_retriever.embedding_model_name"
_EMBEDDING_MODEL_REVISION_METADATA_KEY: Final[bytes] = b"nemo_retriever.embedding_model_revision"
_MISSING_FTS_POSITIONS_ERROR: Final[str] = "position is not found but required for phrase queries"
# Appended rows remain searchable through LanceDB's unindexed-tail scan until
# optimize() folds them into FTS. These thresholds follow its recommended cadence.
_SERVICE_OPTIMIZE_WRITE_THRESHOLD: Final[int] = 20
_SERVICE_OPTIMIZE_ROW_THRESHOLD: Final[int] = 100_000
# Appends leave an unindexed tail that LanceDB searches exactly. A larger tail is
# folded into the indexes as a delta, deltas are merged once there are
# _MAX_INDEX_SEGMENTS of them, and the indexes are retrained when the table doubles.
_INDEX_TAIL_MIN_ROWS: Final[int] = 1_000
_INDEX_TAIL_FRACTION: Final[float] = 0.1
_MAX_INDEX_SEGMENTS: Final[int] = 4
_RETRAIN_GROWTH: Final[int] = 2


def _filesystem_lancedb_path(uri: str) -> Path | None:
    """Resolve an embedded LanceDB path, including a local ``file://`` URI."""

    uri_text = os.fspath(uri)
    parsed = urlparse(uri_text)
    if parsed.scheme == "file":
        if parsed.netloc:
            return None
        return Path(url2pathname(parsed.path))
    if "://" not in uri_text:
        return Path(uri_text)
    return None


def _is_filesystem_lancedb_uri(uri: str) -> bool:
    """Return whether ``uri`` names the embedded filesystem implementation."""

    return _filesystem_lancedb_path(uri) is not None


def _local_table_lock(uri: str, table_name: str, *, phase: str) -> AbstractContextManager[Any]:
    """Return a process-shared phase lock for a local LanceDB table."""

    root = _filesystem_lancedb_path(uri)
    if root is None:
        return nullcontext()
    root = root.expanduser().resolve()
    lock_dir = root / ".nemo-retriever-locks"
    lock_dir.mkdir(parents=True, exist_ok=True)
    return FileLock(lock_dir / f"{phase}-{_table_token(table_name)}.lock")


def _table_token(table_name: str) -> str:
    """Filesystem-safe name for per-table lock and staging paths."""

    return hashlib.sha256(table_name.encode("utf-8")).hexdigest()[:24]


# Rows per Lance page for fixed-size-list vector columns. Lance flushes a vector page only at the
# boundary of an Arrow batch, after the page reached its ~8 MiB target, so a batch larger than that
# becomes one oversized page (``max_rows_per_group``/``max_bytes_per_file`` do not split it). 1024
# rows x 2048-d float32 is one 8 MiB page, the layout the streaming writer gets from
# ``_bounded_record_batches``; 8192-row batches gave 64 MiB pages and 5-10x slower index-bypass
# (brute-force) vector scans, with ANN unaffected. ``write_fragments`` takes its batch size from here
# so worker-written tables keep the writer's layout.
_LANCE_ROWS_PER_PAGE = 1024


def _rebatched(batches: Iterable[pa.RecordBatch], rows: int) -> Iterator[pa.RecordBatch]:
    """Yield ``batches`` re-sliced so that no batch exceeds ``rows`` rows."""

    for batch in batches:
        for start in range(0, batch.num_rows, rows):
            yield batch.slice(start, min(rows, batch.num_rows - start))


def _table_mutation_lock(uri: str, table_name: str) -> AbstractContextManager[Any]:
    """Return the process-shared mutation lock for a local LanceDB table."""

    return _local_table_lock(uri, table_name, phase="table")


def _table_index_lock(uri: str, table_name: str) -> AbstractContextManager[Any]:
    """Return the process-shared index lock for a local LanceDB table."""

    return _local_table_lock(uri, table_name, phase="index")


def _without_fts_phrase_syntax(query_text: str) -> str:
    """Convert a quoted FTS phrase into an unquoted term query."""

    return " ".join(query_text.replace('"', " ").split())


def _run_fts_query_with_legacy_index_fallback(build_query, query_text: str) -> list[dict[str, Any]]:
    """Run FTS, retrying quoted searches on indexes built without positions."""

    try:
        return build_query(query_text).to_list()
    except RuntimeError as exc:
        fallback_text = _without_fts_phrase_syntax(query_text)
        if _MISSING_FTS_POSITIONS_ERROR not in str(exc) or fallback_text == query_text or not fallback_text:
            raise
        logger.info("LanceDB FTS index does not contain positions; retrying quoted query without phrase syntax.")
        return build_query(fallback_text).to_list()


def _normalize_on_bad_vectors(value: str) -> str:
    """Validate and normalize an ``on_bad_vectors`` policy string.

    LanceDB's ``Table.create`` accepts a fixed set of policies for handling rows
    whose vector column does not match the declared fixed-size schema. We
    surface the same vocabulary on this wrapper for direct SDK configuration.

    Args:
        value: User-supplied policy name. Whitespace and case are ignored.

    Returns:
        The normalized lower-case policy string.

    Raises:
        ValueError: If ``value`` is not one of ``drop``, ``fill``, ``null``,
            or ``error``.
    """
    normalized = (value or "drop").strip().lower()
    if normalized not in _VALID_ON_BAD_VECTORS:
        raise ValueError(f"on_bad_vectors must be one of {sorted(_VALID_ON_BAD_VECTORS)}; got {value!r}")
    return normalized


def _stabilize_fill_vectors(
    rows: list[dict[str, Any]],
    *,
    vector_dim: int,
    fill_value: float,
) -> list[dict[str, Any]]:
    """Make ``fill`` independent of the installed LanceDB release.

    LanceDB 0.34 replaces the complete vector when its width is wrong or any
    element is NaN. Newer releases preserve valid elements and fill only the
    invalid positions. NeMo Retriever supports both installation paths, so
    normalize the historical public behavior before handing rows to LanceDB.
    Values that LanceDB cannot coerce remain untouched so its normal validation
    and error reporting still apply.
    """

    replacement = [float(fill_value)] * int(vector_dim)
    stabilized: list[dict[str, Any]] = []
    for row in rows:
        status, _ = _inspect_vector(row.get("vector"), vector_dim)
        if status == "uncoercible":
            stabilized.append(row)
        else:
            stabilized.append({**row, "vector": list(replacement)} if status != "valid" else row)
    return stabilized


def _json_str(value) -> str:
    """
    Convert Python objects (dict/list/etc.) to a compact JSON string.

    LanceDB table schema stores `metadata` and `source` as strings, so we must
    serialize nested structures before ingestion.
    """
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    try:
        return json.dumps(value, ensure_ascii=False, separators=(",", ":"), default=str)
    except Exception:
        return str(value)


def _maybe_parse_json(value):
    """Best-effort parse for JSON-serialized string columns."""
    if value is None:
        return None
    if isinstance(value, (dict, list)):
        return value
    if not isinstance(value, str):
        return value
    s = value.strip()
    if not s:
        return {}
    # Avoid accidental parsing of plain strings that are not JSON objects/arrays.
    if not (s.startswith("{") or s.startswith("[")):
        return value
    try:
        return json.loads(s)
    except Exception:
        return value


def _is_ivf_vector_index(index_type: object) -> bool:
    """Return True if ``index_type`` names an IVF-style index (K-means partitions)."""
    s = str(index_type or "").upper()
    return s.startswith("IVF") or "IVF_" in s


def _effective_ivf_num_partitions(num_rows: int, requested: int) -> int | None:
    """Compute a valid ``num_partitions`` for Lance IVF training.

    K-means centroids must be strictly fewer than the number of training vectors
    (``num_partitions < num_rows``). For empty or single-row tables, IVF
    training is skipped (return ``None``).

    Args:
        num_rows: Row count in the table.
        requested: Caller-configured ``num_partitions``.

    Returns:
        Clamped partition count, or ``None`` if vector index build should be skipped.
    """
    if num_rows <= 0:
        return None
    if num_rows == 1:
        return None
    cap = num_rows - 1
    return min(int(requested), max(1, cap))


def _vector_index_config(
    index_type: object,
    *,
    metric: str,
    num_partitions: int | None,
    target_partition_size: int | None,
    num_sub_vectors: int | None,
    num_bits: int,
    max_iterations: int,
    sample_rate: int,
    hnsw_m: int,
    hnsw_ef_construction: int,
    accelerator: str | None,
) -> Any | None:
    """Build a LanceDB unified vector-index configuration when supported."""

    normalized = str(index_type or "").strip().upper().replace("-", "_")
    common = {
        "distance_type": metric,
        "num_partitions": num_partitions,
        "target_partition_size": target_partition_size,
        "max_iterations": max_iterations,
        "sample_rate": sample_rate,
        "accelerator": accelerator,
    }
    hnsw = {**common, "m": hnsw_m, "ef_construction": hnsw_ef_construction}
    if normalized in {"HNSW_SQ", "IVF_HNSW_SQ"}:
        return HnswSq(**hnsw)
    if normalized in {"HNSW_FLAT", "IVF_HNSW_FLAT"}:
        return HnswFlat(**hnsw)
    if normalized in {"HNSW_PQ", "IVF_HNSW_PQ"}:
        return HnswPq(**hnsw, num_sub_vectors=num_sub_vectors, num_bits=num_bits)
    if normalized == "IVF_SQ":
        return IvfSq(**common)
    if normalized == "IVF_FLAT":
        return IvfFlat(**common)
    if normalized == "IVF_PQ":
        return IvfPq(**common, num_sub_vectors=num_sub_vectors, num_bits=num_bits)
    return None


def _json_escape_arrow_strings(values: Any) -> Any:
    """JSON-escape a string Arrow array without converting vectors to Python."""

    escaped = pc.fill_null(pc.cast(values, pa.string()), "")
    for pattern, replacement in (
        ("\\", "\\\\"),
        ('"', '\\"'),
        ("\b", "\\b"),
        ("\f", "\\f"),
        ("\n", "\\n"),
        ("\r", "\\r"),
        ("\t", "\\t"),
    ):
        escaped = pc.replace_substring(escaped, pattern=pattern, replacement=replacement)
    return escaped


def _arrow_json_object(fields: Sequence[tuple[str, Any]]) -> Any:
    """Create a JSON object from Arrow string columns using vectorized kernels."""

    pieces: list[Any] = [pa.scalar("{")]
    for index, (name, values) in enumerate(fields):
        if index:
            pieces.append(pa.scalar(","))
        pieces.extend(
            (
                pa.scalar(json.dumps(str(name), ensure_ascii=False) + ':"'),
                _json_escape_arrow_strings(values),
                pa.scalar('"'),
            )
        )
    pieces.extend((pa.scalar("}"), pa.scalar("")))
    return pc.binary_join_element_wise(*pieces)


def _with_retrieval_mode_metadata(
    schema: pa.Schema,
    retrieval_mode: str | None,
    embedding_model_name: str | None = None,
    embedding_model_revision: str | None = None,
) -> pa.Schema:
    if retrieval_mode is None:
        return schema
    metadata = dict(schema.metadata or {})
    encoded_mode = str(retrieval_mode).encode("utf-8")
    metadata[_RETRIEVAL_MODE_METADATA_KEY] = encoded_mode
    metadata[_NEMO_RETRIEVER_RETRIEVAL_MODE_METADATA_KEY] = encoded_mode
    if embedding_model_name:
        metadata[_EMBEDDING_MODEL_METADATA_KEY] = embedding_model_name.encode("utf-8")
    if embedding_model_revision:
        metadata[_EMBEDDING_MODEL_REVISION_METADATA_KEY] = embedding_model_revision.encode("utf-8")
    return schema.with_metadata(metadata)


def _lancedb_arrow_schema(
    vector_dim: int,
    *,
    retrieval_mode: str | None = None,
    embedding_model_name: str | None = None,
    embedding_model_revision: str | None = None,
) -> pa.Schema:
    schema = pa.schema(
        [
            pa.field("vector", pa.list_(pa.float32(), int(vector_dim))),
            pa.field("text", pa.string()),
            pa.field("metadata", pa.string()),
            pa.field("source", pa.string()),
            pa.field("id", pa.string()),
        ]
    )
    return _with_retrieval_mode_metadata(
        schema,
        retrieval_mode,
        embedding_model_name,
        embedding_model_revision,
    )


def _sparse_lancedb_arrow_schema(*, retrieval_mode: str | None = "sparse") -> pa.Schema:
    schema = pa.schema(
        [
            pa.field("text", pa.string()),
            pa.field("metadata", pa.string()),
            pa.field("source", pa.string()),
            pa.field("id", pa.string()),
        ]
    )
    return _with_retrieval_mode_metadata(schema, retrieval_mode)


def _schema_vector_dim(schema: pa.Schema) -> int | None:
    """Return a fixed vector width from a LanceDB table schema when present."""
    try:
        vector_type = schema.field("vector").type
    except KeyError:
        return None
    if pa.types.is_fixed_size_list(vector_type):
        return int(vector_type.list_size)
    return None


def lancedb_row_count(uri: str, table_name: str) -> int:
    """Return the number of rows in a LanceDB table."""
    table = lancedb.connect(uri).open_table(table_name)
    return int(table.count_rows())


def _validate_append_schema(table: Any, expected_schema: pa.Schema, *, table_name: str, uri: str) -> None:
    """Fail before append when an existing table cannot accept this writer's rows."""
    existing_schema = _table_schema(table)
    existing_fields = {field.name: field for field in existing_schema}

    for expected_field in expected_schema:
        existing_field = existing_fields.get(expected_field.name)
        if existing_field is None:
            raise ValueError(
                f"LanceDB table {table_name!r} at {uri!r} is missing required field "
                f"{expected_field.name!r}; use overwrite=True to replace the table."
            )
        if existing_field.type != expected_field.type:
            raise ValueError(
                f"LanceDB table {table_name!r} at {uri!r} has incompatible field "
                f"{expected_field.name!r}: got {existing_field.type}, expected {expected_field.type}; "
                "use overwrite=True to replace the table."
            )


def _validate_append_embedding_model(
    table: Any,
    embedding_model_name: str | None,
    embedding_model_revision: str | None,
    *,
    table_name: str,
    uri: str,
) -> None:
    """Reject appends that would mix known embedding models in one table."""
    if not embedding_model_name:
        return

    metadata = _table_schema(table).metadata or {}
    stored_value = metadata.get(_EMBEDDING_MODEL_METADATA_KEY)
    if stored_value is None:
        return

    stored_model = stored_value.decode("utf-8", errors="replace").strip()
    if stored_model and stored_model != embedding_model_name:
        raise ValueError(
            f"LanceDB table {table_name!r} at {uri!r} uses embedding model {stored_model!r}; "
            f"cannot append vectors from {embedding_model_name!r}. Use the table model or overwrite the table."
        )

    stored_revision_value = metadata.get(_EMBEDDING_MODEL_REVISION_METADATA_KEY)
    if stored_revision_value is None:
        return
    stored_revision = stored_revision_value.decode("utf-8", errors="replace").strip()
    if stored_revision and not embedding_model_revision:
        raise ValueError(
            f"LanceDB table {table_name!r} at {uri!r} uses embedding model revision {stored_revision!r}; "
            "cannot append vectors without a known revision. Use the table revision or overwrite the table."
        )
    if stored_revision and stored_revision != embedding_model_revision:
        raise ValueError(
            f"LanceDB table {table_name!r} at {uri!r} uses embedding model revision {stored_revision!r}; "
            f"cannot append vectors from revision {embedding_model_revision!r}. "
            "Use the table revision or overwrite the table."
        )


def _is_missing_lancedb_table_error(exc: ValueError) -> bool:
    return "was not found" in str(exc)


def _record_timing(event: str, duration_s: float, extra: dict | None = None):
    timing_path = os.getenv("NV_INGEST_LANCEDB_TIMING_PATH")
    if not timing_path:
        return
    payload = {
        "event": event,
        "duration_s": duration_s,
        "timestamp_s": time.time(),
    }
    if extra:
        payload.update(extra)
    timing_dir = os.path.dirname(timing_path)
    if timing_dir:
        os.makedirs(timing_dir, exist_ok=True)
    with open(timing_path, "a") as f:
        f.write(json.dumps(payload) + "\n")


def _get_text_for_element(element):
    """
    Extract searchable text from an element based on document_type.

    This prevents base64-encoded images from being stored in the text field.
    """
    doc_type = element.get("document_type")
    metadata = element.get("metadata", {})

    if doc_type == "text":
        return metadata.get("content")
    elif doc_type == "structured":
        # Tables, charts, infographics
        table_meta = metadata.get("table_metadata", {})
        return table_meta.get("table_content")
    elif doc_type == "image":
        # Use caption/OCR text, not raw base64 image data
        image_meta = metadata.get("image_metadata", {})
        content_meta = metadata.get("content_metadata", {})
        if content_meta.get("subtype") == "page_image":
            return image_meta.get("text")
        else:
            return image_meta.get("caption")
    elif doc_type == "audio":
        audio_meta = metadata.get("audio_metadata", {})
        return audio_meta.get("audio_transcript")
    else:
        # Fallback for unknown types
        return metadata.get("content")


def _create_lancedb_result(
    element: dict[str, Any],
    *,
    expected_dim: int | None,
) -> tuple[dict[str, Any] | None, str | None]:
    """Project one canonical NRL record, returning its drop reason if rejected."""

    metadata = element.get("metadata", {})
    embedding = metadata.get("embedding")
    if embedding is None:
        return None, "dropped_no_embedding"

    if expected_dim is not None and (not isinstance(embedding, (list, tuple)) or len(embedding) != expected_dim):
        got_len: Any = len(embedding) if hasattr(embedding, "__len__") else "n/a"
        logger.debug(
            "Dropping row with bad embedding (got_len=%s, expected=%d, doc_type=%s)",
            got_len,
            expected_dim,
            element.get("document_type"),
        )
        return None, "dropped_bad_length"

    fields, drop_reason = _lancedb_row_fields(element)
    if fields is None:
        return None, drop_reason
    return {"vector": embedding, **fields}, None


def _lancedb_row_fields(element: dict[str, Any]) -> tuple[dict[str, Any] | None, str | None]:
    """Project the stored string columns of one canonical record; the vector is handled by the caller."""

    metadata = element.get("metadata", {})
    doc_type = element.get("document_type")
    content_meta = metadata.get("content_metadata", {})
    split_content = embedding_split_content(metadata)
    text = split_content if split_content is not None else _get_text_for_element(element)
    if split_content is not None:
        content_meta = {**content_meta, EMBEDDING_SPLIT_METADATA_KEY: metadata[EMBEDDING_SPLIT_METADATA_KEY]}

    if split_content is None and (not isinstance(text, str) or not text.strip()):
        is_canonical_image = (
            doc_type == "image" and isinstance(content_meta, dict) and content_meta.get("type") == "image"
        )
        if not is_canonical_image:
            source_name = metadata.get("source_metadata", {}).get("source_name", "unknown")
            page_number = content_meta.get("page_number") if isinstance(content_meta, dict) else None
            logger.debug(
                "No text found for entity: %s page: %s type: %s",
                source_name,
                page_number,
                doc_type,
            )
            return None, "dropped_no_text"
        text = ""

    row_id = content_meta.get("id") if isinstance(content_meta, dict) else None
    if row_id is None and isinstance(metadata, dict):
        row_id = metadata.get("id")
    return (
        {
            "text": text,
            "metadata": _json_str(content_meta),
            "source": _json_str(metadata.get("source_metadata", {})),
            "id": str(row_id) if row_id is not None else "",
        },
        None,
    )


def _log_lancedb_result_counts(counts: dict[str, int], *, expected_dim: int | None) -> None:
    if not any(counts[key] for key in ("dropped_no_embedding", "dropped_bad_length", "dropped_no_text")):
        return
    logger.warning(
        "_create_lancedb_results: accepted=%d dropped_no_embedding=%d "
        "dropped_bad_length=%d dropped_no_text=%d expected_dim=%s",
        counts["accepted"],
        counts["dropped_no_embedding"],
        counts["dropped_bad_length"],
        counts["dropped_no_text"],
        expected_dim,
    )


def _create_lancedb_results(
    results,
    *,
    expected_dim: int | None = _DEFAULT_VECTOR_DIM,
) -> tuple[list, dict[str, int]]:
    """Transform Nemo Retriever Library (NRL) pipeline results into LanceDB ingestible rows.

    Extracts the appropriate searchable text per ``document_type`` and, when
    ``expected_dim`` is set, validates that each row's embedding is shaped
    consistently with the LanceDB fixed-size-list schema before forwarding it
    to the writer. Canonical image records may use ``text=""`` when both
    ``document_type`` and ``content_metadata.type`` are ``"image"``; all other
    dense records still require text. The graph adapter owns image-backing
    validation and emits that normalized record shape.
    Rows whose embedding is missing, of the wrong type, or of the wrong length
    are dropped and counted; per-row reasons are emitted at ``DEBUG`` and a
    single structured ``WARNING`` summary is emitted at the end of the call
    when any drops occurred.

    Passing ``expected_dim=None`` disables the length check entirely. Callers
    that prefer to defer to LanceDB's ``on_bad_vectors`` policy on the writer
    side (e.g. ``LanceDB(on_bad_vectors="error")``) should use this mode so
    bad rows reach LanceDB rather than being silently dropped at the wrapper.

    Args:
        results: Iterable of pipeline output result lists, where each element
            is a per-document list of NRL record dicts.
        expected_dim: Required vector length, or ``None`` to skip the length
            check. Defaults to :data:`_DEFAULT_VECTOR_DIM`.

    Returns:
        ``(rows, counts)`` where ``rows`` is the list of dicts shaped for
        LanceDB ingestion (``vector``, ``text``, ``metadata``, ``source``)
        and ``counts`` is a dict containing ``accepted``,
        ``dropped_no_embedding``, ``dropped_bad_length``, and
        ``dropped_no_text`` keys.
    """
    lancedb_rows: list[dict[str, Any]] = []
    expected_dim_int = int(expected_dim) if expected_dim is not None else None
    counts = {
        "accepted": 0,
        "dropped_no_embedding": 0,
        "dropped_bad_length": 0,
        "dropped_no_text": 0,
    }
    for result in results:
        for element in result:
            row, drop_reason = _create_lancedb_result(element, expected_dim=expected_dim_int)
            if drop_reason is not None:
                counts[drop_reason] += 1
                continue
            if row is not None:
                lancedb_rows.append(row)
                counts["accepted"] += 1

    _log_lancedb_result_counts(counts, expected_dim=expected_dim_int)
    return lancedb_rows, counts


def _to_service_lancedb_row(row: dict[str, Any]) -> dict[str, Any] | None:
    """Adapt one canonical dense row to the established service table schema."""

    content_metadata = _maybe_parse_json(row.get("metadata"))
    if not isinstance(content_metadata, dict):
        content_metadata = {}
    source_metadata = _maybe_parse_json(row.get("source"))
    if not isinstance(source_metadata, dict):
        source_metadata = {}
    source_id = next(
        (
            str(value).strip()
            for value in (
                source_metadata.get("source_id"),
                source_metadata.get("source_name"),
            )
            if isinstance(value, str) and value.strip()
        ),
        "",
    )
    content_type = normalize_content_type(content_metadata.get("type") or content_metadata.get("_content_type"))
    if content_type:
        content_metadata = dict(content_metadata)
        content_metadata["type"] = content_type
        content_metadata["_content_type"] = content_type
    wide_row = build_lancedb_row(
        SimpleNamespace(
            metadata={
                "source_path": source_id,
                "content_metadata": content_metadata,
            },
            path=source_id,
            page_number=content_metadata.get("page_number"),
            text=row.get("text") or "",
            _stored_image_uri=content_metadata.get("stored_image_uri"),
            _content_type=content_type,
            _bbox_xyxy_norm=content_metadata.get("bbox_xyxy_norm"),
        ),
        embedding=row.get("vector"),
    )
    if wide_row is None:
        return None
    wide_row["metadata"] = _json_str(content_metadata)
    wide_row["source"] = _json_str(source_metadata)
    wide_row["content_type"] = content_type or ""
    return wide_row


def _to_service_lancedb_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Adapt canonical dense rows to the established service table schema."""

    wide_rows = []
    for row in rows:
        wide_row = _to_service_lancedb_row(row)
        if wide_row is not None:
            wide_rows.append(wide_row)
    return wide_rows


def _create_sparse_lancedb_result(element: dict[str, Any]) -> dict[str, Any] | None:
    metadata = element.get("metadata", {})
    content_meta = metadata.get("content_metadata", {})
    text = _get_text_for_element(element)
    if not isinstance(text, str) or not text.strip():
        source_name = metadata.get("source_metadata", {}).get("source_name", "unknown")
        page_number = content_meta.get("page_number") if isinstance(content_meta, dict) else None
        logger.debug("No text found for sparse entity: %s page: %s", source_name, page_number)
        return None

    row_id = content_meta.get("id") if isinstance(content_meta, dict) else None
    if row_id is None and isinstance(metadata, dict):
        row_id = metadata.get("id")
    return {
        "text": text,
        "metadata": _json_str(content_meta),
        "source": _json_str(metadata.get("source_metadata", {})),
        "id": str(row_id) if row_id is not None else "",
    }


def _log_sparse_result_counts(counts: dict[str, int]) -> None:
    if counts["dropped_no_text"]:
        logger.warning(
            "_create_sparse_lancedb_results: accepted=%d dropped_no_text=%d",
            counts["accepted"],
            counts["dropped_no_text"],
        )


def _create_sparse_lancedb_results(results) -> tuple[list, dict[str, int]]:
    """Transform NRL records into LanceDB rows for FTS-only sparse retrieval."""

    lancedb_rows: list[dict[str, Any]] = []
    counts = {"accepted": 0, "dropped_no_text": 0}
    for result in results:
        for element in result:
            row = _create_sparse_lancedb_result(element)
            if row is None:
                counts["dropped_no_text"] += 1
                continue
            lancedb_rows.append(row)
            counts["accepted"] += 1

    _log_sparse_result_counts(counts)
    return lancedb_rows, counts


class _StreamSource:
    """One canonical input stream, opened once, then packed into bounded Arrow batches."""

    #: The exception the input raised while LanceDB was pulling batches, if any.
    #: LanceDB's reader re-raises it as a generic error; the writer restores it.
    input_failure: BaseException | None = None

    def open(self, stats: _StreamStats) -> bool:
        """Consume input until the first storable item; return whether the stream needs a write.

        Sets ``stats.vector_dim`` when the stream has to infer it.
        """
        raise NotImplementedError

    def arrow_batches(
        self, *, schema: pa.Schema, max_batch_bytes: int, stats: _StreamStats, include_digest: bool
    ) -> Iterator[pa.RecordBatch]:
        return self._recording_failures(
            self._arrow_batches(
                schema=schema, max_batch_bytes=max_batch_bytes, stats=stats, include_digest=include_digest
            )
        )

    def _arrow_batches(
        self, *, schema: pa.Schema, max_batch_bytes: int, stats: _StreamStats, include_digest: bool
    ) -> Iterator[pa.RecordBatch]:
        raise NotImplementedError

    def _recording_failures(self, batches: Iterator[pa.RecordBatch]) -> Iterator[pa.RecordBatch]:
        """Remember the input-side exception: LanceDB's reader rewraps it before it reaches the caller."""
        try:
            yield from batches
        except Exception as exc:
            self.input_failure = exc
            # Type only: conversion errors can quote row content, and the
            # exception itself is re-raised to the caller with full context.
            logger.error(
                "VDB stream input failed (%s) while LanceDB was consuming batches; nothing was committed.",
                type(exc).__name__,
            )
            raise


class _RecordStreamSource(_StreamSource):
    """Canonical record dictionaries: per-row projection and vector policy."""

    def __init__(self, backend: "LanceDB", records: Iterable[dict[str, Any]]) -> None:
        self._backend = backend
        self._records = records
        self._rows: Iterator[dict[str, Any]] = iter(())

    def open(self, stats: _StreamStats) -> bool:
        backend = self._backend
        canonical_rows = backend._iter_stream_rows(self._records, stats)
        missing = object()
        first_canonical_row = next(canonical_rows, missing)
        if first_canonical_row is missing and stats.client_records == 0:
            return False
        canonical_row_stream = chain(
            () if first_canonical_row is missing else (first_canonical_row,),
            canonical_rows,
        )
        if stats.vector_dim is None and not backend.sparse:
            stats.vector_dim, canonical_row_stream = _infer_vector_dim_with_spooled_prefix(
                canonical_row_stream,
                validate_vector_length=backend.validate_vector_length,
                on_bad_vectors=backend.on_bad_vectors,
            )
        self._rows = _apply_deferred_bad_vector_policy(
            canonical_row_stream,
            vector_dim=int(stats.vector_dim or 0),
            sparse=backend.sparse,
            on_bad_vectors=backend.on_bad_vectors,
            fill_value=backend.fill_value,
        )
        return True

    def _arrow_batches(
        self, *, schema: pa.Schema, max_batch_bytes: int, stats: _StreamStats, include_digest: bool
    ) -> Iterator[pa.RecordBatch]:
        return _checked_batches(
            self._rows,
            schema=schema,
            max_batch_bytes=max_batch_bytes,
            stats=stats,
            include_digest=include_digest,
        )


class _BatchStreamSource(_StreamSource):
    """Canonical record batches: per-row string projection, one Arrow operation per vector column."""

    def __init__(self, backend: "LanceDB", batches: Iterable[CanonicalRecordBatch]) -> None:
        self._backend = backend
        self._batches = batches
        self._columns: Iterator[_PreparedColumns] = iter(())

    def open(self, stats: _StreamStats) -> bool:
        columns = self._backend._iter_stream_columns(self._batches, stats)
        first = next(columns, None)
        if first is None:
            # Every record was dropped: the stream still finalizes like the record path.
            return stats.client_records > 0
        self._columns = chain((first,), columns)
        return True

    def _arrow_batches(
        self, *, schema: pa.Schema, max_batch_bytes: int, stats: _StreamStats, include_digest: bool
    ) -> Iterator[pa.RecordBatch]:
        return _bounded_record_batches(
            self._columns,
            schema=schema,
            max_batch_bytes=max_batch_bytes,
            stats=stats,
            include_digest=include_digest,
        )


_PROCESS_LOCAL_LOCKS: dict[str, Callable[[], Any]] = {
    "_collection_store_lock": threading.Lock,
    "_connection_lock": threading.RLock,
    "_write_lock": threading.Lock,
    "_stream_lock": threading.Lock,
    "_index_lock": threading.Lock,
    "_index_generation_lock": threading.Lock,
}


@functools.lru_cache(maxsize=1)
def _lancedb_default_storage_version() -> str:
    """Lance data-file version that this LanceDB release writes for a new table."""

    import lance

    with tempfile.TemporaryDirectory(prefix="nrl-lance-version-") as probe:
        lancedb.connect(uri=probe).create_table("probe", schema=pa.schema([pa.field("x", pa.int32())]))
        return str(lance.dataset(os.path.join(probe, "probe.lance")).data_storage_version)


class LanceDB(VDB):
    """LanceDB operator implementing the VDB interface."""

    def __init__(
        self,
        uri: str | None = None,
        overwrite: bool = True,
        table_name: str = "nemo-retriever",
        index_type: str = "IVF_HNSW_SQ",
        metric: str = "l2",
        num_partitions: int | None = None,
        target_partition_size: int | None = None,
        num_sub_vectors: int | None = 256,
        num_bits: int = 8,
        max_iterations: int = 50,
        sample_rate: int = 256,
        hnsw_m: int = 20,
        hnsw_ef_construction: int = 300,
        index_accelerator: str | None = None,
        index_cache_size_bytes: int | None = None,
        metadata_cache_size_bytes: int | None = None,
        hybrid: bool = False,
        sparse: bool = False,
        fts_language: str = "English",
        embedding_model_name: str | None = None,
        vector_dim: int | None = _DEFAULT_VECTOR_DIM,
        on_bad_vectors: str = "drop",
        fill_value: float = 0.0,
        validate_vector_length: bool = True,
        build_index: bool | None = None,
        expiration_cleanup_enabled: bool = True,
        embedding_model_revision: str | None = None,
        stream_batch_bytes: int = _DEFAULT_STREAM_BATCH_BYTES,
        stream_optimize: bool = False,
        stream_operation_id: str | None = None,
        input_format: str = "nrl",
        worker_write_rows: int = 2048,
        **kwargs,
    ):
        create_index = kwargs.pop("create_index", None)
        service_table_schema = bool(kwargs.pop("_service_table_schema", False))
        service_index_mode = kwargs.pop("_service_index_mode", None)
        if build_index is None:
            build_index = True if create_index is None else bool(create_index)
        elif create_index is not None and bool(create_index) != bool(build_index):
            raise ValueError("Pass only one index toggle: build_index or create_index.")

        if vector_dim is not None and int(vector_dim) <= 0:
            raise ValueError(f"vector_dim must be positive; got {vector_dim}")
        if num_partitions is not None and target_partition_size is not None:
            raise ValueError("Pass only one partition control: num_partitions or target_partition_size.")
        if num_partitions is None and target_partition_size is None:
            target_partition_size = _DEFAULT_TARGET_PARTITION_SIZE
        for name, value in (
            ("num_partitions", num_partitions),
            ("target_partition_size", target_partition_size),
            ("num_sub_vectors", num_sub_vectors),
            ("num_bits", num_bits),
            ("max_iterations", max_iterations),
            ("sample_rate", sample_rate),
            ("hnsw_m", hnsw_m),
            ("hnsw_ef_construction", hnsw_ef_construction),
            ("index_cache_size_bytes", index_cache_size_bytes),
            ("metadata_cache_size_bytes", metadata_cache_size_bytes),
        ):
            if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value <= 0):
                raise ValueError(f"{name} must be a positive integer or None")
        input_format = str(input_format).strip().lower()
        if input_format not in {"nrl", "embedding_parquet"}:
            raise ValueError("input_format must be 'nrl' or 'embedding_parquet'")
        if sparse and hybrid:
            raise ValueError("LanceDB sparse ingest cannot also be hybrid; pass only one retrieval mode.")
        if isinstance(stream_batch_bytes, bool) or not isinstance(stream_batch_bytes, int) or stream_batch_bytes <= 0:
            raise ValueError("stream_batch_bytes must be a positive integer")
        if not isinstance(stream_optimize, bool):
            raise TypeError("stream_optimize must be a boolean")
        if stream_operation_id is not None:
            if not isinstance(stream_operation_id, str) or not stream_operation_id.strip():
                raise ValueError("stream_operation_id must be a non-empty string or None")
            stream_operation_id = stream_operation_id.strip()
        self.uri = uri or "lancedb"
        self.overwrite = bool(overwrite)
        self.table_name = table_name
        self.build_index = bool(build_index)
        self.index_type = index_type
        self.metric = metric
        self.num_partitions = num_partitions
        self.target_partition_size = target_partition_size
        self.num_sub_vectors = num_sub_vectors
        self.num_bits = num_bits
        self.max_iterations = max_iterations
        self.sample_rate = sample_rate
        self.hnsw_m = hnsw_m
        self.hnsw_ef_construction = hnsw_ef_construction
        self.index_accelerator = index_accelerator
        self.index_cache_size_bytes = index_cache_size_bytes
        self.metadata_cache_size_bytes = metadata_cache_size_bytes
        self._lancedb_session = lancedb.Session(
            index_cache_size_bytes=index_cache_size_bytes,
            metadata_cache_size_bytes=metadata_cache_size_bytes,
        )
        self.hybrid = hybrid
        self.sparse = bool(sparse)
        self.fts_language = fts_language
        self.embedding_model_name = embedding_model_name
        self.embedding_model_revision = embedding_model_revision
        self.vector_dim = int(vector_dim) if vector_dim is not None else None
        self.on_bad_vectors = _normalize_on_bad_vectors(on_bad_vectors)
        self.fill_value = float(fill_value)
        self.validate_vector_length = bool(validate_vector_length)
        self.expiration_cleanup_enabled = bool(expiration_cleanup_enabled)
        self.stream_batch_bytes = stream_batch_bytes
        self.stream_optimize = stream_optimize
        self.stream_operation_id = stream_operation_id
        self.input_format = input_format
        # Remote stores and private service schemas retain the legacy path.
        self.supports_stream_ingest = (
            _is_filesystem_lancedb_uri(self.uri) and not service_table_schema and service_index_mode is None
        )
        # Canonicalize batches in parallel, but retain one final table writer.
        self.supports_prepared_stream_ingest = bool(
            self.supports_stream_ingest
            and self.overwrite
            and not self.sparse
            and self.vector_dim is not None
            and self.stream_operation_id is None
        )
        # Dense tables hand the worker write Arrow vector batches; sparse tables store no vector.
        self.worker_write_batches = not self.sparse
        # Worker-native sink: Ray workers project + write Lance fragments (``write_partition``),
        # the driver commits once (``commit_partitions``). ``worker_write_rows`` bounds rows per
        # write (one fragment each).
        self.worker_write_rows = int(worker_write_rows)
        if self.worker_write_rows < 1:
            raise ValueError(f"worker_write_rows must be a positive integer, got {worker_write_rows!r}")
        self._staging_uri: str | None = None
        self._service_table_schema = service_table_schema
        self._service_index_mode = str(service_index_mode) if service_index_mode is not None else None
        self._writes_since_optimize = 0
        # Process-local status is diagnostic; persisted index statistics are authoritative.
        self._last_optimization: dict[str, Any] = {
            "status": "never",
            "completed_at": None,
            "error": None,
        }
        self._collection_store: Any | None = None
        self._collection_store_init_failed = False
        self._collection_store_lock = threading.Lock()
        # Reuse native LanceDB handles for the lifetime of this backend. Opening
        # a connection and table for every service health check and query leaves
        # native file descriptors pending collection long enough for sustained
        # workloads to exhaust the process limit.
        self._connection_lock = threading.RLock()
        self._connections: dict[str, Any] = {}
        self._opened_tables: dict[tuple[str, str], Any] = {}
        # Row admission is serialized on its own short-lived lock so a caller
        # never waits on index maintenance to get its rows committed.
        self._write_lock = threading.Lock()
        # Serialize the complete streaming lifecycle within this instance;
        # the filesystem lock coordinates other local instances and processes.
        self._stream_lock = threading.Lock()
        # LanceDB treats competing index commits as a conflict, so only one
        # rebuild may run at a time. Rebuilds are coalesced by generation:
        # a rebuild that starts after a batch was committed also covers it.
        self._index_lock = threading.Lock()
        self._index_generation_lock = threading.Lock()
        self._index_requested_generation = 0
        self._index_completed_generation = 0
        super().__init__(**kwargs)
        if self._service_index_mode is not None and self.hybrid:
            db = self._connect()
            if self.table_name in db.list_tables().tables:
                self._ensure_fts_index(self._open_table(self.table_name))

    @staticmethod
    def _is_fts_index(index: Any) -> bool:
        index_type = str(getattr(index, "index_type", "") or "").lower()
        index_name = str(getattr(index, "name", "") or "").lower()
        return index_type == "fts" or "text" in index_name or "fts" in index_name

    def _ensure_fts_index(self, table: Any) -> None:
        if inspect_lancedb_table_object(table).has_fts:
            return
        started = time.perf_counter()
        num_rows = int(table.count_rows())
        table.create_fts_index("text", language=self.fts_language, replace=True)
        wait_for_column_index(table, "text", covered_rows=num_rows)
        _record_timing("lancedb.fts_index_ready", time.perf_counter() - started)

    def _fts_unindexed_rows(self, table: Any) -> int | None:
        values: list[int] = []
        try:
            indices = list(table.list_indices())
        except Exception:
            logger.debug(
                "Unable to enumerate LanceDB indexes for %s",
                getattr(self, "table_name", "<unknown>"),
                exc_info=True,
            )
            return None
        for index in indices:
            if not self._is_fts_index(index):
                continue
            try:
                stats = table.index_stats(index.name)
            except Exception:
                logger.debug("Unable to read LanceDB index stats for %s", index.name, exc_info=True)
                continue
            value = (
                stats.get("num_unindexed_rows")
                if isinstance(stats, dict)
                else getattr(stats, "num_unindexed_rows", None)
            )
            if value is not None:
                values.append(int(value))
        return sum(values) if values else None

    def _optimize_service_table_if_due(self, table: Any) -> None:
        # Persisted FTS statistics keep the row threshold valid across restarts.
        unindexed_rows = self._fts_unindexed_rows(table)
        if self._writes_since_optimize < _SERVICE_OPTIMIZE_WRITE_THRESHOLD and (
            unindexed_rows is None or unindexed_rows < _SERVICE_OPTIMIZE_ROW_THRESHOLD
        ):
            return
        try:
            table.optimize()
        except Exception as exc:
            self._last_optimization = {
                "status": "error",
                "completed_at": datetime.now(timezone.utc).isoformat(),
                "error": str(exc),
            }
            logger.exception("LanceDB optimization failed for table %r", self.table_name)
            # Preserve the trigger state so a later write retries transient failures.
            return
        self._writes_since_optimize = 0
        self._last_optimization = {
            "status": "ok",
            "completed_at": datetime.now(timezone.utc).isoformat(),
            "error": None,
        }

    def _connect(self, uri: str | None = None) -> Any:
        """Return a backend-owned LanceDB connection for ``uri``."""

        resolved_uri = str(uri or self.uri)
        with self._connection_lock:
            connection = self._connections.get(resolved_uri)
            if connection is None:
                connection = lancedb.connect(uri=resolved_uri, session=self._lancedb_session)
                self._connections[resolved_uri] = connection
            return connection

    def _open_table(self, table_name: str, *, uri: str | None = None) -> Any:
        """Return a backend-owned table handle instead of reopening per query."""

        resolved_uri = str(uri or self.uri)
        key = (resolved_uri, table_name)
        with self._connection_lock:
            table = self._opened_tables.get(key)
            if table is None:
                table = self._connect(resolved_uri).open_table(table_name)
                self._opened_tables[key] = table
            return table

    def _remember_table(self, table_name: str, table: Any, *, uri: str | None = None) -> Any:
        """Cache a table returned by a create or append operation."""

        resolved_uri = str(uri or self.uri)
        with self._connection_lock:
            self._opened_tables[(resolved_uri, table_name)] = table
        return table

    def _get_collection_store(self) -> Any:
        """Lazily initialize collection catalogs only when a collection API is used."""

        store = self._collection_store
        if store is None:
            with self._collection_store_lock:
                store = self._collection_store
                if store is None:
                    from nemo_retriever.common.vdb.lancedb_collections import (
                        LanceDBCollectionStore,
                    )

                    try:
                        store = LanceDBCollectionStore(
                            self,
                            expiration_cleanup_enabled=self.expiration_cleanup_enabled,
                        )
                    except Exception:
                        self._collection_store_init_failed = True
                        raise
                    self._collection_store_init_failed = False
                    self._collection_store = store
        return store

    def create_collection(
        self,
        *,
        scope: str,
        request: CollectionCreateRequest,
    ) -> CollectionInfo:
        """Create a logical collection through the LanceDB collection store."""

        return self._get_collection_store().create_collection(scope, request)

    def get_collection(
        self,
        *,
        scope: str,
        collection_name: str,
    ) -> CollectionInfo:
        """Return a logical collection from the LanceDB collection store."""

        return self._get_collection_store().get_collection(scope, collection_name)

    def list_collections(
        self,
        *,
        scope: str,
        limit: int,
        continuation_token: str | None,
    ) -> CollectionPage:
        """List logical collections through the LanceDB collection store."""

        return self._get_collection_store().list_collections(
            scope,
            limit,
            continuation_token,
        )

    def update_collection(
        self,
        *,
        scope: str,
        collection_name: str,
        request: CollectionUpdateRequest,
    ) -> CollectionInfo:
        """Update a logical collection through the LanceDB collection store."""

        return self._get_collection_store().update_collection(
            scope,
            collection_name,
            request,
        )

    def delete_collection(
        self,
        *,
        scope: str,
        collection_name: str,
        if_exists: bool,
    ) -> CollectionDeleteResult:
        """Delete a logical collection through the LanceDB collection store."""

        return self._get_collection_store().delete_collection(
            scope,
            collection_name,
            if_exists,
        )

    def get_document(
        self,
        *,
        scope: str,
        collection_name: str,
        document_id: str,
    ) -> DocumentInfo:
        """Return one collection document through the LanceDB collection store."""

        return self._get_collection_store().get_document(
            scope,
            collection_name,
            document_id,
        )

    def list_documents(
        self,
        *,
        scope: str,
        collection_name: str,
        limit: int,
        continuation_token: str | None,
    ) -> DocumentPage:
        """List collection documents through the LanceDB collection store."""

        return self._get_collection_store().list_documents(
            scope,
            collection_name,
            limit,
            continuation_token,
        )

    def delete_document(
        self,
        *,
        scope: str,
        collection_name: str,
        document_id: str,
        if_exists: bool,
    ) -> DocumentDeleteResult:
        """Delete one collection document through the LanceDB collection store."""

        return self._get_collection_store().delete_document(
            scope,
            collection_name,
            document_id,
            if_exists,
        )

    def write_collection(
        self,
        records: list,
        *,
        context: CollectionWriteContext,
    ) -> CollectionWriteResult:
        """Write canonical records using the collection lifecycle contract."""

        return self._get_collection_store().write_collection(records, context=context)

    def retrieve_collection(
        self,
        vectors: list,
        *,
        scope: str,
        collection_name: str,
        query_texts: list[str],
        top_k: int,
        **kwargs: Any,
    ) -> tuple[list[list[dict[str, Any]]], list[str]]:
        """Retrieve scoped collection hits using LanceDB's collection contract."""

        return self._get_collection_store().retrieve_collection(
            vectors,
            scope=scope,
            collection_name=collection_name,
            query_texts=query_texts,
            top_k=top_k,
            **kwargs,
        )

    def reconcile_collections(self) -> dict[str, int]:
        """Resume interrupted collection and document lifecycle operations."""

        return self._get_collection_store().reconcile_collections()

    def health(self) -> dict[str, Any]:
        """Return legacy table and optional collection-store health."""

        from nemo_retriever.common.vdb.lancedb_collections import LanceDBCollectionStore

        db = self._connect()
        table_exists = self.table_name in db.list_tables().tables
        total_rows = 0
        effective_mode: str | None = None
        retrieval_strategies: list[str] = []
        table: Any | None = None
        capabilities = None
        if table_exists:
            table = self._open_table(self.table_name)
            self._checkout_latest(table)
            try:
                total_rows = int(table.count_rows())
            except Exception:
                logger.warning(
                    "Failed to count rows in the default LanceDB table",
                    exc_info=True,
                )
            try:
                capabilities = inspect_lancedb_table_object(table)
                mode = capabilities.retrieval_mode
                if mode in {"dense", "hybrid"}:
                    effective_mode = str(mode)
                    retrieval_strategies = [str(mode)]
                else:
                    effective_mode = "unknown"
            except Exception:
                effective_mode = "unknown"
                logger.warning(
                    "Failed to resolve the default LanceDB retrieval mode",
                    exc_info=True,
                )

        if self._collection_store_init_failed:
            raise RuntimeError("Collection catalog initialization failed")
        store = self._collection_store
        collection_health = store.health() if store is not None else LanceDBCollectionStore.empty_health()
        service_health: dict[str, Any] = {}
        if self._service_index_mode is not None:
            service_health = {
                "configured_index_mode": self._service_index_mode,
                "effective_index_mode": effective_mode,
                "fts_present": bool(capabilities and capabilities.has_fts),
                "fts_unindexed_rows": (
                    self._fts_unindexed_rows(table)
                    if table is not None and capabilities is not None and capabilities.has_fts
                    else None
                ),
                "last_optimization": dict(self._last_optimization),
            }
        return {
            **collection_health,
            **service_health,
            "total_rows": total_rows,
            "table_exists": table_exists,
            "effective_retrieval_mode": effective_mode,
            "retrieval_strategies": retrieval_strategies,
        }

    def get_index_metadata(self, key: str, **kwargs: Any) -> str | None:
        """Read one NeMo Retriever metadata value from the selected table."""
        uri = str(kwargs.get("table_path") or kwargs.get("uri") or kwargs.get("lancedb_uri") or self.uri)
        table_name = str(kwargs.get("table_name") or kwargs.get("lancedb_table") or self.table_name)
        table = self._open_table(table_name, uri=uri)
        self._checkout_latest(table)
        metadata = _table_schema(table).metadata or {}
        value = metadata.get(f"nemo_retriever.{key}".encode("utf-8"))
        if value is None and key == "retrieval_mode":
            value = metadata.get(_RETRIEVAL_MODE_METADATA_KEY)
        if value is None:
            return None
        return value.decode("utf-8", errors="replace").strip() or None

    def create_index(self, records=None, table_name: str = "nemo-retriever", **kwargs):
        """Create or update a LanceDB table and populate it with transformed records.

        Validates per-row vector shape (when ``validate_vector_length`` is set
        on the instance and ``on_bad_vectors`` is not ``"error"``) and forwards
        LanceDB's ``on_bad_vectors`` policy as defense-in-depth so that any
        rows escaping the row-builder check are still handled by the LanceDB
        writer instead of aborting the run. When ``on_bad_vectors == "error"``
        the wrapper deliberately skips its own length check so that LanceDB
        itself raises on the bad row, matching the documented strict-fail
        semantics of that policy.
        """
        connect_start = time.perf_counter()
        db = self._connect()
        _record_timing("lancedb.connect", time.perf_counter() - connect_start)
        record_batches = list(records or [])

        if self.sparse:
            results, counts = _create_sparse_lancedb_results(record_batches)
            schema = _sparse_lancedb_arrow_schema()
            write_kwargs: dict[str, Any] = {}
        else:
            enforce_dim = self.validate_vector_length and self.on_bad_vectors != "error"
            vector_dim = self.vector_dim
            if vector_dim is None and not self.overwrite:
                try:
                    existing_table = self._open_table(self.table_name)
                except ValueError as exc:
                    if not _is_missing_lancedb_table_error(exc):
                        raise
                else:
                    vector_dim = _schema_vector_dim(_table_schema(existing_table))

            if vector_dim is None:
                results, counts = _create_lancedb_results(record_batches, expected_dim=None)
                vector_dim = infer_vector_dim(results)
                if vector_dim <= 0:
                    raise ValueError("Cannot infer LanceDB vector_dim because no non-empty embedding was produced.")
                if enforce_dim:
                    results, counts = _create_lancedb_results(record_batches, expected_dim=vector_dim)
            else:
                results, counts = _create_lancedb_results(
                    record_batches, expected_dim=vector_dim if enforce_dim else None
                )

            if self.on_bad_vectors == "fill":
                results = _stabilize_fill_vectors(
                    results,
                    vector_dim=vector_dim,
                    fill_value=self.fill_value,
                )

            if self._service_table_schema:
                results = _to_service_lancedb_rows(results)
                schema = _with_retrieval_mode_metadata(
                    lancedb_schema(vector_dim),
                    "hybrid" if self.hybrid else "dense",
                    embedding_model_name=self.embedding_model_name,
                    embedding_model_revision=self.embedding_model_revision,
                )
            else:
                schema = _lancedb_arrow_schema(
                    vector_dim,
                    retrieval_mode="hybrid" if self.hybrid else "dense",
                    embedding_model_name=self.embedding_model_name,
                    embedding_model_revision=self.embedding_model_revision,
                )

            write_kwargs = {
                "on_bad_vectors": self.on_bad_vectors,
            }
            if self.on_bad_vectors == "fill":
                write_kwargs["fill_value"] = self.fill_value

        create_kwargs: dict[str, Any] = {
            "schema": schema,
            **write_kwargs,
        }

        create_start = time.perf_counter()

        if self.overwrite:
            table = db.create_table(
                table_name,
                data=results,
                mode="overwrite",
                **create_kwargs,
            )
            event = "lancedb.create_table"
        else:
            try:
                table = self._open_table(table_name)
            except ValueError as exc:
                if not _is_missing_lancedb_table_error(exc):
                    raise
                table = db.create_table(
                    table_name,
                    data=results,
                    mode="create",
                    **create_kwargs,
                )
                event = "lancedb.create_table"
            else:
                _validate_append_schema(table, schema, table_name=table_name, uri=self.uri)
                if results:
                    _validate_append_embedding_model(
                        table,
                        self.embedding_model_name,
                        self.embedding_model_revision,
                        table_name=table_name,
                        uri=self.uri,
                    )
                    existing_rows = int(table.count_rows())
                    logger.warning(
                        "Appending %d row(s) to existing LanceDB table %r at %s "
                        "(existing_rows=%d). Append mode does not deduplicate; rerunning the same inputs "
                        "will duplicate rows.",
                        len(results),
                        table_name,
                        self.uri,
                        existing_rows,
                    )
                    table.add(
                        results,
                        mode="append",
                        **write_kwargs,
                    )
                event = "lancedb.add_rows"

        self._remember_table(table_name, table)
        _record_timing(
            event,
            time.perf_counter() - create_start,
            {"rows": len(results), **counts},
        )
        return table

    def write_to_index(
        self,
        records,
        table=None,
        index_type="IVF_HNSW_SQ",
        metric="l2",
        num_partitions: int | None = None,
        target_partition_size: int | None = None,
        num_sub_vectors: int | None = 256,
        num_bits: int = 8,
        max_iterations: int = 50,
        sample_rate: int = 256,
        hnsw_m: int = 20,
        hnsw_ef_construction: int = 300,
        index_accelerator: str | None = None,
        hybrid: bool | None = None,
        sparse: bool | None = None,
        fts_language: str | None = None,
        **kwargs,
    ):
        """Create vector and optionally FTS indexes on the LanceDB table.

        ``target_partition_size`` lets LanceDB derive the partition count as
        the table grows. For explicit IVF partition counts, ``num_partitions``
        is clamped so that ``num_partitions < row_count``. Empty or single-row
        tables skip the vector index; hybrid FTS may still be built.
        """
        hybrid = hybrid if hybrid is not None else self.hybrid
        sparse = sparse if sparse is not None else self.sparse
        fts_language = fts_language or self.fts_language

        if sparse:
            fts_index_start = time.perf_counter()
            sparse_rows = int(table.count_rows())
            table.create_fts_index("text", language=fts_language, replace=True)
            wait_for_column_index(table, "text", covered_rows=sparse_rows)
            _record_timing("lancedb.fts_index_ready", time.perf_counter() - fts_index_start)
            return

        if num_partitions is not None and target_partition_size is not None:
            raise ValueError("Pass only one partition control: num_partitions or target_partition_size.")
        if num_partitions is None and target_partition_size is None:
            target_partition_size = _DEFAULT_TARGET_PARTITION_SIZE

        num_rows = int(table.count_rows())
        use_ivf = _is_ivf_vector_index(index_type)
        if use_ivf and num_rows < 2:
            effective_partitions = None
        elif use_ivf and num_partitions is not None:
            effective_partitions = _effective_ivf_num_partitions(num_rows, int(num_partitions))
        else:
            effective_partitions = num_partitions

        vector_index_start = time.perf_counter()
        if use_ivf and effective_partitions is None and num_rows < 2:
            if num_rows == 0:
                logger.warning("Skipping LanceDB vector index: empty table (index_type=%s).", index_type)
            else:
                logger.info(
                    "Skipping LanceDB vector index: IVF needs at least two rows (got %d; index_type=%s).",
                    num_rows,
                    index_type,
                )
        else:
            partitions_for_index = int(effective_partitions) if effective_partitions is not None else None
            if use_ivf and num_partitions is not None and partitions_for_index != num_partitions:
                logger.info(
                    "Clamping num_partitions from %d to %d (table has %d rows; IVF requires partitions < row count).",
                    num_partitions,
                    partitions_for_index,
                    num_rows,
                )
            config = _vector_index_config(
                index_type,
                metric=metric,
                num_partitions=partitions_for_index,
                target_partition_size=target_partition_size,
                num_sub_vectors=num_sub_vectors,
                num_bits=num_bits,
                max_iterations=max_iterations,
                sample_rate=sample_rate,
                hnsw_m=hnsw_m,
                hnsw_ef_construction=hnsw_ef_construction,
                accelerator=index_accelerator,
            )
            if config is None:
                table.create_index(
                    index_type=index_type,
                    metric=metric,
                    num_partitions=partitions_for_index,
                    target_partition_size=target_partition_size,
                    num_sub_vectors=num_sub_vectors,
                    accelerator=index_accelerator,
                    vector_column_name="vector",
                    replace=True,
                )
            else:
                table.create_index(
                    "vector",
                    config=config,
                    replace=True,
                )
            wait_for_column_index(table, "vector", covered_rows=num_rows)
            _record_timing("lancedb.vector_index_ready", time.perf_counter() - vector_index_start)

        if hybrid:
            fts_index_start = time.perf_counter()
            table.create_fts_index("text", language=fts_language, replace=True)
            wait_for_column_index(table, "text", covered_rows=num_rows)
            _record_timing("lancedb.fts_index_ready", time.perf_counter() - fts_index_start)

    def _iter_stream_rows(
        self,
        records: Iterable[dict[str, Any]],
        stats: _StreamStats,
    ) -> Iterator[dict[str, Any]]:
        """Project canonical NRL records one at a time for LanceDB storage."""

        dense_counts = {
            "accepted": 0,
            "dropped_no_embedding": 0,
            "dropped_bad_length": 0,
            "dropped_no_text": 0,
        }
        sparse_counts = {"accepted": 0, "dropped_no_text": 0}
        for record in records:
            stats.client_records += 1

            if self.sparse:
                row = _create_sparse_lancedb_result(record)
                if row is None:
                    sparse_counts["dropped_no_text"] += 1
                    continue
                sparse_counts["accepted"] += 1
                yield row
                continue

            enforce_dim = self.validate_vector_length and self.on_bad_vectors != "error"
            expected_dim = stats.vector_dim if enforce_dim else None
            row, drop_reason = _create_lancedb_result(record, expected_dim=expected_dim)
            if drop_reason is not None:
                dense_counts[drop_reason] += 1
                continue
            if row is None:
                continue
            dense_counts["accepted"] += 1
            yield row

        if self.sparse:
            _log_sparse_result_counts(sparse_counts)
        else:
            _log_lancedb_result_counts(dense_counts, expected_dim=stats.vector_dim)

    def _iter_stream_columns(
        self,
        batches: Iterable[CanonicalRecordBatch],
        stats: _StreamStats,
    ) -> Iterator[_PreparedColumns]:
        """Project canonical record batches for LanceDB storage, vectors staying in Arrow.

        Row selection, drop counts, and the bad-vector policy match
        :meth:`_iter_stream_rows` followed by the deferred row policy; only the
        vector column is handled as one Arrow operation per chunk. Each yielded
        chunk is sized from per-row byte estimates to stay under
        ``stream_batch_bytes`` before any Arrow column is built, and only that
        chunk's vectors are copied out of the input batch.
        """

        counts = {
            "accepted": 0,
            "dropped_no_embedding": 0,
            "dropped_bad_length": 0,
            "dropped_no_text": 0,
        }
        enforce_dim = self.validate_vector_length and self.on_bad_vectors != "error"
        for batch in batches:
            stats.client_records += len(batch.records)
            fields: list[dict[str, Any]] = []
            kept: list[int] = []
            for index, record in enumerate(batch.records):
                row_fields, _drop_reason = _lancedb_row_fields(record)
                if row_fields is None:
                    counts["dropped_no_text"] += 1
                    continue
                kept.append(index)
                fields.append(row_fields)
            if not kept:
                continue
            kept_positions = np.asarray(kept, dtype=np.int64)
            lengths = _vector_lengths(batch.vectors)[kept_positions]
            if stats.vector_dim is None:
                stats.vector_dim = int(lengths[0])
            vector_dim = int(stats.vector_dim)
            selected = np.arange(len(kept))
            if enforce_dim:
                selected = np.flatnonzero(lengths == vector_dim)
                counts["dropped_bad_length"] += len(kept) - selected.size
            estimates = [
                _estimated_prepared_row_bytes(fields[position], vector_dim=vector_dim) for position in selected
            ]
            for chunk in _row_chunks(selected, estimates, max_batch_bytes=self.stream_batch_bytes):
                policy_kept, fixed_vectors = _apply_bad_vector_policy(
                    batch.vectors.take(pa.array(kept_positions[chunk], type=pa.int64())),
                    vector_dim=vector_dim,
                    on_bad_vectors=self.on_bad_vectors,
                    fill_value=self.fill_value,
                )
                chunk_fields = [fields[position] for position in chunk[policy_kept]]
                counts["accepted"] += len(chunk_fields)
                yield _PreparedColumns(
                    vector=fixed_vectors,
                    text=pa.array([row["text"] for row in chunk_fields], type=pa.string()),
                    metadata=pa.array([row["metadata"] for row in chunk_fields], type=pa.string()),
                    source=pa.array([row["source"] for row in chunk_fields], type=pa.string()),
                    id=pa.array([row["id"] for row in chunk_fields], type=pa.string()),
                )
        _log_lancedb_result_counts(counts, expected_dim=stats.vector_dim)

    def _stream_schema(self, vector_dim: int | None) -> pa.Schema:
        if self.sparse:
            return _sparse_lancedb_arrow_schema()
        if vector_dim is None:
            raise ValueError("Cannot infer LanceDB vector_dim because no non-empty embedding was produced.")

        retrieval_mode = "hybrid" if self.hybrid else "dense"
        return _lancedb_arrow_schema(
            vector_dim,
            retrieval_mode=retrieval_mode,
            embedding_model_name=self.embedding_model_name,
            embedding_model_revision=self.embedding_model_revision,
        )

    def _stream_request_fingerprint(self, schema: pa.Schema, *, mode: str) -> str:
        """Identify settings that affect the durable table result."""

        return json.dumps(
            {
                "table": self.table_name,
                "mode": mode,
                "schema": schema.to_string(show_schema_metadata=True),
                "build_index": self.build_index,
                "index_type": str(self.index_type),
                "metric": str(self.metric),
                "num_partitions": self.num_partitions,
                "target_partition_size": self.target_partition_size,
                "num_sub_vectors": self.num_sub_vectors,
                "num_bits": self.num_bits,
                "max_iterations": self.max_iterations,
                "sample_rate": self.sample_rate,
                "hnsw_m": self.hnsw_m,
                "hnsw_ef_construction": self.hnsw_ef_construction,
                "index_accelerator": self.index_accelerator,
                "input_format": self.input_format,
                "fts_language": str(self.fts_language),
                "hybrid": self.hybrid,
                "sparse": self.sparse,
                "on_bad_vectors": self.on_bad_vectors,
                "fill_value": self.fill_value,
                "validate_vector_length": self.validate_vector_length,
                "optimize": self.stream_optimize,
            },
            sort_keys=True,
            separators=(",", ":"),
        )

    def _mutate_stream_data(
        self,
        *,
        db: Any,
        existing_table: Any | None,
        markers: SinkOperationMarkers | None,
        mode: str,
        base_version: int | None,
        schema: pa.Schema,
        batches: Iterable[pa.RecordBatch],
        stats: _StreamStats,
    ) -> int:
        """Perform or recover the single Lance data mutation."""

        if markers is not None and markers.state == "data":
            return int(markers.recorded_version)

        if existing_table is not None and mode == "append" and stats.rows_written == 0:
            # Legacy append does not create a table version when every client
            # record is dropped, but still finalizes the operation.
            existing_table.checkout_latest()
            data_version = int(existing_table.version)
            if markers is not None:
                markers.mark_data(existing_table, version=data_version, rows=0, digest=stats.digest)
            return data_version

        write_kwargs: dict[str, Any] = {"on_bad_vectors": self.on_bad_vectors}
        if self.on_bad_vectors == "fill":
            write_kwargs["fill_value"] = self.fill_value
        input_failures: list[BaseException] = []

        def recording_input_failures() -> Iterator[pa.RecordBatch]:
            try:
                yield from batches
            except ValueError as exc:  # VdbUploadError, OversizedVdbRowError and bad-vector errors
                input_failures.append(exc)
                raise

        reader = pa.RecordBatchReader.from_batches(schema, recording_input_failures())
        try:
            if existing_table is None:
                table = db.create_table(
                    self.table_name,
                    data=reader,
                    schema=schema,
                    mode="create",
                    **write_kwargs,
                )
                data_version = int(table.version)
            else:
                add_result = existing_table.add(reader, mode=mode, **write_kwargs)
                table = existing_table
                table.checkout_latest()
                data_version = int(add_result.version)
        except (OSError, RuntimeError, ValueError, pa.ArrowException) as exc:
            if markers is not None:
                markers.abort_if_unchanged(existing_table)
            if existing_table is None:
                created_table = None
                try:
                    created_table = lancedb.connect(uri=self.uri).open_table(self.table_name)
                except ValueError as open_exc:
                    if not _is_missing_lancedb_table_error(open_exc):
                        raise
                if created_table is not None:
                    created_table.checkout_latest()
                    created_version = int(created_table.version)
                    if markers is not None and _matches_create_identity(
                        created_table,
                        operation_id=markers.operation_id,
                        request_fingerprint=markers.request_fingerprint,
                    ):
                        raise DataCommittedFinalizationError(
                            self.table_name,
                            created_version,
                            retry_operation_id=markers.operation_id,
                        ) from exc
                    raise CommitOutcomeUnknown(
                        f"LanceDB table creation may have committed at version {created_version}. "
                        "Do not replay these records; reconcile the table before another write."
                    ) from exc
            elif base_version is not None and mode == "append":
                latest = lancedb.connect(uri=self.uri).open_table(self.table_name)
                latest.checkout_latest()
                latest_version = int(latest.version)
                if latest_version != base_version:
                    operation = f" operation_id {markers.operation_id!r}" if markers is not None else ""
                    raise CommitOutcomeUnknown(
                        f"LanceDB append{operation} may have committed while the table advanced "
                        f"from version {base_version} to {latest_version}. Do not replay these records; "
                        "reconcile the table before another write."
                    ) from exc
            if input_failures:
                # LanceDB's reader rewraps input errors such as VdbUploadError as a generic error.
                raise input_failures[0] from exc
            raise

        if markers is not None:
            try:
                markers.mark_data(
                    table,
                    version=data_version,
                    rows=stats.rows_written,
                    digest=stats.digest,
                )
            except (OSError, RuntimeError, ValueError) as exc:
                retry_operation_id = markers.operation_id if existing_table is None or mode == "overwrite" else None
                recovery_action = None
                if retry_operation_id is None:
                    recovery_action = (
                        "The durable data marker was not recorded. Do not replay this append. "
                        f"Inspect committed version {data_version}, complete the configured index and optimization "
                        f"maintenance, then delete pending Lance tag {markers.pending_tag!r} only after confirming "
                        "that the version contains the intended rows."
                    )
                raise DataCommittedFinalizationError(
                    self.table_name,
                    data_version,
                    retry_operation_id=retry_operation_id,
                    recovery_action=recovery_action,
                ) from exc
        return data_version

    def _finalize_stream_write(
        self,
        *,
        markers: SinkOperationMarkers | None,
        data_version: int,
        expected_schema: pa.Schema,
        expected_rows: int,
        stats: _StreamStats,
    ) -> None:
        """Validate data and indexes before recording durable success."""

        fresh_table = self._connect().open_table(self.table_name)
        if self.build_index:
            self._maintain_indexes(None, fresh_table)
        if self.stream_optimize:
            with self._index_lock, _table_index_lock(self.uri, self.table_name):
                fresh_table.checkout_latest()
                fresh_table.optimize()

        fresh_table.checkout_latest()
        if not _schemas_have_same_fields(_table_schema(fresh_table), expected_schema):
            raise RuntimeError(f"LanceDB schema validation failed for table {self.table_name!r}")
        final_rows = int(fresh_table.count_rows())
        if final_rows != expected_rows:
            raise RuntimeError(
                f"LanceDB row-count validation failed for table {self.table_name!r}: "
                f"expected {expected_rows}, got {final_rows}."
            )
        if self.build_index:
            vector_index_expected = not self.sparse and not (_is_ivf_vector_index(self.index_type) and final_rows < 2)
            _validate_index_coverage(
                fresh_table,
                rows=final_rows,
                vector_index_expected=vector_index_expected,
                text_index_expected=self.sparse or self.hybrid,
            )

        final_version = int(fresh_table.version)
        if final_version < data_version:
            raise RuntimeError(
                f"LanceDB version validation failed for table {self.table_name!r}: "
                f"data_version={data_version}, final_version={final_version}."
            )
        if markers is not None:
            markers.mark_success(
                fresh_table,
                version=final_version,
                rows=stats.rows_written,
                digest=stats.digest,
            )
        self._remember_table(self.table_name, fresh_table)

    def _durable_stream_schema(
        self,
        *,
        existing_table: Any | None,
        base_schema: pa.Schema,
        operation_id: str,
        mode: str,
    ) -> tuple[pa.Schema, str, bool]:
        """Bind a caller-owned operation ID to the requested table result."""

        request_fingerprint = self._stream_request_fingerprint(base_schema, mode=mode)
        recovered_create = bool(
            existing_table is not None
            and _matches_create_identity(
                existing_table,
                operation_id=operation_id,
                request_fingerprint=request_fingerprint,
            )
        )
        if existing_table is not None and not recovered_create and not _bounded_create_is_finalized(existing_table):
            raise VdbWriteNotFinalized(
                f"LanceDB table {self.table_name!r} has an unfinished create operation; "
                "retry the original operation with its original stream_operation_id before starting another write."
            )
        schema = (
            _with_create_identity(
                base_schema,
                operation_id=operation_id,
                request_fingerprint=request_fingerprint,
            )
            if existing_table is None
            else base_schema
        )
        return schema, request_fingerprint, recovered_create

    def _prepare_durable_stream_recovery(
        self,
        *,
        existing_table: Any | None,
        operation_id: str,
        request_fingerprint: str,
        mode: str,
        recovered_create: bool,
        arrow_batches: Iterator[pa.RecordBatch],
        base_schema: pa.Schema,
        stats: _StreamStats,
    ) -> SinkOperationMarkers | None:
        """Prepare or resume the explicit durable-retry state machine."""

        markers = SinkOperationMarkers.prepare(
            existing_table,
            operation_id=operation_id,
            request_fingerprint=request_fingerprint,
            mode=mode,
        )
        if recovered_create or markers.state in {"data", "success"}:
            try:
                for _ in arrow_batches:
                    pass
            except (OSError, RuntimeError, TypeError, ValueError, pa.ArrowException):
                if markers.state == "write":
                    markers.abort_if_unchanged(existing_table)
                raise

        if recovered_create and markers.state == "write":
            stored_rows, stored_digest = _table_content_identity(existing_table, base_schema)
            if stored_rows != stats.rows_written or stored_digest != stats.digest:
                raise VdbOperationConflict(
                    f"VDB sink operation_id {operation_id!r} found a created table with different stored content."
                )
            existing_table.checkout_latest()
            markers.mark_data(
                existing_table,
                version=int(existing_table.version),
                rows=stats.rows_written,
                digest=stats.digest,
            )
        elif markers.state in {"data", "success"}:
            markers.verify_input(rows=stats.rows_written, digest=stats.digest)

        if markers.state != "success":
            return markers

        markers.cleanup_after_success(existing_table)
        _assert_lancedb_table_ready(existing_table)
        self._remember_table(self.table_name, existing_table)
        return None

    def __getstate__(self) -> dict[str, Any]:
        """Settings only: locks and open LanceDB handles stay in the process that created them."""

        state = dict(self.__dict__)
        for name in _PROCESS_LOCAL_LOCKS:
            state.pop(name, None)
        state.pop("_lancedb_session", None)
        state.update(_connections={}, _opened_tables={}, _collection_store=None)
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._lancedb_session = lancedb.Session(
            index_cache_size_bytes=self.index_cache_size_bytes,
            metadata_cache_size_bytes=self.metadata_cache_size_bytes,
        )
        for name, lock_type in _PROCESS_LOCAL_LOCKS.items():
            setattr(self, name, lock_type())

    @property
    def supports_worker_write(self) -> bool:
        """Worker-native writes cover one-shot ingest: a new table, or ``overwrite=True``, without
        ``stream_operation_id``. Appends and durable operations use :meth:`stream_ingest`."""

        if not self.supports_stream_ingest or self.stream_operation_id is not None:
            return False
        if self.overwrite:
            return True
        try:
            lancedb.connect(uri=self.uri).open_table(self.table_name)
        except ValueError as exc:
            if not _is_missing_lancedb_table_error(exc):
                raise
            return True
        return False

    @contextmanager
    def worker_write(self) -> Iterator["LanceDB"]:
        """Hold this table's write locks for one worker-native write and yield the backend the write tasks use.

        The write tasks put their fragments in a staging directory beside the table, and
        :meth:`commit_partitions` moves them into the table just before its one commit. Leaving the block
        deletes the staging directory, so a write that fails, is rejected, or is interrupted before the
        commit leaves no files in the table. A failed commit deletes the files it moved unless the
        table version changed, since the commit may then have landed. The next write to the table
        deletes a staging directory left by a killed process. As with :meth:`stream_ingest`, writes to
        one table run one at a time.

        Yields:
            LanceDB: A settings-only copy for the Ray write tasks (:meth:`write_partition`) and the
            driver commit (:meth:`commit_partitions`).

        Raises:
            ValueError: If the table name is not a valid LanceDB table name, or the table is not on a
                local filesystem path.
        """

        validate_table_name(self.table_name)
        staging = Path(self._lance_table_uri()).parent / ".nemo-retriever-staging" / _table_token(self.table_name)
        with self._stream_lock, _table_mutation_lock(self.uri, self.table_name):
            shutil.rmtree(staging, ignore_errors=True)
            worker = copy.copy(self)
            worker._staging_uri = str(staging)
            # Ray workers can run in another working directory, so they get absolute paths.
            worker.uri = str(Path(self._lance_table_uri()).parent)
            try:
                yield worker
            finally:
                shutil.rmtree(staging, ignore_errors=True)

    def _move_staged_files(self, fragments: list[Any], moved: list[Path]) -> None:
        """Move the fragments' files into the table, appending each destination to ``moved`` as it lands."""

        staged, table_data = Path(self._staging_uri) / "data", Path(self._lance_table_uri()) / "data"
        table_data.mkdir(parents=True, exist_ok=True)
        for fragment in fragments:
            for data_file in fragment.files:
                os.replace(staged / data_file.path, table_data / data_file.path)
                moved.append(table_data / data_file.path)

    def _lance_table_uri(self) -> str:
        path = _filesystem_lancedb_path(self.uri)
        if path is None:
            raise ValueError(f"worker_write requires a local LanceDB uri, got {self.uri!r}")
        return str((path.expanduser() / f"{self.table_name}.lance").absolute())

    def write_partition(self, batches: Iterable[CanonicalRecordBatch]) -> dict[str, Any]:
        """Worker side of the worker-native sink: project one partition and write Lance fragments.

        Projects the rows with ``_iter_stream_columns`` + ``_bounded_record_batches``, vectors staying
        in Arrow, and hands the Arrow batches to ``lance.write_fragments``. Returns a JSON-safe receipt
        with the fragment metadata and the row tallies ``commit_partitions`` needs.
        """

        return self._write_partition_source(_BatchStreamSource(self, batches))

    def write_partition_records(self, records: Iterable[dict[str, Any]]) -> dict[str, Any]:
        """Write one partition of canonical record dictionaries as Lance fragments (worker side, sparse tables).

        ``write_partition`` for the record form that ``stream_ingest`` takes. Nothing is committed: the
        caller passes the receipt to ``commit_partitions`` on the driver.

        Parameters
        ----------
        records
            Canonical NRL records for this partition, in the shape ``stream_ingest`` accepts.

        Returns
        -------
        dict
            JSON-safe receipt: written fragment metadata and the row counts and row hashes
            ``commit_partitions`` aggregates.

        Raises
        ------
        ValueError
            A record does not match this table's schema (for example, a vector of the wrong width).
        OSError
            Lance cannot write the fragment files under the table path.
        """

        return self._write_partition_source(_RecordStreamSource(self, records))

    def _write_partition_source(self, source: _StreamSource) -> dict[str, Any]:
        import lance.fragment

        stats = _StreamStats(vector_dim=self.vector_dim)
        receipt: dict[str, Any] = {
            "fragments": [],
            "rows_written": 0,
            "client_records": 0,
            "vector_dim": 0,
        }
        if not source.open(stats):
            receipt["client_records"] = stats.client_records
            return receipt
        schema = self._stream_schema(stats.vector_dim)
        reader = pa.RecordBatchReader.from_batches(
            schema,
            _rebatched(
                source.arrow_batches(
                    schema=schema,
                    max_batch_bytes=self.stream_batch_bytes,
                    stats=stats,
                    include_digest=False,
                ),
                _LANCE_ROWS_PER_PAGE,
            ),
        )
        fragments = lance.fragment.write_fragments(
            reader,
            self._staging_uri,
            schema=schema,
            data_storage_version=_lancedb_default_storage_version(),
        )
        receipt.update(
            fragments=[json.dumps(fragment.to_json()) for fragment in fragments],
            rows_written=stats.rows_written,
            client_records=stats.client_records,
            vector_dim=int(stats.vector_dim or 0),
        )
        return receipt

    def commit_partitions(self, receipts: Iterable[dict[str, Any]]) -> None:
        """Driver side of the worker-native sink: one Lance commit, then the stream path's finalize.

        Call it on the backend that :meth:`worker_write` yields, inside that block. The commit creates the
        table, or replaces it when ``overwrite`` is set.

        Args:
            receipts: The receipts :meth:`write_partition` or :meth:`write_partition_records` returned.

        Raises:
            ValueError: If partitions disagree on the vector width, or the table exists and ``overwrite``
                is not set.
            DataCommittedFinalizationError: If the data was committed but finalization failed.
        """

        from lance.fragment import FragmentMetadata

        stats = _StreamStats(vector_dim=self.vector_dim)
        encoded_fragments: list[str] = []
        for receipt in receipts:
            stats.client_records += int(receipt["client_records"])
            stats.rows_written += int(receipt["rows_written"])
            dim = int(receipt["vector_dim"])
            if dim:
                if stats.vector_dim is None:
                    stats.vector_dim = dim
                elif dim != int(stats.vector_dim):
                    raise ValueError(f"worker partitions disagree on vector_dim: {dim} vs {stats.vector_dim}")
            encoded_fragments.extend(receipt["fragments"])

        with self._write_lock:
            try:
                existing_table = lancedb.connect(uri=self.uri).open_table(self.table_name)
            except ValueError as exc:
                if not _is_missing_lancedb_table_error(exc):
                    raise
                existing_table = None
            if existing_table is not None:
                # As the stream path: do not replace a table whose durable write is not finalized.
                _assert_lancedb_table_ready(existing_table)
            if existing_table is not None and not self.overwrite:
                raise ValueError(
                    f"worker_write creates or overwrites LanceDB table {self.table_name!r}; append with stream_ingest"
                )
            if stats.client_records == 0:
                # Same as the stream path: nothing to write, and no table is created.
                if existing_table is not None:
                    self._remember_table(self.table_name, existing_table)
                return

            schema = self._stream_schema(stats.vector_dim)
            data_version = self._commit_worker_fragments(
                [FragmentMetadata.from_json(encoded) for encoded in encoded_fragments],
                schema=schema,
                base_version=None if existing_table is None else int(existing_table.version),
            )
            try:
                self._finalize_stream_write(
                    markers=None,
                    data_version=data_version,
                    expected_schema=schema,
                    expected_rows=stats.rows_written,
                    stats=stats,
                )
            except Exception as exc:  # noqa: BLE001 - the data is committed; callers must not replay it.
                logger.error(
                    "LanceDB data committed at version %s but finalization failed for table %r.",
                    data_version,
                    self.table_name,
                    exc_info=True,
                )
                raise DataCommittedFinalizationError(self.table_name, data_version) from exc

    def _commit_worker_fragments(self, fragments: list[Any], *, schema: pa.Schema, base_version: int | None) -> int:
        """Move the fragments' files into the table and commit them as one Lance version."""

        import lance

        moved: list[Path] = []
        try:
            self._move_staged_files(fragments, moved)
            dataset = lance.LanceDataset.commit(
                self._lance_table_uri(), lance.LanceOperation.Overwrite(schema, fragments), read_version=base_version
            )
        except Exception:
            self._discard_uncommitted_files(moved, base_version=base_version)
            raise
        return int(dataset.version)

    def _discard_uncommitted_files(self, moved: list[Path], *, base_version: int | None) -> None:
        """After a failed commit, delete moved files only if the table is still at ``base_version``.

        A newer version means the commit may have landed, possibly followed by other commits whose
        retained versions still reference the files, so they stay. So do they when the table cannot be read.
        """

        import lance

        try:
            version: int | None = int(lance.dataset(self._lance_table_uri()).version)
        except ValueError as exc:
            if "was not found" not in str(exc):
                logger.warning("Keeping %d moved LanceDB files: cannot read the table", len(moved), exc_info=True)
                return
            version = None
        except (OSError, RuntimeError):
            logger.warning("Keeping %d moved LanceDB files: cannot read the table", len(moved), exc_info=True)
            return
        if version != base_version:
            logger.warning("Keeping %d moved LanceDB files: the table moved to version %s", len(moved), version)
            return
        for path in moved:
            try:
                path.unlink(missing_ok=True)
            except OSError:
                logger.warning("Could not delete moved LanceDB file %s", path, exc_info=True)

    def _write_stream_records(self, records: Iterable[dict[str, Any]], *, operation_id: str | None) -> None:
        """Consume canonical NRL records through one coordinated LanceDB mutation."""

        stats = _StreamStats(vector_dim=self.vector_dim)
        with self._write_lock:
            db = self._connect()
            try:
                existing_table = db.open_table(self.table_name)
            except ValueError as exc:
                if not _is_missing_lancedb_table_error(exc):
                    raise
                existing_table = None
            table_exists = existing_table is not None
            base_version: int | None = None
            base_rows = 0
            if existing_table is not None:
                existing_table.checkout_latest()
                base_version = int(existing_table.version)
                if not self.overwrite:
                    base_rows = int(existing_table.count_rows())
                if operation_id is None:
                    _assert_lancedb_table_ready(existing_table)

            if stats.vector_dim is None and existing_table is not None and not self.overwrite and not self.sparse:
                stats.vector_dim = _schema_vector_dim(_table_schema(existing_table))

            canonical_rows = self._iter_stream_rows(records, stats)
            missing = object()
            first_canonical_row = next(canonical_rows, missing)
            if first_canonical_row is missing:
                if stats.client_records == 0:
                    if operation_id is not None:
                        _reject_empty_operation_bypass(existing_table, operation_id=operation_id)
                    if existing_table is not None:
                        self._remember_table(self.table_name, existing_table)
                    return

            canonical_row_stream = chain(
                () if first_canonical_row is missing else (first_canonical_row,),
                canonical_rows,
            )
            if stats.vector_dim is None and not self.sparse:
                stats.vector_dim, canonical_row_stream = _infer_vector_dim_with_spooled_prefix(
                    canonical_row_stream,
                    validate_vector_length=self.validate_vector_length,
                    on_bad_vectors=self.on_bad_vectors,
                )

            policy_rows = _apply_deferred_bad_vector_policy(
                canonical_row_stream,
                vector_dim=int(stats.vector_dim or 0),
                sparse=self.sparse,
                on_bad_vectors=self.on_bad_vectors,
                fill_value=self.fill_value,
            )

            base_schema = self._stream_schema(stats.vector_dim)
            mode = "overwrite" if self.overwrite else "append"
            if operation_id is None:
                schema = base_schema
                request_fingerprint = None
                recovered_create = False
            else:
                schema, request_fingerprint, recovered_create = self._durable_stream_schema(
                    existing_table=existing_table,
                    base_schema=base_schema,
                    operation_id=operation_id,
                    mode=mode,
                )

            expected_schema = base_schema
            if existing_table is not None and not self.overwrite:
                _validate_append_schema(existing_table, schema, table_name=self.table_name, uri=self.uri)
                _validate_append_embedding_model(
                    existing_table,
                    self.embedding_model_name,
                    self.embedding_model_revision,
                    table_name=self.table_name,
                    uri=self.uri,
                )
                expected_schema = _table_schema(existing_table)

            arrow_batches = _checked_batches(
                policy_rows,
                schema=schema,
                max_batch_bytes=self.stream_batch_bytes,
                stats=stats,
                include_digest=operation_id is not None,
            )
            first_batch = next(arrow_batches, None)
            if operation_id is None:
                markers = None
                mutation_base_version = base_version
            else:
                markers = self._prepare_durable_stream_recovery(
                    existing_table=existing_table,
                    operation_id=operation_id,
                    request_fingerprint=request_fingerprint,
                    mode=mode,
                    recovered_create=recovered_create,
                    arrow_batches=arrow_batches,
                    base_schema=base_schema,
                    stats=stats,
                )
                if markers is None:
                    return
                mutation_base_version = markers.base_version

            initial_batches = (
                (pa.RecordBatch.from_pylist([], schema=schema),) if first_batch is None else (first_batch,)
            )

            data_version = self._mutate_stream_data(
                db=db,
                existing_table=existing_table,
                markers=markers,
                mode=mode,
                base_version=mutation_base_version,
                schema=schema,
                batches=chain(initial_batches, arrow_batches),
                stats=stats,
            )
            try:
                created_from_absent = not table_exists or recovered_create
                if self.overwrite or created_from_absent:
                    expected_rows = stats.rows_written
                else:
                    append_base_rows = (
                        base_rows
                        if markers is None
                        else _rows_at_version(self.uri, self.table_name, mutation_base_version)
                    )
                    expected_rows = append_base_rows + stats.rows_written
                self._finalize_stream_write(
                    markers=markers,
                    data_version=data_version,
                    expected_schema=expected_schema,
                    expected_rows=expected_rows,
                    stats=stats,
                )
            except Exception as exc:  # noqa: BLE001 - terminal post-commit boundary preserves replay safety.
                logger.error(
                    "LanceDB data committed at version %s but finalization failed for table %r.",
                    data_version,
                    self.table_name,
                    exc_info=True,
                )
                raise DataCommittedFinalizationError(
                    self.table_name,
                    data_version,
                    retry_operation_id=operation_id,
                ) from exc

    def prepare_stream_ingest_batch(self, records: Iterable[dict[str, Any]]) -> pa.Table:
        """Convert one graph batch into canonical LanceDB Arrow columns."""

        if not self.supports_prepared_stream_ingest:
            raise UnsupportedVDBOperation(
                "LanceDB prepared streaming requires a local, dense, non-durable overwrite "
                "with an explicit vector_dim."
            )

        stats = _StreamStats(vector_dim=self.vector_dim)
        rows = self._iter_stream_rows(records, stats)
        policy_rows = _apply_deferred_bad_vector_policy(
            rows,
            vector_dim=int(self.vector_dim or 0),
            sparse=False,
            on_bad_vectors=self.on_bad_vectors,
            fill_value=self.fill_value,
        )
        schema = self._stream_schema(self.vector_dim)
        prepared = list(
            _checked_batches(
                policy_rows,
                schema=schema,
                max_batch_bytes=self.stream_batch_bytes,
                stats=stats,
                include_digest=False,
            )
        )
        return pa.Table.from_batches(prepared, schema=schema)

    def prepare_embedding_parquet_batch(self, batch: Any) -> pa.Table:
        """Project staged embedding Parquet into LanceDB columns without copying vectors to Python."""

        if self.input_format != "embedding_parquet":
            raise UnsupportedVDBOperation("Set input_format='embedding_parquet' for staged embedding input.")
        if not self.supports_prepared_stream_ingest:
            raise UnsupportedVDBOperation("Embedding Parquet input requires prepared local dense streaming.")
        if isinstance(batch, pa.RecordBatch):
            batch = pa.Table.from_batches([batch])
        if not isinstance(batch, pa.Table):
            raise TypeError(f"Embedding Parquet batches must be pyarrow.Table, got {type(batch).__name__}.")

        required = {"id", "document_id", "text", "url", "file_path", "dump", "source_id", "vector"}
        missing = sorted(required.difference(batch.column_names))
        if missing:
            raise ValueError(f"Embedding Parquet batch is missing required column(s): {', '.join(missing)}")
        vector_type = batch.schema.field("vector").type
        if not pa.types.is_fixed_size_list(vector_type) or vector_type.list_size != self.vector_dim:
            raise ValueError(
                f"Embedding Parquet vector type must be fixed_size_list<float32>[{self.vector_dim}]; "
                f"got {vector_type}."
            )
        if vector_type.value_type != pa.float32():
            raise ValueError(f"Embedding Parquet vectors must contain float32 values; got {vector_type.value_type}.")

        metadata = _arrow_json_object(
            (
                ("id", batch.column("id")),
                ("document_id", batch.column("document_id")),
                ("type", pa.repeat("text", batch.num_rows)),
            )
        )
        source = _arrow_json_object(
            (
                ("source_id", batch.column("source_id")),
                ("source_name", batch.column("url")),
                ("url", batch.column("url")),
                ("file_path", batch.column("file_path")),
                ("dump", batch.column("dump")),
                ("document_id", batch.column("document_id")),
            )
        )
        schema = self._stream_schema(self.vector_dim)
        return pa.Table.from_arrays(
            [batch.column("vector"), batch.column("text"), metadata, source, batch.column("id")],
            schema=schema,
        )

    def _write_prepared_stream_batches(self, batches: Iterable[Any]) -> None:
        """Write canonical Arrow batches without materializing Python rows."""

        schema = self._stream_schema(self.vector_dim)
        stats = _StreamStats(vector_dim=self.vector_dim)

        def canonical_batches() -> Iterator[pa.RecordBatch]:
            for value in batches:
                if isinstance(value, pa.Table):
                    value_batches = value.to_batches()
                elif isinstance(value, pa.RecordBatch):
                    value_batches = (value,)
                else:
                    raise TypeError(
                        "Prepared LanceDB stream batches must be pyarrow.Table or "
                        f"pyarrow.RecordBatch, got {type(value).__name__}."
                    )
                for batch in value_batches:
                    if batch.num_rows == 0:
                        continue
                    if not _schemas_have_same_fields(batch.schema, schema):
                        raise ValueError(
                            "Prepared LanceDB batch schema does not match the configured table schema: "
                            f"expected={schema}, actual={batch.schema}."
                        )
                    stats.client_records += int(batch.num_rows)
                    stats.rows_written += int(batch.num_rows)
                    yield batch.replace_schema_metadata(schema.metadata)

        prepared = canonical_batches()
        first_batch = next(prepared, None)
        if first_batch is None:
            return

        with self._write_lock:
            db = self._connect()
            try:
                existing_table = db.open_table(self.table_name)
            except ValueError as exc:
                if not _is_missing_lancedb_table_error(exc):
                    raise
                existing_table = None

            base_version: int | None = None
            if existing_table is not None:
                existing_table.checkout_latest()
                _assert_lancedb_table_ready(existing_table)
                base_version = int(existing_table.version)

            data_version = self._mutate_stream_data(
                db=db,
                existing_table=existing_table,
                markers=None,
                mode="overwrite",
                base_version=base_version,
                schema=schema,
                batches=chain((first_batch,), prepared),
                stats=stats,
            )
            try:
                self._finalize_stream_write(
                    markers=None,
                    data_version=data_version,
                    expected_schema=schema,
                    expected_rows=stats.rows_written,
                    stats=stats,
                )
            except Exception as exc:  # noqa: BLE001 - terminal post-commit boundary.
                logger.error(
                    "Prepared LanceDB data committed at version %s but finalization failed for table %r.",
                    data_version,
                    self.table_name,
                    exc_info=True,
                )
                raise DataCommittedFinalizationError(
                    self.table_name,
                    data_version,
                    retry_operation_id=None,
                ) from exc

    def stream_ingest_prepared_batches(self, batches: Iterable[Any]) -> None:
        """Ingest canonical Arrow batches through one LanceDB mutation."""

        if not self.supports_prepared_stream_ingest:
            raise UnsupportedVDBOperation("LanceDB prepared streaming is unavailable for this configuration.")
        with self._stream_lock, _table_mutation_lock(self.uri, self.table_name):
            self._write_prepared_stream_batches(batches)

    def stream_ingest(self, records: Iterable[dict[str, Any]]) -> None:
        """Ingest canonical records through one bounded LanceDB lifecycle.

        Parameters
        ----------
        records
            A single-pass iterable of canonical NeMo Retriever record
            dictionaries. It is consumed synchronously and to exhaustion.

        Returns
        -------
        None

        Raises
        ------
        UnsupportedVDBOperation
            If the LanceDB URI is not backed by the local filesystem.
        CommitOutcomeUnknown
            If LanceDB may have committed an append but did not acknowledge it.
        DataCommittedFinalizationError
            If data committed but validation, indexing, or optimization failed.
        ValueError
            If records or configured streaming controls are invalid.
        RuntimeError
            If mutation, recovery, validation, indexing, or optimization fails.
        """

        if not self.supports_stream_ingest:
            raise UnsupportedVDBOperation("LanceDB.stream_ingest() is unavailable; use the legacy global-batch path.")

        with self._stream_lock, _table_mutation_lock(self.uri, self.table_name):
            self._write_stream_records(records, operation_id=self.stream_operation_id)

    def _reject_stream_controls_for_legacy_operation(self, operation: str) -> None:
        active_controls = []
        if self.stream_batch_bytes != _DEFAULT_STREAM_BATCH_BYTES:
            active_controls.append(f"stream_batch_bytes={self.stream_batch_bytes}")
        if self.stream_optimize:
            active_controls.append("stream_optimize=True")
        if self.stream_operation_id is not None:
            active_controls.append("stream_operation_id")
        if active_controls:
            controls = ", ".join(active_controls)
            raise ValueError(
                f"LanceDB.{operation}() cannot use {controls}; these controls require "
                "LanceDB.stream_ingest() through the streaming-ingest path."
            )

    def _assert_legacy_table_ready(self, table_name: str) -> None:
        """Refresh and reject a target with durable unfinished stream state."""

        try:
            table = self._connect().open_table(table_name)
        except ValueError as exc:
            if _is_missing_lancedb_table_error(exc):
                return
            raise
        _assert_lancedb_table_ready(table)
        self._remember_table(table_name, table)

    def run(self, records):
        """Commit rows, then bring the table indexes up to date.

        Row admission and index maintenance use separate locks. This keeps
        concurrent appends durable while serializing LanceDB index commits.
        """
        self._reject_stream_controls_for_legacy_operation("run")
        service_write = self._service_index_mode is not None
        with _table_mutation_lock(self.uri, self.table_name), self._write_lock:
            self._assert_legacy_table_ready(self.table_name)
            table_existed = False
            if service_write:
                db = self._connect()
                table_existed = self.table_name in db.list_tables().tables

            table = self.create_index(records=records, table_name=self.table_name)

        if self.build_index:
            self._maintain_indexes(records, table)
        elif service_write and self.hybrid:
            self._maintain_service_fts(table, table_existed=table_existed)
        else:
            logger.info(
                "Skipping LanceDB index creation for table %r because build_index=False.",
                self.table_name,
            )

        return records

    def _maintain_service_fts(self, table: Any, *, table_existed: bool) -> None:
        """Create or incrementally maintain the service's FTS index."""
        with self._index_lock, _table_index_lock(self.uri, self.table_name):
            self._checkout_latest(table)
            self._ensure_fts_index(table)
            if table_existed:
                self._writes_since_optimize += 1
                self._optimize_service_table_if_due(table)

    def _update_indexes(self, table: Any) -> bool:
        """Fold appended rows into the existing indexes; return False when they must be built from scratch."""
        columns = [("text",)] if self.sparse else [("vector",), ("text",)] if self.hybrid else [("vector",)]
        indexes = {tuple(index.columns): index for index in table.list_indices()}
        if any(column not in indexes for column in columns):
            return False
        names = {column: index.name for column, index in indexes.items()}
        if not self.sparse:
            vector = table.index_stats(names[("vector",)])
            if (vector.index_type, vector.distance_type) != (self.index_type.upper(), self.metric.lower()):
                return False
        if self.sparse or self.hybrid:
            language = (getattr(indexes[("text",)], "index_details", None) or {}).get("language", "")
            if language.lower() != self.fts_language.lower():
                return False
        dataset = table.to_lance()
        # Merges leave the trained segment alone, so it stays the largest one and records the training size.
        # A segment over an empty table has no stats, so it counts as 0 rows and forces a full build.
        segments = dataset.stats.index_stats(names[columns[0]])["indices"]
        trained_rows = max(
            (
                int(segment.get("num_docs", 0))
                if self.sparse
                else sum(int(part["size"]) for part in segment.get("partitions", []))
            )
            for segment in segments
        )
        rows = int(table.count_rows())
        if rows >= _RETRAIN_GROWTH * trained_rows:
            return False
        unindexed = max(int(table.index_stats(names[column]).num_unindexed_rows) for column in columns)
        if unindexed > max(_INDEX_TAIL_MIN_ROWS, _INDEX_TAIL_FRACTION * (rows - unindexed)):
            merge = len(segments) - 1 if len(segments) >= _MAX_INDEX_SEGMENTS else 0
            dataset.optimize.optimize_indices(num_indices_to_merge=merge)
            table.checkout_latest()
        return True

    def _maintain_indexes(self, records, table) -> None:
        """Bring table indexes up to date with the rows committed by this call.

        Returns once an index build that started after this caller's rows were
        committed has finished. Callers that arrive while such a build is
        already running wait for it rather than queueing another one.
        """
        with self._index_generation_lock:
            self._index_requested_generation += 1
            required_generation = self._index_requested_generation

        while True:
            with self._index_generation_lock:
                if self._index_completed_generation >= required_generation:
                    return

            with self._index_lock, _table_index_lock(self.uri, self.table_name):
                with self._index_generation_lock:
                    if self._index_completed_generation >= required_generation:
                        return
                    building_generation = self._index_requested_generation

                # Index the newest committed version, not the snapshot this
                # caller happened to open, so one update can cover the rows
                # of every writer it has coalesced.
                self._checkout_latest(table)
                if not self._update_indexes(table):
                    self.write_to_index(
                        records,
                        table=table,
                        index_type=self.index_type,
                        metric=self.metric,
                        num_partitions=self.num_partitions,
                        target_partition_size=self.target_partition_size,
                        num_sub_vectors=self.num_sub_vectors,
                        num_bits=self.num_bits,
                        max_iterations=self.max_iterations,
                        sample_rate=self.sample_rate,
                        hnsw_m=self.hnsw_m,
                        hnsw_ef_construction=self.hnsw_ef_construction,
                        index_accelerator=self.index_accelerator,
                        hybrid=self.hybrid,
                        sparse=self.sparse,
                        fts_language=self.fts_language,
                    )

                with self._index_generation_lock:
                    self._index_completed_generation = max(
                        self._index_completed_generation,
                        building_generation,
                    )

    @staticmethod
    def _checkout_latest(table) -> None:
        """Advance ``table`` to the latest committed version when supported."""
        checkout_latest = getattr(table, "checkout_latest", None)
        if not callable(checkout_latest):
            return
        try:
            checkout_latest()
        except Exception as exc:  # noqa: BLE001 - version refresh is advisory.
            logger.debug("Could not advance LanceDB table handle to the latest version: %s", exc)

    def sparse_retrieval(self, query_texts: Iterable[str], **kwargs: Any) -> list[list[dict[str, Any]]]:
        """Search a LanceDB FTS-only table without query embeddings."""
        table_path = kwargs.pop("table_path", self.uri)
        table_name = kwargs.pop("table_name", self.table_name)
        result_fields = kwargs.pop("result_fields", None)
        top_k = int(kwargs.pop("top_k", 10))
        text_column_value = kwargs.pop("text_column_name", kwargs.pop("fts_columns", "text"))
        if isinstance(text_column_value, (list, tuple)):
            text_column_name = str(text_column_value[0] if text_column_value else "text")
        else:
            text_column_name = str(text_column_value)

        search_kwargs_raw = kwargs.pop("search_kwargs", None)
        if search_kwargs_raw is None:
            search_kwargs: dict[str, Any] = {}
        elif not isinstance(search_kwargs_raw, dict):
            raise TypeError(f"search_kwargs must be a dict or None; got {type(search_kwargs_raw).__name__}")
        else:
            search_kwargs = dict(search_kwargs_raw)

        query_type = search_kwargs.get("query_type")
        if query_type is not None:
            query_type_value = getattr(query_type, "value", query_type)
            if str(query_type_value).lower() != "fts":
                raise ValueError(
                    "LanceDB sparse retrieval requires search_kwargs['query_type']='fts'; " f"got {query_type!r}."
                )
        search_kwargs["query_type"] = "fts"
        search_kwargs.setdefault("fts_columns", text_column_name)

        where_clause = kwargs.pop("where", None)
        _filter_fallback = kwargs.pop("_filter", None)
        if where_clause is None:
            where_clause = _filter_fallback
        if where_clause is not None:
            where_clause = str(where_clause).strip() or None

        table = self._open_table(table_name, uri=table_path)
        self._checkout_latest(table)
        _assert_lancedb_table_ready(table)

        search_results = []
        for query_text in query_texts:

            def build_query(text: str):
                query = table.search(text, **search_kwargs)
                if where_clause is not None:
                    query = query.where(where_clause)
                query = query.limit(top_k)
                if result_fields is not None:
                    query = query.select(result_fields)
                return query

            search_results.append(_run_fts_query_with_legacy_index_fallback(build_query, str(query_text)))

        return search_results

    def retrieval(self, vectors: Iterable[Sequence[float]], **kwargs: Any) -> list[list[dict[str, Any]]]:
        """Search LanceDB with precomputed query vectors.

        Keyword arguments
        -----------------
        where:
            Optional SQL predicate (Lance / DataFusion) applied on the vector
            query builder via ``.where(...)`` before ``limit``. Filter against
            table columns: ``vector``, ``text``, ``metadata``, ``source``.
            Note: ``metadata`` and ``source`` are JSON strings at rest.
        _filter:
            Alias for ``where`` when ``where`` is omitted (call-site parity).
        search_kwargs:
            Optional dict of extra keyword arguments forwarded to
            ``table.search`` (e.g. ``query_type``, ``fts_columns``). Do not
            pass ``vector_column_name`` here; use the top-level
            ``vector_column_name`` retrieval argument instead.
        query_texts:
            Raw query strings aligned with ``vectors``. Required for
            ``hybrid=True`` and ignored for dense-only retrieval.
        hybrid_fusion:
            Optional :class:`HybridFusionPolicy`. When present, each hybrid leg
            retrieves at least ``candidate_depth`` rows, applies weighted RRF,
            and returns only the requested ``top_k`` rows.
        retrieval_workers:
            Number of query vectors searched concurrently. The default of 1
            preserves serialized behavior. Results retain input query order.
        """
        hybrid = kwargs.pop("hybrid", self.hybrid)
        hybrid_fusion = kwargs.pop("hybrid_fusion", None)
        query_texts = kwargs.pop("query_texts", None)
        table_path = kwargs.pop("table_path", self.uri)
        table_name = kwargs.pop("table_name", self.table_name)

        result_fields = kwargs.pop("result_fields", None)
        top_k = int(kwargs.pop("top_k", 10))
        refine_factor = int(kwargs.pop("refine_factor", 50))
        n_probe = int(kwargs.pop("n_probe", kwargs.pop("nprobes", 64)))
        retrieval_workers = int(kwargs.pop("retrieval_workers", 1))
        if retrieval_workers <= 0:
            raise ValueError("retrieval_workers must be positive")
        distance_type = str(kwargs.pop("metric", kwargs.pop("distance_type", self.metric)))
        vector_column_name = str(kwargs.pop("vector_column_name", "vector"))

        search_kwargs_raw = kwargs.pop("search_kwargs", None)
        if search_kwargs_raw is None:
            search_kwargs: dict[str, Any] = {}
        elif not isinstance(search_kwargs_raw, dict):
            raise TypeError(f"search_kwargs must be a dict or None; got {type(search_kwargs_raw).__name__}")
        else:
            search_kwargs = dict(search_kwargs_raw)

        if hybrid:
            if query_texts is None:
                raise ValueError(
                    "LanceDB hybrid retrieval requires query_texts. Pass query_texts=your_queries "
                    "alongside vectors when calling retrieval() with hybrid=True."
                )
            query_type = search_kwargs.get("query_type")
            if query_type is not None:
                query_type_value = getattr(query_type, "value", query_type)
                if str(query_type_value).lower() != "hybrid":
                    raise ValueError(
                        "LanceDB hybrid retrieval requires search_kwargs['query_type']='hybrid'; "
                        f"got {query_type!r}."
                    )
            search_kwargs["query_type"] = "hybrid"
            search_kwargs.setdefault("fts_columns", "text")
        elif hybrid_fusion is not None:
            raise ValueError("hybrid_fusion requires hybrid=True")

        if hybrid_fusion is not None and not isinstance(hybrid_fusion, HybridFusionPolicy):
            raise TypeError(
                "hybrid_fusion must be a HybridFusionPolicy or None; " f"got {type(hybrid_fusion).__name__}"
            )

        where_clause = kwargs.pop("where", None)
        _filter_fallback = kwargs.pop("_filter", None)
        if where_clause is None:
            where_clause = _filter_fallback
        if where_clause is not None:
            where_clause = str(where_clause).strip() or None

        table = self._open_table(table_name, uri=table_path)
        self._checkout_latest(table)
        _assert_lancedb_table_ready(table)

        if hybrid:
            vectors_for_search = list(vectors)
            query_texts_list = [query_texts] if isinstance(query_texts, str) else list(query_texts)
            if len(query_texts_list) != len(vectors_for_search):
                raise ValueError(
                    "LanceDB hybrid retrieval requires query_texts length to match vectors length; "
                    f"got query_texts={len(query_texts_list)} vectors={len(vectors_for_search)}."
                )
        else:
            vectors_for_search = list(vectors)
            query_texts_list = []

        def search_one(item: tuple[int, Sequence[float]]) -> list[dict[str, Any]]:
            idx, vector = item
            if hybrid:

                def build_query(text: str, *, query_vector=vector):
                    query = (
                        table.search(vector_column_name=vector_column_name, **search_kwargs)
                        .vector(query_vector)
                        .text(text)
                        .distance_type(distance_type)
                    )
                    if where_clause is not None:
                        query = query.where(where_clause)
                    query_limit = max(top_k, hybrid_fusion.candidate_depth) if hybrid_fusion is not None else top_k
                    query = query.limit(query_limit).refine_factor(refine_factor).nprobes(n_probe)
                    if hybrid_fusion is not None:
                        query = query.rerank(WeightedRRFReranker(hybrid_fusion))
                    if result_fields is not None:
                        query = query.select(result_fields)
                    return query

                results = _run_fts_query_with_legacy_index_fallback(
                    build_query,
                    str(query_texts_list[idx]),
                )
                if hybrid_fusion is not None:
                    results = results[:top_k]
            else:
                query = table.search([vector], vector_column_name=vector_column_name, **search_kwargs)
                query = query.distance_type(distance_type)
                if where_clause is not None:
                    query = query.where(where_clause)
                query = query.limit(top_k).refine_factor(refine_factor).nprobes(n_probe)
                if result_fields is not None:
                    query = query.select(result_fields)
                results = query.to_list()
            return results

        indexed_vectors = list(enumerate(vectors_for_search))
        if retrieval_workers == 1 or len(indexed_vectors) <= 1:
            return [search_one(item) for item in indexed_vectors]
        worker_count = min(retrieval_workers, len(indexed_vectors))
        with ThreadPoolExecutor(max_workers=worker_count, thread_name_prefix="lancedb-query") as pool:
            return list(pool.map(search_one, indexed_vectors))
