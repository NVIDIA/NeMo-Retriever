# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Helpers for per-query trace caching and logging.

Traces are written as one JSON file per query:
  traces/<trace_run_name>/<dataset_dir>/<query_id>.json
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

from retrieval_bench.utils.redaction import redact_sensitive_data

logger = logging.getLogger(__name__)

TRACE_SCHEMA_VERSION = 2

_VOLATILE_CONFIG_KEYS = {
    "init_ms",
    "retriever_init_ms",
    "retrieval_time_milliseconds",
    "rerank_time_milliseconds",
    "per_query_retrieval_time_milliseconds",
    "per_query_rerank_time_milliseconds",
    "per_query_rerank_pairs_scored",
    "per_query_trace",
}

_LLM_CONFIG_EXCLUDE_KEYS = {
    "api_key",
    "raw_log_pardir",
    "instant_log",
    "prompt_cache_key",
    "prompt_cache_retention",
}


def _slugify(value: str) -> str:
    """
    Make a filesystem-friendly string.

    Keeps [A-Za-z0-9._-], replaces anything else with '_'.

    Important: we intentionally preserve double-underscore separators (e.g. `A__B__C`)
    used in run naming for readability.
    """
    value = (value or "").strip()
    if not value:
        return "unnamed"
    value = value.replace("/", "_")
    value = re.sub(r"[^A-Za-z0-9._-]+", "_", value)
    # Preserve `__` separators but avoid pathological underscore runs produced by replacement.
    value = re.sub(r"_{3,}", "__", value).strip("_")
    return value or "unnamed"


def model_id_short(model_id: Optional[str]) -> Optional[str]:
    if not model_id:
        return None
    return str(model_id).split("/")[-1]


# Maps pipeline class names to short, snake_case kind tags used as the leading
# segment of every storage path (logs/, results/, traces/). Unknown pipelines
# fall back to a lowercased class name with a trailing "_pipeline" suffix
# stripped, so the convention extends sensibly to new pipeline classes.
_PIPELINE_KIND_BY_CLASS_NAME: Dict[str, str] = {
    "DenseRetrievalPipeline": "oneshot_retrieval",
    "AgenticRetrievalPipeline": "agentic_retrieval",
}


def pipeline_kind(pipeline: Any) -> str:
    """Return the short snake_case kind tag for ``pipeline``.

    See :data:`_PIPELINE_KIND_BY_CLASS_NAME` for the canonical mapping; unknown
    classes get a stripped/lowercased fallback so the convention generalises.
    """
    cls = pipeline.__class__.__name__
    if cls in _PIPELINE_KIND_BY_CLASS_NAME:
        return _PIPELINE_KIND_BY_CLASS_NAME[cls]
    name = re.sub(r"(?<!^)(?=[A-Z])", "_", cls).lower()
    return name.removesuffix("_pipeline") or name


def _model_to_plain_dict(value: Any) -> Optional[Dict[str, Any]]:
    """Render pydantic/dataclass-style config objects as plain dictionaries."""
    if value is None:
        return None
    if isinstance(value, dict):
        return dict(value)
    model_dump = getattr(value, "model_dump", None)
    if callable(model_dump):
        return dict(model_dump())
    dataclass_fields = getattr(value, "__dataclass_fields__", None)
    if dataclass_fields is not None:
        return {name: getattr(value, name) for name in dataclass_fields if hasattr(value, name)}
    if hasattr(value, "__dict__"):
        return dict(getattr(value, "__dict__"))
    return None


def _canonicalize(value: Any) -> Any:
    """Make values deterministic and JSON-serializable for config hashing."""
    plain = _model_to_plain_dict(value)
    if plain is not None and not isinstance(value, dict):
        value = plain

    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        out: Dict[str, Any] = {}
        for key, item in value.items():
            key_s = str(key)
            if key_s in _VOLATILE_CONFIG_KEYS:
                continue
            out[key_s] = _canonicalize(item)
        return {key: out[key] for key in sorted(out)}
    if isinstance(value, (list, tuple)):
        return [_canonicalize(item) for item in value]
    if isinstance(value, set):
        return sorted(_canonicalize(item) for item in value)
    enum_value = getattr(value, "value", None)
    if isinstance(enum_value, (str, int, float, bool)):
        return enum_value
    return str(value)


def stable_config_hash(config: Dict[str, Any]) -> str:
    """Return a deterministic SHA-256 hash for a canonical config object."""
    payload = json.dumps(_canonicalize(config), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def query_text_hash(query_text: Optional[str]) -> str:
    return hashlib.sha256(str(query_text or "").encode("utf-8")).hexdigest()


def _normalized_excluded_ids(excluded_ids: Optional[Sequence[Any]]) -> list[str]:
    if not isinstance(excluded_ids, (list, tuple, set)):
        return []
    return sorted({str(did) for did in excluded_ids if str(did) and str(did) != "N/A"})


def build_trace_output_config_base(
    *,
    pipeline: Any,
    dataset: str,
    dataset_dir: str,
    split: str,
    language: Optional[str],
) -> Dict[str, Any]:
    """Build the effective run config used to validate per-query trace reuse."""
    init_info = _canonicalize(getattr(pipeline, "_init_info", None) or {})
    reranker_info = _canonicalize(getattr(pipeline, "_reranker_init_info", None))
    keyword_info = _canonicalize(getattr(pipeline, "_keyword_search_init_info", None))
    agent_config = _model_to_plain_dict(getattr(pipeline, "_agent_config", None))
    if agent_config and agent_config.get("system_prompt"):
        # Match Agent's local-file precedence over packaged prompt templates.
        prompt = Path(agent_config["system_prompt"])
        if not prompt.exists():
            prompt = Path(__file__).resolve().parents[1] / "nemo_agentic" / "prompts" / prompt
        if prompt.is_file():
            agent_config["system_prompt_sha256"] = hashlib.sha256(prompt.read_bytes()).hexdigest()
    llm_config = _model_to_plain_dict(getattr(pipeline, "_llm_config", None))
    if isinstance(llm_config, dict):
        llm_config = {key: value for key, value in llm_config.items() if key not in _LLM_CONFIG_EXCLUDE_KEYS}

    retriever_candidate_top_k = getattr(pipeline, "top_k", None)
    if retriever_candidate_top_k is None:
        retriever_candidate_top_k = getattr(pipeline, "retriever_top_k", None)

    agent_target_top_k = None
    if isinstance(agent_config, dict):
        agent_target_top_k = agent_config.get("target_top_k", None)

    keyword_search_enabled = bool(getattr(pipeline, "enable_keyword_search", False)) or (
        getattr(pipeline, "backend", None) == "bm25"
    )

    return _canonicalize(
        redact_sensitive_data(
            {
                "trace_schema_version": TRACE_SCHEMA_VERSION,
                "dataset": {
                    "name": dataset,
                    "dataset_dir": dataset_dir,
                    "split": split,
                    "language": language,
                },
                "pipeline": {
                    "kind": pipeline_kind(pipeline),
                    "class": pipeline.__class__.__name__,
                    "model_id": getattr(pipeline, "model_id", None),
                    "backend": getattr(pipeline, "backend", None),
                    "retriever_candidate_top_k": retriever_candidate_top_k,
                    "agent_target_top_k": agent_target_top_k,
                    "init_info": init_info,
                },
                "reranker": {
                    "backend": getattr(pipeline, "reranker_backend", None),
                    "model_id": getattr(pipeline, "reranker_model_id", None),
                    "depth": getattr(pipeline, "rerank_depth", None),
                    "init_info": reranker_info,
                },
                "agent": {
                    "llm_model": getattr(pipeline, "llm_model", None),
                    "num_concurrent": getattr(pipeline, "num_concurrent", None),
                    "config": agent_config,
                    "llm_config": llm_config,
                    "passage_max_tokens": getattr(pipeline, "_max_passage_tokens", None),
                    "keyword_search_enabled": keyword_search_enabled,
                    "keyword_search_model_id": getattr(pipeline, "keyword_search_model_id", None),
                    "keyword_search_init_info": keyword_info,
                },
            }
        )
    )


def build_trace_output_config_for_query(
    *,
    base_config: Dict[str, Any],
    query_id: str,
    query_text: Optional[str],
    excluded_ids: Optional[Sequence[Any]] = None,
) -> Dict[str, Any]:
    config = dict(base_config)
    query_config = {
        "id": str(query_id),
        "text_hash": query_text_hash(query_text),
    }
    excluded_ids_norm = _normalized_excluded_ids(excluded_ids)
    if excluded_ids_norm:
        query_config["excluded_ids"] = excluded_ids_norm
    config["query"] = query_config
    return _canonicalize(config)


def _ann_run_name_suffix(init_info: Any) -> Optional[str]:
    if not isinstance(init_info, dict):
        return None
    ann_backend = init_info.get("ann_backend", None)
    ann_index = init_info.get("ann_index", None)
    if (not ann_backend or ann_backend == "none") and isinstance(init_info.get("dense_init_info"), dict):
        return _ann_run_name_suffix(init_info["dense_init_info"])
    if not ann_backend or ann_backend == "none":
        return None
    parts = ["ann", str(ann_backend)]
    if ann_index:
        parts.append(str(ann_index).lower())
    return "_".join(parts)


def _adapter_run_name_suffix(init_info: Any) -> Optional[str]:
    """
    Run-name discriminator for non-``hf`` backend adapters.

    A same-model API run must not land in the same traces/results directory
    as the local run (``default_trace_run_name`` keys off ``model_id``, which
    the API path keeps equal to the wire model name). hf runs carry no
    ``backend_adapter`` key at all, so their run names are byte-identical to
    before. Recurses into ``dense_init_info`` for hybrid, mirroring
    ``_ann_run_name_suffix``.
    """
    if not isinstance(init_info, dict):
        return None
    adapter = init_info.get("backend_adapter", None)
    if not adapter and isinstance(init_info.get("dense_init_info"), dict):
        return _adapter_run_name_suffix(init_info["dense_init_info"])
    if not adapter or adapter == "hf":
        return None
    return f"via_{adapter}"


def default_trace_run_name(pipeline: Any) -> str:
    init_info = getattr(pipeline, "_init_info", None)
    mid = init_info.get("model_id") if isinstance(init_info, dict) and init_info.get("model_id") else None
    if mid is None:
        mid = getattr(pipeline, "model_id", None)
    mid_short = model_id_short(mid)
    llm_mid = getattr(pipeline, "llm_model", None)
    llm_short = model_id_short(llm_mid)
    rrk_mid = getattr(pipeline, "reranker_model_id", None)
    rrk_short = model_id_short(rrk_mid)

    # Convention:
    #   <pipeline_kind>__<retriever_short>[__via_<adapter>][__ann_...][__rerank_<reranker_short>][__<llm_short>]
    # The optional ``via_<adapter>`` and ``rerank_<reranker_short>`` segments
    # are inserted only when a non-hf backend adapter / a reranker is
    # configured; absent / None preserves the existing run-dir naming.
    parts = [pipeline_kind(pipeline)]
    if mid_short:
        parts.append(mid_short)
    adapter_suffix = _adapter_run_name_suffix(init_info)
    if adapter_suffix:
        parts.append(adapter_suffix)
    ann_suffix = _ann_run_name_suffix(init_info)
    if ann_suffix:
        parts.append(ann_suffix)
    if rrk_short:
        parts.append(f"rerank_{rrk_short}")
    if llm_short:
        parts.append(llm_short)
    return _slugify("__".join(parts))


def dataset_trace_dir(dataset_name: str, split: str = "test", language: Optional[str] = None) -> str:
    """
    Trace subdirectory name for a dataset.

    Simplified by design: we use a stable filesystem-friendly identifier.

    - ViDoRe: keep existing short-name behavior:
      'vidore/vidore_v3_finance_en' -> 'vidore_v3_finance_en'
    - BRIGHT/TRQA: include the dataset prefix to avoid collisions:
      'bright/biology' -> 'bright__biology'
      'trqa/wiki1' -> 'trqa__wiki1__test'

    Split/language are otherwise intentionally ignored to keep paths stable and simple.
    """
    ds = str(dataset_name or "unknown_dataset").strip()
    if ds.startswith("beir:"):
        tail = ds.split(":", 1)[1].rstrip("/").split("/")[-1]
        return _slugify(f"beir__{tail}")
    parts = [p for p in ds.split("/") if p]
    if len(parts) >= 2 and parts[0].lower() == "browsecomp_plus":
        return _slugify(f"browsecomp_plus__{parts[1]}")
    if len(parts) >= 2 and parts[0].lower() == "trqa":
        split_slug = _slugify(str(split or "test").strip() or "test")
        return _slugify(f"trqa__{parts[1]}__{split_slug}")
    if len(parts) >= 2 and parts[0].lower() == "bright":
        return _slugify(f"bright__{parts[1]}")
    return _slugify(parts[-1] if parts else "unknown_dataset")


def trace_path(
    traces_dir: str,
    trace_run_name: str,
    dataset_dir: str,
    query_id: str,
) -> Path:
    return Path(traces_dir) / _slugify(trace_run_name) / _slugify(dataset_dir) / f"{_slugify(query_id)}.json"


def load_trace_file(path: Path) -> Optional[Dict[str, Any]]:
    try:
        if not path.exists():
            return None
        with open(path, "r") as f:
            obj = json.load(f)
        if not isinstance(obj, dict):
            return None
        return obj
    except Exception:
        logger.debug("Failed to load trace file %s", path, exc_info=True)
        return None


def extract_run_and_time_ms(trace_obj: Dict[str, Any]) -> Optional[Tuple[Dict[str, float], float]]:
    """
    Returns (run, retrieval_time_ms) if trace has required fields; otherwise None.
    """
    run = trace_obj.get("run", None)
    t = trace_obj.get("retrieval_time_milliseconds", None)
    if not isinstance(run, dict):
        return None
    if not isinstance(t, (int, float)):
        return None
    return run, float(t)


def extract_valid_run_and_time_ms(
    trace_obj: Dict[str, Any],
    *,
    expected_trace_output_config_hash: str,
) -> Tuple[Optional[Tuple[Dict[str, float], float]], Optional[str]]:
    """
    Return cached run/timing only when the trace config matches the current run.

    The path/name convention is still the first lookup key. This check is the
    second gate that prevents a same-name trace from being reused when the
    effective retriever, reranker, agent, dataset, or query config changed.
    """
    extracted = extract_run_and_time_ms(trace_obj)
    if extracted is None:
        return None, "missing_run_or_timing"

    actual_hash = trace_obj.get("trace_output_config_hash", None)
    if not isinstance(actual_hash, str) or not actual_hash:
        return None, "missing_trace_output_config_hash"
    if actual_hash != expected_trace_output_config_hash:
        return None, "trace_output_config_hash_mismatch"
    return extracted, None


def write_trace_file(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as f:
        json.dump(payload, f, indent=2)
    tmp.replace(path)


def write_query_trace(
    *,
    traces_dir: str,
    trace_run_name: str,
    dataset: str,
    dataset_dir: str,
    query_id: str,
    pipeline_class: str,
    model_id: Optional[str],
    retrieval_time_milliseconds: Optional[float],
    run: Optional[Dict[str, float]],
    split: str = "test",
    language: Optional[str] = None,
    query_ids_selector: Optional[str] = None,
    pipeline_trace: Optional[Dict[str, Any]] = None,
    generated_answer: Optional[str] = None,
    reranker: Optional[Dict[str, Any]] = None,
    trace_output_config: Optional[Dict[str, Any]] = None,
    trace_output_config_hash: Optional[str] = None,
) -> Path:
    """
    Write a per-query trace JSON file in the canonical evaluator format.

    This is intended for pipelines that want to write traces incrementally (per query)
    while preserving evaluator caching semantics (which require `run` + numeric time).
    """
    payload: Dict[str, Any] = {
        "query_id": query_id,
        "dataset": dataset,
        "dataset_dir": dataset_dir,
        "split": split,
        "language": language,
        "query_ids_selector": query_ids_selector,
        "trace_run_name": trace_run_name,
        "pipeline_class": pipeline_class,
        "model_id": model_id,
        "retrieval_time_milliseconds": retrieval_time_milliseconds,
        "run": run,
        "generated_answer": generated_answer,
        "reranker": reranker,
    }
    if isinstance(trace_output_config, dict):
        payload["trace_schema_version"] = TRACE_SCHEMA_VERSION
        payload["trace_output_config"] = trace_output_config
    if isinstance(trace_output_config_hash, str) and trace_output_config_hash:
        payload["trace_output_config_hash"] = trace_output_config_hash
    if isinstance(pipeline_trace, dict):
        payload["pipeline_trace"] = pipeline_trace

    p = trace_path(traces_dir, trace_run_name, dataset_dir, query_id)
    write_trace_file(p, payload)
    return p
