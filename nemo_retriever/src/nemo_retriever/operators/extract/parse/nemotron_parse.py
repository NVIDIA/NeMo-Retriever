# SPDX-FileCopyrightText: Copyright (c) 2024-25, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Nemotron Parse pipeline stage for native multipart and legacy contracts.

Runs the Nemotron Parse model on full page images to extract structured
document content (text, tables, charts, infographics) with optional Parse 3.5 crop refinement,
replacing the page-elements → OCR multi-stage pipeline.
"""

from __future__ import annotations

from contextvars import copy_context
from dataclasses import asdict, dataclass
from enum import Enum
from importlib import import_module
from itertools import cycle
from threading import Lock
from typing import Any, Dict, List, Literal, Optional, Tuple
from urllib.parse import urlsplit

import base64
import io
import json
import logging
import re
import threading
import zlib
import time
import traceback

import numpy as np
import pandas as pd
from bs4 import BeautifulSoup

from nemo_retriever.common.modality.parse.nemotron_parse_postprocessing import (
    extract_classes_bboxes,
    postprocess_text as _postprocess_element_text,
)
from nemo_retriever.operators.abstract_operator import AbstractOperator
from nemo_retriever.operators.cpu_operator import CPUOperator
from nemo_retriever.operators.gpu_operator import GPUOperator
from nemo_retriever.operators.operator_archetype import ArchetypeOperator
from nemo_retriever.models.nim.chat_completions import invoke_chat_completion_step, invoke_chat_completions_images
from nemo_retriever.models.nim.nim import NIMClient, invoke_image_inference_batches
from nemo_retriever.common.params import RemoteRetryParams
from nemo_retriever.common.params.utils import (
    NEMOTRON_PARSE35_MODEL,
    NEMOTRON_PARSE35_DEFAULT_TASK_PROMPT,
    NEMOTRON_PARSE_LOCAL_DEFAULT_MODEL,
    NEMOTRON_PARSE_LOCAL_MODELS,
    validate_nemotron_parse_endpoint_list,
    resolve_nemotron_parse_dflash_tokens,
    validate_nemotron_parse_mode,
)

logger = logging.getLogger(__name__)

# A tagged stream opens with the first element's bounding-box coordinates; stray
# coordinate-like text inside Markdown does not start a tagged stream.
_RE_TAGGED_STREAM_START = re.compile(r"<x_\d+(?:\.\d+)?><y_\d+(?:\.\d+)?>")

try:
    from PIL import Image
except Exception:  # pragma: no cover
    Image = None  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

NEMOTRON_PARSE_REMOTE_DEFAULT_MODEL = "nvidia/nemotron-parse-v1.2"
NEMOTRON_PARSE_HOSTED_MODEL = "nvidia/nemotron-parse"
NEMOTRON_PARSE_DEFAULT_TASK_PROMPT = NEMOTRON_PARSE35_DEFAULT_TASK_PROMPT


def _is_parse35_model(model_name: Optional[str]) -> bool:
    return str(model_name or "").lower() in {NEMOTRON_PARSE35_MODEL.lower(), "nemotron-3.5-parse"}


# Map Nemotron Parse class labels to the pipeline content channels.
_PARSE_CLASS_TO_CHANNEL: Dict[str, str] = {
    "Table": "table",
    "Chart": "chart",
    "Picture": "infographic",
    "Infographic": "infographic",
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _error_payload(*, stage: str, exc: BaseException) -> Dict[str, Any]:
    return {
        "timing": None,
        "error": {
            "stage": str(stage),
            "type": exc.__class__.__name__,
            "message": str(exc),
            "traceback": "".join(traceback.format_exception(type(exc), exc, exc.__traceback__)),
        },
    }


def _page_label(row: Any) -> str:
    """Identify a page in log messages by its source path and page number."""
    return f"path={getattr(row, 'path', None)!s} page={getattr(row, 'page_number', None)!s}"


def _completion(finish_reason: Any = None, output_tokens: Any = None, *, failed: bool = False) -> Dict[str, Any]:
    """Describe whether generation failed, hit its output token limit, or finished.

    ``complete`` requires a reported stop reason other than ``length``. Backends that
    report none (chat-completions and Transformers) are ``unknown`` rather than
    assumed finished.
    """
    status = (
        "failed"
        if failed
        else "unknown" if finish_reason is None else "incomplete" if finish_reason == "length" else "complete"
    )
    return {
        "status": status,
        "finish_reason": finish_reason,
        "output_tokens": output_tokens,
    }


def _extract_parse_text(response_item: Any) -> str:
    """Extract text from a Nemotron Parse NIM response item."""
    if response_item is None:
        return ""
    if isinstance(response_item, str):
        return response_item.strip()
    if isinstance(response_item, dict):
        for key in ("generated_text", "text", "output_text", "prediction", "output", "data"):
            value = response_item.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
            if isinstance(value, list) and value:
                first = value[0]
                if isinstance(first, str) and first.strip():
                    return first.strip()
                if isinstance(first, dict):
                    inner = _extract_parse_text(first)
                    if inner:
                        return inner
    if isinstance(response_item, list):
        for item in response_item:
            text = _extract_parse_text(item)
            if text:
                return text
    try:
        return str(response_item).strip()
    except Exception:
        return ""


_LOOP_TAIL_CHARS = 2000
_LOOP_MAX_COMPRESSION_RATIO = 0.1


def _looks_repetitive(text: str) -> bool:
    """Return True when the output tail compresses like a generation loop."""
    tail = text[-_LOOP_TAIL_CHARS:].encode("utf-8")
    return len(tail) >= _LOOP_TAIL_CHARS and len(zlib.compress(tail)) / len(tail) < _LOOP_MAX_COMPRESSION_RATIO


_RE_WORD = re.compile(r"\w{2,}", re.UNICODE)
_TEXT_LAYER_MIN_WORDS = 30


def _words(text: Any) -> List[str]:
    return _RE_WORD.findall(text.lower()) if isinstance(text, str) else []


def _structured_lines(text: str) -> List[str]:
    if "<table" in text.lower():
        return [
            " ".join(cell.get_text() for cell in row.find_all(["th", "td"], recursive=False))
            for row in BeautifulSoup(text, "html.parser").find_all("tr")
        ]
    lines = [line.strip() for line in text.splitlines()]
    return [line[1:-1].replace("|", " ") if line.startswith("|") and line.endswith("|") else line for line in lines]


def _drop_structured_lines(native_text: str, structured_texts: List[str]) -> Tuple[str, int]:
    """Remove native text-layer lines already present in Parse table, chart, or infographic text.

    Remove a line only if it matches one structured line or table row after
    removing table markup and normalizing whitespace.
    """
    rows = {" ".join(line.split()) for text in structured_texts for line in _structured_lines(text)}
    rows.discard("")
    if not rows:
        return native_text, 0
    kept: List[str] = []
    dropped = 0
    for line in native_text.splitlines():
        if " ".join(line.split()) in rows:
            dropped += 1
            continue
        kept.append(line)
    return "\n".join(kept) if dropped else native_text, dropped


def _text_layer_fallback(parse_text: Optional[str], native_text: Any, min_overlap: float) -> bool:
    """Return True when the native PDF text layer should replace Parse page text.

    Applies when the page has at least ``_TEXT_LAYER_MIN_WORDS`` native words and
    either Parse produced no page text or fewer than ``min_overlap`` of its
    words occur in the native text layer (for example, pages whose embedded
    fonts render as unreadable glyphs).
    """
    native_words = _words(native_text)
    if min_overlap <= 0 or len(native_words) < _TEXT_LAYER_MIN_WORDS:
        return False
    parse_words = _words(parse_text)
    if not parse_words:
        return True
    native_set = set(native_words)
    overlap = sum(1 for word in parse_words if word in native_set) / len(parse_words)
    return overlap < min_overlap


def _route_parsed_elements(
    raw_text: str,
    *,
    extract_tables: bool,
    extract_charts: bool,
    extract_infographics: bool,
    parse35: bool = False,
    parse35_document: dict[str, Any] | None = None,
    table_format: Optional[str] = None,
    ordered_regions: Optional[List[Dict[str, Any]]] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], Optional[str]]:
    """Split raw Nemotron Parse output by element class into pipeline channels.

    Returns ``(table_items, chart_items, infographic_items, page_text)``
    where each ``*_items`` list contains ``{"bbox_xyxy_norm": ..., "text": ...}``
    dicts and ``page_text`` is the concatenated text of non-structured elements
    (or ``None`` if there are none).
    """
    if parse35:
        from nemo_retriever.common.modality.parse.nemotron_parse35_postprocessing import _postprocess_parse35_blocks

        elements = [
            (block["class"], block["bbox"], block["content"])
            for block in _postprocess_parse35_blocks(
                raw_text, table_format=table_format or "markdown", document=parse35_document
            )
        ]
    else:
        classes, bboxes, texts = extract_classes_bboxes(raw_text)
        elements = [
            (cls, bbox, _postprocess_element_text(text, cls=cls, table_format="markdown"))
            for cls, bbox, text in zip(classes, bboxes, texts)
        ]
    table_items: List[Dict[str, Any]] = []
    chart_items: List[Dict[str, Any]] = []
    infographic_items: List[Dict[str, Any]] = []
    text_parts: List[str] = []

    for cls, bbox, processed in elements:
        bbox_list = list(bbox)
        if not processed:
            continue
        channel = _PARSE_CLASS_TO_CHANNEL.get(cls)
        entry = {"bbox_xyxy_norm": bbox_list, "text": processed}
        if channel == "table" and extract_tables:
            table_items.append(entry)
            if ordered_regions is not None:
                ordered_regions.append({**entry, "label_name": "table"})
        elif channel == "chart" and extract_charts:
            chart_items.append(entry)
            if ordered_regions is not None:
                ordered_regions.append({**entry, "label_name": "chart"})
        elif channel == "infographic" and extract_infographics:
            infographic_items.append(entry)
            if ordered_regions is not None:
                ordered_regions.append({**entry, "label_name": "infographic"})
        else:
            # Text, Title, Header_footer, Formula, etc. → page text
            text_parts.append(processed)
            if ordered_regions is not None:
                ordered_regions.append({**entry, "label_name": "text"})

    page_text = "\n\n".join(text_parts) if text_parts else None
    return table_items, chart_items, infographic_items, page_text


class _NemotronParseContractProfile(str, Enum):
    HOSTED_TOOL_CALL = "hosted_tool_call"
    LEGACY_TOOL_CALL = "legacy_tool_call"
    V1_2_TAGGED = "v1_2_tagged"


@dataclass(frozen=True)
class _ResolvedNemotronParseContract:
    model: str
    profile: _NemotronParseContractProfile
    has_build_endpoint: bool

    @property
    def uses_tool_call_routing(self) -> bool:
        return self.profile in {
            _NemotronParseContractProfile.HOSTED_TOOL_CALL,
            _NemotronParseContractProfile.LEGACY_TOOL_CALL,
        }


def _is_legacy_nemotron_parse_model(model_name: str) -> bool:
    normalized = model_name.lower()
    return bool(re.search(r"v1[._][01](?!\d)", normalized))


def _is_nvidia_build_endpoint(invoke_url: str) -> bool:
    return (urlsplit(invoke_url).hostname or "").lower() == "integrate.api.nvidia.com"


def _resolve_nemotron_parse_contract(
    invoke_url: str,
    model_name: Optional[str],
) -> _ResolvedNemotronParseContract:
    """Resolve the internal request/response contract for a chat endpoint."""

    invoke_urls = validate_nemotron_parse_endpoint_list(invoke_url)
    if not invoke_urls:
        raise ValueError("Nemotron Parse invoke_url is required.")

    build_endpoints = [_is_nvidia_build_endpoint(url) for url in invoke_urls]
    explicit_model = str(model_name or "").strip()
    resolved_model = explicit_model or (
        NEMOTRON_PARSE_HOSTED_MODEL if all(build_endpoints) else NEMOTRON_PARSE_REMOTE_DEFAULT_MODEL
    )
    normalized_model = resolved_model.lower()
    if normalized_model == NEMOTRON_PARSE_HOSTED_MODEL:
        profile = _NemotronParseContractProfile.HOSTED_TOOL_CALL
    elif _is_legacy_nemotron_parse_model(normalized_model):
        profile = _NemotronParseContractProfile.LEGACY_TOOL_CALL
    else:
        profile = _NemotronParseContractProfile.V1_2_TAGGED

    return _ResolvedNemotronParseContract(
        model=resolved_model,
        profile=profile,
        has_build_endpoint=any(build_endpoints),
    )


def _route_tool_call_elements(
    raw_json_text: str,
    *,
    extract_tables: bool,
    extract_charts: bool,
    extract_infographics: bool,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], Optional[str]]:
    """Route hosted or legacy tool-call JSON into pipeline content channels."""

    try:
        parsed = json.loads(raw_json_text)
    except (json.JSONDecodeError, TypeError):
        return [], [], [], None

    elements: List[Dict[str, Any]] = []

    def _collect(value: Any) -> None:
        if isinstance(value, dict):
            if "type" in value and ("text" in value or "bbox" in value):
                elements.append(value)
                return
            for nested in value.values():
                _collect(nested)
        elif isinstance(value, list):
            for nested in value:
                _collect(nested)

    _collect(parsed)

    table_items: List[Dict[str, Any]] = []
    chart_items: List[Dict[str, Any]] = []
    infographic_items: List[Dict[str, Any]] = []
    text_parts: List[str] = []

    for elem in elements:
        cls = str(elem.get("type", ""))
        raw_text = str(elem.get("text", "")).strip()
        if not raw_text:
            continue
        text = _postprocess_element_text(raw_text, cls=cls, table_format="markdown")
        if not text:
            continue
        bbox = elem.get("bbox", {})
        bbox_list = [
            float(bbox.get("xmin", 0)),
            float(bbox.get("ymin", 0)),
            float(bbox.get("xmax", 0)),
            float(bbox.get("ymax", 0)),
        ]
        channel = _PARSE_CLASS_TO_CHANNEL.get(cls)
        entry = {"bbox_xyxy_norm": bbox_list, "text": text}
        if channel == "table" and extract_tables:
            table_items.append(entry)
        elif channel == "chart" and extract_charts:
            chart_items.append(entry)
        elif channel == "infographic" and extract_infographics:
            infographic_items.append(entry)
        else:
            text_parts.append(text)

    page_text = "\n\n".join(text_parts) if text_parts else None
    return table_items, chart_items, infographic_items, page_text


def _decode_page_image(page_image_b64: str) -> np.ndarray:
    """Decode a base64 page image to an HWC uint8 numpy array."""
    raw = base64.b64decode(page_image_b64)
    with Image.open(io.BytesIO(raw)) as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8).copy()


# ---------------------------------------------------------------------------
# Main stage function
# ---------------------------------------------------------------------------


def _validate_parse_mode(mode: str, model: str | None, invoke_url: str | None, task_prompt: str | None) -> None:
    validate_nemotron_parse_mode(mode, model=model, invoke_url=invoke_url)
    if mode != "single" and task_prompt is not None:
        raise ValueError("Multi-pass Parse uses the HF stage prompts; custom task_prompt is not supported.")


def _parse35_multipass(
    images: list[Any],
    *,
    mode: str,
    model: Any,
    model_name: str,
    invoke_url: str,
    api_key: str | None,
    timeout_s: float,
    retry: RemoteRetryParams,
    sampling: dict[str, Any],
) -> list[dict[str, Any]]:
    """Delegate stage selection, cropping, and merging to the pinned HF parser."""
    from nemo_retriever.common.modality.parse.nemotron_parse35_postprocessing import _load_parse35_helpers

    hf = import_module(f"{_load_parse35_helpers().__name__}.inference")
    endpoints = cycle(validate_nemotron_parse_endpoint_list(invoke_url))
    endpoint_lock = Lock()
    caller_context = copy_context()

    def backend(image: Any, *, prompt: str, stage: str, settings: Any) -> dict[str, Any]:
        generation = asdict(settings)
        try:
            if not invoke_url:
                return model.invoke_response(image, task_prompt=prompt, sampling_params=generation)
            with endpoint_lock:
                endpoint = next(endpoints)
            stream = io.BytesIO()
            image.save(stream, format="PNG")
            encoded = base64.b64encode(stream.getvalue()).decode("ascii")
            response = caller_context.copy().run(
                invoke_chat_completion_step,
                invoke_url=endpoint,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{encoded}"}},
                        ],
                    }
                ],
                model=model_name,
                api_key=api_key,
                timeout_s=timeout_s,
                temperature=generation.pop("temperature"),
                max_tokens=generation.pop("max_tokens"),
                extra_body={**generation, "skip_special_tokens": False},
                max_retries=retry.remote_max_retries,
                max_429_retries=retry.remote_max_429_retries,
            )
            choice = response["choices"][0]
            return {
                "raw_out": choice["message"].get("content"),
                "finish_reason": choice.get("finish_reason"),
                "usage": response.get("usage", {}),
            }
        except Exception as exc:
            raise hf.GenerationError(stage, {"error": str(exc)}) from exc

    parser = hf.DocumentParser(model=model_name, backend=backend, fullpage=hf.GenerationSettings(**sampling))
    if invoke_url:
        pages = [Image.fromarray(image) for image in images]
        return parser.parse_many(pages, mode=mode, concurrency=retry.remote_max_pool_workers)
    return [parser.parse(Image.fromarray(image), mode=mode) for image in images]


def nemotron_parse_pages(
    batch_df: Any,
    *,
    model: Any = None,
    invoke_url: Optional[str] = None,
    api_key: Optional[str] = None,
    request_timeout_s: float = 120.0,
    extract_text: bool = False,
    extract_tables: bool = False,
    extract_charts: bool = False,
    extract_infographics: bool = False,
    nemotron_parse_model: Optional[str] = None,
    nemotron_parse_table_format: Optional[str] = None,
    parse_sampling_params: Optional[Dict[str, Any]] = None,
    parse_mode: str = "single",
    task_prompt: Optional[str] = None,
    text_layer_min_overlap: float = 0.0,
    length_retry_max_tokens: Optional[int] = None,
    remote_retry: RemoteRetryParams | None = None,
    nim_client: NIMClient | None = None,
    **kwargs: Any,
) -> Any:
    """Run Nemotron Parse on full page images.

    Single mode makes one call per page; double/triple delegate refinement to HF.
    Multi-pass sampling overrides affect only the full-page stage. The structured output is
    split by element class (Text, Table, Chart, Picture, …) and routed to
    the corresponding pipeline content columns (``table``, ``chart``,
    ``infographic``).  Non-structured elements (headings, body text, …) are
    concatenated into the ``text`` column, replacing the upstream pdfium
    extraction when ``extract_text`` is ``True``.

    ``nemotron_parse_table_format`` selects ``markdown`` (the 3.5 default), ``HTML``,
    ``simple_html``, or ``latex`` for Parse 3.5 Table blocks only.
    ``parse_sampling_params`` contains validated Parse 3.5 generation overrides
    (temperature, repetition_penalty, top_k, top_p, seed, max_tokens). Remote
    overrides require chat-completions URLs. In single mode, local adapters must
    be configured with those settings at construction, as the GPU actor does.
    Multi-pass supplies settings per call and uses HF defaults for unset fields.
    Unset single-pass settings retain the selected backend's defaults.
    Unsupported models or endpoints raise ValueError before inference.
    With no format selection, legacy models retain Markdown tables.
    ``task_prompt=None`` preserves the default prompt with picture text disabled.
    An explicit prompt takes precedence.
    An explicit format requires an identified Parse 3.5 model; invalid selections
    raise ``ValueError`` before inference.

    Native ``/v1/parse`` endpoints return tagged content in ``content``, which
    uses the same element routing. Untagged Markdown is preserved as page text.

    Each parsed page records ``completion`` in its ``nemotron_parse_v1_2``
    metadata: ``status`` is ``"complete"``, ``"incomplete"`` when generation
    reached its output token limit (``finish_reason="length"``), ``"unknown"``
    when the backend reports no stop reason, or ``"failed"``.
    Incomplete pages keep their fully tagged elements, drop the unterminated
    final element, and log ``Warning: Nemotron Parse page incomplete:`` with the
    page's source path and page number. Failures log
    ``Warning: Nemotron Parse batch failed:`` or ``Warning: Nemotron Parse page failed:``.
    """
    from nemo_retriever.common.params import ParseParams

    sampling = ParseParams(**(parse_sampling_params or {}))._sampling_overrides()
    retry = remote_retry or RemoteRetryParams(
        remote_max_pool_workers=int(kwargs.get("remote_max_pool_workers", 16)),
        remote_max_retries=int(kwargs.get("remote_max_retries", 10)),
        remote_max_429_retries=int(kwargs.get("remote_max_429_retries", 5)),
    )
    if not isinstance(batch_df, pd.DataFrame):
        raise NotImplementedError("nemotron_parse_pages currently only supports pandas.DataFrame input.")

    invoke_url = str(invoke_url or "").strip() or str(kwargs.get("nemotron_parse_invoke_url") or "").strip()
    use_remote = bool(invoke_url)
    selected_model = nemotron_parse_model
    if not use_remote and selected_model is None:
        selected_model = getattr(model, "model_name", None)
    parse35 = _is_parse35_model(selected_model)
    if nemotron_parse_table_format is not None:
        if nemotron_parse_table_format not in ("HTML", "simple_html", "markdown", "latex"):
            raise ValueError("nemotron_parse_table_format must be HTML, simple_html, markdown, or latex.")
        if not parse35:
            raise ValueError("nemotron_parse_table_format requires an explicitly identified Parse 3.5 model.")
    if sampling:
        if not parse35:
            raise ValueError("Parse sampling overrides require an explicitly identified Parse 3.5 model.")
        if use_remote and any(
            not url.rstrip("/").endswith("/v1/chat/completions")
            for url in validate_nemotron_parse_endpoint_list(invoke_url)
        ):
            raise ValueError("Parse sampling overrides require local inference or /v1/chat/completions URLs.")
    _validate_parse_mode(
        parse_mode, NEMOTRON_PARSE35_MODEL if not use_remote and parse35 else selected_model, invoke_url, task_prompt
    )
    if task_prompt is None:
        task_prompt = NEMOTRON_PARSE_DEFAULT_TASK_PROMPT
    if use_remote:
        validate_nemotron_parse_endpoint_list(invoke_url)
    if not use_remote and model is None:
        raise ValueError("A local `model` is required when `invoke_url` is not provided.")

    n_rows = len(batch_df)
    all_table: List[List[Dict[str, Any]]] = [[] for _ in range(n_rows)]
    all_chart: List[List[Dict[str, Any]]] = [[] for _ in range(n_rows)]
    all_infographic: List[List[Dict[str, Any]]] = [[] for _ in range(n_rows)]
    all_text: List[Optional[str]] = [None] * n_rows
    all_ordered_regions: List[Optional[List[Dict[str, Any]]]] = [None] * n_rows
    all_meta: List[Dict[str, Any]] = [{"timing": None, "error": None} for _ in range(n_rows)]

    t0_total = time.perf_counter()

    # -- Phase 1: collect page images that need inference ----------------
    batch_indices: List[int] = []  # index into batch_df
    batch_images: List[Any] = []  # numpy arrays (local) or b64 strings (remote)
    rows = list(batch_df.itertuples(index=False))

    for idx, row in enumerate(rows):
        page_image = getattr(row, "page_image", None) or {}
        page_image_b64 = page_image.get("image_b64") if isinstance(page_image, dict) else None
        if not isinstance(page_image_b64, str) or not page_image_b64:
            continue
        try:
            if use_remote and parse_mode == "single":
                batch_images.append(page_image_b64)
            else:
                batch_images.append(_decode_page_image(page_image_b64))
            batch_indices.append(idx)
        except Exception as e:
            logger.warning(
                f"Warning: Nemotron Parse page failed: {_page_label(row)} {type(e).__name__}: {e}", exc_info=e
            )
            all_meta[idx] = {
                "timing": None,
                "error": {
                    "stage": "nemotron_parse_pages_decode",
                    "type": e.__class__.__name__,
                    "message": str(e),
                    "traceback": "".join(traceback.format_exception(type(e), e, e.__traceback__)),
                },
                "completion": _completion(failed=True),
            }

    # -- Phase 2: run model inference in a single batch ------------------
    raw_texts: List[str] = [""] * len(batch_indices)
    # (finish_reason, output_tokens) per inferred page; None when unreported.
    outcomes: List[Tuple[Any, Any]] = [(None, None)] * len(batch_indices)
    uses_tool_call_routing = False
    contract: _ResolvedNemotronParseContract | None = None
    native_parse = False
    documents: list[dict[str, Any]] = []
    if batch_images:
        try:
            if parse_mode != "single":
                from nemo_retriever.models.hf_model_registry import get_hf_revision

                documents = _parse35_multipass(
                    batch_images,
                    mode=parse_mode,
                    model=model,
                    model_name=selected_model,
                    invoke_url=invoke_url,
                    api_key=api_key,
                    timeout_s=request_timeout_s,
                    retry=retry,
                    sampling=sampling,
                )
                raw_texts = [document["raw_out"] for document in documents]
                for idx, document in zip(batch_indices, documents):
                    all_meta[idx]["multipass"] = {
                        **document["inference"],
                        "helper_revision": get_hf_revision(NEMOTRON_PARSE35_MODEL),
                    }
            elif use_remote:
                endpoints = validate_nemotron_parse_endpoint_list(invoke_url)
                native_endpoints = [urlsplit(url).path.rstrip("/") == "/v1/parse" for url in endpoints]
                if any(native_endpoints) and not all(native_endpoints):
                    raise ValueError("Do not mix native /v1/parse and legacy Parse endpoint contracts.")
                native_parse = all(native_endpoints)
                if native_parse:
                    client = nim_client or NIMClient(max_pool_workers=int(retry.remote_max_pool_workers))
                    try:
                        responses = client.invoke_parse_pages(
                            invoke_url=invoke_url,
                            image_b64_list=batch_images,
                            api_key=api_key,
                            timeout_s=float(request_timeout_s),
                            max_retries=int(retry.remote_max_retries),
                            max_429_retries=int(retry.remote_max_429_retries),
                            allow_incomplete=True,
                        )
                    finally:
                        if nim_client is None:
                            client.shutdown()
                    raw_texts = [response["content"].strip() for response in responses]
                    outcomes = []
                    for idx, response in zip(batch_indices, responses):
                        usage = response.get("usage")
                        outcomes.append(
                            (
                                response.get("finish_reason"),
                                usage.get("output_tokens") if isinstance(usage, dict) else None,
                            )
                        )
                        all_meta[idx]["native_parse"] = {
                            "finish_reason": response.get("finish_reason"),
                            "usage": usage,
                        }
                elif "/v1/chat/completions" in invoke_url:
                    contract = _resolve_nemotron_parse_contract(invoke_url, nemotron_parse_model)
                    uses_tool_call_routing = contract.uses_tool_call_routing
                    extra_body: Dict[str, Any] = {"max_tokens": 8192}
                    if parse35:
                        extra_body.update(max_tokens=8744, top_k=1, skip_special_tokens=False)
                    if contract.profile == _NemotronParseContractProfile.LEGACY_TOOL_CALL:
                        extra_body["tools"] = [{"type": "function", "function": {"name": "markdown_bbox"}}]
                    _chat_kw = dict(
                        invoke_url=invoke_url,
                        image_b64_list=batch_images,
                        model=contract.model,
                        api_key=api_key,
                        timeout_s=float(request_timeout_s),
                        task_prompt=None if uses_tool_call_routing else task_prompt,
                        repetition_penalty=(
                            None if contract.profile == _NemotronParseContractProfile.HOSTED_TOOL_CALL else 1.1
                        ),
                        extra_body=extra_body,
                        max_retries=int(retry.remote_max_retries),
                        max_429_retries=int(retry.remote_max_429_retries),
                    )
                    if sampling:
                        for key in ("temperature", "repetition_penalty"):
                            if key in sampling:
                                _chat_kw[key] = sampling[key]
                        extra_body.update(
                            {k: v for k, v in sampling.items() if k not in ("temperature", "repetition_penalty")}
                        )
                    if nim_client is not None:
                        raw_texts = nim_client.invoke_chat_completions_images(**_chat_kw)
                    else:
                        raw_texts = invoke_chat_completions_images(
                            **_chat_kw,
                            max_pool_workers=int(retry.remote_max_pool_workers),
                        )
                else:
                    _img_kw = dict(
                        invoke_url=invoke_url,
                        image_b64_list=batch_images,
                        api_key=api_key,
                        timeout_s=float(request_timeout_s),
                        max_batch_size=int(kwargs.get("inference_batch_size", 8)),
                        max_retries=int(retry.remote_max_retries),
                        max_429_retries=int(retry.remote_max_429_retries),
                    )
                    if nim_client is not None:
                        response_items = nim_client.invoke_image_inference_batches(**_img_kw)
                    else:
                        response_items = invoke_image_inference_batches(
                            **_img_kw,
                            max_pool_workers=int(retry.remote_max_pool_workers),
                        )
                    raw_texts = [_extract_parse_text(item) for item in response_items]
            else:
                # Local models use task_prompt and return tagged text.
                invoke_batch_results = getattr(model, "invoke_batch_results", None)
                invoke_batch = getattr(model, "invoke_batch", None)
                if invoke_batch_results is not None:
                    results = invoke_batch_results(batch_images, task_prompt=task_prompt)
                    raw_texts = [str(result.text or "").strip() for result in results]
                    outcomes = [(result.finish_reason, result.output_tokens) for result in results]
                    retry = [
                        pos
                        for pos, (reason, tokens) in enumerate(outcomes)
                        if length_retry_max_tokens
                        and reason == "length"
                        and isinstance(tokens, int)
                        and tokens < length_retry_max_tokens
                        and not _looks_repetitive(raw_texts[pos])
                    ]
                    if retry:
                        try:
                            retried = invoke_batch_results(
                                [batch_images[pos] for pos in retry],
                                task_prompt=task_prompt,
                                max_tokens=length_retry_max_tokens,
                            )
                        except Exception as retry_error:
                            pages = ", ".join(_page_label(rows[batch_indices[pos]]) for pos in retry)
                            logger.warning(
                                f"Warning: Nemotron Parse length retry failed; keeping first-pass output: "
                                f"max_tokens={length_retry_max_tokens} pages=[{pages}] "
                                f"{type(retry_error).__name__}: {retry_error}",
                                exc_info=retry_error,
                            )
                            for pos in retry:
                                all_meta[batch_indices[pos]]["length_retry"] = {
                                    "max_tokens": length_retry_max_tokens,
                                    "retry_failure": f"{type(retry_error).__name__}: {retry_error}",
                                }
                        else:
                            for pos, result in zip(retry, retried, strict=True):
                                raw_texts[pos] = str(result.text or "").strip()
                                outcomes[pos] = (result.finish_reason, result.output_tokens)
                                all_meta[batch_indices[pos]]["length_retry"] = {"max_tokens": length_retry_max_tokens}
                elif invoke_batch is not None:
                    raw_texts = [str(t or "").strip() for t in invoke_batch(batch_images, task_prompt=task_prompt)]
                else:
                    raw_texts = [str(model.invoke(img, task_prompt=task_prompt) or "").strip() for img in batch_images]
        except BaseException as e:
            if (
                contract is not None
                and nemotron_parse_model
                and contract.has_build_endpoint
                and contract.profile == _NemotronParseContractProfile.V1_2_TAGGED
                and "text input" in str(e).lower()
            ):
                hint = ValueError(
                    "Nemotron Parse model/contract mismatch: NVIDIA Build model "
                    "`nvidia/nemotron-parse` uses an image-only tool-call contract, but "
                    f"`{contract.model}` selected the v1.2 text-control-token contract. "
                    "Use `nemotron_parse_model='nvidia/nemotron-parse'` with Build, or send "
                    "the versioned v1.2 model to a compatible self-hosted endpoint."
                )
                hint.__cause__ = e
                e = hint
            logger.warning(f"Warning: Nemotron Parse batch failed: {type(e).__name__}: {e}", exc_info=e)
            err = {
                "stage": "nemotron_parse_pages",
                "type": e.__class__.__name__,
                "message": str(e),
                "traceback": "".join(traceback.format_exception(type(e), e, e.__traceback__)),
            }
            if parse_mode != "single":
                err["parse_mode"] = parse_mode
                err["inference_stage"] = getattr(e, "stage", None)
                response = getattr(e, "response", None)
                err["finish_reason"] = response.get("finish_reason") if isinstance(response, dict) else None
            for i in batch_indices:
                all_meta[i] = {"timing": None, "error": err, "completion": _completion(failed=True)}
            raw_texts = []

    # -- Phase 3: route parsed elements into content channels ------------
    # Untagged Markdown keeps tables inline in page text, so it is never replaced.
    untagged_pages: set[int] = set()
    route_fn = _route_tool_call_elements if uses_tool_call_routing else _route_parsed_elements
    for pos, raw_text in enumerate(raw_texts):
        idx = batch_indices[pos]
        try:
            completion = _completion(*outcomes[pos])
            all_meta[idx]["completion"] = completion
            if completion["status"] == "incomplete":
                logger.warning(
                    f"Warning: Nemotron Parse page incomplete: {_page_label(rows[idx])} "
                    f"finish_reason={completion['finish_reason']} output_tokens={completion['output_tokens']}"
                )
            if native_parse and not extract_classes_bboxes(raw_text)[0]:
                if completion["status"] == "incomplete" and _RE_TAGGED_STREAM_START.match(raw_text):
                    # Capped before the first tagged element finished: there is
                    # nothing usable to route, and the raw tags are not page text.
                    continue
                # Only complete bounding-box/class sequences select the tagged
                # router. Literal or incomplete tags remain page Markdown.
                if not extract_text:
                    raise ValueError("Untagged native Parse content requires extract_text=True.")
                all_text[idx] = raw_text
                if raw_text.strip():
                    untagged_pages.add(idx)
                continue
            ordered_regions: List[Dict[str, Any]] = []
            route_kwargs = (
                {
                    "parse35": parse35,
                    "parse35_document": documents[pos] if documents else None,
                    "table_format": nemotron_parse_table_format,
                    "ordered_regions": ordered_regions if parse35 else None,
                }
                if not uses_tool_call_routing
                else {}
            )
            fp_tables, fp_charts, fp_infographics, fp_text = route_fn(
                raw_text,
                extract_tables=extract_tables,
                extract_charts=extract_charts,
                extract_infographics=extract_infographics,
                **route_kwargs,
            )
            all_table[idx] = fp_tables
            all_chart[idx] = fp_charts
            all_infographic[idx] = fp_infographics
            if fp_text is not None:
                all_text[idx] = fp_text
            if parse35:
                all_ordered_regions[idx] = [
                    region for region in ordered_regions if extract_text or region["label_name"] != "text"
                ]
        except BaseException as e:
            logger.warning(
                f"Warning: Nemotron Parse page failed: {_page_label(rows[idx])} {type(e).__name__}: {e}", exc_info=e
            )
            all_meta[idx] = {
                "timing": None,
                "error": {
                    "stage": "nemotron_parse_pages_route",
                    "type": e.__class__.__name__,
                    "message": str(e),
                    "traceback": "".join(traceback.format_exception(type(e), e, e.__traceback__)),
                },
                "completion": _completion(*outcomes[pos], failed=True),
            }

    # Native /v1/parse endpoints serve Parse 3.5 and select the model server-side.
    if extract_text and (parse35 or native_parse) and text_layer_min_overlap > 0 and "text" in batch_df.columns:
        native_col = batch_df.columns.get_loc("text")
        for idx in batch_indices:
            if all_meta[idx].get("error") is not None or idx in untagged_pages:
                continue
            native_text = batch_df.iat[idx, native_col]
            if not _text_layer_fallback(all_text[idx], native_text, text_layer_min_overlap):
                continue
            structured = [item["text"] for items in (all_table, all_chart, all_infographic) for item in items[idx]]
            native_text, dropped = _drop_structured_lines(native_text, structured)
            all_text[idx] = native_text
            all_meta[idx]["text_source"] = "text_layer"
            if dropped:
                all_meta[idx]["text_layer_lines_dropped"] = dropped
            if all_ordered_regions[idx] is not None:
                all_ordered_regions[idx] = [
                    {"bbox_xyxy_norm": [0.0, 0.0, 1.0, 1.0], "text": native_text, "label_name": "text"}
                ] + [region for region in all_ordered_regions[idx] if region["label_name"] != "text"]

    elapsed = time.perf_counter() - t0_total
    for meta in all_meta:
        meta["timing"] = {"seconds": float(elapsed)}

    out = batch_df.copy()
    if extract_text and "text" in out.columns:
        for i, parse_text in enumerate(all_text):
            if parse_text is not None:
                out.iat[i, out.columns.get_loc("text")] = parse_text
    elif extract_text:
        out["text"] = [t if t is not None else "" for t in all_text]
    if parse35:
        out["ordered_regions"] = all_ordered_regions
        out["ordered_page_text_separator"] = "\n\n"
        out["ordered_page_text"] = [
            (
                "\n\n".join(region["text"].strip() for region in regions if region["text"].strip())
                if regions is not None
                else None
            )
            for regions in all_ordered_regions
        ]
    out["table"] = all_table
    out["chart"] = all_chart
    out["infographic"] = all_infographic
    out["table_parse"] = all_table
    out["chart_parse"] = all_chart
    out["infographic_parse"] = all_infographic
    out["nemotron_parse_v1_2"] = all_meta
    return out


# ---------------------------------------------------------------------------
# Ray actor
# ---------------------------------------------------------------------------


class NemotronParseGPUActor(AbstractOperator, GPUOperator):
    """Ray-friendly callable that initialises the selected local Parse model once per actor."""

    # Ray UDF threads per actor, so several batches share one vLLM engine and its scheduler.
    UDF_THREADS: int = 16

    def __init__(
        self,
        *,
        extract_text: bool = False,
        extract_tables: bool = False,
        extract_charts: bool = False,
        extract_infographics: bool = False,
        nemotron_parse_invoke_url: Optional[str] = None,
        nemotron_parse_model: Optional[str] = None,
        nemotron_parse_table_format: Optional[str] = None,
        parse_sampling_params: Optional[Dict[str, Any]] = None,
        text_layer_min_overlap: float = 0.0,
        length_retry_max_tokens: Optional[int] = None,
        nemotron_parse_dflash_tokens: int | Literal["auto"] | None = "auto",
        parse_mode: str = "single",
        invoke_url: Optional[str] = None,
        api_key: Optional[str] = None,
        request_timeout_s: float = 120.0,
        task_prompt: Optional[str] = None,
        remote_max_pool_workers: int = 16,
        remote_max_retries: int = 10,
        remote_max_429_retries: int = 5,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self._invoke_url = str(nemotron_parse_invoke_url or "").strip() or str(invoke_url or "").strip()
        self._nemotron_parse_model = nemotron_parse_model
        self._nemotron_parse_table_format = nemotron_parse_table_format
        self._parse_sampling_params = dict(parse_sampling_params or {})
        self._text_layer_min_overlap = float(text_layer_min_overlap)
        self._length_retry_max_tokens = length_retry_max_tokens
        self._nemotron_parse_dflash_tokens = resolve_nemotron_parse_dflash_tokens(
            nemotron_parse_dflash_tokens,
            model_id=nemotron_parse_model,
            invoke_url=self._invoke_url,
        )
        validate_nemotron_parse_endpoint_list(self._invoke_url)
        self._api_key = api_key
        self._request_timeout_s = float(request_timeout_s)
        self._parse_mode = parse_mode
        selected_model = nemotron_parse_model or (NEMOTRON_PARSE_LOCAL_DEFAULT_MODEL if not self._invoke_url else None)
        _validate_parse_mode(parse_mode, selected_model, self._invoke_url, task_prompt)
        self._task_prompt = task_prompt
        self._remote_retry = RemoteRetryParams(
            remote_max_pool_workers=int(remote_max_pool_workers),
            remote_max_retries=int(remote_max_retries),
            remote_max_429_retries=int(remote_max_429_retries),
        )
        self._model = None
        self._model_lock = threading.Lock()
        if self._invoke_url:
            self._nim_client = NIMClient(max_pool_workers=int(remote_max_pool_workers))
        else:
            self._nim_client = None
        self._extract_text = bool(extract_text)
        self._extract_tables = bool(extract_tables)
        self._extract_charts = bool(extract_charts)
        self._extract_infographics = bool(extract_infographics)

    def preprocess(self, data: Any, **kwargs: Any) -> Any:
        return data

    def _ensure_model(self) -> None:
        """Load the selected local model on the worker rather than the driver."""
        if self._model is not None or self._invoke_url:
            return
        with self._model_lock:
            if self._model is None:
                self._load_model()

    def _load_model(self) -> None:
        model_id = self._nemotron_parse_model or NEMOTRON_PARSE_LOCAL_DEFAULT_MODEL
        if model_id not in NEMOTRON_PARSE_LOCAL_MODELS:
            raise ValueError(
                f"Unsupported local Nemotron Parse model: {model_id}. "
                f"Use `{NEMOTRON_PARSE_LOCAL_DEFAULT_MODEL}` locally, or configure "
                "`nemotron_parse_invoke_url` or `invoke_url` to use a compatible remote model."
            )
        from nemo_retriever.models.local import NemotronParse35

        model_kwargs: Dict[str, Any] = {
            "task_prompt": self._task_prompt if self._task_prompt is not None else NEMOTRON_PARSE_DEFAULT_TASK_PROMPT,
            "backend": "vllm",
        }
        model_kwargs["dflash_tokens"] = self._nemotron_parse_dflash_tokens
        if self._parse_sampling_params:
            model_kwargs["sampling_params"] = {
                key: value for key, value in self._parse_sampling_params.items() if key != "max_tokens"
            }
            if "max_tokens" in self._parse_sampling_params:
                model_kwargs["max_tokens"] = self._parse_sampling_params["max_tokens"]
        self._model = NemotronParse35(**model_kwargs)

    def cleanup(self) -> None:
        """Shut down the local engine and its event-loop thread; repeated calls are safe."""
        with self._model_lock:
            if self._model is not None:
                self._model.unload()
                self._model = None

    def process(self, data: Any, **kwargs: Any) -> Any:
        self._ensure_model()
        return nemotron_parse_pages(
            data,
            model=self._model,
            invoke_url=self._invoke_url,
            nemotron_parse_model=self._nemotron_parse_model,
            nemotron_parse_table_format=self._nemotron_parse_table_format,
            parse_sampling_params=self._parse_sampling_params,
            text_layer_min_overlap=self._text_layer_min_overlap,
            length_retry_max_tokens=self._length_retry_max_tokens,
            parse_mode=self._parse_mode,
            api_key=self._api_key,
            request_timeout_s=self._request_timeout_s,
            task_prompt=self._task_prompt,
            extract_text=self._extract_text,
            extract_tables=self._extract_tables,
            extract_charts=self._extract_charts,
            extract_infographics=self._extract_infographics,
            remote_retry=self._remote_retry,
            nim_client=self._nim_client,
            **kwargs,
        )

    def postprocess(self, data: Any, **kwargs: Any) -> Any:
        return data

    def __call__(self, batch_df: Any, **override_kwargs: Any) -> Any:
        try:
            return self.run(batch_df, **override_kwargs)
        except BaseException as e:
            logger.warning(f"Warning: Nemotron Parse batch failed: {type(e).__name__}: {e}", exc_info=e)
            if isinstance(batch_df, pd.DataFrame):
                out = batch_df.copy()
                payload = _error_payload(stage="nemotron_parse_actor_call", exc=e)
                n = len(out.index)
                out["table"] = [[] for _ in range(n)]
                out["chart"] = [[] for _ in range(n)]
                out["infographic"] = [[] for _ in range(n)]
                out["table_parse"] = [[] for _ in range(n)]
                out["chart_parse"] = [[] for _ in range(n)]
                out["infographic_parse"] = [[] for _ in range(n)]
                out["nemotron_parse_v1_2"] = [payload for _ in range(n)]
                return out
            return [{"nemotron_parse_v1_2": _error_payload(stage="nemotron_parse_actor_call", exc=e)}]


class NemotronParseCPUActor(AbstractOperator, CPUOperator):
    """CPU-only variant that delegates to a remote Nemotron Parse endpoint.

    Defaults to the build.nvidia.com chat completions endpoint.
    No local GPU model is loaded. Explicit DFlash2 draft lengths are rejected;
    use ``"auto"`` or ``None`` to retain remote fallback.
    """

    DEFAULT_INVOKE_URL = "https://integrate.api.nvidia.com/v1/chat/completions"

    def __init__(
        self,
        *,
        extract_text: bool = False,
        extract_tables: bool = False,
        extract_charts: bool = False,
        extract_infographics: bool = False,
        nemotron_parse_invoke_url: Optional[str] = None,
        nemotron_parse_model: Optional[str] = None,
        nemotron_parse_table_format: Optional[str] = None,
        parse_sampling_params: Optional[Dict[str, Any]] = None,
        text_layer_min_overlap: float = 0.0,
        length_retry_max_tokens: Optional[int] = None,
        nemotron_parse_dflash_tokens: int | Literal["auto"] | None = "auto",
        parse_mode: str = "single",
        invoke_url: Optional[str] = None,
        api_key: Optional[str] = None,
        request_timeout_s: float = 120.0,
        task_prompt: Optional[str] = None,
        remote_max_pool_workers: int = 16,
        remote_max_retries: int = 10,
        remote_max_429_retries: int = 5,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self._invoke_url = (
            str(nemotron_parse_invoke_url or "").strip() or str(invoke_url or "").strip() or self.DEFAULT_INVOKE_URL
        )
        self._nemotron_parse_model = nemotron_parse_model
        self._nemotron_parse_table_format = nemotron_parse_table_format
        self._parse_sampling_params = dict(parse_sampling_params or {})
        self._text_layer_min_overlap = float(text_layer_min_overlap)
        self._length_retry_max_tokens = length_retry_max_tokens
        self._nemotron_parse_dflash_tokens = resolve_nemotron_parse_dflash_tokens(
            nemotron_parse_dflash_tokens,
            model_id=nemotron_parse_model,
            invoke_url=self._invoke_url,
        )
        validate_nemotron_parse_endpoint_list(self._invoke_url)
        self._api_key = api_key
        self._request_timeout_s = float(request_timeout_s)
        self._parse_mode = parse_mode
        selected_model = nemotron_parse_model or (NEMOTRON_PARSE_LOCAL_DEFAULT_MODEL if not self._invoke_url else None)
        _validate_parse_mode(parse_mode, selected_model, self._invoke_url, task_prompt)
        self._task_prompt = task_prompt
        self._remote_retry = RemoteRetryParams(
            remote_max_pool_workers=int(remote_max_pool_workers),
            remote_max_retries=int(remote_max_retries),
            remote_max_429_retries=int(remote_max_429_retries),
        )
        self._model = None
        self._nim_client = NIMClient(max_pool_workers=int(remote_max_pool_workers))
        self._extract_text = bool(extract_text)
        self._extract_tables = bool(extract_tables)
        self._extract_charts = bool(extract_charts)
        self._extract_infographics = bool(extract_infographics)

    def preprocess(self, data: Any, **kwargs: Any) -> Any:
        return data

    def process(self, data: Any, **kwargs: Any) -> Any:
        return nemotron_parse_pages(
            data,
            model=self._model,
            invoke_url=self._invoke_url,
            nemotron_parse_model=self._nemotron_parse_model,
            nemotron_parse_table_format=self._nemotron_parse_table_format,
            parse_sampling_params=self._parse_sampling_params,
            text_layer_min_overlap=self._text_layer_min_overlap,
            length_retry_max_tokens=self._length_retry_max_tokens,
            parse_mode=self._parse_mode,
            api_key=self._api_key,
            request_timeout_s=self._request_timeout_s,
            task_prompt=self._task_prompt,
            extract_text=self._extract_text,
            extract_tables=self._extract_tables,
            extract_charts=self._extract_charts,
            extract_infographics=self._extract_infographics,
            remote_retry=self._remote_retry,
            nim_client=self._nim_client,
            **kwargs,
        )

    def postprocess(self, data: Any, **kwargs: Any) -> Any:
        return data

    def __call__(self, batch_df: Any, **override_kwargs: Any) -> Any:
        try:
            return self.run(batch_df, **override_kwargs)
        except BaseException as e:
            logger.warning(f"Warning: Nemotron Parse batch failed: {type(e).__name__}: {e}", exc_info=e)
            if isinstance(batch_df, pd.DataFrame):
                out = batch_df.copy()
                payload = _error_payload(stage="nemotron_parse_actor_call", exc=e)
                n = len(out.index)
                out["table"] = [[] for _ in range(n)]
                out["chart"] = [[] for _ in range(n)]
                out["infographic"] = [[] for _ in range(n)]
                out["table_parse"] = [[] for _ in range(n)]
                out["chart_parse"] = [[] for _ in range(n)]
                out["infographic_parse"] = [[] for _ in range(n)]
                out["nemotron_parse_v1_2"] = [payload for _ in range(n)]
                return out
            return [{"nemotron_parse_v1_2": _error_payload(stage="nemotron_parse_actor_call", exc=e)}]


class NemotronParseActor(ArchetypeOperator):
    """Graph-facing Nemotron Parse archetype."""

    _cpu_variant_class = NemotronParseCPUActor
    _gpu_variant_class = NemotronParseGPUActor

    @classmethod
    def prefers_cpu_variant(cls, operator_kwargs: dict[str, Any] | None = None) -> bool:
        kwargs = operator_kwargs or {}
        return bool(
            str(kwargs.get("nemotron_parse_invoke_url") or "").strip() or str(kwargs.get("invoke_url") or "").strip()
        )

    def __init__(
        self,
        *,
        extract_text: bool = False,
        extract_tables: bool = False,
        extract_charts: bool = False,
        extract_infographics: bool = False,
        nemotron_parse_invoke_url: Optional[str] = None,
        nemotron_parse_model: Optional[str] = None,
        nemotron_parse_table_format: Optional[str] = None,
        parse_sampling_params: Optional[Dict[str, Any]] = None,
        text_layer_min_overlap: float = 0.0,
        length_retry_max_tokens: Optional[int] = None,
        nemotron_parse_dflash_tokens: int | Literal["auto"] | None = "auto",
        parse_mode: str = "single",
        invoke_url: Optional[str] = None,
        api_key: Optional[str] = None,
        request_timeout_s: float = 120.0,
        task_prompt: Optional[str] = None,
        remote_max_pool_workers: int = 16,
        remote_max_retries: int = 10,
        remote_max_429_retries: int = 5,
        **kwargs: Any,
    ) -> None:
        resolve_nemotron_parse_dflash_tokens(
            nemotron_parse_dflash_tokens,
            model_id=nemotron_parse_model,
            invoke_url=nemotron_parse_invoke_url or invoke_url,
        )
        super().__init__(
            extract_text=extract_text,
            extract_tables=extract_tables,
            extract_charts=extract_charts,
            extract_infographics=extract_infographics,
            nemotron_parse_invoke_url=nemotron_parse_invoke_url,
            nemotron_parse_model=nemotron_parse_model,
            nemotron_parse_table_format=nemotron_parse_table_format,
            parse_sampling_params=parse_sampling_params,
            text_layer_min_overlap=text_layer_min_overlap,
            length_retry_max_tokens=length_retry_max_tokens,
            parse_mode=parse_mode,
            invoke_url=invoke_url,
            api_key=api_key,
            request_timeout_s=request_timeout_s,
            task_prompt=task_prompt,
            remote_max_pool_workers=remote_max_pool_workers,
            remote_max_retries=remote_max_retries,
            remote_max_429_retries=remote_max_429_retries,
            nemotron_parse_dflash_tokens=nemotron_parse_dflash_tokens,
            **kwargs,
        )
