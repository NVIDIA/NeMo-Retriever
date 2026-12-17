# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""LLM token cost estimation engine.

Pure calculation: no I/O beyond loading a JSON rate card. The CLI shim that
turns ``results.json`` into a pretty cost table lives in
:mod:`retrieval_bench.cli.cost`.

Rate card (default values shipped at ``cost_config.json``) follows the schema:

* ``input_per_mtok`` -- standard input price ($/M tokens)
* ``cache_5m_write_per_mtok`` -- 1.25x base input per Anthropic pricing
* ``cache_1h_write_per_mtok`` -- 2x base input per Anthropic pricing
* ``cache_read_per_mtok`` -- 0.1x base input (cache hit)
* ``output_per_mtok`` -- output token price

Reference: https://platform.claude.com/docs/en/about-claude/pricing
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Literal, Mapping, Optional, Tuple

logger = logging.getLogger(__name__)

CacheTTL = Literal["5m", "1h"]


# ---------------------------------------------------------------------------
# Rate card
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ModelRate:
    """Per-MTok USD rates for a single model.

    All fields are floats in USD per 1,000,000 tokens. The four cache-related
    fields exist because Anthropic prices cache writes by TTL bucket and
    cache reads at a flat 10% of base input. See the pricing doc for the
    1.25x / 2x / 0.1x multiplier rationale.
    """

    input_per_mtok: float
    cache_5m_write_per_mtok: float
    cache_1h_write_per_mtok: float
    cache_read_per_mtok: float
    output_per_mtok: float

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ModelRate":
        return cls(
            input_per_mtok=float(data["input_per_mtok"]),
            cache_5m_write_per_mtok=float(data["cache_5m_write_per_mtok"]),
            cache_1h_write_per_mtok=float(data["cache_1h_write_per_mtok"]),
            cache_read_per_mtok=float(data["cache_read_per_mtok"]),
            output_per_mtok=float(data["output_per_mtok"]),
        )


# Path to the default rate card committed alongside this module.
DEFAULT_COST_CONFIG_PATH = Path(__file__).with_name("cost_config.json")


# ---------------------------------------------------------------------------
# Model id resolution
# ---------------------------------------------------------------------------


# LiteLLM-style model ids may carry one or more routing segments before the
# actual model slug, e.g.:
#   nvidia_nim/nvidia/nemotron-3-ultra-nvfp4
#   bedrock/anthropic/claude-opus-4-5
#   vertex_ai/anthropic/claude-opus-4-5
#   anthropic/claude-opus-4-8
#   openai/gpt-5.5
#   openrouter/anthropic/claude-opus-4-8
# We iteratively peel any leading segment whose lowercased form matches one
# of the known relay/provider keywords below, so adding a new gateway in
# the future doesn't require enumerating every concrete prefix combination.
_RELAY_SEGMENTS: frozenset = frozenset(
    {
        "nvidia_nim",
        "nvidia-nim",
        "bedrock",
        "vertex_ai",
        "vertex-ai",
        "aws",
        "azure",
        "openai",
        "anthropic",
        "nvidia",
        "meta",
        "mistral",
        "google",
        "cohere",
        "together_ai",
        "together-ai",
        "fireworks_ai",
        "fireworks-ai",
        "deepinfra",
        "groq",
        "openrouter",
    }
)


def _strip_provider_prefix(model_id: str) -> str:
    """Strip any number of known provider/relay segments from the model id.

    Walks left-to-right and peels each leading ``<segment>/`` whose
    lowercased form is in :data:`_RELAY_SEGMENTS`. Stops at the first
    segment that isn't recognised, so the remaining slug is the model
    name proper (e.g. ``bedrock-claude-opus-4-8``, ``gpt-5.5``).

    Unknown gateways are passed through verbatim so callers can add
    one-off rate-card aliases without us guessing.
    """
    parts = model_id.split("/")
    while len(parts) > 1 and parts[0].lower() in _RELAY_SEGMENTS:
        parts = parts[1:]
    return "/".join(parts)


def _canonicalize(model_id: str) -> str:
    """Canonicalize a model id for rate-card lookup.

    Rules:
      * strip provider/relay prefixes (see :func:`_strip_provider_prefix`)
      * lowercase
      * normalize ``4.5`` / ``4_5`` / ``4-5`` all to ``4-5`` (the form
        claude.com uses in their model slugs); same for any single
        dot/underscore between digits in the model slug.
      * strip a leading ``bedrock-`` prefix on Anthropic SKUs (some Bedrock
        and gateway routes call the model ``bedrock-claude-opus-4-8`` whereas
        Anthropic's own pricing page uses just ``claude-opus-4-8``).
      * strip a trailing ``-bedrock``, ``-global``, or ``-us`` region
        suffix that some provider routes append.
    """
    s = _strip_provider_prefix(model_id.strip()).lower()
    # 4.5 / 4_5 -> 4-5  (and same for any single dot/underscore between digits)
    s = re.sub(r"(?<=\d)[._](?=\d)", "-", s)
    if s.startswith("bedrock-"):
        s = s[len("bedrock-") :]
    s = re.sub(r"-(bedrock|global|us|eu|apac)$", "", s)
    return s


def resolve_rate(model_id: str, rate_map: Mapping[str, ModelRate]) -> Optional[Tuple[str, ModelRate]]:
    """Look up a ``ModelRate`` for the given LiteLLM model string.

    Returns a ``(canonical_key, rate)`` tuple, or ``None`` if no rate is
    available. Tries the canonical key first, then any aliases the rate map
    declared via the same canonical form (we do a final re-canonicalization
    pass over the rate map keys so callers can mix dot/dash forms).
    """
    canon = _canonicalize(model_id)
    if canon in rate_map:
        return canon, rate_map[canon]

    # Re-canonicalize the rate map keys and try again. This makes
    # rate_map keys like "claude-opus-4.5" match a query of "claude-opus-4-5"
    # (and vice versa) without forcing the JSON author to pick one form.
    for k, v in rate_map.items():
        if _canonicalize(k) == canon:
            return canon, v
    return None


# ---------------------------------------------------------------------------
# Rate map loading
# ---------------------------------------------------------------------------


def load_rate_map(path: Optional[Path] = None) -> Dict[str, ModelRate]:
    """Load a rate-card JSON into a ``{canonical_id: ModelRate}`` dict.

    Falls back to :data:`DEFAULT_COST_CONFIG_PATH` when ``path`` is ``None``.
    Keys are canonicalized on load, so authors can write ``claude-opus-4.5``
    or ``claude-opus-4-5`` interchangeably.
    """
    p = Path(path) if path is not None else DEFAULT_COST_CONFIG_PATH
    with open(p, "r") as f:
        raw = json.load(f)
    if not isinstance(raw, dict):
        raise ValueError(f"cost config at {p} must be a JSON object, got {type(raw).__name__}")
    out: Dict[str, ModelRate] = {}
    for k, v in raw.items():
        # Underscore-prefixed keys are pseudo-comments (e.g. "_comment",
        # "_source"); skip them so authors can leave provenance metadata
        # inline next to the numbers.
        if isinstance(k, str) and k.startswith("_"):
            continue
        if not isinstance(v, dict):
            raise ValueError(f"cost config entry {k!r} must be a dict, got {type(v).__name__}")
        out[_canonicalize(str(k))] = ModelRate.from_dict(v)
    return out


# ---------------------------------------------------------------------------
# Cost computation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CostBreakdown:
    """Per-call (or per-aggregate) cost breakdown returned by :func:`compute_cost`.

    Token counts mirror the four billing categories in the pricing doc;
    ``input_tokens`` is the *uncached* input portion only (i.e. base input
    after cache reads and cache writes are subtracted out).
    """

    input_tokens: int
    cache_write_tokens: int
    cache_read_tokens: int
    output_tokens: int
    input_usd: float
    cache_write_usd: float
    cache_read_usd: float
    output_usd: float
    total_usd: float
    source: str  # "usage", "usage_openai", or "none"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _coerce_int(v: Any) -> int:
    """Best-effort int coercion; returns 0 for None/non-numeric."""
    if isinstance(v, bool):  # bool is an int subclass; treat as not-a-token-count
        return 0
    if isinstance(v, int):
        return v
    if isinstance(v, float):
        return int(v)
    return 0


def _extract_token_counts(usage: Mapping[str, Any]) -> Tuple[int, int, int, int, str]:
    """Pull (input_uncached, cache_write, cache_read, output, source) from a usage dict.

    Handles two provider-native nested shapes:

    1. **Anthropic-native nested shape** -- the deep-merged
       usage dict written by
       :func:`retrieval_bench.usage_utils.deep_merge_usage` for
       Anthropic/Bedrock Claude calls. Has top-level
       ``cache_creation_input_tokens`` and ``cache_read_input_tokens``.
       Uncached input = ``prompt_tokens - cache_read - cache_write``.

    2. **OpenAI-native nested shape** -- cache info lives at
       ``prompt_tokens_details.cached_tokens``. OpenAI uses implicit caching
       with NO cache-write charge -- only the read side is metered cheaper.
       So we treat ``cached_tokens`` as ``cache_read`` and leave
       ``cache_write = 0``. Uncached input = ``prompt_tokens - cached_tokens``.

    When there's neither Anthropic-native cache fields nor an OpenAI
    ``cached_tokens`` field, we fall back to charging everything as uncached
    (the safe over-estimate).
    """
    prompt = _coerce_int(usage.get("prompt_tokens"))
    completion = _coerce_int(usage.get("completion_tokens"))
    cache_write = _coerce_int(usage.get("cache_creation_input_tokens"))
    cache_read = _coerce_int(usage.get("cache_read_input_tokens"))

    # OpenAI-shaped usage tunnels cache reads through
    # ``prompt_tokens_details.cached_tokens``. Only inspect it when we
    # haven't already found Anthropic-native cache fields, to avoid
    # double-counting on relays that emit both.
    source = "usage"
    if cache_read == 0 and cache_write == 0:
        details = usage.get("prompt_tokens_details")
        if isinstance(details, Mapping):
            openai_cached = _coerce_int(details.get("cached_tokens"))
            if openai_cached > 0:
                cache_read = openai_cached
                source = "usage_openai"

    uncached_input = max(prompt - cache_write - cache_read, 0)
    return uncached_input, cache_write, cache_read, completion, source


def compute_cost(
    usage: Optional[Mapping[str, Any]],
    rate: ModelRate,
    *,
    cache_ttl: CacheTTL = "5m",
) -> CostBreakdown:
    """Compute per-category USD cost for one ``usage`` snapshot.

    Parameters
    ----------
    usage :
        A nested usage dict for one agent bucket, or a total obtained by
        summing agent buckets. ``None`` is treated as zero usage.
    rate :
        The :class:`ModelRate` to charge against.
    cache_ttl :
        Which write multiplier to apply to ``cache_creation_input_tokens``.
        ``"5m"`` -> 1.25x base input, ``"1h"`` -> 2x base input. Has no
        effect when usage carries no cache write info.
    """
    if usage is None:
        return CostBreakdown(0, 0, 0, 0, 0.0, 0.0, 0.0, 0.0, 0.0, "none")

    input_tok, write_tok, read_tok, out_tok, source = _extract_token_counts(usage)

    write_rate = rate.cache_5m_write_per_mtok if cache_ttl == "5m" else rate.cache_1h_write_per_mtok

    input_usd = input_tok * rate.input_per_mtok / 1_000_000.0
    write_usd = write_tok * write_rate / 1_000_000.0
    read_usd = read_tok * rate.cache_read_per_mtok / 1_000_000.0
    output_usd = out_tok * rate.output_per_mtok / 1_000_000.0
    total_usd = input_usd + write_usd + read_usd + output_usd

    return CostBreakdown(
        input_tokens=input_tok,
        cache_write_tokens=write_tok,
        cache_read_tokens=read_tok,
        output_tokens=out_tok,
        input_usd=input_usd,
        cache_write_usd=write_usd,
        cache_read_usd=read_usd,
        output_usd=output_usd,
        total_usd=total_usd,
        source=source,
    )
