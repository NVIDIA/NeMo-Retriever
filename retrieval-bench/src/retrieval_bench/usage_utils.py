# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generic recursive aggregator for LiteLLM ``response.usage`` dicts.

Why this exists
---------------
LiteLLM responses carry a ``usage`` block whose schema varies by model. The
two we routinely mix in retrieval-bench are very heterogeneous::

    # claude-opus-4-5 (post-cache-control fix)
    {
        "completion_tokens": 569,
        "prompt_tokens": 55177,
        "total_tokens": 55746,
        "completion_tokens_details": {
            "accepted_prediction_tokens": null,
            "audio_tokens": null,
            "reasoning_tokens": 0,
            "rejected_prediction_tokens": null,
            "text_tokens": 569,
        },
        "prompt_tokens_details": {
            "audio_tokens": null,
            "cached_tokens": 54551,
            "text_tokens": 1,
            "cache_creation_tokens": 625,
        },
        "cache_creation_input_tokens": 625,
        "cache_read_input_tokens": 54551,
    }

    # gpt-oss-120b
    {
        "completion_tokens": 197,
        "prompt_tokens": 3227,
        "total_tokens": 3424,
        "completion_tokens_details": null,                # whole nested dict is null
        "prompt_tokens_details": {                        # smaller schema
            "audio_tokens": null,
            "cached_tokens": 32,
        },
    }

Aggregating these naively (a flat ``dict.update`` or a 3-key ``int +=`` loop)
either drops data, overwrites real numbers with ``None``, or crashes on type
mismatches. ``deep_merge_usage`` lazy-locks each key's type on first non-null
sample and then sums integers / recurses into dicts; ``None`` after the lock
is a no-op.

Aggregation rules (final, contract)
-----------------------------------
For each key ``k`` encountered across the running aggregator and an incoming
sample:

1. ``sample[k]`` is ``None`` AND ``acc[k]`` missing or ``None`` -> store/keep
   ``None``.
2. ``sample[k]`` is ``None`` AND ``acc[k]`` is already typed (int or dict)
   -> **no-op** (ignore the null, keep current ``acc[k]``).
3. ``sample[k]`` is non-``None`` AND ``acc[k]`` missing or ``None``
   -> deep-copy ``sample[k]`` into ``acc[k]`` (this is the type-lock event).
4. ``sample[k]`` is dict AND ``acc[k]`` is dict -> recurse.
5. ``sample[k]`` is int AND ``acc[k]`` is int -> ``acc[k] += sample[k]``.
6. Type mismatch (locked-int meets dict, or locked-dict meets int)
   -> raise :class:`TypeError` carrying the dotted key path and observed
   types. We deliberately do NOT silently coerce; a real schema regression
   should be loud.

Booleans are int subclasses in Python; we explicitly exclude them from the
"int sum" branch so a ``True`` never becomes ``1`` of someone's
``prompt_tokens``. Floats and other scalar types are out of contract for
``response.usage`` today; the helper keeps the most recent value to avoid
crashing if a provider ever adds one (e.g. a future ``kv_hit_rate``).
"""

from __future__ import annotations

import contextvars
import logging
from contextlib import contextmanager
from copy import deepcopy
from typing import Any, Dict, Iterator, Mapping, Optional, Tuple

logger = logging.getLogger(__name__)

_MISSING = object()
"""Sentinel distinguishing 'key not yet seen' from 'key seen as None'."""

_CURRENT_USAGE_AGENT: "contextvars.ContextVar[Optional[str]]" = contextvars.ContextVar(
    "retrieval_bench_current_usage_agent",
    default=None,
)


def get_current_usage_agent() -> Optional[str]:
    """Return the ambient LLM-usage agent bucket, if one is bound."""
    return _CURRENT_USAGE_AGENT.get()


@contextmanager
def bind_usage_agent(agent_name: Optional[str]) -> Iterator[None]:
    """Temporarily bind LLM usage to an agent bucket.

    The LLM wrapper reads this ContextVar around each ``acompletion`` call and
    deep-merges the returned LiteLLM usage into the corresponding agent bucket.
    """
    token = _CURRENT_USAGE_AGENT.set(agent_name)
    try:
        yield
    finally:
        _CURRENT_USAGE_AGENT.reset(token)


def deep_merge_usage(
    acc: Optional[Dict[str, Any]],
    sample: Optional[Mapping[str, Any]],
    *,
    _path: str = "",
) -> Dict[str, Any]:
    """Aggregate ``sample`` into ``acc`` in place; return ``acc``.

    See module docstring for the full rule contract.

    Parameters
    ----------
    acc :
        Running aggregate. ``None`` is treated as an empty dict (a fresh one
        is created and returned).
    sample :
        New ``response.usage`` snapshot. ``None`` and empty dicts are
        no-ops.

    Returns
    -------
    dict
        The mutated (or freshly created) accumulator. Always non-None.

    Raises
    ------
    TypeError
        On a type-lock conflict, e.g. a key that was first seen as an int
        now arriving as a dict (or vice versa). The error message includes
        the dotted key path so schema regressions are easy to localize.
    """
    if acc is None:
        acc = {}
    if sample is None:
        return acc
    for k, v in sample.items():
        path = f"{_path}.{k}" if _path else k
        cur = acc.get(k, _MISSING)

        if v is None:
            # Rule 1: nothing seen yet -> remember the slot exists, value None.
            # Rule 2: already typed -> no-op.
            if cur is _MISSING:
                acc[k] = None
            continue

        if isinstance(v, dict):
            if cur is _MISSING or cur is None:
                # Rule 3: type-lock event for a dict slot.
                acc[k] = deepcopy(v)
            elif isinstance(cur, dict):
                # Rule 4: dict + dict -> recurse.
                deep_merge_usage(cur, v, _path=path)
            else:
                # Rule 6: int slot, sample is dict.
                raise TypeError(
                    f"deep_merge_usage: type lock conflict at {path!r}: acc is {type(cur).__name__}, sample is dict"
                )
            continue

        # int (excluding bool, which is an int subclass).
        if isinstance(v, int) and not isinstance(v, bool):
            if cur is _MISSING or cur is None:
                # Rule 3: type-lock event for an int slot.
                acc[k] = int(v)
            elif isinstance(cur, int) and not isinstance(cur, bool):
                # Rule 5: int + int -> sum.
                acc[k] = cur + int(v)
            else:
                # Rule 6: dict (or other) slot, sample is int.
                raise TypeError(
                    f"deep_merge_usage: type lock conflict at {path!r}: acc is {type(cur).__name__}, sample is int"
                )
            continue

        # Out-of-contract scalar (float, str, bool, list, ...). usage today is
        # null|int|dict-of-(null|int|dict), so we shouldn't get here for any
        # provider we support; keep the latest value as a safety net rather
        # than crashing the run on a provider extension.
        acc[k] = v

    return acc


def deep_merge_usage_breakdown(
    acc: Optional[Dict[str, Any]],
    sample: Optional[Mapping[str, Any]],
) -> Dict[str, Any]:
    """Deep-merge an agent-keyed usage breakdown into ``acc``.

    The expected shape is ``{"main_agent": usage, "top5_agent": usage}``,
    where each usage value follows the LiteLLM ``response.usage`` schema handled
    by :func:`deep_merge_usage`.
    """
    if acc is None:
        acc = {}
    if sample is None:
        return acc
    for agent_name, usage in sample.items():
        if not isinstance(agent_name, str) or not agent_name:
            continue
        if not isinstance(usage, Mapping) or not usage:
            continue
        agent_acc = acc.get(agent_name)
        if not isinstance(agent_acc, dict):
            agent_acc = {}
            acc[agent_name] = agent_acc
        deep_merge_usage(agent_acc, usage)
    return acc


def sum_usage_breakdown(
    usage_by_agent: Optional[Mapping[str, Any]],
) -> Dict[str, Any]:
    """Collapse an agent-keyed usage breakdown into one total usage dict."""
    total: Dict[str, Any] = {}
    if usage_by_agent is None:
        return total
    for usage in usage_by_agent.values():
        if isinstance(usage, Mapping) and usage:
            deep_merge_usage(total, usage)
    return total


# ---------------------------------------------------------------------------
# Reranker token-usage aggregation
# ---------------------------------------------------------------------------
#
# Cross-encoder rerankers don't produce LiteLLM-style ``response.usage`` dicts
# (no provider call, no cache tiers). What they *do* have, and what we record
# as ``stats["token_usage"]`` per rerank call, is a small flat dict::
#
#     {
#         "prompt_tokens": int,        # sum across pairs in this call
#         "completion_tokens": int,    # 1/pair for sampled decoder paths
#                                      # (vLLM Qwen3), 0 for forward-pass
#                                      # scorers (Nemotron classifier)
#         "total_tokens": int,         # prompt + completion
#         "pairs_scored": int,         # pairs whose tokens were measured
#         "truncated_pairs": int,      # pairs whose body was truncated to fit
#                                      # the reranker's max_length budget
#     }
#
# Aggregating these across the many rerank() calls a single agent query makes
# (or across all queries) is straightforward integer addition; the dedicated
# helper below exists so callers don't reach for ``deep_merge_usage``, which
# is over-powered (and over-strict) for this flat int-only shape.

# Keys we sum element-wise when merging reranker token-usage snapshots.
# Defined as a tuple so callers can iterate / extend without touching the
# merge loop, and so the doc-string above stays the single source of truth
# for the schema.
_RERANKER_USAGE_INT_KEYS: Tuple[str, ...] = (
    "prompt_tokens",
    "completion_tokens",
    "total_tokens",
    "pairs_scored",
    "truncated_pairs",
)


def merge_reranker_token_usage(
    acc: Optional[Dict[str, int]],
    sample: Optional[Mapping[str, Any]],
) -> Optional[Dict[str, int]]:
    """Sum a per-call reranker token-usage snapshot into ``acc``.

    Returns the (possibly-newly-allocated) accumulator. ``None`` semantics:

    * ``sample is None`` -> no-op; return ``acc`` unchanged (may itself be
      ``None``). Rerankers that don't expose tokenization emit ``None`` for
      every call, and we want a final aggregate of ``None`` rather than a
      misleading all-zero dict in that case.
    * ``sample is not None`` AND ``acc is None`` -> allocate a fresh
      zero-initialised accumulator, then sum ``sample`` into it.

    Only the keys in :data:`_RERANKER_USAGE_INT_KEYS` are summed; any other
    keys in ``sample`` are ignored (forward-compatibility with future fields
    a reranker might emit but the aggregator hasn't been taught about yet).
    Non-int values are silently coerced to ``0`` to keep the aggregate
    numeric even if a backend regresses its schema.
    """
    if sample is None:
        return acc
    if acc is None:
        acc = {k: 0 for k in _RERANKER_USAGE_INT_KEYS}
    for k in _RERANKER_USAGE_INT_KEYS:
        v = sample.get(k, 0)
        if isinstance(v, bool):  # bool is an int subclass; treat as not-a-count
            v = 0
        elif isinstance(v, int):
            pass
        elif isinstance(v, float):
            v = int(v)
        else:
            v = 0
        acc[k] = int(acc.get(k, 0)) + v
    return acc


def coerce_usage_to_dict(usage: Any) -> Optional[Dict[str, Any]]:
    """Best-effort conversion of a LiteLLM usage object to a plain dict.

    LiteLLM >= 1.40 returns ``ModelResponse.usage`` as a pydantic v2 model;
    older releases (and some downstream wrappers) return a plain dict, a
    pydantic v1 model, or a ``SimpleNamespace``. We try ``model_dump``,
    ``dict``, and ``__dict__`` in that order. ``None`` and unsupported
    shapes return ``None`` so callers can short-circuit.
    """
    if usage is None:
        return None
    if isinstance(usage, dict):
        return dict(usage)
    # pydantic v2
    md = getattr(usage, "model_dump", None)
    if callable(md):
        try:
            out = md()
            if isinstance(out, dict):
                return out
        except (TypeError, AttributeError, ValueError):
            logger.debug("usage.model_dump() failed; falling back to next coercion strategy", exc_info=True)
    # pydantic v1 / namedtuple-ish
    d = getattr(usage, "dict", None)
    if callable(d):
        try:
            out = d()
            if isinstance(out, dict):
                return out
        except (TypeError, AttributeError, ValueError):
            logger.debug("usage.dict() failed; falling back to __dict__", exc_info=True)
    # SimpleNamespace / plain object
    raw = getattr(usage, "__dict__", None)
    if isinstance(raw, dict):
        return dict(raw)
    return None
