# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for ``retrieval_bench.usage_utils.deep_merge_usage``.

Exercises the contract described in the module docstring:

* type-locking on first non-null sample
* int + int -> sum, dict + dict -> recurse
* null is no-op once a slot is typed
* both-null stays null
* type mismatch raises TypeError with the dotted key path
* keys appearing only in later samples get added correctly

The fixtures mirror real claude-opus-4-5 / gpt-oss-120b ``usage`` payloads.
"""

from __future__ import annotations

import copy

import pytest

from retrieval_bench.usage_utils import (
    coerce_usage_to_dict,
    deep_merge_usage,
    deep_merge_usage_breakdown,
    sum_usage_breakdown,
)

# ---------------------------------------------------------------------------
# Fixtures: realistic ``response.usage`` shapes from each model family
# ---------------------------------------------------------------------------


def _claude_usage(*, prompt: int, completion: int, cache_create: int, cache_read: int, reasoning: int) -> dict:
    """Build a claude-opus-4-5 ``usage`` snapshot with parametric ints."""
    return {
        "completion_tokens": completion,
        "prompt_tokens": prompt,
        "total_tokens": prompt + completion,
        "completion_tokens_details": {
            "accepted_prediction_tokens": None,
            "audio_tokens": None,
            "reasoning_tokens": reasoning,
            "rejected_prediction_tokens": None,
            "text_tokens": completion,
        },
        "prompt_tokens_details": {
            "audio_tokens": None,
            "cached_tokens": cache_read,
            "text_tokens": prompt - cache_read - cache_create,
            "cache_creation_tokens": cache_create,
        },
        "cache_creation_input_tokens": cache_create,
        "cache_read_input_tokens": cache_read,
    }


def _gpt_oss_usage(*, prompt: int, completion: int, cached: int) -> dict:
    """Build a gpt-oss-120b ``usage`` snapshot.

    Differences vs claude:
      * ``completion_tokens_details`` is a top-level null
      * ``prompt_tokens_details`` is a smaller dict (no text_tokens, no cache_creation_tokens)
      * No ``cache_creation_input_tokens`` / ``cache_read_input_tokens`` at top level
    """
    return {
        "completion_tokens": completion,
        "prompt_tokens": prompt,
        "total_tokens": prompt + completion,
        "completion_tokens_details": None,
        "prompt_tokens_details": {
            "audio_tokens": None,
            "cached_tokens": cached,
        },
    }


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_initial_claude_sample_deep_copies():
    """First non-null sample fully populates the accumulator (and is decoupled)."""
    sample = _claude_usage(prompt=4125, completion=368, cache_create=0, cache_read=0, reasoning=151)

    acc = deep_merge_usage(None, sample)

    assert acc == sample
    # Mutate the source sample; accumulator must not change (deep-copy contract).
    sample["prompt_tokens_details"]["cached_tokens"] = 99999
    assert acc["prompt_tokens_details"]["cached_tokens"] == 0


def test_claude_plus_claude_sums_ints_and_recurses_into_dicts():
    """int + int -> sum; nested dict + dict -> recurse; nulls preserved."""
    a = _claude_usage(prompt=4125, completion=368, cache_create=0, cache_read=0, reasoning=151)
    b = _claude_usage(prompt=55177, completion=569, cache_create=625, cache_read=54551, reasoning=0)

    acc = deep_merge_usage(None, a)
    deep_merge_usage(acc, b)

    assert acc["prompt_tokens"] == 4125 + 55177
    assert acc["completion_tokens"] == 368 + 569
    assert acc["total_tokens"] == (4125 + 368) + (55177 + 569)
    assert acc["cache_creation_input_tokens"] == 0 + 625
    assert acc["cache_read_input_tokens"] == 0 + 54551

    # Nested dict ints summed:
    assert acc["completion_tokens_details"]["reasoning_tokens"] == 151 + 0
    assert acc["completion_tokens_details"]["text_tokens"] == 368 + 569
    assert acc["prompt_tokens_details"]["cached_tokens"] == 0 + 54551
    assert acc["prompt_tokens_details"]["cache_creation_tokens"] == 0 + 625

    # Nulls inside nested dicts preserved (no spurious ints introduced):
    assert acc["completion_tokens_details"]["accepted_prediction_tokens"] is None
    assert acc["completion_tokens_details"]["audio_tokens"] is None
    assert acc["prompt_tokens_details"]["audio_tokens"] is None


def test_claude_then_gpt_oss_null_is_no_op_on_locked_dict_slot():
    """gpt-oss has completion_tokens_details=null; merging into a claude-typed
    accumulator must NOT clobber the dict slot, only sum the ints that are present."""
    claude = _claude_usage(prompt=4125, completion=368, cache_create=0, cache_read=0, reasoning=151)
    gpt = _gpt_oss_usage(prompt=3227, completion=197, cached=32)

    acc = deep_merge_usage(None, claude)
    deep_merge_usage(acc, gpt)

    # Top-level ints sum.
    assert acc["prompt_tokens"] == 4125 + 3227
    assert acc["completion_tokens"] == 368 + 197
    assert acc["total_tokens"] == (4125 + 368) + (3227 + 197)

    # gpt-oss completion_tokens_details was null -> claude's locked dict survives unchanged.
    assert acc["completion_tokens_details"]["reasoning_tokens"] == 151
    assert acc["completion_tokens_details"]["text_tokens"] == 368

    # gpt-oss prompt_tokens_details was a smaller dict -> ints sum, claude's extra keys preserved.
    assert acc["prompt_tokens_details"]["cached_tokens"] == 0 + 32
    assert acc["prompt_tokens_details"]["text_tokens"] == 4125  # only claude provided this
    assert acc["prompt_tokens_details"]["cache_creation_tokens"] == 0  # only claude provided this
    assert acc["prompt_tokens_details"]["audio_tokens"] is None  # both nulled it

    # gpt-oss did NOT provide cache_creation_input_tokens/cache_read_input_tokens; claude's stay.
    assert acc["cache_creation_input_tokens"] == 0
    assert acc["cache_read_input_tokens"] == 0


def test_gpt_oss_then_claude_lazy_init_on_second_sample():
    """gpt-oss's null on completion_tokens_details only registers the slot as null;
    the second (claude) sample then type-locks it as a dict."""
    gpt = _gpt_oss_usage(prompt=3227, completion=197, cached=32)
    claude = _claude_usage(prompt=4125, completion=368, cache_create=0, cache_read=0, reasoning=151)

    acc = deep_merge_usage(None, gpt)

    # After the gpt-oss-only sample, the slot is recorded as null.
    assert "completion_tokens_details" in acc
    assert acc["completion_tokens_details"] is None

    deep_merge_usage(acc, claude)

    # Now type-locked as dict by the claude sample.
    assert isinstance(acc["completion_tokens_details"], dict)
    assert acc["completion_tokens_details"]["reasoning_tokens"] == 151
    assert acc["completion_tokens_details"]["text_tokens"] == 368
    # Top-level ints summed.
    assert acc["prompt_tokens"] == 3227 + 4125
    assert acc["completion_tokens"] == 197 + 368

    # Claude introduced new top-level keys -> they're added cleanly.
    assert acc["cache_creation_input_tokens"] == 0
    assert acc["cache_read_input_tokens"] == 0


def test_both_samples_null_for_a_key_stays_null():
    """If every sample has null for a key, it should remain null in the accumulator."""
    a = {"prompt_tokens": 10, "weird_extension": None}
    b = {"prompt_tokens": 20, "weird_extension": None}

    acc = deep_merge_usage(None, a)
    deep_merge_usage(acc, b)

    assert acc["prompt_tokens"] == 30
    assert "weird_extension" in acc
    assert acc["weird_extension"] is None


def test_type_mismatch_dict_then_int_raises_with_path():
    """Once locked as dict, a later int sample at the same key must raise."""
    a = {"prompt_tokens_details": {"cached_tokens": 5}}
    b = {"prompt_tokens_details": 42}  # int, not dict -- type-lock conflict

    acc = deep_merge_usage(None, a)
    with pytest.raises(TypeError, match=r"prompt_tokens_details"):
        deep_merge_usage(acc, b)


def test_type_mismatch_int_then_dict_raises_with_path():
    """Symmetric case: int locked first, dict arriving later must raise.

    The dotted path should reflect nesting (here we put the conflict one
    level deep so we can also verify the ``parent.child`` formatting)."""
    a = {"completion_tokens_details": {"reasoning_tokens": 5}}
    b = {"completion_tokens_details": {"reasoning_tokens": {"unexpected": 1}}}

    acc = deep_merge_usage(None, a)
    with pytest.raises(TypeError, match=r"completion_tokens_details\.reasoning_tokens"):
        deep_merge_usage(acc, b)


def test_fresh_key_appears_in_later_sample():
    """A key absent from earlier samples must appear in the accumulator on first sight."""
    a = {"prompt_tokens": 10, "completion_tokens": 5}
    b = {"prompt_tokens": 20, "completion_tokens": 7, "cache_read_input_tokens": 8017}

    acc = deep_merge_usage(None, a)
    deep_merge_usage(acc, b)

    assert acc["prompt_tokens"] == 30
    assert acc["completion_tokens"] == 12
    assert acc["cache_read_input_tokens"] == 8017


def test_none_sample_is_a_full_no_op():
    """Passing ``sample=None`` should leave the accumulator untouched."""
    a = _claude_usage(prompt=10, completion=5, cache_create=0, cache_read=0, reasoning=0)
    acc = deep_merge_usage(None, a)
    snapshot = copy.deepcopy(acc)

    out = deep_merge_usage(acc, None)
    assert out is acc
    assert acc == snapshot


def test_none_acc_returns_fresh_dict():
    """``acc=None`` should be treated as an empty dict (a new one is returned)."""
    sample = {"prompt_tokens": 1}
    out = deep_merge_usage(None, sample)
    assert out == {"prompt_tokens": 1}
    assert isinstance(out, dict)


def test_bool_is_not_summed_as_int():
    """Booleans are int subclasses in Python; they must NOT enter the int-sum branch.

    The helper falls through to the 'out-of-contract scalar' safety net,
    which keeps the latest value. (No production usage block contains bools,
    so this is purely a guard against accidental coercion.)
    """
    a = {"flag": True}
    b = {"flag": True}
    acc = deep_merge_usage(None, a)
    deep_merge_usage(acc, b)
    # Critically: NOT 2.
    assert acc["flag"] is True


def test_coerce_usage_to_dict_handles_dict_namespace_and_pydantic_v2():
    """``coerce_usage_to_dict`` should accept dicts, pydantic-v2-style ``model_dump``
    objects, plain ``__dict__`` namespaces, and return None for unsupported inputs."""
    # 1. plain dict -> shallow copy
    d = {"prompt_tokens": 1}
    out = coerce_usage_to_dict(d)
    assert out == d and out is not d

    # 2. pydantic v2 lookalike with model_dump
    class _Fake:
        def model_dump(self):
            return {"prompt_tokens": 7}

    assert coerce_usage_to_dict(_Fake()) == {"prompt_tokens": 7}

    # 3. SimpleNamespace-ish via __dict__
    class _NS:
        pass

    ns = _NS()
    ns.prompt_tokens = 3
    ns.foo = None
    assert coerce_usage_to_dict(ns) == {"prompt_tokens": 3, "foo": None}

    # 4. None and unsupported types
    assert coerce_usage_to_dict(None) is None
    assert coerce_usage_to_dict(42) is None  # no model_dump, no dict, no __dict__


def test_usage_breakdown_helpers_merge_per_agent_and_sum_total():
    acc = deep_merge_usage_breakdown(
        None,
        {
            "main_agent": _claude_usage(
                prompt=10,
                completion=2,
                cache_create=3,
                cache_read=4,
                reasoning=1,
            ),
            "top5_agent": _gpt_oss_usage(prompt=7, completion=1, cached=2),
        },
    )
    deep_merge_usage_breakdown(
        acc,
        {
            "main_agent": _claude_usage(
                prompt=11,
                completion=3,
                cache_create=0,
                cache_read=5,
                reasoning=2,
            ),
        },
    )

    assert acc["main_agent"]["prompt_tokens"] == 21
    assert acc["main_agent"]["completion_tokens"] == 5
    assert acc["main_agent"]["prompt_tokens_details"]["cache_creation_tokens"] == 3
    assert acc["top5_agent"]["prompt_tokens"] == 7

    total = sum_usage_breakdown(acc)
    assert total["prompt_tokens"] == 28
    assert total["completion_tokens"] == 6
    assert total["total_tokens"] == 34
    assert total["prompt_tokens_details"]["cached_tokens"] == 11
