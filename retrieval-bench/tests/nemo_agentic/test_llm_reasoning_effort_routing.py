# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Regression tests for ``reasoning_effort`` routing in
:class:`retrieval_bench.nemo_agentic.llm_handler.LLM`.

Why this exists
---------------
LiteLLM 1.85's ``nvidia_nim`` provider uses a static
``get_supported_openai_params`` list last refreshed 2024-07-05, well before
``reasoning_effort`` joined the OpenAI surface. With our production default
``drop_params=True``, LiteLLM silently strips any kwarg that isn't in that
list -- so a literal ``self.completion_kwargs["reasoning_effort"] = "high"``
never reaches NIM for nvidia_nim/* models. Empirically reproducible::

    >>> from litellm.utils import get_optional_params
    >>> get_optional_params(
    ...     model="nvidia_nim/nvidia/nemotron-3-ultra-nvfp4",
    ...     custom_llm_provider="nvidia_nim",
    ...     drop_params=True,
    ...     reasoning_effort="high",
    ...     temperature=0.0,
    ... )
    {'temperature': 0.0, 'stream': False, 'extra_body': {}}    # reasoning_effort gone

The fix routes ``reasoning_effort`` through the same supported-or-extra-body
helper that already handles ``thinking`` / ``cache_control`` / cache keys.
``extra_body`` keys are passed opaquely by LiteLLM and reach the upstream
relay as request-body fields, so the strip is bypassed.

These tests pin both branches:

  1. When ``litellm.get_supported_openai_params(model)`` lists
     ``reasoning_effort``, the kwarg lands at the top level of
     ``completion_kwargs`` (so first-party LiteLLM validation applies).
  2. When the list does NOT include ``reasoning_effort``, the kwarg lands
     inside ``completion_kwargs["extra_body"]``.
  3. ``reasoning_effort=None`` (the CLI default in many smoke tests) is a
     full no-op: no top-level kwarg, no ``extra_body`` insertion.
"""

from __future__ import annotations

from typing import Any, List, Optional

import pytest

from retrieval_bench.nemo_agentic import llm_handler as llm_handler_mod
from retrieval_bench.nemo_agentic.configs import LLMConfig
from retrieval_bench.nemo_agentic.llm_handler import LLM

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_config(reasoning_effort: Optional[str], model: str = "nvidia_nim/test-model") -> LLMConfig:
    """Build a minimal LLMConfig; only the fields the routing logic reads matter."""
    return LLMConfig(
        model=model,
        api_key=None,
        base_url=None,
        drop_params=True,
        reasoning_effort=reasoning_effort,
    )


def _patch_supported_params(monkeypatch: pytest.MonkeyPatch, supported: Optional[List[str]]) -> None:
    """Stub ``litellm.get_supported_openai_params`` to return ``supported``.

    ``supported=None`` simulates a provider that LiteLLM cannot introspect
    (the helper currently degrades to "treat all params as unsupported", i.e.
    everything routes via ``extra_body``).
    """

    def _fake(*args: Any, **kwargs: Any) -> Optional[List[str]]:
        return supported

    # The LLM constructor reads this via getattr(litellm, "get_supported_openai_params").
    monkeypatch.setattr(llm_handler_mod.litellm, "get_supported_openai_params", _fake, raising=False)


# ---------------------------------------------------------------------------
# LLM (LiteLLM path) -- the production code path
# ---------------------------------------------------------------------------


class TestLLMReasoningEffortRouting:
    def test_routed_to_extra_body_when_unsupported(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """nvidia_nim-style: provider does not list ``reasoning_effort`` ->
        kwarg must land inside ``extra_body`` (and NOT at the top level)."""
        _patch_supported_params(
            monkeypatch,
            # Mirrors the real nvidia_nim default list as of LiteLLM 1.85.
            ["stream", "temperature", "top_p", "max_tokens", "tools"],
        )
        llm = LLM(_make_config(reasoning_effort="high"))
        assert "reasoning_effort" not in llm.completion_kwargs
        eb = llm.completion_kwargs.get("extra_body")
        assert isinstance(eb, dict)
        assert eb.get("reasoning_effort") == "high"

    def test_routed_to_top_level_when_supported(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """First-party OpenAI / future-NIM: provider lists
        ``reasoning_effort`` -> kwarg lands at the top level so LiteLLM's
        own validation applies and the request is built natively."""
        _patch_supported_params(
            monkeypatch,
            ["stream", "temperature", "reasoning_effort", "tools"],
        )
        llm = LLM(_make_config(reasoning_effort="high"))
        assert llm.completion_kwargs.get("reasoning_effort") == "high"
        # If we mis-routed to extra_body too, both branches would fire.
        # The router puts each value in exactly one place.
        eb = llm.completion_kwargs.get("extra_body")
        if isinstance(eb, dict):
            assert "reasoning_effort" not in eb

    def test_introspection_unavailable_falls_back_to_extra_body(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """``get_supported_openai_params`` returning ``None`` (older/newer
        LiteLLM, custom provider) must NOT crash and must NOT silently drop
        the kwarg; we err on the side of forwarding via extra_body."""
        _patch_supported_params(monkeypatch, None)
        llm = LLM(_make_config(reasoning_effort="high"))
        assert "reasoning_effort" not in llm.completion_kwargs
        assert llm.completion_kwargs.get("extra_body", {}).get("reasoning_effort") == "high"

    def test_none_is_full_noop(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """No ``reasoning_effort`` set -> no top-level kwarg and no
        ``extra_body['reasoning_effort']``. Critical so smoke tests that
        omit the flag stay byte-identical to the pre-fix wire request."""
        _patch_supported_params(monkeypatch, ["stream", "temperature"])
        llm = LLM(_make_config(reasoning_effort=None))
        assert "reasoning_effort" not in llm.completion_kwargs
        assert "reasoning_effort" not in llm.completion_kwargs.get("extra_body", {}) or True
        # Strictly: extra_body, if present, must not carry reasoning_effort.
        eb = llm.completion_kwargs.get("extra_body", {})
        assert "reasoning_effort" not in eb

    @pytest.mark.parametrize("blank", ["", "   ", "\t\n"])
    def test_blank_string_is_noop(self, monkeypatch: pytest.MonkeyPatch, blank: str) -> None:
        """Empty / whitespace-only values are normalized to None semantics
        (no top-level kwarg, no extra_body insertion). Prevents the worker
        script from accidentally pushing ``reasoning_effort=''`` when an
        unset env var collapses to an empty string."""
        _patch_supported_params(monkeypatch, ["stream", "temperature"])
        llm = LLM(_make_config(reasoning_effort=blank))
        assert "reasoning_effort" not in llm.completion_kwargs
        eb = llm.completion_kwargs.get("extra_body", {})
        assert "reasoning_effort" not in eb

    def test_value_is_trimmed_before_forwarding(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Trailing whitespace from env-pass-through should not reach the wire
        (LiteLLM/NIM both validate the string against {minimal,low,medium,high})."""
        _patch_supported_params(monkeypatch, ["stream", "temperature"])
        llm = LLM(_make_config(reasoning_effort="  high  "))
        assert llm.completion_kwargs.get("extra_body", {}).get("reasoning_effort") == "high"

    def test_does_not_clobber_existing_extra_body(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """If another router call (``thinking``) already populated
        ``extra_body``, the ``reasoning_effort`` routing must MERGE into
        that dict rather than overwrite it."""
        _patch_supported_params(monkeypatch, ["stream", "temperature"])
        cfg = LLMConfig(
            model="nvidia_nim/test-model",
            api_key=None,
            base_url=None,
            drop_params=True,
            reasoning_effort="high",
            thinking={"type": "enabled", "budget_tokens": 4096},
        )
        llm = LLM(cfg)
        eb = llm.completion_kwargs.get("extra_body")
        assert isinstance(eb, dict)
        assert eb.get("reasoning_effort") == "high"
        assert eb.get("thinking") == {"type": "enabled", "budget_tokens": 4096}
