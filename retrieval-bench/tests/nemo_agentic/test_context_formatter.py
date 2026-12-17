# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Tests for :mod:`retrieval_bench.nemo_agentic.context`.

Covers the four context modes, the empty-reasoning policies, the global-query
placeholder behavior, custom instruction / body-template overrides, and
``extract_reasoning_from_message`` across the three known LiteLLM exposure
shapes (``reasoning_content``, ``thinking_blocks``, inline ``<think>``).
"""

from __future__ import annotations

import asyncio
import types

import pytest

from retrieval_bench.nemo_agentic.context import (
    RerankerContextConfig,
    RerankerContextFormatter,
    RerankerContextMode,
    RetrieverContextConfig,
    RetrieverContextFormatter,
    RetrieverContextMode,
    bind_global_query,
    bind_reasoning,
    default_body_template,
    default_instruction,
    default_rerank_body_template,
    default_rerank_instruction,
    extract_reasoning_from_message,
    get_current_global_query,
    get_current_reasoning,
    parse_retriever_context_mode,
    validate_reranker_context_config,
    validate_retriever_context_config,
)

# ---------------------------------------------------------------------------
# Context mode parsing
# ---------------------------------------------------------------------------


def test_retriever_context_mode_parse_accepts_supported_values():
    assert RetrieverContextMode.parse("none") is RetrieverContextMode.NONE
    assert RetrieverContextMode.parse("reasoning") is RetrieverContextMode.REASONING
    assert RetrieverContextMode.parse(RetrieverContextMode.REASONING) is RetrieverContextMode.REASONING


def test_retriever_context_mode_parse_rejects_unknown_values():
    with pytest.raises(ValueError, match="Unknown retriever context mode"):
        RetrieverContextMode.parse("nonsense")


def test_reranker_context_mode_parse_accepts_supported_values():
    assert RerankerContextMode.parse("none") is RerankerContextMode.NONE
    assert RerankerContextMode.parse("reasoning") is RerankerContextMode.REASONING
    assert RerankerContextMode.parse("global_query") is RerankerContextMode.GLOBAL_QUERY
    assert RerankerContextMode.parse("global-query") is RerankerContextMode.GLOBAL_QUERY
    assert RerankerContextMode.parse("BOTH") is RerankerContextMode.BOTH
    assert RerankerContextMode.parse(RerankerContextMode.REASONING) is RerankerContextMode.REASONING


def test_reranker_context_mode_parse_rejects_unknown_values():
    with pytest.raises(ValueError, match="Unknown reranker context mode"):
        RerankerContextMode.parse("nonsense")


# ---------------------------------------------------------------------------
# Mode defaults
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", [RetrieverContextMode.NONE, RetrieverContextMode.REASONING])
def test_supported_retriever_modes_have_defaults(mode: RetrieverContextMode):
    assert default_instruction(mode)


@pytest.mark.parametrize("mode", [RerankerContextMode.GLOBAL_QUERY, RerankerContextMode.BOTH])
def test_retriever_context_rejects_reranker_only_modes(mode: RerankerContextMode):
    with pytest.raises(ValueError, match="Unsupported retriever context mode"):
        parse_retriever_context_mode(mode)
    with pytest.raises(ValueError, match="Unsupported retriever context mode"):
        default_instruction(mode)
    with pytest.raises(ValueError, match="Unsupported retriever context mode"):
        default_body_template(mode)


def test_retriever_context_rejects_global_query_placeholder():
    cfg = RetrieverContextConfig(
        mode=RetrieverContextMode.REASONING,
        body_template="Original question: {global_query}\n\nQuery: {query}",
    )

    with pytest.raises(ValueError, match="Unsupported retriever context placeholder"):
        validate_retriever_context_config(cfg)


@pytest.mark.parametrize(
    ("mode", "template"),
    [
        (RetrieverContextMode.NONE, "{reasoning}\n\nQuery: {query}"),
        (RetrieverContextMode.NONE, "{global_query}\n\nQuery: {query}"),
        (RetrieverContextMode.REASONING, "{global_query}\n\nQuery: {query}"),
    ],
)
def test_retriever_context_template_fields_must_match_mode(
    mode: RetrieverContextMode,
    template: str,
):
    cfg = RetrieverContextConfig(mode=mode, body_template=template)

    with pytest.raises(ValueError, match="Unsupported retriever context placeholder"):
        validate_retriever_context_config(cfg)


@pytest.mark.parametrize(
    ("mode", "template"),
    [
        (RerankerContextMode.NONE, "{reasoning}\n#Query: {query}"),
        (RerankerContextMode.NONE, "{global_query}\n#Query: {query}"),
        (RerankerContextMode.REASONING, "{global_query:>10}\n#Query: {query}"),
        (RerankerContextMode.GLOBAL_QUERY, "{reasoning!s}\n#Query: {query}"),
    ],
)
def test_reranker_context_template_fields_must_match_mode(
    mode: RerankerContextMode,
    template: str,
):
    cfg = RerankerContextConfig(mode=mode, body_template=template)

    with pytest.raises(ValueError, match="Unsupported reranker context placeholder"):
        validate_reranker_context_config(cfg)


@pytest.mark.parametrize(
    "template",
    [
        "Original question: {global_query!s}\n\nQuery: {query}",
        "Original question: {global_query:>10}\n\nQuery: {query}",
        "Original question: {global_query[0]}\n\nQuery: {query}",
        "Original question: {global_query.text}\n\nQuery: {query}",
    ],
)
def test_retriever_context_rejects_formatted_global_query_placeholder(template: str):
    cfg = RetrieverContextConfig(mode=RetrieverContextMode.REASONING, body_template=template)

    with pytest.raises(ValueError, match="Unsupported retriever context placeholder"):
        validate_retriever_context_config(cfg)


def test_retriever_context_ignores_escaped_global_query_literal():
    cfg = RetrieverContextConfig(
        mode=RetrieverContextMode.REASONING,
        body_template="Literal {{global_query}}\n\nQuery: {query}",
    )

    validate_retriever_context_config(cfg)
    fmt = RetrieverContextFormatter(cfg)
    assert fmt.format_body(query="q", reasoning="r") == "Literal {global_query}\n\nQuery: q"


@pytest.mark.parametrize("mode", list(RerankerContextMode))
def test_reranker_context_allows_query_only_template_for_any_mode(mode: RerankerContextMode):
    cfg = RerankerContextConfig(mode=mode, body_template="just {query}")

    assert validate_reranker_context_config(cfg) is cfg
    assert (
        RerankerContextFormatter(cfg).format_rerank_body(
            query="q",
            reasoning="ignored",
            global_query="ignored",
        )
        == "just q"
    )


@pytest.mark.parametrize("mode", list(RerankerContextMode))
def test_every_mode_has_reranker_defaults_and_body_templates(mode: RerankerContextMode):
    assert default_rerank_instruction(mode)
    assert default_rerank_body_template(mode)


@pytest.mark.parametrize("mode", [RetrieverContextMode.NONE, RetrieverContextMode.REASONING])
def test_supported_retriever_modes_have_body_templates(mode: RetrieverContextMode):
    assert default_body_template(mode)


# ---------------------------------------------------------------------------
# Formatter: NONE mode is a pass-through
# ---------------------------------------------------------------------------


def test_none_mode_returns_raw_query_even_with_context():
    retriever_fmt = RetrieverContextFormatter(RetrieverContextConfig(mode=RetrieverContextMode.NONE))
    reranker_fmt = RerankerContextFormatter(RerankerContextConfig(mode=RerankerContextMode.NONE))

    assert retriever_fmt.format_body(query="hello", reasoning="ignored") == "hello"
    assert retriever_fmt.resolved_instruction() == default_instruction(RetrieverContextMode.NONE)
    assert reranker_fmt.resolved_rerank_instruction() == default_rerank_instruction(RerankerContextMode.NONE)


def test_none_mode_rerank_body_ignores_field_transformer():
    calls = []

    def transform(field: str, text: str) -> str:
        calls.append((field, text))
        return f"{field.upper()}[{text}]"

    fmt = RerankerContextFormatter(RerankerContextConfig(mode=RerankerContextMode.NONE))

    assert (
        fmt.format_rerank_body(
            query="sub-q",
            reasoning="ignored",
            global_query="ignored",
            field_transformer=transform,
        )
        == "sub-q"
    )
    assert calls == []


# ---------------------------------------------------------------------------
# Formatter: REASONING mode
# ---------------------------------------------------------------------------


def test_reasoning_mode_with_reasoning_emits_body():
    fmt = RetrieverContextFormatter(RetrieverContextConfig(mode=RetrieverContextMode.REASONING))
    assert fmt.format_body(query="q", reasoning="because") == "Reasoning: because\n\nQuery: q"


def test_reasoning_mode_substitutes_placeholder_when_empty():
    fmt = RetrieverContextFormatter(RetrieverContextConfig(mode=RetrieverContextMode.REASONING))
    assert fmt.format_body(query="q") == "Reasoning: Empty\n\nQuery: q"


def test_reasoning_mode_skip_policy_falls_back_to_raw_query():
    fmt = RetrieverContextFormatter(
        RetrieverContextConfig(mode=RetrieverContextMode.REASONING, empty_reasoning_policy="skip")
    )
    assert fmt.format_body(query="q") == "q"
    # Whitespace-only reasoning counts as empty.
    assert fmt.format_body(query="q", reasoning="   \n\t  ") == "q"


def test_reasoning_mode_custom_placeholder():
    fmt = RetrieverContextFormatter(
        RetrieverContextConfig(mode=RetrieverContextMode.REASONING, empty_reasoning_placeholder="N/A")
    )
    assert fmt.format_body(query="q") == "Reasoning: N/A\n\nQuery: q"


@pytest.mark.parametrize("mode", [RerankerContextMode.GLOBAL_QUERY, RerankerContextMode.BOTH])
def test_reranker_only_modes_reject_retriever_formatter(mode: RerankerContextMode):
    with pytest.raises(ValueError, match="Unsupported retriever context mode"):
        RetrieverContextFormatter(RetrieverContextConfig(mode=mode))


def test_nested_rerank_body_uses_contextual_fields():
    reasoning = RerankerContextFormatter(RerankerContextConfig(mode=RerankerContextMode.REASONING))
    global_query = RerankerContextFormatter(RerankerContextConfig(mode=RerankerContextMode.GLOBAL_QUERY))
    both = RerankerContextFormatter(RerankerContextConfig(mode=RerankerContextMode.BOTH))

    assert reasoning.format_rerank_body(query="sub-q", reasoning="r") == "#Reasoning Trace: r\n#Query: sub-q"
    assert (
        global_query.format_rerank_body(query="sub-q", global_query="Q")
        == "#Original Question (global query): Q\n#Query: sub-q"
    )
    assert (
        both.format_rerank_body(query="sub-q", reasoning="r", global_query="Q")
        == "#Original Question (global query): Q\n#Reasoning Trace: r\n#Query: sub-q"
    )
    assert reasoning.format_rerank_body(query="sub-q") == "#Reasoning Trace: Empty\n#Query: sub-q"


def test_rerank_body_field_transformer_applies_per_field():
    calls = []

    def transform(field: str, text: str) -> str:
        calls.append((field, text))
        return f"{field.upper()}[{text}]"

    fmt = RerankerContextFormatter(RerankerContextConfig(mode=RerankerContextMode.BOTH))
    out = fmt.format_rerank_body(
        query="sub-q",
        reasoning="r",
        global_query="Q",
        field_transformer=transform,
    )

    assert out == (
        "#Original Question (global query): GLOBAL_QUERY[Q]\n#Reasoning Trace: REASONING[r]\n#Query: QUERY[sub-q]"
    )
    assert calls == [("query", "sub-q"), ("reasoning", "r"), ("global_query", "Q")]


def test_rerank_body_field_transformer_detects_format_conversions():
    calls = []

    def transform(field: str, text: str) -> str:
        calls.append((field, text))
        return f"{field.upper()}[{text}]"

    fmt = RerankerContextFormatter(
        RerankerContextConfig(
            mode=RerankerContextMode.BOTH,
            body_template="G={global_query!s}\nR={reasoning!s}\nQ={query}",
        )
    )
    out = fmt.format_rerank_body(
        query="sub-q",
        reasoning="r",
        global_query="Q",
        field_transformer=transform,
    )

    assert out == "G=GLOBAL_QUERY[Q]\nR=REASONING[r]\nQ=QUERY[sub-q]"
    assert calls == [("query", "sub-q"), ("reasoning", "r"), ("global_query", "Q")]


# ---------------------------------------------------------------------------
# Custom instruction / body template overrides
# ---------------------------------------------------------------------------


def test_custom_instruction_overrides_mode_default():
    retriever_fmt = RetrieverContextFormatter(
        RetrieverContextConfig(mode=RetrieverContextMode.REASONING, instruction="custom instruct")
    )
    reranker_fmt = RerankerContextFormatter(
        RerankerContextConfig(mode=RerankerContextMode.REASONING, instruction="custom instruct")
    )
    assert retriever_fmt.resolved_instruction() == "custom instruct"
    assert reranker_fmt.resolved_rerank_instruction() == "custom instruct"


def test_custom_body_template_used_in_format_body():
    fmt = RetrieverContextFormatter(
        RetrieverContextConfig(
            mode=RetrieverContextMode.REASONING,
            body_template="[Q={query}][R={reasoning}]",
        )
    )
    assert fmt.format_body(query="q", reasoning="r") == "[Q=q][R=r]"


def test_none_mode_custom_body_template_is_rendered():
    fmt = RetrieverContextFormatter(
        RetrieverContextConfig(
            mode=RetrieverContextMode.NONE,
            body_template="custom query: {query}",
        )
    )

    assert fmt.format_body(query="q", reasoning="ignored") == "custom query: q"


def test_body_template_with_only_query_skips_context_substitution():
    # Template references no context placeholders; missing reasoning / global
    # query is therefore a no-op.
    fmt = RetrieverContextFormatter(
        RetrieverContextConfig(mode=RetrieverContextMode.REASONING, body_template="just {query}")
    )
    assert fmt.format_body(query="q") == "just q"
    assert fmt.format_body(query="q", reasoning="r") == "just q"


def test_unknown_placeholder_raises_value_error():
    with pytest.raises(ValueError, match="Unsupported retriever context placeholder"):
        RetrieverContextFormatter(
            RetrieverContextConfig(mode=RetrieverContextMode.REASONING, body_template="{query} {unknown}")
        )


def test_reranker_unknown_placeholder_raises_value_error():
    with pytest.raises(ValueError, match="Unsupported reranker context placeholder"):
        RerankerContextFormatter(
            RerankerContextConfig(mode=RerankerContextMode.REASONING, body_template="{query} {unknown}")
        )


# ---------------------------------------------------------------------------
# Ambient ContextVars (helpers + scoped bindings)
# ---------------------------------------------------------------------------


def test_helpers_return_none_when_unset():
    assert get_current_reasoning() is None
    assert get_current_global_query() is None


def test_scoped_bindings_round_trip():
    assert get_current_reasoning() is None
    with bind_reasoning("r1"):
        assert get_current_reasoning() == "r1"
        with bind_global_query("Q1"):
            assert get_current_global_query() == "Q1"
            with bind_reasoning("r2"):
                assert get_current_reasoning() == "r2"
            assert get_current_reasoning() == "r1"
        assert get_current_global_query() is None
    assert get_current_reasoning() is None


def test_ambient_context_isolated_per_asyncio_task():
    """Each asyncio task gets its own ContextVar copy.

    This is the property that lets concurrent agent runs (one per query in
    ``num_concurrent`` loops) share the module-level helpers without leaking
    one query's reasoning into another's retrieve call.
    """

    async def main() -> tuple[str | None, str | None]:
        async def worker(label: str) -> str | None:
            with bind_reasoning(label):
                await asyncio.sleep(0)
                return get_current_reasoning()

        a, b = await asyncio.gather(worker("A"), worker("B"))
        return a, b

    a, b = asyncio.run(main())
    assert {a, b} == {"A", "B"}
    # Outer scope is unaffected by either task's binding.
    assert get_current_reasoning() is None


# ---------------------------------------------------------------------------
# extract_reasoning_from_message
# ---------------------------------------------------------------------------


def test_extract_returns_none_for_empty_message():
    msg = types.SimpleNamespace(content=None)
    assert extract_reasoning_from_message(msg) is None
    assert extract_reasoning_from_message(None) is None


def test_extract_handles_reasoning_content():
    msg = types.SimpleNamespace(content="visible", reasoning_content="hidden thoughts here")
    assert extract_reasoning_from_message(msg) == "hidden thoughts here"


def test_extract_handles_anthropic_thinking_blocks():
    msg = types.SimpleNamespace(
        content="text",
        thinking_blocks=[
            {"type": "thinking", "thinking": "first thought"},
            {"type": "thinking", "thinking": "second thought"},
        ],
    )
    assert extract_reasoning_from_message(msg) == "first thought\nsecond thought"


def test_extract_handles_inline_think_tags_and_picks_last_block():
    msg = types.SimpleNamespace(content="<think>old</think> middle <think>new and final</think>")
    assert extract_reasoning_from_message(msg) == "new and final"


def test_extract_prefers_reasoning_content_over_inline_think_tags():
    msg = types.SimpleNamespace(
        content="<think>ignored</think>",
        reasoning_content="winning channel",
    )
    assert extract_reasoning_from_message(msg) == "winning channel"


def test_extract_treats_blank_strings_as_missing():
    msg = types.SimpleNamespace(content="just text", reasoning_content="   ")
    assert extract_reasoning_from_message(msg) is None
