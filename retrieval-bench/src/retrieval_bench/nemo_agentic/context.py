# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Reasoning- and global-query-aware retrieval/reranking context for the
agentic pipeline.

This module is the single source of truth for the optional retrieval and
reranking context surfaces used by the ``RetrieveTool`` wrapper in
:mod:`retrieval_bench.pipelines.agentic`, the dense retriever singleton, and
Qwen reranker prompts. Retriever and reranker context intentionally use
different mode/config types: retrievers support only ``none`` and
``reasoning``; rerankers support ``none``, ``reasoning``, ``global_query``,
and ``both``.

The agent loop publishes the per-turn reasoning trace (``tau_t``) and the
per-query global question (``Q``) into module-level :class:`contextvars.ContextVar`
slots. The ``RetrieveTool`` wrapper -- whose LLM-facing signature stays
unchanged -- reads those slots via the :func:`get_current_reasoning` and
:func:`get_current_global_query` helpers and forwards the values as
``**kwargs`` to the actual retriever function. The retriever singleton
materializes the augmented body using a preconfigured
:class:`RetrieverContextFormatter` and the existing
``Instruct: ... Query: ...`` encoder template. Rerankers use a separate
:class:`RerankerContextFormatter` because they support global-query context
surfaces that retrievers intentionally reject.

Layout::

  Agent.run_for_input  -- bind_global_query(Q) ----+
  Agent.next_step      -- set_current_reasoning(t) +-> ContextVars
                                                   |
  RetrieveTool._acall  -- get_current_reasoning()  |
                       -- get_current_global_query +<- (helpers)
                       -- forwards as **kwargs ----.
                                                    \
  HfDenseSingletonRetriever.retrieve(query, **kwargs)-> RetrieverContextFormatter.format_body
                                                       -> encoder
"""

from __future__ import annotations

import contextvars
import dataclasses
import string
from contextlib import contextmanager
from enum import Enum
from typing import Callable, Iterator, Literal, Optional

# ---------------------------------------------------------------------------
# Modes, config, defaults
# ---------------------------------------------------------------------------


def _mode_value(value: object) -> str:
    if isinstance(value, Enum):
        raw = value.value
    else:
        raw = value
    return str(raw or "none").strip().lower().replace("-", "_")


class RetrieverContextMode(str, Enum):
    """How retrieval context augments the issued query.

    Retriever entry points support only ``NONE`` and ``REASONING``. Global
    query and combined-context surfaces are deliberately reranker-only so
    retrieval baselines can be paired with any reranker context mode.
    """

    NONE = "none"
    REASONING = "reasoning"

    @classmethod
    def parse(cls, value: "str | RetrieverContextMode") -> "RetrieverContextMode":
        if isinstance(value, RetrieverContextMode):
            return value
        v = _mode_value(value)
        try:
            return cls(v)
        except ValueError as e:
            raise ValueError(
                f"Unknown retriever context mode {value!r}; must be one of: {', '.join(m.value for m in cls)}"
            ) from e


class RerankerContextMode(str, Enum):
    """How reranker context augments the issued query."""

    NONE = "none"
    REASONING = "reasoning"
    GLOBAL_QUERY = "global_query"
    BOTH = "both"

    @classmethod
    def parse(cls, value: "str | RerankerContextMode") -> "RerankerContextMode":
        if isinstance(value, RerankerContextMode):
            return value
        v = _mode_value(value)
        try:
            return cls(v)
        except ValueError as e:
            raise ValueError(
                f"Unknown reranker context mode {value!r}; must be one of: {', '.join(m.value for m in cls)}"
            ) from e


_DEFAULT_RETRIEVER_INSTRUCTIONS: dict[RetrieverContextMode, str] = {
    RetrieverContextMode.NONE: ("Given a web search query, retrieve relevant passages that answer the query"),
    RetrieverContextMode.REASONING: (
        "Given a web search query and the user's reasoning trace that motivated the "
        "query, retrieve relevant passages that answer the query in light of the "
        "reasoning context"
    ),
}


# Reranker defaults are mode-specific because the context-aware reranker was
# trained with these instructions.
_DEFAULT_RERANK_INSTRUCTIONS: dict[RerankerContextMode, str] = {
    RerankerContextMode.NONE: ("Given a web search query, retrieve relevant passages that answer the query"),
    RerankerContextMode.REASONING: (
        "Given a user generated web search query and the user's reasoning trace that "
        "motivated the query (when available), retrieve relevant passages that answer "
        "the query in light of the reasoning context"
    ),
    RerankerContextMode.GLOBAL_QUERY: (
        "Given a user generated query issued during an iterative research session and "
        "the original question (global query) that motivated the session, retrieve "
        "relevant passages that answer the query in light of the original question"
    ),
    RerankerContextMode.BOTH: (
        "Given a user generated query, the original question (global query), and the "
        "user's reasoning trace (when available) that motivated the query, retrieve "
        "relevant passages that answer the query in light of the original question and "
        "reasoning context"
    ),
}


# Default retriever body templates. ``{query}`` is the issued query and is
# always required. Retriever context supports only NONE and REASONING.
_DEFAULT_RETRIEVER_BODY_TEMPLATES: dict[RetrieverContextMode, str] = {
    RetrieverContextMode.NONE: "{query}",
    RetrieverContextMode.REASONING: "Reasoning: {reasoning}\n\nQuery: {query}",
}


_DEFAULT_RERANK_BODY_TEMPLATES: dict[RerankerContextMode, str] = {
    RerankerContextMode.NONE: "{query}",
    RerankerContextMode.REASONING: "#Reasoning Trace: {reasoning}\n#Query: {query}",
    RerankerContextMode.GLOBAL_QUERY: ("#Original Question (global query): {global_query}\n#Query: {query}"),
    RerankerContextMode.BOTH: (
        "#Original Question (global query): {global_query}\n#Reasoning Trace: {reasoning}\n#Query: {query}"
    ),
}


EmptyReasoningPolicy = Literal["substitute", "skip"]
_TEMPLATE_FORMATTER = string.Formatter()
_QUERY_TEMPLATE_FIELDS = frozenset({"query"})
_REASONING_TEMPLATE_FIELDS = frozenset({"query", "reasoning"})
_GLOBAL_QUERY_TEMPLATE_FIELDS = frozenset({"query", "global_query"})
_BOTH_TEMPLATE_FIELDS = frozenset({"query", "reasoning", "global_query"})
_TEMPLATE_FIELD_ORDER = ("query", "reasoning", "global_query")


@dataclasses.dataclass(frozen=True)
class RetrieverContextConfig:
    """User-facing knobs for retriever context augmentation.

    All fields are optional; ``mode=NONE`` (the default) yields baseline
    behavior that is byte-for-byte identical to the pre-existing pipeline.
    """

    mode: RetrieverContextMode = RetrieverContextMode.NONE
    instruction: Optional[str] = None
    body_template: Optional[str] = None
    empty_reasoning_policy: EmptyReasoningPolicy = "substitute"
    empty_reasoning_placeholder: str = "Empty"

    def __post_init__(self) -> None:
        if self.empty_reasoning_policy not in ("substitute", "skip"):
            raise ValueError(
                f"empty_reasoning_policy must be 'substitute' or 'skip', got {self.empty_reasoning_policy!r}"
            )
        mode = parse_retriever_context_mode(self.mode)
        if mode is not self.mode:
            object.__setattr__(self, "mode", mode)


@dataclasses.dataclass(frozen=True)
class RerankerContextConfig:
    """User-facing knobs for reranker context augmentation."""

    mode: RerankerContextMode = RerankerContextMode.NONE
    instruction: Optional[str] = None
    body_template: Optional[str] = None
    empty_reasoning_policy: EmptyReasoningPolicy = "substitute"
    empty_reasoning_placeholder: str = "Empty"
    empty_global_query_placeholder: str = ""

    def __post_init__(self) -> None:
        if self.empty_reasoning_policy not in ("substitute", "skip"):
            raise ValueError(
                f"empty_reasoning_policy must be 'substitute' or 'skip', got {self.empty_reasoning_policy!r}"
            )
        mode = RerankerContextMode.parse(self.mode)
        if mode is not self.mode:
            object.__setattr__(self, "mode", mode)


def default_instruction(mode: RetrieverContextMode) -> str:
    return _DEFAULT_RETRIEVER_INSTRUCTIONS[parse_retriever_context_mode(mode)]


def parse_retriever_context_mode(
    mode: "str | RetrieverContextMode | RerankerContextMode",
) -> RetrieverContextMode:
    raw = _mode_value(mode)
    try:
        return RetrieverContextMode(raw)
    except ValueError as e:
        if raw in {RerankerContextMode.GLOBAL_QUERY.value, RerankerContextMode.BOTH.value}:
            raise ValueError(f"Unsupported retriever context mode {raw!r}; must be one of: none, reasoning") from e
        raise ValueError(f"Unknown retriever context mode {mode!r}; must be one of: none, reasoning") from e


def validate_retriever_context_config(cfg: RetrieverContextConfig) -> RetrieverContextConfig:
    mode = parse_retriever_context_mode(cfg.mode)
    _validate_template_fields_for_mode(
        surface="retriever",
        mode=mode,
        body_template=cfg.body_template,
    )
    return cfg


def validate_reranker_context_config(cfg: RerankerContextConfig) -> RerankerContextConfig:
    mode = RerankerContextMode.parse(cfg.mode)
    _validate_template_fields_for_mode(
        surface="reranker",
        mode=mode,
        body_template=cfg.body_template,
    )
    return cfg


def default_rerank_instruction(mode: RerankerContextMode) -> str:
    return _DEFAULT_RERANK_INSTRUCTIONS[RerankerContextMode.parse(mode)]


def default_body_template(mode: RetrieverContextMode) -> str:
    return _DEFAULT_RETRIEVER_BODY_TEMPLATES[parse_retriever_context_mode(mode)]


def default_rerank_body_template(mode: RerankerContextMode) -> str:
    return _DEFAULT_RERANK_BODY_TEMPLATES[RerankerContextMode.parse(mode)]


def _template_field_roots(template: str) -> set[str]:
    """Return root replacement-field names used by a format template.

    ``string.Formatter`` handles escaped braces and format conversions, so
    ``{global_query!s}`` and ``{global_query:>10}`` are treated as the same
    logical ``global_query`` field while ``{{global_query}}`` is ignored.
    """
    roots: set[str] = set()

    def collect(format_string: str) -> None:
        for _, field_name, format_spec, _ in _TEMPLATE_FORMATTER.parse(format_string):
            if field_name:
                root = field_name.split(".", 1)[0].split("[", 1)[0]
                if root:
                    roots.add(root)
            if format_spec and "{" in format_spec:
                collect(format_spec)

    collect(template)
    return roots


def _allowed_template_fields_for_mode(
    mode: "RetrieverContextMode | RerankerContextMode",
) -> frozenset[str]:
    if isinstance(mode, RetrieverContextMode):
        if mode is RetrieverContextMode.NONE:
            return _QUERY_TEMPLATE_FIELDS
        if mode is RetrieverContextMode.REASONING:
            return _REASONING_TEMPLATE_FIELDS
    elif isinstance(mode, RerankerContextMode):
        if mode is RerankerContextMode.NONE:
            return _QUERY_TEMPLATE_FIELDS
        if mode is RerankerContextMode.REASONING:
            return _REASONING_TEMPLATE_FIELDS
        if mode is RerankerContextMode.GLOBAL_QUERY:
            return _GLOBAL_QUERY_TEMPLATE_FIELDS
        if mode is RerankerContextMode.BOTH:
            return _BOTH_TEMPLATE_FIELDS
    raise TypeError(f"Unknown context mode type {type(mode).__name__}: {mode!r}")


def _format_placeholders(fields: "set[str] | frozenset[str]") -> str:
    ordered = [name for name in _TEMPLATE_FIELD_ORDER if name in fields]
    ordered.extend(sorted(set(fields) - set(_TEMPLATE_FIELD_ORDER)))
    return ", ".join(f"{{{name}}}" for name in ordered)


def _validate_template_fields_for_mode(
    *,
    surface: str,
    mode: "RetrieverContextMode | RerankerContextMode",
    body_template: Optional[str],
) -> None:
    if body_template is None:
        return
    allowed = _allowed_template_fields_for_mode(mode)
    used = _template_field_roots(body_template)
    unsupported = used - allowed
    if unsupported:
        raise ValueError(
            f"Unsupported {surface} context placeholder(s) {_format_placeholders(unsupported)} "
            f"for mode {mode.value!r}; {surface} context mode {mode.value!r} "
            f"supports only {_format_placeholders(allowed)}"
        )


# ---------------------------------------------------------------------------
# Formatters
# ---------------------------------------------------------------------------


def _render_context_template(
    cfg: "RetrieverContextConfig | RerankerContextConfig",
    template: str,
    *,
    query: str,
    reasoning: Optional[str] = None,
    global_query: Optional[str] = None,
    field_transformer: Optional[Callable[[str, str], str]] = None,
) -> str:
    query_val = str(query)
    reasoning_val = (reasoning or "").strip() if reasoning is not None else ""
    global_query_val = (global_query or "").strip() if global_query is not None else ""

    template_fields = _template_field_roots(template)
    needs_reasoning = "reasoning" in template_fields
    needs_global = "global_query" in template_fields

    if needs_reasoning and not reasoning_val:
        if cfg.empty_reasoning_policy == "skip":
            return query_val
        reasoning_val = cfg.empty_reasoning_placeholder

    if needs_global and not global_query_val:
        global_query_val = getattr(cfg, "empty_global_query_placeholder", "")

    if field_transformer is not None:
        query_val = field_transformer("query", query_val)
        if needs_reasoning and reasoning_val:
            reasoning_val = field_transformer("reasoning", reasoning_val)
        if needs_global and global_query_val:
            global_query_val = field_transformer("global_query", global_query_val)

    try:
        return template.format(
            query=query_val,
            reasoning=reasoning_val,
            global_query=global_query_val,
        )
    except KeyError as e:
        raise ValueError(
            f"Unknown placeholder {e!s} in context body_template; "
            "supported placeholders are {query}, {reasoning}, {global_query}"
        ) from e


class RetrieverContextFormatter:
    """Materializes the retriever encoder body from retriever context config.

    The formatter is stateless beyond the configuration; it does no I/O and
    is safe to share across threads / tasks. Callers construct it once at
    init time and call :meth:`format_body` on every retrieve.
    """

    __slots__ = ("_cfg", "_template")

    def __init__(self, cfg: RetrieverContextConfig) -> None:
        self._cfg = validate_retriever_context_config(cfg)
        self._template = cfg.body_template
        if self._template is None:
            self._template = default_body_template(cfg.mode)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    @property
    def config(self) -> RetrieverContextConfig:
        return self._cfg

    @property
    def mode(self) -> RetrieverContextMode:
        return self._cfg.mode

    def resolved_instruction(self) -> str:
        """Return the user-overridden retriever instruction or stable default."""
        if self._cfg.instruction is not None:
            return self._cfg.instruction
        return default_instruction(self._cfg.mode)

    def format_body(
        self,
        *,
        query: str,
        reasoning: Optional[str] = None,
    ) -> str:
        """Build the encoder ``Query:`` body for one retrieval call.

        - ``mode=NONE``: renders the configured query-only template.
        - ``mode=REASONING`` with missing reasoning:
            * policy=substitute: substitute :attr:`empty_reasoning_placeholder`
            * policy=skip: return just ``query`` (degrades to baseline for this turn)
        """
        if self._template is None:
            raise ValueError(f"Missing retriever context body template for mode {self._cfg.mode.value!r}")
        return _render_context_template(
            self._cfg,
            self._template,
            query=query,
            reasoning=reasoning,
        )


class RerankerContextFormatter:
    """Materializes the reranker ``<Query>:`` body from reranker context config."""

    __slots__ = ("_cfg", "_template")

    def __init__(self, cfg: RerankerContextConfig) -> None:
        self._cfg = validate_reranker_context_config(cfg)
        self._template = self._cfg.body_template
        if self._template is None:
            self._template = default_rerank_body_template(self._cfg.mode)

    @property
    def config(self) -> RerankerContextConfig:
        return self._cfg

    @property
    def mode(self) -> RerankerContextMode:
        return self._cfg.mode

    def resolved_rerank_instruction(self) -> str:
        """Return the user-overridden instruction or the reranker mode default."""
        if self._cfg.instruction is not None:
            return self._cfg.instruction
        return default_rerank_instruction(self._cfg.mode)

    def format_rerank_body(
        self,
        *,
        query: str,
        reasoning: Optional[str] = None,
        global_query: Optional[str] = None,
        field_transformer: Optional[Callable[[str, str], str]] = None,
    ) -> str:
        """Build the reranker query/body surface for one call."""
        if self._cfg.mode is RerankerContextMode.NONE:
            field_transformer = None
        return _render_context_template(
            self._cfg,
            self._template,
            query=query,
            reasoning=reasoning,
            global_query=global_query,
            field_transformer=field_transformer,
        )


# ---------------------------------------------------------------------------
# Ambient context (ContextVar-based)
# ---------------------------------------------------------------------------
#
# These mirror the existing ``_CURRENT_QUERY_ID`` ContextVar used by
# ``pipelines/agentic.py`` for usage tracking. Each agent task gets its own
# scoped values automatically (Python ``contextvars`` are per-task in
# ``asyncio``).


_CURRENT_REASONING: "contextvars.ContextVar[Optional[str]]" = contextvars.ContextVar(
    "nemo_agentic_current_reasoning",
    default=None,
)
_CURRENT_GLOBAL_QUERY: "contextvars.ContextVar[Optional[str]]" = contextvars.ContextVar(
    "nemo_agentic_current_global_query",
    default=None,
)


def get_current_reasoning() -> Optional[str]:
    """Helper: read the ambient per-turn reasoning trace, or ``None``.

    Called from inside the LLM-facing tool wrapper to fetch the agent's
    chain-of-thought without changing the tool's signature.
    """
    return _CURRENT_REASONING.get()


def get_current_global_query() -> Optional[str]:
    """Helper: read the ambient per-query global research question, or ``None``."""
    return _CURRENT_GLOBAL_QUERY.get()


def set_current_reasoning(value: Optional[str]) -> "contextvars.Token[Optional[str]]":
    """Set the ambient reasoning value. Returns a token for :func:`reset_reasoning`."""
    return _CURRENT_REASONING.set(value)


def set_current_global_query(
    value: Optional[str],
) -> "contextvars.Token[Optional[str]]":
    """Set the ambient global-query value. Returns a token for :func:`reset_global_query`."""
    return _CURRENT_GLOBAL_QUERY.set(value)


def reset_reasoning(token: "contextvars.Token[Optional[str]]") -> None:
    _CURRENT_REASONING.reset(token)


def reset_global_query(token: "contextvars.Token[Optional[str]]") -> None:
    _CURRENT_GLOBAL_QUERY.reset(token)


@contextmanager
def bind_reasoning(value: Optional[str]) -> Iterator[None]:
    """Scoped binding for the ambient reasoning value."""
    tok = _CURRENT_REASONING.set(value)
    try:
        yield
    finally:
        _CURRENT_REASONING.reset(tok)


@contextmanager
def bind_global_query(value: Optional[str]) -> Iterator[None]:
    """Scoped binding for the ambient global-query value."""
    tok = _CURRENT_GLOBAL_QUERY.set(value)
    try:
        yield
    finally:
        _CURRENT_GLOBAL_QUERY.reset(tok)


# ---------------------------------------------------------------------------
# Reasoning extraction from LiteLLM responses
# ---------------------------------------------------------------------------


def extract_reasoning_from_message(message: object) -> Optional[str]:
    """Best-effort extraction of the per-turn reasoning trace.

    Handles three exposure shapes observed across LiteLLM providers:

    1. ``message.reasoning_content`` (gpt-oss via NIM, GLM, DeepSeek-R1)
    2. ``message.thinking_blocks`` (Anthropic extended thinking)
    3. Inline ``<think>...</think>`` blocks in ``message.content``
       (Tongyi-DeepResearch and similar ReAct-style agents)

    Returns ``None`` when no reasoning channel is populated.
    """
    if message is None:
        return None

    reasoning_content = _coerce_str(getattr(message, "reasoning_content", None))
    if reasoning_content:
        return reasoning_content

    thinking_blocks = getattr(message, "thinking_blocks", None)
    if thinking_blocks:
        parts: list[str] = []
        for block in thinking_blocks:
            if isinstance(block, dict):
                if block.get("type") == "thinking":
                    text = block.get("thinking") or block.get("text") or ""
                else:
                    text = block.get("thinking") or block.get("text") or ""
            else:
                text = getattr(block, "thinking", None) or getattr(block, "text", None) or ""
            if text:
                parts.append(str(text).strip())
        if parts:
            return "\n".join(parts)

    content = getattr(message, "content", None)
    if isinstance(content, str) and "<think>" in content and "</think>" in content:
        # Capture the last <think>...</think> block; if multiple are present
        # the final one reflects the LLM's most recent reasoning state.
        import re

        matches = re.findall(r"<think>(.*?)</think>", content, flags=re.DOTALL)
        if matches:
            tail = matches[-1].strip()
            if tail:
                return tail

    return None


def _coerce_str(value: object) -> Optional[str]:
    if value is None:
        return None
    if isinstance(value, str):
        v = value.strip()
        return v if v else None
    try:
        v = str(value).strip()
        return v if v else None
    except Exception:
        return None


__all__ = [
    "EmptyReasoningPolicy",
    "RetrieverContextMode",
    "RerankerContextMode",
    "RetrieverContextConfig",
    "RerankerContextConfig",
    "RetrieverContextFormatter",
    "RerankerContextFormatter",
    "default_instruction",
    "default_rerank_instruction",
    "parse_retriever_context_mode",
    "validate_reranker_context_config",
    "validate_retriever_context_config",
    "default_body_template",
    "default_rerank_body_template",
    "get_current_reasoning",
    "get_current_global_query",
    "set_current_reasoning",
    "set_current_global_query",
    "reset_reasoning",
    "reset_global_query",
    "bind_reasoning",
    "bind_global_query",
    "extract_reasoning_from_message",
]
