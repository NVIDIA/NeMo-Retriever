# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Implements a class and related utilities to make LLM API calls."""

import asyncio
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Union
from uuid import uuid4

import aiofiles
import litellm
from litellm.exceptions import BadRequestError, ContentPolicyViolationError, ContextWindowExceededError
from litellm.types.utils import ModelResponse

from .configs import LLMConfig
from .logging_utils import get_logger_with_config

logger, _ = get_logger_with_config()

LLM_ERROR_PREFIX = "LLMError:"

# Reduce noisy provider/help banners on handled API errors.
if hasattr(litellm, "suppress_debug_info"):
    litellm.suppress_debug_info = True


def _patch_litellm_nvidia_nim_cache_passthrough() -> bool:
    """Stop LiteLLM's ``nvidia_nim`` provider from stripping ``cache_control``.

    LiteLLM's ``OpenAIGPTConfig.(async_)transform_request`` calls
    ``remove_cache_control_flag_from_messages_and_tools`` on every outgoing
    request, which iterates over ``messages`` and ``tools`` and deletes any
    ``cache_control`` field via ``filter_value_from_dict``. Because
    ``NvidiaNimConfig`` extends ``OpenAIGPTConfig`` without overriding that
    method, every Anthropic-style cache-control marker is silently scrubbed
    before the request leaves the process. NIM itself relays the markers to
    upstream Anthropic-compatible backends when they are present.

    The Databricks provider has the same problem and ships an explicit
    no-op override (see
    ``litellm/llms/databricks/chat/transformation.py`` 270-283 with the
    comment "Override the parent class method to preserve cache_control...").
    We mirror that fix locally by replacing the method with a no-op on the
    NIM config class at module import time.

    Disable by exporting ``RB_PATCH_LITELLM_CACHE_CONTROL=0`` (e.g. to A/B
    against an upstream LiteLLM release that ships this fix natively).

    Returns ``True`` if the patch was applied this call, ``False`` otherwise
    (e.g. disabled via env, already applied, or the import failed on an
    incompatible LiteLLM version).
    """
    if os.environ.get("RB_PATCH_LITELLM_CACHE_CONTROL", "1").lower() in ("0", "false", "no", "off"):
        logger.info("RB_PATCH_LITELLM_CACHE_CONTROL=0 — skipping cache_control passthrough patch.")
        return False

    try:
        from litellm.llms.nvidia_nim.chat.transformation import NvidiaNimConfig
    except Exception as e:  # pragma: no cover - depends on installed litellm
        logger.warning(
            "Could not import NvidiaNimConfig to patch cache_control passthrough: %s. "
            "Anthropic prompt caching may be silently disabled for nvidia_nim/* models.",
            e,
        )
        return False

    if getattr(NvidiaNimConfig, "_rb_cache_control_patched", False):
        return False

    def _noop_remove_cache_control_flag(self, model, messages, tools=None):
        # Same signature as OpenAIGPTConfig.remove_cache_control_flag_from_messages_and_tools
        # but a no-op so cache_control survives all the way to NIM.
        return messages, tools

    NvidiaNimConfig.remove_cache_control_flag_from_messages_and_tools = (  # type: ignore[assignment]
        _noop_remove_cache_control_flag
    )
    NvidiaNimConfig._rb_cache_control_patched = True  # type: ignore[attr-defined]
    logger.info(
        "Patched litellm NvidiaNimConfig.remove_cache_control_flag_from_messages_and_tools "
        "to no-op so Anthropic cache_control markers reach NIM (set "
        "RB_PATCH_LITELLM_CACHE_CONTROL=0 to disable)."
    )
    return True


_patch_litellm_nvidia_nim_cache_passthrough()


def is_error(response: Any) -> bool:
    """Return True if the response from the LLM handler is an error string."""
    return isinstance(response, str) and response.startswith(LLM_ERROR_PREFIX)


_TAGGABLE_BLOCK_TYPES = frozenset({"text", "tool_result", "tool_use", "image", "document"})
_SENSITIVE_LOG_KEYS = frozenset({"api_key", "headers", "extra_headers", "authorization"})


def _sanitize_request_kwargs_for_log(request_kwargs: Dict[str, Any]) -> Dict[str, Any]:
    """Return a shallow copy of request kwargs with sensitive keys stripped."""
    return {k: v for k, v in request_kwargs.items() if str(k).lower() not in _SENSITIVE_LOG_KEYS}


def _block_has_cache_control(block: Any) -> bool:
    """True if ``block`` is a dict carrying an Anthropic ``cache_control`` marker."""
    return isinstance(block, dict) and isinstance(block.get("cache_control"), dict)


def _is_text_block(block: Any) -> bool:
    return isinstance(block, dict) and block.get("type") == "text"


def _is_taggable_block(block: Any) -> bool:
    """True if ``block`` is a content block that Anthropic accepts a marker on."""
    return isinstance(block, dict) and block.get("type") in _TAGGABLE_BLOCK_TYPES


def _find_last_markable_msg_idx(messages: List[Dict[str, Any]]) -> Optional[int]:
    """Return the index of the most-recent message we can safely add a marker to.

    Returns ``None`` when either no message is markable OR the most-recent
    markable message already carries a deliberate ``cache_control`` marker
    (see :meth:`LLM._with_last_message_cache_control_marker` for the dedup
    rationale).
    """
    for i in range(len(messages) - 1, -1, -1):
        msg = messages[i]
        if not isinstance(msg, dict):
            continue
        content = msg.get("content")
        if isinstance(content, str):
            if content.strip() == "":
                # Empty assistant tool-call turn: skip, look further back.
                continue
            return i  # plain-string content cannot carry a pre-existing marker
        if isinstance(content, list) and any(_is_taggable_block(p) for p in content):
            if any(_block_has_cache_control(p) for p in content):
                return None  # caller already marked this message; preserve their intent
            return i
    return None


def _apply_cache_control_to_last_block(message: Dict[str, Any], cache_control: Dict[str, Any]) -> Dict[str, Any]:
    """Return a copy of ``message`` with ``cache_control`` on its last taggable block.

    Handles both content shapes:
    - ``content: str``: wrap into a single-block text list carrying the marker.
    - ``content: [blocks]``: copy the list, attach the marker to the last
      taggable block (text / tool_result / tool_use / image / document); leave
      the rest untouched. If no taggable block exists the message is returned
      verbatim.
    """
    out = dict(message)
    content = out.get("content")
    cc = dict(cache_control)
    if isinstance(content, str):
        out["content"] = [{"type": "text", "text": content, "cache_control": cc}]
        return out
    if not isinstance(content, list):
        return out
    last_taggable_idx = max((j for j, p in enumerate(content) if _is_taggable_block(p)), default=-1)
    if last_taggable_idx < 0:
        return out
    new_content: List[Any] = []
    for j, part in enumerate(content):
        if j == last_taggable_idx and isinstance(part, dict):
            marked = dict(part)
            marked["cache_control"] = cc
            new_content.append(marked)
        else:
            new_content.append(part)
    out["content"] = new_content
    return out


def normalize_messages_for_api(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Normalize message content from list-of-content-blocks to plain strings.

    Some OpenAI-compatible endpoints only accept string content for certain roles.
    This converts text-only `content` lists (e.g., [{"type":"text","text":"..."}])
    into a plain string. Messages with non-text blocks (e.g., image_url) are left as-is.
    Block-level metadata is discarded when a text-only list is collapsed, so
    callers that depend on per-block markers should keep the original shape.
    """

    normalized: List[Dict[str, Any]] = []
    for msg in messages:
        msg = dict(msg)
        content = msg.get("content")
        if isinstance(content, list):
            text_parts: List[str] = []
            all_text = True
            for item in content:
                if isinstance(item, dict) and item.get("type") == "text":
                    text_parts.append(str(item.get("text", "")))
                else:
                    all_text = False
                    break
            if all_text:
                if len(text_parts) == 0:
                    msg["content"] = None
                elif len(text_parts) == 1:
                    msg["content"] = text_parts[0]
                else:
                    msg["content"] = "\n".join(text_parts)
        normalized.append(msg)
    return normalized


def write_json(obj: Any, log_dir: Union[str, Path], filename: Union[str, Path]):
    """Write an object to a json file."""
    if log_dir is None:
        return
    path = Path(log_dir, filename)
    path.parent.mkdir(exist_ok=True, parents=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


async def awrite_json(obj: Any, log_dir: Union[str, Path], filename: Union[str, Path]):
    """Write an object to a json file async."""
    if log_dir is None:
        return
    path = Path(log_dir, filename)
    path.parent.mkdir(exist_ok=True, parents=True)
    async with aiofiles.open(path.as_posix(), "w") as f:
        await f.write(json.dumps(obj, indent=2))


async def make_acall_with_ratelimit_pause(*args: Any, **kwargs: Any):
    """Make an LLM call and pause on ratelimits (fixed 60s, max 3 attempts)."""
    i = 0
    while True:
        try:
            return await litellm.acompletion(*args, **kwargs)
        except litellm.RateLimitError:
            if i > 2:
                raise
            logger.info(f"Rate Limit. Sleep for a min (i={i}).")
            await asyncio.sleep(60)
            i += 1


class LLM:
    def __init__(self, llm_config: LLMConfig) -> None:
        """LLM client to make calls to chat completion endpoint via LiteLLM."""
        self.config = llm_config
        self._cache_control_message_marker: Optional[Dict[str, Any]] = None

        self.completion_kwargs = dict(
            model=self.config.model,
            tool_choice=self.config.tool_choice,
            base_url=self.config.base_url,
            api_version=self.config.api_version,
            num_retries=self.config.num_retries,
            max_completion_tokens=self.config.max_completion_tokens,
        )
        if self.config.drop_params:
            self.completion_kwargs["drop_params"] = self.config.drop_params
        if self.config.allowed_openai_params is not None and len(self.config.allowed_openai_params) != 0:
            self.completion_kwargs["allowed_openai_params"] = self.config.allowed_openai_params
        supported_params = None
        get_supported_openai_params = getattr(litellm, "get_supported_openai_params", None)
        if callable(get_supported_openai_params):
            try:
                supported_params = get_supported_openai_params(model=self.config.model)
            except Exception:
                supported_params = None

        def _param_supported(name: str) -> bool:
            return isinstance(supported_params, list) and name in supported_params

        def _set_param_or_extra_body(name: str, value: Any) -> None:
            if value is None:
                return
            if _param_supported(name):
                self.completion_kwargs[name] = value
                return
            # Some OpenAI-compatible endpoints only accept provider-specific
            # parameters via `extra_body`; keep top-level kwargs clean.
            extra_body = self.completion_kwargs.get("extra_body")
            if not isinstance(extra_body, dict):
                extra_body = {}
            extra_body[name] = value
            self.completion_kwargs["extra_body"] = extra_body
            logger.info("Forwarding `%s` via extra_body for model=%s.", name, self.config.model)

        model_lower = str(self.config.model).lower()
        use_anthropic_message_cache_markers = "anthropic" in model_lower

        # ``reasoning_effort`` must go through the same supported/extra_body
        # router as ``thinking`` / ``cache_control``. Concretely, LiteLLM
        # 1.85's ``nvidia_nim.get_supported_openai_params`` is a static list
        # last refreshed 2024-07 (long before reasoning_effort existed) and
        # does NOT include it; with ``drop_params=True`` (our production
        # default) LiteLLM silently strips it before the wire. Confirmed
        # empirically: ``litellm.utils.get_optional_params(...,
        # reasoning_effort='high', drop_params=True)`` returns ``{}`` for
        # ``nvidia_nim/...``. Routing via ``extra_body`` survives because
        # LiteLLM passes ``extra_body`` keys through opaquely.
        if isinstance(self.config.reasoning_effort, str) and self.config.reasoning_effort.strip():
            _set_param_or_extra_body("reasoning_effort", self.config.reasoning_effort.strip())

        if isinstance(self.config.thinking, dict) and len(self.config.thinking) != 0:
            _set_param_or_extra_body("thinking", dict(self.config.thinking))
        if isinstance(self.config.cache_control, dict) and len(self.config.cache_control) != 0:
            effective_cache_control = dict(self.config.cache_control)
            if use_anthropic_message_cache_markers:
                # Anthropic prompt caching is exclusively driven by `cache_control`
                # markers on content blocks (system/messages/tools). There is no
                # top-level `cache_control` API field. Sending one via extra_body
                # causes upstream Anthropic-compatible routes to return 400 with
                # "request did not allow prompt caching".
                self._cache_control_message_marker = dict(effective_cache_control)
                logger.info(
                    "Applying `cache_control` as message-block marker for model=%s (no request-level cache_control).",
                    self.config.model,
                )
            else:
                _set_param_or_extra_body("cache_control", effective_cache_control)
        if isinstance(self.config.prompt_cache_key, str) and self.config.prompt_cache_key.strip():
            if use_anthropic_message_cache_markers:
                logger.warning(
                    "Ignoring `prompt_cache_key` for anthropic model=%s; using cache_control markers instead.",
                    self.config.model,
                )
            else:
                _set_param_or_extra_body("prompt_cache_key", self.config.prompt_cache_key.strip())
        if isinstance(self.config.prompt_cache_retention, str) and self.config.prompt_cache_retention.strip():
            if use_anthropic_message_cache_markers:
                logger.warning(
                    "Ignoring `prompt_cache_retention` for anthropic model=%s; use cache_control ttl instead.",
                    self.config.model,
                )
            else:
                _set_param_or_extra_body("prompt_cache_retention", self.config.prompt_cache_retention.strip())
        self._api_key: Optional[str] = None
        if self.config.api_key is not None:
            api_key_str = self.config.api_key.strip()
            if api_key_str.startswith("os.environ/"):
                self._api_key = os.environ[api_key_str.removeprefix("os.environ/")]
            else:
                self._api_key = self.config.api_key

    async def log_extra_data_log_dir(
        self,
        subdir: Optional[str] = None,
        info: Optional[Any] = None,
        filename: str = "extra_info.json",
    ) -> None:
        if info is None or self.config.raw_log_pardir is None or subdir is None:
            return
        if not filename.endswith(".json"):
            raise ValueError(f"filename must end with '.json', got {filename!r}")
        json_log_dir = Path(self.config.raw_log_pardir, subdir)
        await awrite_json(obj=info, log_dir=json_log_dir, filename=filename)

    def pre_completion(self, messages: list[dict], tools: Optional[list[dict]] = None, **kwargs: Any) -> tuple:
        """Prepare request kwargs and logging context before calling LiteLLM."""
        logging_kwargs = kwargs.pop("logging_kwargs", None)
        if logging_kwargs is None or "step" not in logging_kwargs:
            curr_step = uuid4().hex
        else:
            curr_step = logging_kwargs["step"]

        json_log_dir = None
        if self.config.raw_log_pardir is not None and logging_kwargs is not None and "subdir" in logging_kwargs:
            json_log_dir = Path(self.config.raw_log_pardir, logging_kwargs["subdir"])

        request_messages = messages
        request_tools = tools
        if isinstance(self._cache_control_message_marker, dict):
            # Multi-turn caching strategy (Anthropic allows up to 4 breakpoints
            # per request; longest prefix match wins):
            #   1. Mark the LAST `tools` entry so the stable `tools + system`
            #      prefix is always cached.
            #   2. Mark the SYSTEM message so caching still works on the very
            #      first turn even if a provider does not forward per-tool
            #      `cache_control`.
            #   3. Mark the LAST message in the conversation so the entire
            #      prior history (user + assistant + tool results) is included
            #      in the cache prefix. On the next turn, that breakpoint moves
            #      forward over the new messages and Anthropic's cascading
            #      window picks up the longest matching prefix from the prior
            #      breakpoint -- giving the most cache reuse possible.
            request_messages = self._with_cache_control_marker(
                messages=messages,
                cache_control=self._cache_control_message_marker,
            )
            request_messages = self._with_last_message_cache_control_marker(
                messages=request_messages,
                cache_control=self._cache_control_message_marker,
            )
            if isinstance(request_tools, list) and len(request_tools) > 0:
                request_tools = self._with_tool_cache_control_marker(
                    tools=request_tools,
                    cache_control=self._cache_control_message_marker,
                )

        # Merge in steps so per-call kwargs can intentionally override defaults
        # without raising `TypeError` on duplicate keys.
        request_kwargs = {"messages": request_messages}
        request_kwargs.update(self.completion_kwargs)
        request_kwargs.update(kwargs)
        if request_tools is not None:
            request_kwargs["tools"] = request_tools
        else:
            request_kwargs.pop("tool_choice", None)

        logged_request_kwargs = _sanitize_request_kwargs_for_log(request_kwargs)
        io_log_kwargs = {
            "input_json": dict(obj=logged_request_kwargs, log_dir=json_log_dir, filename=f"{curr_step}_prompt.json")
        }
        logging_ctx = {
            "logging_kwargs": logging_kwargs,
            "json_log_dir": json_log_dir,
            "curr_step": curr_step,
        }
        return request_kwargs, logging_ctx, io_log_kwargs

    @staticmethod
    def _with_cache_control_marker(messages: list[dict], cache_control: Dict[str, Any]) -> list[dict]:
        """Return a copy of messages with one explicit cache marker block."""
        if not isinstance(messages, list) or len(messages) == 0:
            return messages

        out_messages: list[dict] = []
        for msg in messages:
            out_messages.append(dict(msg))

        target_idx = None
        if isinstance(out_messages[0].get("role"), str) and out_messages[0].get("role") == "system":
            target_idx = 0
        else:
            target_idx = len(out_messages) - 1

        target = dict(out_messages[target_idx])
        content = target.get("content")

        cc = dict(cache_control)
        if isinstance(content, str):
            target["content"] = [{"type": "text", "text": content, "cache_control": cc}]
        elif isinstance(content, list):
            replaced = False
            new_parts = []
            for part in content:
                if isinstance(part, dict):
                    p = dict(part)
                    if not replaced and p.get("type") == "text":
                        p["cache_control"] = cc
                        replaced = True
                    new_parts.append(p)
                else:
                    new_parts.append(part)
            if not replaced:
                new_parts.append({"type": "text", "text": "", "cache_control": cc})
            target["content"] = new_parts
        else:
            return out_messages

        out_messages[target_idx] = target
        return out_messages

    @staticmethod
    def _with_last_message_cache_control_marker(messages: list[dict], cache_control: Dict[str, Any]) -> list[dict]:
        """Attach a ``cache_control`` marker on the LAST eligible message.

        This caches the entire conversation history up to and including the most
        recent assistant/tool turn. Combined with the static system + tools
        breakpoint, multi-turn agents reuse the maximum possible prefix on each
        call.

        Content-shape behaviour
        -----------------------
        - ``content: str`` → wrap into ``[{type: "text", text, cache_control}]``.
        - ``content: [blocks]`` → set ``cache_control`` on the LAST taggable
          block (text / tool_result / tool_use / image / document).
        - ``content: None`` or empty string (typical of assistant tool-call
          turns) → skip and fall back to the previous non-empty message.

        Pre-existing breakpoint dedup
        -----------------------------
        If the first eligible message (scanning from the tail) already carries
        a ``cache_control`` marker on at least one block, this function
        returns the input unchanged. The caller (currently
        :meth:`SelectionAgent.select_topk`) has placed an explicit breakpoint
        at a specific prefix boundary we must not shadow. Adding a second
        marker to the same message would create two cache breakpoints in one
        message; some Anthropic-compatible gateways only honor one of them for
        cache_read on subsequent requests — the explicit one is byte-identical
        across sibling select calls, while an appended second marker captures
        the per-call trailing "Select N…" block and never matches.
        """
        if not isinstance(messages, list) or len(messages) == 0:
            return messages
        target_idx = _find_last_markable_msg_idx(messages)
        if target_idx is None:
            return messages
        out_messages: list[dict] = [dict(m) if isinstance(m, dict) else m for m in messages]
        out_messages[target_idx] = _apply_cache_control_to_last_block(
            message=out_messages[target_idx], cache_control=cache_control
        )
        return out_messages

    @staticmethod
    def _with_tool_cache_control_marker(tools: list[dict], cache_control: Dict[str, Any]) -> list[dict]:
        """Return a copy of ``tools`` with a cache marker on the last tool definition.

        For Anthropic models, ``cache_control`` may be attached either at the top of
        a tool entry or on its nested ``function`` object; we attach it to the nested
        ``function`` since LiteLLM's anthropic adapter also reads
        ``tool["function"]["cache_control"]`` and Bedrock's tool-cache markers are
        passed through similarly.
        """
        if not isinstance(tools, list) or len(tools) == 0:
            return tools
        out_tools: list[dict] = []
        for t in tools:
            out_tools.append(dict(t) if isinstance(t, dict) else t)
        last_idx = len(out_tools) - 1
        last = out_tools[last_idx]
        if not isinstance(last, dict):
            return out_tools
        last = dict(last)
        func = last.get("function")
        if isinstance(func, dict):
            func = dict(func)
            func["cache_control"] = dict(cache_control)
            last["function"] = func
        else:
            last["cache_control"] = dict(cache_control)
        out_tools[last_idx] = last
        return out_tools

    def post_completion(self, request_kwargs: dict, response: ModelResponse, logging_ctx: dict):
        """Finish logging after the completion method is finished."""
        metadata_kv = {}
        additional_headers = getattr(response, "_hidden_params", {}).get("additional_headers", {}) or {}
        remaining_tpm = additional_headers.get("llm_provider-x-ratelimit-remaining-tokens", "-1")
        remaining_rq = additional_headers.get("llm_provider-x-ratelimit-remaining-requests", "-1")
        metadata_kv["TPM"] = f"{int(remaining_tpm):,}"
        metadata_kv["RQ"] = f"{int(remaining_rq):,}"

        json_log_dir = logging_ctx["json_log_dir"]
        curr_step = logging_ctx["curr_step"]

        io_log_kwargs = {}
        io_log_kwargs["output_json"] = dict(
            obj=response.model_dump(), log_dir=json_log_dir, filename=f"{curr_step}_response.json"
        )
        return response, metadata_kv, io_log_kwargs

    async def acompletion(self, messages: list[dict], tools: Optional[list[dict]] = None, **kwargs: Any):
        """Call the chat completion endpoint and return results."""
        io_log_kwargs: dict[str, Any] = {}
        return_metadata = kwargs.pop("return_metadata", False)

        request_kwargs, logging_ctx, pre_io = self.pre_completion(messages=messages, tools=tools, **kwargs)
        io_log_kwargs.update(pre_io)
        if self.config.instant_log:
            await awrite_json(**io_log_kwargs["input_json"])

        try:
            call_kwargs = dict(request_kwargs)
            if self._api_key is not None and not call_kwargs.get("api_key"):
                call_kwargs["api_key"] = self._api_key
            response = await make_acall_with_ratelimit_pause(**call_kwargs)
        except (ContentPolicyViolationError, ContextWindowExceededError, BadRequestError) as e:
            if isinstance(e, BadRequestError):
                err_str = str(e).lower()
                is_known_recoverable = (
                    "ContentPolicyViolationError".lower() in err_str
                    or "ContextWindowExceededError".lower() in err_str
                    or ("context" in err_str and "window" in err_str)
                    or ("context" in str(e).lower() and "reduce" in str(e).lower())
                    or ("max_tokens must be at least 1" in err_str and "got -" in err_str)
                )
                if not is_known_recoverable:
                    raise
            if self.config.strict_error_handling:
                raise
            print(LLM_ERROR_PREFIX + " " + str(e))
            return LLM_ERROR_PREFIX + " " + str(e)

        _, metadata_kv, post_io = self.post_completion(
            request_kwargs=request_kwargs, response=response, logging_ctx=logging_ctx
        )
        io_log_kwargs.update(post_io)

        if self.config.instant_log:
            await awrite_json(**io_log_kwargs["output_json"])

        if return_metadata:
            output = dict(response=response, metadata_kv=metadata_kv, io_log_kwargs=io_log_kwargs)
            try:
                r = response.model_dump()
                r.pop("choices", None)
                output["api_response_extras"] = r
            except Exception:
                pass
            return output
        return response


def create_llm_client(llm_config: LLMConfig) -> LLM:
    """Create the LiteLLM-backed LLM client."""
    return LLM(llm_config)
