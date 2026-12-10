# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
vLLM-backed Qwen3 reranker singleton (Qwen3-Reranker model family).

The scoring recipe follows the Qwen3-Reranker model card: format the
(Instruct, Query, Document) chat-template prompt, sample one answer token with
vLLM, and read the answer-position logprobs for the ``"yes"`` / ``"no"``
token ids to compute ``score = softmax([no, yes])[..., 1]``. Requests are
submitted through vLLM's async engine so rerank pairs can be scheduled
concurrently while preserving the same scoring semantics as the synchronous
vLLM implementation.

Extra vLLM-only kwargs (forwarded through ``--reranker-args`` JSON) are
recognized opportunistically -- unknown kwargs are forwarded to vLLM's async
engine so users can pass through any vLLM kwarg without code edits:

    --reranker-args '{"tensor_parallel_size": 2,
                      "gpu_memory_utilization": 0.9,
                      "enforce_eager": false,
                      "max_num_seqs": 256}'

The singleton intentionally does not import ``vllm`` at module load -- the
import happens lazily inside :meth:`init` so this module is safe to import
in environments where vLLM isn't installed.
"""

from __future__ import annotations

import asyncio
import logging
import math
import os
import threading
import time
import uuid
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)


def _cuda_visible_devices_for_vllm(device: str) -> Optional[str]:
    if not isinstance(device, str) or not device.startswith("cuda:"):
        return None
    suffix = device.split(":", 1)[1].strip()
    if not suffix:
        return None
    devices: List[str] = []
    for raw_part in suffix.replace("+", ",").split(","):
        part = raw_part.strip()
        if part.startswith("cuda:"):
            part = part.split(":", 1)[1].strip()
        if part:
            devices.append(part)
    return ",".join(devices) if devices else None


_DEFAULT_INSTRUCTION = "Given a web search query, retrieve relevant passages that answer the query"
_DEFAULT_GLOBAL_QUERY_MAX_LENGTH = 2048
_DEFAULT_SUB_QUERY_MAX_LENGTH = 256
_DEFAULT_REASONING_MAX_LENGTH = 512
_DEFAULT_SEED = 42
_SYSTEM_PROMPT = (
    "Judge whether the Document meets the requirements based on the Query "
    'and the Instruct provided. Note that the answer can only be "yes" or "no".'
)
# Chat-template fragments straight from the Qwen3-Reranker model card.
_PREFIX = "<|im_start|>system\n" + _SYSTEM_PROMPT + "<|im_end|>\n<|im_start|>user\n"
_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


# How many top tokens to request via SamplingParams.logprobs at the answer
# position. The Qwen3-Reranker is fine-tuned to put yes/no as the dominant
# tokens here, so 20 is plenty of headroom.
_LOGPROBS_TOP_K = 20
_MISSING_LOGPROB = -10.0
_MIN_BODY_TOKENS = 16
_SAMPLE_HEADROOM_TOKENS = 8


def _format_pair(instruction: str, query: str, doc: str) -> str:
    return f"<Instruct>: {instruction}\n<Query>: {query}\n<Document>: {doc}"


def _format_full_prompt(instruction: str, query: str, doc: str) -> str:
    """Build the full model-card prompt string for tests/debugging."""
    return _PREFIX + _format_pair(instruction, query, doc) + _SUFFIX


def _truncate_text_tokens(tokenizer: Any, text: str, limit: Optional[int]) -> str:
    """Cut ``text`` to at most ``limit`` tokens with the reranker tokenizer."""
    if not limit or not text:
        return str(text)
    ids = tokenizer.encode(str(text), add_special_tokens=False)
    if len(ids) <= int(limit):
        return str(text)
    return tokenizer.decode(ids[: int(limit)])


def _encode_and_truncate_right(tokenizer: Any, texts: Sequence[str], max_length: int) -> Tuple[List[List[int]], int]:
    """Encode texts and cut token tails, independent of tokenizer defaults."""
    truncated = 0
    output: List[List[int]] = []
    for text in texts:
        ids = tokenizer.encode(str(text), add_special_tokens=False)
        if len(ids) > int(max_length):
            truncated += 1
            ids = ids[: int(max_length)]
        output.append(ids)
    return output, truncated


@dataclass
class _State:
    model_id: str
    max_length: int
    batch_size: int
    family: str
    instruction: str
    global_query_max_length: Optional[int]
    sub_query_max_length: Optional[int]
    reasoning_max_length: Optional[int]
    device: str
    llm: Any
    tokenizer: Any
    token_true_id: int
    token_false_id: int
    sampling_params: Any
    tokens_prompt_cls: Any
    extra_init_kwargs: Dict[str, Any]
    # Cached at init: ``_PREFIX`` / ``_SUFFIX`` tokenized once so we can
    # compute the per-pair body budget and assemble tokenized prompts without
    # retokenizing the envelope on every score call. ``envelope_token_count``
    # is the precomputed ``len(prefix_token_ids) + len(suffix_token_ids)``.
    prefix_token_ids: List[int]
    suffix_token_ids: List[int]
    envelope_token_count: int


def _get_logprob_for_token(lp_at_pos: Any, token_id: int) -> Optional[float]:
    """Robustly extract the log-probability of ``token_id`` from vLLM logprobs."""
    if lp_at_pos is None:
        return None
    try:
        entry = lp_at_pos.get(token_id)
    except AttributeError:
        for tid, val in lp_at_pos:  # type: ignore[union-attr]
            if int(tid) == int(token_id):
                return float(getattr(val, "logprob", val))
        return None
    if entry is None:
        return None
    if hasattr(entry, "logprob"):
        return float(entry.logprob)
    try:
        return float(entry)
    except (TypeError, ValueError):
        return None


def _yes_no_log_softmax(yes_lp: Optional[float], no_lp: Optional[float]) -> float:
    yes = yes_lp if yes_lp is not None else _MISSING_LOGPROB
    no = no_lp if no_lp is not None else _MISSING_LOGPROB
    m = max(yes, no)
    log_z = m + math.log(math.exp(yes - m) + math.exp(no - m))
    return math.exp(yes - log_z)


def _single_token_id(tokenizer: Any, token_text: str, *, model_id: str) -> int:
    tokenized = tokenizer(str(token_text), add_special_tokens=False)
    token_ids = getattr(tokenized, "input_ids", tokenized.get("input_ids") if hasattr(tokenized, "get") else None)
    if not isinstance(token_ids, list) or len(token_ids) != 1:
        raise RuntimeError(
            f"Tokenizer for {model_id!r} did not yield exactly one token id for {token_text!r}; "
            "cannot use as a Qwen3-style reranker."
        )
    return int(token_ids[0])


class QwenRerankerVLLMSingleton:
    """Lazy-loaded Qwen3-family reranker on vLLM's async engine."""

    supports_instruction_override = True

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._sync_run_lock = threading.Lock()
        self._state: Optional[_State] = None
        self._active_calls = 0
        self._sync_runner: Optional[asyncio.Runner] = None

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------
    def init(
        self,
        *,
        model_id: str,
        max_length: int = 8192,
        batch_size: int = 256,
        family: str = "qwen3",
        instruction: Optional[str] = None,
        global_query_max_length: Optional[int] = _DEFAULT_GLOBAL_QUERY_MAX_LENGTH,
        sub_query_max_length: Optional[int] = _DEFAULT_SUB_QUERY_MAX_LENGTH,
        reasoning_max_length: Optional[int] = _DEFAULT_REASONING_MAX_LENGTH,
        device: str = "cuda",
        **vllm_kwargs: Any,
    ) -> None:
        """Lazy-load the vLLM engine.

        ``batch_size`` maps to vLLM's ``max_num_seqs`` (concurrent in-flight
        sequences). ``device`` selects the GPU; in vLLM single-GPU mode this
        is honored via the ``CUDA_VISIBLE_DEVICES`` env var or by extracting
        the index for ``--device``.

        Unknown ``**vllm_kwargs`` are forwarded straight to vLLM's async
        engine args so callers can pass any vLLM kwarg (``tensor_parallel_size``,
        ``gpu_memory_utilization``, ``enforce_eager``, ``dtype``,
        ``swap_space``, ``quantization``, etc.) through ``--reranker-args``
        without source edits here.
        """
        with self._lock:
            instruction = instruction or _DEFAULT_INSTRUCTION

            normalized_global_query_max_length = (
                int(global_query_max_length) if global_query_max_length is not None else None
            )
            normalized_sub_query_max_length = int(sub_query_max_length) if sub_query_max_length is not None else None
            normalized_reasoning_max_length = int(reasoning_max_length) if reasoning_max_length is not None else None

            if (
                self._state is not None
                and self._state.model_id == str(model_id)
                and self._state.max_length == int(max_length)
                and self._state.batch_size == int(batch_size)
                and self._state.family == str(family)
                and self._state.instruction == str(instruction)
                and self._state.global_query_max_length == normalized_global_query_max_length
                and self._state.sub_query_max_length == normalized_sub_query_max_length
                and self._state.reasoning_max_length == normalized_reasoning_max_length
                and self._state.device == str(device)
                and self._state.extra_init_kwargs == dict(vllm_kwargs)
            ):
                return

            if self._state is not None:
                raise RuntimeError(
                    "Qwen vLLM reranker singleton is already initialized with a different "
                    "configuration in this Python process. Call unload() before changing "
                    "model_id, max_length, batch_size, family, instruction, query-field "
                    "caps, device, or vLLM kwargs."
                )

            try:
                from vllm import AsyncEngineArgs, AsyncLLMEngine, SamplingParams  # type: ignore
                from vllm.inputs import TokensPrompt  # type: ignore
            except ImportError as e:  # pragma: no cover
                raise ImportError(
                    "vLLM is required for qwen3-reranker-* backends. "
                    "Install with `pip install 'retrieval-bench[vllm]'` "
                    "or `pip install -e '.[vllm]'` from a source checkout."
                ) from e

            t0 = time.perf_counter()
            llm_kwargs: Dict[str, Any] = {
                "model": str(model_id),
                "max_model_len": int(max_length),
                "trust_remote_code": True,
            }
            llm_kwargs.update(vllm_kwargs)
            # Map ``batch_size`` -> ``max_num_seqs`` unless the caller already
            # passed one explicitly through ``vllm_kwargs``. This preserves
            # ``--reranker-args '{"batch_size": N}'`` ergonomics so users
            # don't need a new kwarg name to control concurrency.
            llm_kwargs.setdefault("max_num_seqs", int(batch_size))
            llm_kwargs.setdefault("seed", _DEFAULT_SEED)

            # vLLM uses ``CUDA_VISIBLE_DEVICES`` rather than a ``device=``
            # arg. Treat an explicit ``cuda:N`` / ``cuda:N,M`` as
            # authoritative for the vLLM engine process so the reranker can
            # live on GPUs separate from an already-initialized retriever.
            tp = int(llm_kwargs.get("tensor_parallel_size", 1))
            target_cvd = _cuda_visible_devices_for_vllm(device)
            old_cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
            if target_cvd:
                target_count = len([part for part in target_cvd.split(",") if part])
                if target_count < tp:
                    raise RuntimeError(
                        f"Reranker device={device!r} exposes {target_count} CUDA device(s), "
                        f"but tensor_parallel_size={tp} requires at least {tp}."
                    )
                os.environ["CUDA_VISIBLE_DEVICES"] = target_cvd
                logger.info(
                    "qwen_reranker_vllm: using CUDA_VISIBLE_DEVICES=%s for vLLM "
                    "reranker init from device=%r (previous CUDA_VISIBLE_DEVICES=%r)",
                    target_cvd,
                    device,
                    old_cvd,
                )

            try:
                engine_args = AsyncEngineArgs(**llm_kwargs)
                llm = AsyncLLMEngine.from_engine_args(engine_args)
            finally:
                if target_cvd:
                    if old_cvd is None:
                        os.environ.pop("CUDA_VISIBLE_DEVICES", None)
                    else:
                        os.environ["CUDA_VISIBLE_DEVICES"] = old_cvd
            tokenizer = llm.get_tokenizer()
            token_true_id = _single_token_id(tokenizer, "yes", model_id=str(model_id))
            token_false_id = _single_token_id(tokenizer, "no", model_id=str(model_id))
            # Pre-tokenize the chat-template envelope so ``_score_pairs``
            # can compute the per-pair body budget in constant time.
            # ``add_special_tokens=False`` because ``_PREFIX`` and
            # ``_SUFFIX`` already carry the Qwen3 chat-template specials
            # (``<|im_start|>`` / ``<|im_end|>``) explicitly -- letting
            # the tokenizer add BOS/EOS on top would inflate the
            # envelope count and shrink the body budget unnecessarily.
            prefix_ids = tokenizer.encode(_PREFIX, add_special_tokens=False)
            suffix_ids = tokenizer.encode(_SUFFIX, add_special_tokens=False)
            envelope_len = int(len(prefix_ids)) + int(len(suffix_ids))
            # Guard against a max_length so small the envelope alone won't
            # leave useful room for the pair body plus the sampled yes/no token.
            min_required = envelope_len + _SAMPLE_HEADROOM_TOKENS + _MIN_BODY_TOKENS
            if int(max_length) < min_required:
                raise RuntimeError(
                    f"max_length={max_length} is too small for the Qwen3 "
                    f"chat-template envelope (prefix={len(prefix_ids)} + "
                    f"suffix={len(suffix_ids)} = {envelope_len} tokens) "
                    f"plus {_SAMPLE_HEADROOM_TOKENS}-token sampling headroom. "
                    f"Raise --reranker-args '{{\"max_length\": ...}}' to "
                    f"at least {min_required}."
                )

            sampling_params = SamplingParams(
                max_tokens=1,
                temperature=0.0,
                logprobs=_LOGPROBS_TOP_K,
                allowed_token_ids=[int(token_true_id), int(token_false_id)],
            )

            self._state = _State(
                model_id=str(model_id),
                max_length=int(max_length),
                batch_size=int(batch_size),
                family=str(family),
                instruction=str(instruction),
                global_query_max_length=normalized_global_query_max_length,
                sub_query_max_length=normalized_sub_query_max_length,
                reasoning_max_length=normalized_reasoning_max_length,
                device=str(device),
                llm=llm,
                tokenizer=tokenizer,
                token_true_id=int(token_true_id),
                token_false_id=int(token_false_id),
                sampling_params=sampling_params,
                tokens_prompt_cls=TokensPrompt,
                extra_init_kwargs=dict(vllm_kwargs),
                prefix_token_ids=list(prefix_ids),
                suffix_token_ids=list(suffix_ids),
                envelope_token_count=envelope_len,
            )
            logger.info(
                "Loaded vLLM Qwen reranker %s on %s in %.2fs (max_model_len=%d, max_num_seqs=%d, tp=%d, extras=%s)",
                model_id,
                device,
                time.perf_counter() - t0,
                int(max_length),
                int(llm_kwargs.get("max_num_seqs", batch_size)),
                tp,
                {k: v for k, v in vllm_kwargs.items() if k != "model"},
            )

    def truncate_query_field(self, field: str, text: str) -> str:
        with self._lock:
            state = self._state
            if state is None:
                return str(text)
            if field == "query":
                limit = state.sub_query_max_length
            elif field == "global_query":
                limit = state.global_query_max_length
            elif field == "reasoning":
                limit = state.reasoning_max_length
            else:
                limit = None
            return _truncate_text_tokens(state.tokenizer, str(text), limit)

    def _claim_state(self) -> _State:
        with self._lock:
            if self._state is None:
                raise RuntimeError("Reranker not initialized. Call reranker.init(...) first.")
            self._active_calls += 1
            return self._state

    def _release_state(self) -> None:
        with self._lock:
            self._active_calls = max(0, self._active_calls - 1)

    def unload(self) -> None:
        with self._lock:
            if self._active_calls > 0:
                raise RuntimeError("Cannot unload Qwen vLLM reranker while async rerank calls are active.")
            state = self._state
            self._state = None
        if state is not None:
            self._free_state(state)
        self._close_sync_runner()

    def _ensure_sync_runner(self) -> asyncio.Runner:
        with self._lock:
            if self._sync_runner is None:
                self._sync_runner = asyncio.Runner()
            return self._sync_runner

    def _close_sync_runner(self) -> None:
        with self._lock:
            runner = self._sync_runner
            self._sync_runner = None
        if runner is not None:
            runner.close()

    def _free_state(self, state: Optional[_State]) -> None:
        if state is None:
            return
        try:
            llm = getattr(state, "llm", None)
            if llm is not None:
                shutdown = getattr(llm, "shutdown", None)
                if callable(shutdown):
                    shutdown()
                del state.llm  # type: ignore[misc]
        finally:
            try:
                import torch  # type: ignore

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except ImportError:
                pass

    # ------------------------------------------------------------------
    # Scoring
    # ------------------------------------------------------------------
    def _prepare_prompts(
        self, state: _State, query: str, docs: Sequence[str], *, instruction: Optional[str] = None
    ) -> Tuple[List[Any], int]:
        """Build right-truncated token prompts for vLLM."""
        tokenizer = state.tokenizer
        effective_instruction = state.instruction if instruction is None else str(instruction)
        body_strings: List[str] = [_format_pair(effective_instruction, str(query), str(d)) for d in docs]
        body_max_length = int(state.max_length) - int(state.envelope_token_count) - _SAMPLE_HEADROOM_TOKENS
        body_ids_list, truncated_pairs = _encode_and_truncate_right(
            tokenizer,
            body_strings,
            body_max_length,
        )
        prompts = [
            state.tokens_prompt_cls(
                prompt_token_ids=list(state.prefix_token_ids) + list(body_ids) + list(state.suffix_token_ids)
            )
            for body_ids in body_ids_list
        ]
        return prompts, int(truncated_pairs)

    async def _generate_one(self, state: _State, prompt: Any, *, index: int) -> Any:
        request_id = f"qwen-rerank-{os.getpid()}-{time.monotonic_ns()}-{index}-{uuid.uuid4().hex}"
        final_output = None
        try:
            async for out in state.llm.generate(
                prompt,
                sampling_params=state.sampling_params,
                request_id=request_id,
            ):
                final_output = out
        except asyncio.CancelledError:
            abort = getattr(state.llm, "abort", None)
            if callable(abort):
                ret = abort(request_id)
                if hasattr(ret, "__await__"):
                    await ret
            raise
        if final_output is None:
            raise RuntimeError(f"vLLM returned no output for reranker request_id={request_id!r}.")
        return final_output

    async def _score_pairs(
        self, state: _State, query: str, docs: Sequence[str], *, instruction: Optional[str] = None
    ) -> Tuple[List[float], Dict[str, int]]:
        """Score (query, doc) pairs and return (scores, token_usage).

        ``token_usage`` is the flat reranker-usage dict described in
        :mod:`retrieval_bench.usage_utils`. For the vLLM Qwen3
        path:

        - ``prompt_tokens`` reads vLLM's authoritative
          ``RequestOutput.prompt_token_ids`` per pair.
        - ``completion_tokens`` is the sampled yes/no token count.
        - ``truncated_pairs`` counts pairs whose ``(Instruct, Query,
          Document)`` body had to be cut by our pre-vLLM truncation
          step to fit inside ``max_length - envelope - headroom``. This is more accurate than the
          previous "did vLLM tokenize to exactly max_model_len?"
          heuristic, because that heuristic conflated truncation with
          coincidentally-long prompts, AND vLLM itself can no longer
          truncate here (the pre-truncation guarantees prompts always
          fit under max_model_len before vLLM sees them).
        """
        if not docs:
            return [], {
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
                "pairs_scored": 0,
                "truncated_pairs": 0,
            }

        # Truncate each (Instruct, Query, Document) body to fit inside
        # ``max_length - envelope - _SAMPLE_HEADROOM_TOKENS`` before
        # submitting to vLLM, so the assembled prompt is guaranteed to
        # leave room for the sampled yes/no token. Without this
        # vLLM's V1 engine asserts in ``_bookkeeping_sync`` when a body
        # happens to fill the envelope exactly (observed at depth=50,
        # max_length=4096 on bright/leetcode -- one passage was 4097
        # tokens after envelope wrap, tripping the assert mid-batch).
        #
        # Truncation is done on the body alone (not the prefix/suffix)
        # so the system prompt and the assistant cue are always intact.
        # body_max_length is guaranteed > 0 by the init guard
        # (max_length >= envelope + headroom + _MIN_BODY_TOKENS).
        prompts, truncated_pairs = self._prepare_prompts(state, query, docs, instruction=instruction)

        # Submit each pair as its own async vLLM request. This lets vLLM's
        # scheduler batch the current sub-query's top-``depth`` candidates
        # while also admitting requests from other concurrently-running queries.
        tasks = [asyncio.create_task(self._generate_one(state, prompt, index=i)) for i, prompt in enumerate(prompts)]
        try:
            outputs = await asyncio.gather(*tasks)
        except asyncio.CancelledError:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            raise
        except Exception:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            raise

        scores: List[float] = []
        prompt_tokens_total = 0
        completion_tokens_total = 0
        for out in outputs:
            prompt_ids = getattr(out, "prompt_token_ids", None) or []
            prompt_tokens_total += int(len(prompt_ids))
            choice = out.outputs[0] if getattr(out, "outputs", None) else None
            gen_ids = getattr(choice, "token_ids", None) if choice is not None else None
            if gen_ids is not None:
                completion_tokens_total += int(len(gen_ids))

            lps = getattr(choice, "logprobs", None) if choice is not None else None
            lp_at_pos = lps[-1] if lps else None
            yes_lp = _get_logprob_for_token(lp_at_pos, state.token_true_id)
            no_lp = _get_logprob_for_token(lp_at_pos, state.token_false_id)
            scores.append(_yes_no_log_softmax(yes_lp, no_lp))

        token_usage: Dict[str, int] = {
            "prompt_tokens": int(prompt_tokens_total),
            "completion_tokens": int(completion_tokens_total),
            "total_tokens": int(prompt_tokens_total + completion_tokens_total),
            "pairs_scored": int(len(outputs)),
            "truncated_pairs": int(truncated_pairs),
        }
        return scores, token_usage

    async def arerank(
        self,
        query: str,
        candidates: Sequence[Dict[str, Any]],
        *,
        depth: int,
        instruction_override: Optional[str] = None,
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        """Asynchronously re-score the top ``depth`` candidates and return them sorted desc.

        Matches :meth:`QwenRerankerSingleton.rerank` byte-for-byte: ``head``
        is rescored, ``tail`` passes through unchanged, and per-call stats are
        returned with the reranked candidates for trace accounting.
        """
        state = self._claim_state()
        try:
            cand_list = list(candidates)
            if not cand_list:
                stats = {
                    "pairs_scored": 0,
                    "elapsed_ms": 0.0,
                    "token_usage": {
                        "prompt_tokens": 0,
                        "completion_tokens": 0,
                        "total_tokens": 0,
                        "pairs_scored": 0,
                        "truncated_pairs": 0,
                    },
                }
                return [], stats

            depth_eff = max(0, int(depth))
            head = cand_list[:depth_eff] if depth_eff > 0 else []
            tail = cand_list[depth_eff:] if depth_eff > 0 else list(cand_list)

            t0 = time.perf_counter()
            token_usage: Dict[str, int] = {
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
                "pairs_scored": 0,
                "truncated_pairs": 0,
            }
            if head:
                texts = [str(c.get("text", "")) for c in head]
                new_scores, token_usage = await self._score_pairs(
                    state, str(query), texts, instruction=instruction_override
                )
                for c, s in zip(head, new_scores):
                    c["score"] = float(s)
                head.sort(key=lambda x: x["score"], reverse=True)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            stats = {
                "pairs_scored": int(len(head)),
                "elapsed_ms": float(elapsed_ms),
                "token_usage": dict(token_usage),
            }

            return head + tail, stats
        finally:
            self._release_state()

    def rerank(
        self,
        query: str,
        candidates: Sequence[Dict[str, Any]],
        *,
        depth: int,
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        """Synchronous compatibility wrapper for non-agent one-shot callers."""
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            with self._sync_run_lock:
                runner = self._ensure_sync_runner()
                return runner.run(self.arerank(query, list(candidates), depth=depth))
        raise RuntimeError("Qwen vLLM rerank() cannot be called from a running event loop; await arerank() instead.")


# ---------------------------------------------------------------------------
# Module-level singleton instance
# ---------------------------------------------------------------------------
reranker = QwenRerankerVLLMSingleton()
