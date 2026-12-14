# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
LLM-as-judge interface for answer-generation evaluation.

This implements a RAGAS-style ``AnswerAccuracy`` / ``nv_accuracy`` end-to-end
accuracy judge.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
from typing import Any, Dict, Optional, Tuple

import litellm

DEFAULT_JUDGE_MODEL = "nvidia_nim/mistralai/mixtral-8x22b-instruct-v01"
DEFAULT_MAX_RETRIES = 5
DEFAULT_TEMPERATURE = 0.10

_TEMPLATE_ACCURACY_1 = (
    "Instruction: You are a world class state of the art assistant for rating "
    "a User Answer given a Question. The Question is completely answered by the Reference Answer.\n"
    "Say 4, if User Answer is full contained and equivalent to Reference Answer"
    "in all terms, topics, numbers, metrics, dates and units.\n"
    "Say 2, if User Answer is partially contained and almost equivalent to Reference Answer"
    "in all terms, topics, numbers, metrics, dates and units.\n"
    "Say 0, if User Answer is not contained in Reference Answer or not accurate in all terms, topics,"
    "numbers, metrics, dates and units or the User Answer do not answer the question.\n"
    "Do not explain or justify your rating. Your rating must be only 4, 2 or 0 according to the instructions above.\n"
    "### Question: {query}\n"
    "### {answer0}: {sentence_inference}\n"
    "### {answer1}: {sentence_true}\n"
    "The rating is:\n"
)

_TEMPLATE_ACCURACY_2 = (
    "I will rate the User Answer in comparison to the Reference Answer for a given Question.\n"
    "A rating of 4 indicates that the User Answer is entirely consistent with the Reference Answer, "
    "covering all aspects, topics, numbers, metrics, dates, and units.\n"
    "A rating of 2 signifies that the User Answer is mostly aligned with the Reference Answer, "
    "with minor discrepancies in some areas.\n"
    "A rating of 0 means that the User Answer is either inaccurate, incomplete, or unrelated to the "
    "Reference Answer, or it fails to address the Question.\n"
    "I will provide the rating without any explanation or justification, adhering to the following scale: "
    "0 (no match), 2 (partial match), 4 (exact match).\n"
    "Do not explain or justify my rating. My rating must be only 4, 2 or 0 only.\n\n"
    "Question: {query}\n\n"
    "{answer0}: {sentence_inference}\n\n"
    "{answer1}: {sentence_true}\n\n"
    "Rating: "
)


def _resolve_env_ref(value: Any) -> Any:
    if isinstance(value, str) and value.strip().startswith("os.environ/"):
        env_var = value.strip().removeprefix("os.environ/")
        if env_var not in os.environ:
            raise ValueError(f"Environment variable {env_var!r} is required for LLM judge configuration.")
        return os.environ[env_var]
    return value


def _resolve_env_refs(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _resolve_env_refs(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_resolve_env_refs(v) for v in value]
    return _resolve_env_ref(value)


def resolve_judge_model(judge_model: Optional[str] = None) -> str:
    """Return the concrete judge model used for answer-generation evaluation."""
    model = DEFAULT_JUDGE_MODEL if judge_model is None or not str(judge_model).strip() else str(judge_model).strip()
    model = _resolve_env_ref(model)
    if not isinstance(model, str) or not model.strip():
        raise ValueError("LLM judge model must resolve to a non-empty string.")
    return model.strip()


def _json_fingerprint(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _prepare_judge_config(
    judge_model: Optional[str] = None,
    judge_kwargs: Optional[Dict[str, Any]] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    config = dict(judge_kwargs or {})
    max_retries = _positive_int(config.pop("max_retries", DEFAULT_MAX_RETRIES), name="max_retries")
    temperature = float(config.pop("temperature", DEFAULT_TEMPERATURE))

    request_kwargs = config.pop("request_kwargs", {})
    if not isinstance(request_kwargs, dict):
        raise ValueError("judge_kwargs['request_kwargs'] must be a JSON object when provided.")
    request_kwargs = {**config, **request_kwargs}
    request_kwargs = _resolve_env_refs(request_kwargs)
    request_kwargs_keys = sorted(str(key) for key in request_kwargs.keys())
    model = resolve_judge_model(judge_model)

    effective_base_url = (
        request_kwargs.get("base_url") or os.environ.get("JUDGE_BASE_URL") or os.environ.get("OPENAI_BASE_URL")
    )
    fingerprint_payload = dict(request_kwargs)
    if effective_base_url:
        fingerprint_payload["base_url"] = str(effective_base_url)

    judge_config = {
        "score_parser_version": 2,
        "judge_model": model,
        "max_retries": max_retries,
        "temperature": temperature,
        "request_kwargs_keys": request_kwargs_keys,
        "request_kwargs_fingerprint": _json_fingerprint(fingerprint_payload),
    }
    return judge_config, request_kwargs


def build_judge_config(
    judge_model: Optional[str] = None,
    judge_kwargs: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Return the JSON-serializable effective judge config used for cache matching."""
    judge_config, _ = _prepare_judge_config(judge_model=judge_model, judge_kwargs=judge_kwargs)
    return judge_config


_SCORE_NUMBER_RE = re.compile(r"-?\d+(?:\.\d+)?")
_VALID_RATINGS = {"0": 0.0, "2": 0.5, "4": 1.0}


def _process_score(response: Any) -> Optional[float]:
    text = "" if response is None else str(response)
    numbers = _SCORE_NUMBER_RE.findall(text)
    if len(numbers) != 1:
        return None
    return _VALID_RATINGS.get(numbers[0])


def _average_scores(score0: Optional[float], score1: Optional[float]) -> float:
    if score0 is not None and score1 is not None:
        return (score0 + score1) / 2
    if score0 is not None:
        return score0
    if score1 is not None:
        return score1
    return None


def _positive_int(value: Any, *, name: str) -> int:
    out = int(value)
    if out < 1:
        raise ValueError(f"{name} must be >= 1, got {value!r}.")
    return out


def _response_text(response: Any) -> str:
    content = getattr(response, "content", None)
    if content is None and isinstance(response, dict):
        content = response.get("content")
    if content is not None:
        return str(content)

    choices = getattr(response, "choices", None)
    if choices is None and isinstance(response, dict):
        choices = response.get("choices")
    if choices:
        choice0 = choices[0]
        message = getattr(choice0, "message", None)
        if message is None and isinstance(choice0, dict):
            message = choice0.get("message")
        if message is not None:
            msg_content = getattr(message, "content", None)
            if msg_content is None and isinstance(message, dict):
                msg_content = message.get("content")
            if msg_content is not None:
                return str(msg_content)
        text = getattr(choice0, "text", None)
        if text is None and isinstance(choice0, dict):
            text = choice0.get("text")
        if text is not None:
            return str(text)

    return str(response)


def _build_litellm_call_kwargs(
    *,
    prompt: str,
    model: str,
    temperature: float,
    request_kwargs: Dict[str, Any],
) -> Dict[str, Any]:
    """Build the kwargs for a single judge LiteLLM call.

    Shared by the sync (:func:`_call_litellm`) and async (:func:`_acall_litellm`)
    paths so both issue an identical request payload.
    """
    request_kwargs = dict(request_kwargs)
    # The judge deliberately never sends a token limit: some judge endpoints
    # reject max_tokens/max_completion_tokens. Strip them (along with the keys we
    # set explicitly below) so they can't leak into or collide with the request.
    # Pass a limit via judge_kwargs["request_kwargs"] if your endpoint needs one.
    for key in ("model", "messages", "temperature", "max_tokens", "max_completion_tokens"):
        request_kwargs.pop(key, None)

    caller_base_url = request_kwargs.pop("base_url", None)
    caller_api_key = request_kwargs.pop("api_key", None)

    base_url = caller_base_url or os.environ.get("JUDGE_BASE_URL") or os.environ.get("OPENAI_BASE_URL")
    if not base_url:
        raise ValueError(
            "LLM judge requires a base URL: pass 'base_url' in judge_kwargs or set JUDGE_BASE_URL / OPENAI_BASE_URL."
        )
    api_key = caller_api_key or os.environ.get("JUDGE_API_KEY") or os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise ValueError(
            "LLM judge requires an API key: pass 'api_key' in judge_kwargs or set JUDGE_API_KEY / OPENAI_API_KEY."
        )

    return dict(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=temperature,
        api_key=api_key,
        base_url=base_url,
        **request_kwargs,
    )


def _call_litellm(
    *,
    prompt: str,
    model: str,
    temperature: float,
    request_kwargs: Dict[str, Any],
) -> str:
    kw = _build_litellm_call_kwargs(prompt=prompt, model=model, temperature=temperature, request_kwargs=request_kwargs)
    response = litellm.completion(**kw)
    return _response_text(response)


async def _acall_litellm(
    *,
    prompt: str,
    model: str,
    temperature: float,
    request_kwargs: Dict[str, Any],
) -> str:
    """Async mirror of :func:`_call_litellm` using ``litellm.acompletion``."""
    kw = _build_litellm_call_kwargs(prompt=prompt, model=model, temperature=temperature, request_kwargs=request_kwargs)
    response = await litellm.acompletion(**kw)
    return _response_text(response)


def _judge_with_retries(
    *,
    prompt: str,
    model: str,
    temperature: float,
    max_retries: int,
    request_kwargs: Dict[str, Any],
) -> Dict[str, Any]:
    last_response = ""
    last_error: Optional[Exception] = None
    for retry in range(max_retries):
        try:
            last_response = _call_litellm(
                prompt=prompt,
                model=model,
                temperature=temperature,
                request_kwargs=request_kwargs,
            )
        except Exception as e:
            last_error = e
            continue
        score = _process_score(last_response)
        if score is not None:
            return {"score": score, "response": last_response, "attempts": retry + 1, "error": None}
    error = None
    if last_error is not None:
        error = {
            "type": last_error.__class__.__name__,
            "message": str(last_error),
        }
    return {"score": None, "response": last_response, "attempts": max_retries, "error": error}


async def _ajudge_with_retries(
    *,
    prompt: str,
    model: str,
    temperature: float,
    max_retries: int,
    request_kwargs: Dict[str, Any],
    semaphore: Optional[asyncio.Semaphore] = None,
) -> Dict[str, Any]:
    """Async mirror of :func:`_judge_with_retries`.

    Same retry loop and score-parsing semantics; issues calls with
    ``litellm.acompletion``. When ``semaphore`` is provided, the whole retry
    sequence runs while holding it, so the number of concurrent in-flight judge
    requests is bounded by the semaphore's value.
    """

    async def _run() -> Dict[str, Any]:
        last_response = ""
        last_error: Optional[Exception] = None
        for retry in range(max_retries):
            try:
                last_response = await _acall_litellm(
                    prompt=prompt,
                    model=model,
                    temperature=temperature,
                    request_kwargs=request_kwargs,
                )
            except Exception as e:
                last_error = e
                continue
            score = _process_score(last_response)
            if score is not None:
                return {"score": score, "response": last_response, "attempts": retry + 1, "error": None}
        error = None
        if last_error is not None:
            error = {
                "type": last_error.__class__.__name__,
                "message": str(last_error),
            }
        return {"score": None, "response": last_response, "attempts": max_retries, "error": error}

    if semaphore is not None:
        async with semaphore:
            return await _run()
    return await _run()


def _build_accuracy_prompts(
    *,
    query: str,
    generated_answer: str,
    ground_truth_answer: str,
) -> Tuple[str, str]:
    """Build the two order-swapped E2E accuracy judge prompts."""
    prompt_1 = _TEMPLATE_ACCURACY_1.format(
        query=query,
        answer0="User Answer",
        answer1="Reference Answer",
        sentence_inference=generated_answer,
        sentence_true=ground_truth_answer,
    )
    prompt_2 = _TEMPLATE_ACCURACY_2.format(
        query=query,
        answer0="Reference Answer",
        answer1="User Answer",
        sentence_inference=ground_truth_answer,
        sentence_true=generated_answer,
    )
    return prompt_1, prompt_2


def _assemble_answer_output(
    *,
    score_1: Dict[str, Any],
    score_2: Dict[str, Any],
    model: str,
    judge_config: Dict[str, Any],
    dataset_name: Optional[str],
    query_id: str,
) -> Dict[str, Any]:
    """Combine the two judge ratings into the final answer-evaluation dict.

    Shared by the sync and async judge entry points so both return identical
    structures for the same pair of judge results.
    """
    answer_acc = _average_scores(score_1["score"], score_2["score"])
    output = dict()
    if answer_acc is None:
        output["answer_acc"] = 0.0
        output["status"] = "judge_error"
        output["rationale"] = "N/A"
        output["judge_error"] = "LLM judge did not return a parseable score for either prompt."
    else:
        output["answer_acc"] = answer_acc
        output["status"] = "judged"
        output["rationale"] = f"Combined two E2E accuracy judge ratings ({score_1['score']}, {score_2['score']})."

    output.update(
        {
            "judge_model": model,
            "judge_config": judge_config,
            "raw_judge_response": {
                "dataset_name": dataset_name,
                "query_id": query_id,
                "score_user_answer_vs_reference": score_1["score"],
                "score_reference_answer_vs_user": score_2["score"],
                "attempts_user_answer_vs_reference": score_1["attempts"],
                "attempts_reference_answer_vs_user": score_2["attempts"],
                "error_user_answer_vs_reference": score_1["error"],
                "error_reference_answer_vs_user": score_2["error"],
                "response_user_answer_vs_reference": score_1["response"],
                "response_reference_answer_vs_user": score_2["response"],
            },
        }
    )
    return output


def evaluate_answer_generation(
    *,
    query_id: str,
    query: str,
    generated_answer: str,
    ground_truth_answer: str,
    dataset_name: Optional[str] = None,
    judge_model: Optional[str] = None,
    judge_kwargs: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Judge whether a generated answer correctly answers a query.

    The judge follows the RAGAS ``AnswerAccuracy`` / ``nv_accuracy`` end-to-end
    accuracy rubric: it asks the judge twice, once with the generated answer as
    the "User Answer" and once with the answer order reversed, parses a 0/2/4
    rating, scales each parsed rating by ``/ 4``, and averages the two scores.
    If only one of the two judge calls returns a parseable score, that score is
    used.

    - ``answer_acc``: a numeric score in ``[0, 1]``. Use ``1.0`` when the
      generated answer is correct according to the ground-truth answer, ``0.0``
      when it is incorrect, and ``0.5`` for the partial-credit rating.

    Recommended optional keys include:

    - ``status``: a short status string such as ``"judged"``.
    - ``rationale``: a concise explanation of the judgment.
    - ``judge_model``: the model identifier used for judging.
    - ``raw_judge_response``: a compact parsed representation of the judge
      response, if useful for debugging.

    Args:
        query_id: Query identifier from the evaluated dataset.
        query: Original user query.
        generated_answer: Final answer produced by the pipeline.
        ground_truth_answer: Reference answer loaded from the dataset.
        dataset_name: Optional dataset identifier recorded in the returned
            metadata. The rubric does not currently vary by dataset.
        judge_model: Optional LLM judge model identifier. If ``None``, uses
            :data:`DEFAULT_JUDGE_MODEL`.
        judge_kwargs: Optional judge configuration. Supported control keys are
            ``max_retries`` (default ``5``), ``temperature`` (default ``0.10``),
            and ``request_kwargs`` for each LiteLLM call. Other keys are passed
            through as LiteLLM request kwargs. String values of the form
            ``"os.environ/VAR_NAME"`` are resolved from the environment.

    Returns:
        A JSON-serializable dictionary containing at least numeric
        ``answer_acc``.
    """
    judge_config, request_kwargs = _prepare_judge_config(judge_model=judge_model, judge_kwargs=judge_kwargs)
    model = str(judge_config["judge_model"])
    max_retries = int(judge_config["max_retries"])
    temperature = float(judge_config["temperature"])

    prompt_1, prompt_2 = _build_accuracy_prompts(
        query=query, generated_answer=generated_answer, ground_truth_answer=ground_truth_answer
    )
    score_1 = _judge_with_retries(
        prompt=prompt_1,
        model=model,
        temperature=temperature,
        max_retries=max_retries,
        request_kwargs=request_kwargs,
    )
    score_2 = _judge_with_retries(
        prompt=prompt_2,
        model=model,
        temperature=temperature,
        max_retries=max_retries,
        request_kwargs=request_kwargs,
    )
    return _assemble_answer_output(
        score_1=score_1,
        score_2=score_2,
        model=model,
        judge_config=judge_config,
        dataset_name=dataset_name,
        query_id=query_id,
    )


async def aevaluate_answer_generation(
    *,
    query_id: str,
    query: str,
    generated_answer: str,
    ground_truth_answer: str,
    dataset_name: Optional[str] = None,
    judge_model: Optional[str] = None,
    judge_kwargs: Optional[Dict[str, Any]] = None,
    semaphore: Optional[asyncio.Semaphore] = None,
) -> Dict[str, Any]:
    """Async counterpart of :func:`evaluate_answer_generation`.

    Scoring semantics and the returned dictionary are identical to the sync
    version. The only differences are operational: the two order-swapped judge
    prompts are issued with ``litellm.acompletion`` and run concurrently, and
    when ``semaphore`` is provided each prompt's retry sequence acquires it,
    bounding the number of concurrent in-flight judge requests across every
    query judged with the same semaphore.
    """
    judge_config, request_kwargs = _prepare_judge_config(judge_model=judge_model, judge_kwargs=judge_kwargs)
    model = str(judge_config["judge_model"])
    max_retries = int(judge_config["max_retries"])
    temperature = float(judge_config["temperature"])

    prompt_1, prompt_2 = _build_accuracy_prompts(
        query=query, generated_answer=generated_answer, ground_truth_answer=ground_truth_answer
    )
    score_1, score_2 = await asyncio.gather(
        _ajudge_with_retries(
            prompt=prompt_1,
            model=model,
            temperature=temperature,
            max_retries=max_retries,
            request_kwargs=request_kwargs,
            semaphore=semaphore,
        ),
        _ajudge_with_retries(
            prompt=prompt_2,
            model=model,
            temperature=temperature,
            max_retries=max_retries,
            request_kwargs=request_kwargs,
            semaphore=semaphore,
        ),
    )
    return _assemble_answer_output(
        score_1=score_1,
        score_2=score_2,
        model=model,
        judge_config=judge_config,
        dataset_name=dataset_name,
        query_id=query_id,
    )
