# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""URL and resource validation for per-request webhook sinks."""

from __future__ import annotations

import math
from typing import Any
from urllib.parse import unquote, urlsplit

MAX_WEBHOOK_TIMEOUT_S = 30.0
MAX_WEBHOOK_RETRIES = 3
MAX_WEBHOOK_URL_LENGTH = 8192
MAX_WEBHOOK_DECODE_DEPTH = 3


def webhook_destination(url: str) -> tuple[tuple[str, str, int], str, str]:
    """Parse an HTTP destination using the transport's hostname normalization.

    Args:
        url: Absolute HTTP(S) URL, at most 8192 characters long, without
            userinfo, fragments, traversal, or encoded path separators.

    Returns:
        A tuple containing the normalized (scheme, hostname, effective port)
        origin, the original path (or ``/``), and the original query string.

    Raises:
        ValueError: If the destination is malformed, ambiguous, too long,
            contains a forbidden path segment, or requires more than three
            percent-decoding passes to validate a segment.
    """
    if isinstance(url, str) and len(url) > MAX_WEBHOOK_URL_LENGTH:
        raise ValueError(f"Webhook URL must be at most {MAX_WEBHOOK_URL_LENGTH} characters.")
    if not isinstance(url, str) or not url or any(ord(c) <= 32 or ord(c) == 127 for c in url) or "\\" in url:
        raise ValueError("Webhook URL must be an absolute HTTP(S) URL without whitespace or backslashes.")
    parts = urlsplit(url)
    if (
        parts.scheme not in {"http", "https"}
        or not parts.hostname
        or parts.username is not None
        or parts.password is not None
        or "%" in parts.netloc
        or parts.fragment
    ):
        raise ValueError("Webhook URL must have an HTTP(S) origin without userinfo or a fragment.")
    port = parts.port if parts.port is not None else (443 if parts.scheme == "https" else 80)
    if not 0 < port <= 65535:
        raise ValueError("Webhook URL must specify a valid destination port.")
    # Use the same public preparation API as Requests' transport, rather than
    # Python's IDNA codec, which maps some distinct Unicode domains together.
    from requests import PreparedRequest, RequestException

    prepared = PreparedRequest()
    try:
        prepared.prepare_url(url, None)
    except RequestException as exc:
        raise ValueError("Webhook URL cannot be prepared for HTTP delivery.") from exc
    origin = (parts.scheme, urlsplit(prepared.url).hostname, port)
    path = parts.path or "/"
    for segment in path.split("/"):
        decoded = segment
        for depth in range(MAX_WEBHOOK_DECODE_DEPTH + 1):
            if decoded in {".", ".."} or any(c in decoded for c in "/\\?#"):
                raise ValueError("Webhook URL path must not contain traversal or encoded separators.")
            next_decoded = unquote(decoded)
            if next_decoded == decoded:
                break
            if depth == MAX_WEBHOOK_DECODE_DEPTH:
                raise ValueError("Webhook URL path exceeds the percent-decoding depth limit.")
            decoded = next_decoded
    return origin, path, parts.query


def validate_webhook_delivery(params: dict[str, Any]) -> None:
    """Reject client-controlled delivery settings outside service limits.

    Args:
        params: Webhook parameters. Timeout defaults to 30 seconds and retries
            to three when absent. Custom headers cannot override authority.

    Returns:
        None. The input dictionary is validated without modification.

    Raises:
        ValueError: If timeout is not a finite number in ``(0, 30]``, retries
            are not an integer in ``[0, 3]``, or headers override authority or
            are not a dictionary. Booleans are not accepted as numeric limits.
    """
    timeout = params.get("timeout_s", 30.0)
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)):
        raise ValueError("webhook_params.timeout_s must be a finite number.")
    if not 0 < timeout <= MAX_WEBHOOK_TIMEOUT_S or not math.isfinite(timeout):
        raise ValueError(f"webhook_params.timeout_s must be greater than 0 and at most {MAX_WEBHOOK_TIMEOUT_S:g}.")
    retries = params.get("max_retries", 3)
    if isinstance(retries, bool) or not isinstance(retries, int) or not 0 <= retries <= MAX_WEBHOOK_RETRIES:
        raise ValueError(f"webhook_params.max_retries must be an integer from 0 to {MAX_WEBHOOK_RETRIES}.")
    headers = params.get("headers") or {}
    if not isinstance(headers, dict) or any(str(key).lower() in {"host", ":authority"} for key in headers):
        raise ValueError("webhook_params.headers must not override the destination authority.")
