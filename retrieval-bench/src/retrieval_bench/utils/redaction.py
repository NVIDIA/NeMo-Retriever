# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Helpers for redacting sensitive credentials before persisting artifacts."""

from __future__ import annotations

from typing import Any

SENSITIVE_OUTPUT_KEYS = frozenset({"api_key", "hf_token", "headers", "extra_headers", "authorization"})


def redact_sensitive_data(value: Any) -> Any:
    """Recursively redact sensitive keys from dicts/lists/tuples before persisting."""
    if isinstance(value, dict):
        return {
            k: ("<redacted>" if str(k).lower() in SENSITIVE_OUTPUT_KEYS else redact_sensitive_data(v))
            for k, v in value.items()
        }
    if isinstance(value, list):
        return [redact_sensitive_data(item) for item in value]
    if isinstance(value, tuple):
        return tuple(redact_sensitive_data(item) for item in value)
    return value
