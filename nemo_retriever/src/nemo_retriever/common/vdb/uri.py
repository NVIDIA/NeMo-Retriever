# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Destination normalization for per-request vector database sinks."""

from __future__ import annotations

from typing import Any


def normalize_vdb_upload_kwargs(vdb_kwargs: dict[str, Any] | None) -> dict[str, Any]:
    """Return kwargs with one explicit ``uri`` for validation and execution.

    Service requests must never rely on a backend's implicit local default.
    ``lancedb_uri`` is accepted as a compatibility alias for ``uri``.

    Args:
        vdb_kwargs: Backend keyword arguments containing an explicit ``uri``
            or ``lancedb_uri``. When both are present, their values must match.

    Returns:
        A copy of the backend arguments with the destination stored as ``uri``
        and the compatibility alias removed. Other arguments are preserved.

    Raises:
        ValueError: If the arguments are not an object, no destination is
            supplied, a destination is not a non-empty string, or the two
            destination fields conflict. URI scheme policy is checked separately.
    """
    if vdb_kwargs is not None and not isinstance(vdb_kwargs, dict):
        raise ValueError("vdb_upload_params.vdb_kwargs must be an object.")
    normalized = dict(vdb_kwargs or {})
    for key in ("uri", "lancedb_uri"):
        if key in normalized:
            value = normalized[key]
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"vdb_upload_params.vdb_kwargs.{key} must be a non-empty string.")
    if "uri" in normalized and "lancedb_uri" in normalized:
        if normalized["uri"] != normalized["lancedb_uri"]:
            raise ValueError("vdb_upload_params.vdb_kwargs.uri and lancedb_uri must match when both are provided.")
    if "lancedb_uri" in normalized:
        normalized["uri"] = normalized.pop("lancedb_uri")
    if "uri" not in normalized:
        raise ValueError(
            "vdb_upload_params.vdb_kwargs must include an explicit 'uri' "
            "(or 'lancedb_uri'); no local fallback is allowed in service run_mode."
        )
    return normalized
