# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Prompt registries and small prompt-building helpers.
"""

from .task_instructions import (  # noqa: F401
    BRIGHT_SHORT_INSTRUCTIONS,
    TASK_SHORT_INSTRUCTIONS,
    get_task_description,
    get_task_query_prefix_nemo,
)

__all__ = [
    "BRIGHT_SHORT_INSTRUCTIONS",
    "TASK_SHORT_INSTRUCTIONS",
    "get_task_description",
    "get_task_query_prefix_nemo",
]
