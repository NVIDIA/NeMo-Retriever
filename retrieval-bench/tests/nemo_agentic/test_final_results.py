# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Final-results prompt guidance must match its tool-call schema."""

import re

import pytest

from retrieval_bench.nemo_agentic.tool_helpers import FinalResults


@pytest.mark.parametrize("include_msg", [True, False])
def test_final_results_described_field_matches_schema(include_msg):
    tool = FinalResults(include_msg=include_msg)
    function = tool.spec["function"]
    field = re.search(r"The (\w+) field should be set", function["description"]).group(1)
    assert field in function["parameters"]["properties"]
    assert field in function["parameters"]["required"]
    arguments = {"doc_ids": ["d1"], field: "true"}
    if include_msg:
        arguments["message"] = "Found the relevant document."
    assert tool._call(**arguments) == tool.correct_call_return_value
