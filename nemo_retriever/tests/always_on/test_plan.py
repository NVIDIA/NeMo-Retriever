# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import ray

from nemo_retriever.always_on.stages import plan_pdf_stages
from nemo_retriever.common.params.models import EmbedParams, ExtractParams


def test_the_default_pdf_graph_plans_without_starting_actors():
    """plan_pdf_stages reads RayDataExecutor internals; this fails loudly if a core refactor moves them."""
    ray.init(num_cpus=8, num_gpus=1, include_dashboard=False)  # a logical GPU: nothing is placed on it
    try:
        plans = plan_pdf_stages(ray, ExtractParams(), EmbedParams())
    finally:
        ray.shutdown()
    names = [plan.name for plan in plans]
    assert names[:3] == ["DocToPdfConversionActor", "PDFSplitActor", "PDFExtractionActor"]
    assert {"PageElementDetectionActor", "OCRActor"} <= set(names) and names[-1] == "_BatchEmbedActor"
    assert all(plan.actors >= 1 and plan.batch_rows >= 1 for plan in plans)
    assert {plan.name for plan in plans if plan.num_gpus > 0} >= {"PageElementDetectionActor", "_BatchEmbedActor"}
