# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Public dataset-loading import paths remain compatible."""


def test_top_level_exports_both_dataset_loader_names():
    from retrieval_bench import __all__, load_benchmark_dataset, load_vidore_dataset, pipeline_evaluation

    assert load_vidore_dataset is pipeline_evaluation.load_vidore_dataset
    assert load_benchmark_dataset is pipeline_evaluation.load_benchmark_dataset
    assert {"load_vidore_dataset", "load_benchmark_dataset"} <= set(__all__)
