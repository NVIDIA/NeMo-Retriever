# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Reranker attention selection for the current vLLM construction hook."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("vllm")

from transformers import AutoModelForSequenceClassification
from vllm import PoolingParams
from vllm.config import PoolerConfig, set_current_vllm_config

from nemo_retriever.models.local.nemotron35_rerank_vllm import (
    EncoderOnlyAttention,
    NRLNemotron35RerankModel,
    TransformersMultiModalEmbeddingModel,
)


def _profile():
    return SimpleNamespace(
        config=SimpleNamespace(model_type="mistral3"),
        text_config=SimpleNamespace(model_type="ministral3", is_causal=False, pooling="avg"),
    )


def test_current_hook_uses_bidirectional_attention():
    assert NRLNemotron35RerankModel._get_attn_cls(_profile()) is EncoderOnlyAttention


@pytest.mark.parametrize(
    "target,field,value",
    [
        ("config", "model_type", "llama"),
        ("text_config", "model_type", "llama"),
        ("text_config", "is_causal", True),
        ("text_config", "pooling", "last"),
    ],
)
def test_current_hook_rejects_incompatible_checkpoint(target, field, value):
    model = _profile()
    setattr(getattr(model, target), field, value)
    with pytest.raises(ValueError):
        NRLNemotron35RerankModel._get_attn_cls(model)


@pytest.mark.parametrize("auto_map", [None, {"AutoModelForSequenceClassification": "model.Classifier"}])
@pytest.mark.parametrize("hidden_size", [2048, 4096])
def test_classifier_uses_trained_head_and_raw_mean_pooled_scores(auto_map, hidden_size):
    """Missing HF metadata must not affect classifier construction or scoring."""
    config = SimpleNamespace(num_labels=1, auto_map=auto_map)
    model_config = SimpleNamespace(
        hf_config=config,
        head_dtype=torch.float32,
        pooler_config=PoolerConfig(seq_pooling_type="MEAN", tok_pooling_type="ALL", use_activation=False),
    )
    vllm_config = SimpleNamespace(
        model_config=model_config,
        scheduler_config=SimpleNamespace(enable_chunked_prefill=False, async_scheduling=False),
    )

    def initialize_backbone(self, *, vllm_config, prefix):
        torch.nn.Module.__init__(self)
        self.model_config = vllm_config.model_config
        self.text_config = SimpleNamespace(hidden_size=hidden_size)
        self.device_config = SimpleNamespace(device=torch.device("cpu"))
        self.ignore_unexpected_prefixes = []
        self.ignore_unexpected_suffixes = []
        self.hf_to_vllm_mapper = None
        self.pooler = torch.nn.Identity()

    registry_before = dict(AutoModelForSequenceClassification._model_mapping._extra_content)
    with (
        patch.object(TransformersMultiModalEmbeddingModel, "__init__", initialize_backbone),
        patch.object(AutoModelForSequenceClassification, "from_config", side_effect=AssertionError("HF lookup")),
        set_current_vllm_config(vllm_config),
    ):
        model = NRLNemotron35RerankModel(vllm_config=vllm_config)

    assert dict(AutoModelForSequenceClassification._model_mapping._extra_content) == registry_before
    assert model.score_type == "cross-encoder"
    assert model.classifier.weight.shape == (1, hidden_size)
    assert model.classifier.weight.dtype == torch.float32
    assert model.classifier.bias is None
    assert set(dict(model.named_parameters())) == {"classifier.weight"}
    assert model.pooler.get_supported_tasks() == {"classify", "token_classify"}

    weight = torch.zeros((1, hidden_size))
    weight[:, :4] = torch.tensor([[2.0, -1.0, 3.0, 0.5]])
    assert model.load_weights([("language_model.score.weight", weight)]) == {"classifier.weight"}
    torch.testing.assert_close(model.classifier.weight, weight)
    cursor = SimpleNamespace(prompt_lens_cpu=torch.tensor([2, 1]), is_partial_prefill=lambda: False)
    metadata = SimpleNamespace(
        get_pooling_cursor=lambda: cursor,
        pooling_params=[PoolingParams(task="classify", use_activation=False) for _ in range(2)],
    )
    hidden = torch.zeros((3, hidden_size), dtype=torch.bfloat16)
    hidden[:, :4] = torch.tensor([[1, 2, 3, 4], [3, 4, 5, 6], [-1, 0, 2, 3]], dtype=torch.bfloat16)
    with patch("vllm.utils.torch_utils.is_pin_memory_available", return_value=False):
        scores = model.pooler.poolers_by_task["classify"](hidden, metadata)
    torch.testing.assert_close(scores, torch.tensor([[[15.5]], [[5.5]]]))


def test_classifier_rejects_multiple_labels_before_loading_backbone():
    config = SimpleNamespace(model_config=SimpleNamespace(hf_config=SimpleNamespace(num_labels=2)))
    with patch.object(TransformersMultiModalEmbeddingModel, "__init__") as initialize:
        with pytest.raises(ValueError, match="select a single-logit reranking checkpoint"):
            NRLNemotron35RerankModel(vllm_config=config)
    initialize.assert_not_called()
