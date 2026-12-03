# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Scoped bidirectional attention and trained N3.5 classification-head loading."""

from collections.abc import Iterable

import torch
from vllm.config import VllmConfig
from vllm.model_executor.layers.attention import EncoderOnlyAttention
from vllm.model_executor.layers.pooler import DispatchPooler
from vllm.model_executor.models.transformers import TransformersMultiModalEmbeddingModel
from vllm.model_executor.models.transformers.pooling import ClassifierWithReshape

from nemo_retriever.models.inference.nemotron35_vllm import validate_bidirectional_config


class _RerankClassifier(ClassifierWithReshape, torch.nn.Linear):
    """Retain the sequence dimension used by vLLM's classification head."""


class NRLNemotron35RerankModel(TransformersMultiModalEmbeddingModel):
    """Use mean pooling and the checkpoint's trained head without a sigmoid."""

    default_seq_pooling_type: str = "MEAN"
    score_type: str = "cross-encoder"

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        """Build the checkpoint's single-logit head without an HF classifier lookup.

        The multimodal backbone still uses vLLM's Transformers integration.
        Classification metadata may be absent from quantized checkpoints, so
        construct the known N3.5 head directly instead of asking Transformers
        to instantiate an entire sequence-classification model on meta.

        Args:
            vllm_config: vLLM model and runtime configuration, including the
                checkpoint, device, classification-head dtype, and pooling settings.
            prefix: Module-name prefix forwarded to vLLM's backbone constructor.
                Defaults to an empty string.

        Raises:
            ValueError: If the checkpoint does not have one label; select a compatible
                single-logit Nemotron 3.5 reranking checkpoint.
        """
        if vllm_config.model_config.hf_config.num_labels != 1:
            raise ValueError("N3.5 reranking requires one label; select a single-logit reranking checkpoint.")
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        # Register the head before its pooler alias to retain classifier.weight
        # as the canonical parameter name for loading and model inspection.
        del self.pooler
        with torch.device("meta"):
            self.classifier = _RerankClassifier(self.text_config.hidden_size, 1, bias=False)
        self.init_parameters(self.classifier, dtype=self.model_config.head_dtype)
        self.pooler = DispatchPooler.for_seq_cls(self.model_config.pooler_config, classifier=self.classifier)

    def _get_attn_cls(self) -> type[EncoderOnlyAttention]:
        """Select bidirectional attention using the vLLM 0.32 construction hook.

        Raises:
            ValueError: If checkpoint attention or pooling configuration is invalid.
        """
        validate_bidirectional_config(self.config, self.text_config)
        if getattr(self.text_config, "pooling", None) != "avg":
            raise ValueError("The N3.5 reranker requires mean pooling.")
        return EncoderOnlyAttention

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        """Load all weights and map the trained scoring head to vLLM's head.

        Args:
            weights: Checkpoint tensor names and values.

        Returns:
            Names of weights successfully loaded by vLLM.

        Raises:
            RuntimeError: If the trained classification head was not loaded.
            ValueError: If checkpoint tensors are incompatible.
        """
        mapped = (
            ("classifier.weight" if name == "language_model.score.weight" else name, value) for name, value in weights
        )
        loaded = super().load_weights(mapped)
        if "classifier.weight" not in loaded:
            raise RuntimeError("Nemotron 3.5 reranker trained classification head was not loaded.")
        return loaded
