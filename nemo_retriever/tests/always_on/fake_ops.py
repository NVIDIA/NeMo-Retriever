# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os
import threading
import time

import pandas as pd
import torch

from nemo_retriever.always_on import stages
from nemo_retriever.models.inference.embedding_input import EmbeddingInputPolicy
from nemo_retriever.operators.abstract_operator import AbstractOperator
from nemo_retriever.operators.gpu_operator import GPUOperator


class _Chars:
    """Tokenizer stand-in: one token per character."""

    def encode(self, text, add_special_tokens=True):
        return [ord(c) for c in text]

    def decode(self, ids, skip_special_tokens=False):
        return "".join(map(chr, ids))


def _policy(kwargs):
    return EmbeddingInputPolicy(
        tokenizer=_Chars(), max_tokens=32 if kwargs["input_type"] == "passage" else 8, prefix=""
    )


stages.configure_embedding_input_policy = _policy  # the fake model has no tokenizer to resolve; runs in each worker


class Split(AbstractOperator):
    """CPU: one row per word."""

    def preprocess(self, data, **kwargs):
        return data

    def process(self, data, **kwargs):
        rows = [{**row, "text": word} for row in data.to_dict("records") for word in row["text"].split()]
        return pd.DataFrame(rows, columns=list(data.columns))

    def postprocess(self, data, **kwargs):
        return data


class Empty(AbstractOperator):
    """CPU: returns a frame with no rows and no columns, as NRL's split does for a zero-page PDF."""

    def preprocess(self, data, **kwargs):
        return data

    def process(self, data, **kwargs):
        if (data["text"] == "untagged").any():
            return pd.DataFrame({"text": ["error row"]})
        return pd.DataFrame()

    def postprocess(self, data, **kwargs):
        return data


class _Model:
    def embed(self, texts):
        return torch.tensor([[len(t), 0.0] for t in texts], dtype=torch.bfloat16)

    def embed_queries(self, texts):
        return torch.tensor([[len(t), 1.0] for t in texts], dtype=torch.bfloat16)


class Upper(AbstractOperator, GPUOperator):
    """GPU stand-in: fixed cost per call, so batching shows up as fewer calls."""

    def __init__(self):
        super().__init__()
        self._model = _Model()
        self._serial = threading.Lock()
        self._kwargs = {"embed_model_name": "fake", "embed_model_revision": "0"}

    def preprocess(self, data, **kwargs):
        return data

    def process(self, data, **kwargs):
        time.sleep(0.02)
        if (data["text"] == "exit").any():
            os._exit(1)
        if (data["text"] == "boom").any():
            raise RuntimeError("boom")
        if (data["text"] == "pid").all():
            return data.assign(text=str(os.getpid()))
        return data.assign(text=data["text"].str.upper())

    def postprocess(self, data, **kwargs):
        return data
