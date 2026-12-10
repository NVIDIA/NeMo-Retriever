# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import sys
from types import ModuleType

import pytest

torch = pytest.importorskip("torch")

from retrieval_bench.singletons import colembed_retriever as colembed_mod  # noqa: E402
from retrieval_bench.singletons import nemotron_colembed_vl_v2_retriever as colembed_vl_mod  # noqa: E402
from retrieval_bench.singletons import nemotron_embed_vl_dense_retriever as vl_dense_mod  # noqa: E402


class _FakeModel:
    def __init__(self) -> None:
        self.to_calls: list[str] = []
        self.eval_called = False

    def to(self, device: str):
        self.to_calls.append(str(device))
        return self

    def eval(self):
        self.eval_called = True
        return self


def _install_fake_transformers(monkeypatch, calls: list[tuple[str, dict]]) -> None:
    transformers = ModuleType("transformers")

    class AutoModel:
        @staticmethod
        def from_pretrained(model_id: str, **kwargs):
            calls.append((str(model_id), dict(kwargs)))
            return _FakeModel()

    transformers.AutoModel = AutoModel
    monkeypatch.setitem(sys.modules, "transformers", transformers)


def test_text_colembed_load_model_uses_configured_cuda_device_map(monkeypatch):
    calls: list[tuple[str, dict]] = []
    _install_fake_transformers(monkeypatch, calls)
    monkeypatch.setattr(colembed_mod.torch.cuda, "is_available", lambda: True)

    state = colembed_mod._ColEmbedState.__new__(colembed_mod._ColEmbedState)
    state.model_id = "fake/text-colembed"
    state.device = "cuda:1"

    model = state._load_model()

    assert calls[0][1]["device_map"] == "cuda:1"
    assert state.device == "cuda:1"
    assert model.eval_called


def test_vl_colembed_load_model_moves_to_configured_cuda_device(monkeypatch):
    calls: list[tuple[str, dict]] = []
    _install_fake_transformers(monkeypatch, calls)
    monkeypatch.setattr(colembed_vl_mod.torch.cuda, "is_available", lambda: True)

    state = colembed_vl_mod._NemotronColEmbedVLV2State.__new__(colembed_vl_mod._NemotronColEmbedVLV2State)
    state.model_id = "fake/vl-colembed"
    state.device = "cuda:1"

    model = state._load_model()

    assert calls[0][0] == "fake/vl-colembed"
    assert model.to_calls == ["cuda:1"]
    assert state.device == "cuda:1"
    assert model.eval_called


def test_vl_dense_load_model_moves_to_configured_cuda_device(monkeypatch):
    calls: list[tuple[str, dict]] = []
    _install_fake_transformers(monkeypatch, calls)
    monkeypatch.setattr(vl_dense_mod.torch.cuda, "is_available", lambda: True)

    state = vl_dense_mod._NemotronVLDenseState.__new__(vl_dense_mod._NemotronVLDenseState)
    state.model_id = "fake/vl-dense"
    state.device = "cuda:1"

    model = state._load_model()

    assert calls[0][0] == "fake/vl-dense"
    assert model.to_calls == ["cuda:1"]
    assert state.device == "cuda:1"
    assert model.eval_called
