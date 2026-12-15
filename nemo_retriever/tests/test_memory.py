# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
import hashlib
import threading
import time
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from fastmcp import Client
from fastmcp.exceptions import ToolError
from typer.testing import CliRunner

from nemo_retriever import memory
from nemo_retriever.cli.main import app as root_app
from nemo_retriever.memory import Memory, create_server

DIM = 32


def bag_of_words(text: str) -> list[float]:
    vector = [0.0] * DIM
    for word in text.lower().split():
        vector[int(hashlib.sha256(word.encode()).hexdigest(), 16) % DIM] += 1.0
    return vector


def open_fake(uri: Path, dim: int = DIM) -> Memory:
    def embed(text: str) -> list[float]:
        return bag_of_words(text)[:dim] + [0.0] * max(0, dim - DIM)

    return Memory(str(uri), passage=embed, query=embed)


def call(mcp: Any, tool: str, **arguments: Any) -> Any:
    async def run() -> Any:
        async with Client(mcp) as client:
            return (await client.call_tool(tool, arguments)).structured_content

    return asyncio.run(run())


def test_save_with_existing_key_replaces_the_fact(tmp_path: Path) -> None:
    mem = open_fake(tmp_path)
    mem.save("INC-4821 is assigned to Ana", key="INC-4821.assignee")
    mem.save("INC-4821 is assigned to Bo", key="INC-4821.assignee")

    hits = mem.search("INC-4821 assigned", top_k=10)

    assert [(h["key"], h["text"], h["seq"]) for h in hits] == [("INC-4821.assignee", "INC-4821 is assigned to Bo", 2)]


def test_keys_are_stored_exactly(tmp_path: Path) -> None:
    mem = open_fake(tmp_path)
    mem.save("vendor a ships late", key="vendor/a delay")
    mem.save("vendor a ships early", key="vendor_a_delay")

    assert sorted(h["key"] for h in mem.search("vendor a ships")) == ["vendor/a delay", "vendor_a_delay"]


def test_save_without_key_is_idempotent(tmp_path: Path) -> None:
    mem = open_fake(tmp_path)
    first = mem.save("the plant closes on Fridays")
    second = mem.save("the plant closes on Fridays")

    assert first == second
    assert len(mem.search("plant Fridays")) == 1


def test_search_returns_closest_first_with_save_time(tmp_path: Path) -> None:
    mem = open_fake(tmp_path)
    mem.save("red apples are sweet")
    mem.save("blue whales are large")

    hits = mem.search("blue whales", top_k=1)

    assert [h["text"] for h in hits] == ["blue whales are large"]
    assert hits[0]["saved_at"].endswith("+00:00")
    assert hits[0]["distance"] >= 0.0


def test_reopening_keeps_facts_and_continues_seq(tmp_path: Path) -> None:
    open_fake(tmp_path).save("first fact", key="a")
    reopened = open_fake(tmp_path)
    reopened.save("second fact", key="b")

    assert {h["key"]: h["seq"] for h in reopened.search("fact")} == {"a": 1, "b": 2}


def test_reopening_with_a_different_dimension_fails(tmp_path: Path) -> None:
    open_fake(tmp_path).save("fact")

    with pytest.raises(ValueError, match="schema"):
        open_fake(tmp_path, dim=DIM * 2)


def test_with_block_closes_the_memory(tmp_path: Path) -> None:
    closed: list[bool] = []
    with Memory(str(tmp_path), passage=bag_of_words, query=bag_of_words, close=lambda: closed.append(True)):
        pass

    assert closed == [True]


def test_failed_local_open_unloads_its_model_and_keeps_other_warmed_models(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from nemo_retriever.common.params import EmbedParams
    from nemo_retriever.models import local_embedder_spec, warmup_registry
    from nemo_retriever.operators.embed import gpu_operator, operators

    unloaded: list[bool] = []
    model = type("Model", (), {"unload": lambda self: unloaded.append(True)})()
    spec = type("Spec", (), {"create": lambda self: model})()
    seen: list[object] = []

    class FakeGPUOperator:
        def __init__(self, params: EmbedParams) -> None:
            self.params = params
            seen.append(warmup_registry.get_warmed_model("embed"))

        def __call__(self, df: pd.DataFrame) -> pd.DataFrame:
            return pd.DataFrame({self.params.output_column: [bag_of_words(t) for t in df[self.params.text_column]]})

    monkeypatch.setattr(gpu_operator, "_BatchEmbedActor", FakeGPUOperator)
    monkeypatch.setattr(operators._BatchEmbedActor, "resolve_operator_class", lambda **_: FakeGPUOperator)
    monkeypatch.setattr(local_embedder_spec.LocalEmbedderSpec, "from_config", lambda config: spec)
    open_fake(tmp_path, dim=DIM * 2).save("fact")
    other, ocr = object(), object()

    with warmup_registry.lend_warmed_model("ocr", ocr, spec), warmup_registry.lend_warmed_model(
        "embed", other, object()
    ):
        with pytest.raises(ValueError, match="schema"):
            memory.open_memory(str(tmp_path), EmbedParams())

        assert seen == [model, model]
        assert unloaded == [True]
        assert warmup_registry.get_warmed_model("embed") is other
        assert warmup_registry.get_warmed_model("ocr") is ocr


def test_text_the_operator_splits_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    from nemo_retriever.common.params import EmbedParams
    from nemo_retriever.operators.embed import operators

    split = lambda params: lambda df: pd.DataFrame({"embedding": [[1.0]] * 2})  # noqa: E731
    monkeypatch.setattr(operators._BatchEmbedActor, "resolve_operator_class", lambda **_: split)

    with pytest.raises(ValueError, match="too long"):
        memory.nrl_embedder(EmbedParams(), threading.Lock())("a long fact")


def test_server_exposes_only_save_and_search(tmp_path: Path) -> None:
    mcp = create_server(open_fake(tmp_path))

    async def tool_names() -> set[str]:
        async with Client(mcp) as client:
            return {tool.name for tool in await client.list_tools()}

    assert asyncio.run(tool_names()) == {"save", "search"}


def test_server_saves_and_caps_top_k(tmp_path: Path) -> None:
    mcp = create_server(open_fake(tmp_path))
    for i in range(25):
        assert call(mcp, "save", text=f"fact number {i}", key=f"k{i}") == {"key": f"k{i}"}

    hits = call(mcp, "search", query="fact number", top_k=50)["result"]

    assert len(hits) == memory.MAX_TOP_K
    assert set(hits[0]) == {"key", "text", "saved_at", "seq", "distance"}


def test_slow_save_returns_a_tool_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    mem = open_fake(tmp_path)

    def slow_save(text: str, key: str | None = None) -> str:
        time.sleep(1.0)
        return "late"

    monkeypatch.setattr(mem, "save", slow_save)
    monkeypatch.setattr(memory, "SAVE_TIMEOUT_S", 0.05)

    with pytest.raises(ToolError, match="did not finish save"):
        call(create_server(mem), "save", text="slow fact")


def test_cli_registers_memory_serve() -> None:
    result = CliRunner().invoke(root_app, ["memory", "serve", "--help"])

    assert result.exit_code == 0, result.output
    assert "--embed-invoke-url" in result.output
