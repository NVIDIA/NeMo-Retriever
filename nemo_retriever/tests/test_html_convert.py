# SPDX-FileCopyrightText: Copyright (c) 2024-25, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Unit tests for nemo_retriever.common.modality.html.convert:
html_to_markdown, html_file_to_chunks_df, html_bytes_to_chunks_df.
"""

from pathlib import Path

import pandas as pd
import pytest

from nemo_retriever.common.modality.html.convert import (
    html_bytes_to_chunks_df,
    html_file_to_chunks_df,
    html_to_markdown,
    HtmlChunkParams,
)


class _MockTokenizer:
    """Minimal tokenizer: encode = split on spaces, decode = join."""

    def encode(self, text: str, add_special_tokens: bool = False):
        return text.split()

    def decode(self, ids, skip_special_tokens: bool = True):
        if isinstance(ids, (list, range)):
            return " ".join(str(i) for i in ids)
        return str(ids)


def test_html_to_markdown_str():
    pytest.importorskip("markitdown")
    html = "<html><body><p>Hello world</p></body></html>"
    md = html_to_markdown(html)
    assert isinstance(md, str)
    assert "Hello" in md or "world" in md


def test_html_to_markdown_bytes():
    pytest.importorskip("markitdown")
    html = b"<html><body><h1>Title</h1></body></html>"
    md = html_to_markdown(html)
    assert isinstance(md, str)
    assert "Title" in md


def test_html_to_markdown_path(tmp_path: Path):
    pytest.importorskip("markitdown")
    f = tmp_path / "page.html"
    f.write_text("<html><body><p>From file</p></body></html>", encoding="utf-8")
    md = html_to_markdown(str(f))
    assert isinstance(md, str)
    assert "From" in md or "file" in md


def test_html_file_to_chunks_df(tmp_path: Path, monkeypatch):
    pytest.importorskip("markitdown")
    pytest.importorskip("transformers")
    monkeypatch.setattr(
        "nemo_retriever.common.modality.html.convert._get_txt_tokenizer",
        lambda model_id, cache_dir=None: _MockTokenizer(),
    )
    f = tmp_path / "doc.html"
    f.write_text(
        "<html><body><h1>Heading</h1><p>First paragraph.</p><p>Second paragraph.</p></body></html>",
        encoding="utf-8",
    )
    df = html_file_to_chunks_df(
        str(f),
        params=HtmlChunkParams(max_tokens=512, overlap_tokens=0),
    )
    assert isinstance(df, pd.DataFrame)
    assert "text" in df.columns and "path" in df.columns and "page_number" in df.columns and "metadata" in df.columns
    assert len(df) >= 1
    assert df["path"].iloc[0] == str(f.resolve())
    assert df["page_number"].iloc[0] >= 1
    assert "source_path" in df["metadata"].iloc[0]
    assert "chunk_index" in df["metadata"].iloc[0]
    assert df["text"].iloc[0].strip()


def test_html_file_to_chunks_df_empty_content(tmp_path: Path):
    pytest.importorskip("markitdown")
    pytest.importorskip("transformers")
    f = tmp_path / "empty.html"
    f.write_text("<html><body></body></html>", encoding="utf-8")
    df = html_file_to_chunks_df(str(f), params=HtmlChunkParams(max_tokens=512))
    assert isinstance(df, pd.DataFrame)
    assert list(df.columns) == ["text", "path", "page_number", "metadata"]
    assert len(df) == 0


def test_html_bytes_to_chunks_df(tmp_path: Path, monkeypatch):
    pytest.importorskip("markitdown")
    pytest.importorskip("transformers")
    monkeypatch.setattr(
        "nemo_retriever.common.modality.html.convert._get_txt_tokenizer",
        lambda model_id, cache_dir=None: _MockTokenizer(),
    )
    html_bytes = b"<html><body><p>Chunk content from bytes.</p></body></html>"
    path = str(tmp_path / "virtual.html")
    df = html_bytes_to_chunks_df(html_bytes, path, params=HtmlChunkParams(max_tokens=512, overlap_tokens=0))
    assert isinstance(df, pd.DataFrame)
    assert "text" in df.columns and "path" in df.columns and "page_number" in df.columns and "metadata" in df.columns
    assert len(df) >= 1
    assert df["path"].iloc[0] == path
    assert "source_path" in df["metadata"].iloc[0]
    assert df["text"].iloc[0].strip()


@pytest.mark.parametrize("source_kind", ["file", "bytes"])
def test_html_chunk_params_encoding_controls_decoding(tmp_path: Path, monkeypatch, source_kind: str):
    pytest.importorskip("markitdown")
    monkeypatch.setattr(
        "nemo_retriever.common.modality.html.convert._get_txt_tokenizer",
        lambda model_id, cache_dir=None: _MockTokenizer(),
    )
    expected_text = "Café façade jalapeño año QA_LATIN1_268"
    html_bytes = f"<html><body><h1>{expected_text}</h1></body></html>".encode("latin-1")
    path = tmp_path / "latin1.html"
    path.write_bytes(html_bytes)

    def convert(encoding: str) -> str:
        params = HtmlChunkParams(max_tokens=512, overlap_tokens=0, encoding=encoding)
        if source_kind == "file":
            result = html_file_to_chunks_df(str(path), params=params)
        else:
            result = html_bytes_to_chunks_df(html_bytes, str(path), params=params)
        return result["text"].iloc[0]

    latin1_text = convert("latin-1")
    utf8_text = convert("utf-8")

    assert "Café façade jalapeño año" in latin1_text
    assert "Café façade jalapeño año" not in utf8_text
    assert "jalape�o a�o" in utf8_text


def test_html_bytes_to_chunks_df_falls_back_when_markitdown_returns_empty(tmp_path: Path, monkeypatch):
    pytest.importorskip("markitdown")
    monkeypatch.setattr(
        "nemo_retriever.common.modality.html.convert._get_txt_tokenizer",
        lambda model_id, cache_dir=None: _MockTokenizer(),
    )

    class _EmptyResult:
        text_content = ""

    class _EmptyMarkItDown:
        def convert_stream(self, _source, **_kwargs):
            return _EmptyResult()

    monkeypatch.setattr("markitdown.MarkItDown", _EmptyMarkItDown)

    html_bytes = b"<html><body><h1>Title</h1><p>body</p></body></html>"
    df = html_bytes_to_chunks_df(
        html_bytes,
        str(tmp_path / "virtual.html"),
        params=HtmlChunkParams(max_tokens=512, overlap_tokens=0),
    )

    assert len(df) == 1
    assert "Title" in df["text"].iloc[0]
    assert "body" in df["text"].iloc[0]


def test_html_to_markdown_fallback_ignores_noncontent_blocks(monkeypatch):
    pytest.importorskip("markitdown")

    class _EmptyResult:
        text_content = ""

    class _EmptyMarkItDown:
        def convert_stream(self, _source, **_kwargs):
            return _EmptyResult()

    monkeypatch.setattr("markitdown.MarkItDown", _EmptyMarkItDown)

    markdown = html_to_markdown(
        "<html><head><style>.hidden{display:none}</style></head>"
        "<body><script>ignored()</script><h1>Title</h1><p>body</p></body></html>"
    )

    assert "Title" in markdown
    assert "body" in markdown
    assert "ignored" not in markdown
    assert "hidden" not in markdown


def test_html_actor_custom_extractor_preserves_bytes_and_schema(monkeypatch):
    from nemo_retriever.operators.extract.html.ray_data import HtmlSplitActor

    monkeypatch.setattr(
        "nemo_retriever.common.modality.html.convert._get_txt_tokenizer",
        lambda model_id, cache_dir=None: _MockTokenizer(),
    )
    payload = b"<p>caf\xe9</p>"
    source = "https://example.test/page.html"

    def extract(raw):
        assert raw == payload
        return "custom extracted text"

    result = HtmlSplitActor(extractor=extract)(pd.DataFrame([{"bytes": payload, "path": source}]))
    row = result.iloc[0]
    assert row["text"] == row["content"] == "custom extracted text"
    assert row["path"] == source
    assert row["page_number"] == 1
    assert row["metadata"]["source_path"] == source
    assert row["metadata"]["chunk_index"] == 0


def test_html_actor_can_surface_an_extraction_failure(monkeypatch):
    from nemo_retriever.operators.extract.html.ray_data import HtmlSplitActor

    monkeypatch.setattr(
        "nemo_retriever.common.modality.html.convert._get_txt_tokenizer",
        lambda model_id, cache_dir=None: _MockTokenizer(),
    )
    payloads = pd.DataFrame(
        [
            {"bytes": b"failure", "path": "https://example.test/failed.html"},
            {"bytes": b"", "path": "https://example.test/empty.html"},
            {"bytes": b"valid", "path": "https://example.test/valid.html"},
        ]
    )

    def extract(raw):
        if raw == b"failure":
            raise ValueError("extractor failed")
        return raw.decode()

    result = HtmlSplitActor(extractor=extract)(payloads)
    assert result["text"].tolist() == ["valid"]
    with pytest.raises(ValueError, match="extractor failed"):
        HtmlSplitActor(extractor=extract, raise_on_error=True)(payloads)


_FACTORY_MODULE = """
CALLS = []


def make_extractor():
    CALLS.append(1)
    return lambda raw: "factory:" + raw.decode()


def not_a_factory_result():
    return "text"


VALUE = 3
"""


@pytest.fixture
def factory_module(tmp_path: Path, monkeypatch):
    from nemo_retriever.common.modality.html.convert import load_html_extractor

    module_name = f"html_extractor_factory_{tmp_path.name.replace('-', '_')}"
    (tmp_path / f"{module_name}.py").write_text(_FACTORY_MODULE, encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    load_html_extractor.cache_clear()
    monkeypatch.setattr(
        "nemo_retriever.common.modality.html.convert._get_txt_tokenizer",
        lambda model_id, cache_dir=None: _MockTokenizer(),
    )
    yield module_name
    load_html_extractor.cache_clear()


def test_html_chunk_params_extractor_reference_is_validated():
    from nemo_retriever.common.params import HtmlChunkParams

    assert HtmlChunkParams().extractor is None
    assert HtmlChunkParams(extractor=" pkg.mod:make ").extractor == "pkg.mod:make"
    for bad in ("pkg.mod", "pkg.mod:", ":make", "pkg mod:make", "pkg.mod:make()"):
        with pytest.raises(ValueError):
            HtmlChunkParams(extractor=bad)


def test_html_chunk_params_extractor_round_trips_through_model_dump():
    from nemo_retriever.common.params import HtmlChunkParams

    params = HtmlChunkParams(max_tokens=256, extractor="pkg.mod:make")
    assert HtmlChunkParams.model_validate(params.model_dump()) == params


def test_html_actor_builds_configured_extractor_once_per_process(factory_module):
    import importlib

    from nemo_retriever.common.params import HtmlChunkParams
    from nemo_retriever.operators.extract.html.ray_data import HtmlSplitActor

    params = HtmlChunkParams(extractor=f"{factory_module}:make_extractor")
    batch = pd.DataFrame([{"bytes": b"<p>x</p>", "path": "https://example.test/a.html"}])

    first = HtmlSplitActor(params=params)(batch)
    second = HtmlSplitActor(params=params)(batch)

    assert first["text"].tolist() == second["text"].tolist() == ["factory:<p>x</p>"]
    assert importlib.import_module(factory_module).CALLS == [1]


def test_html_actor_explicit_extractor_overrides_configured_factory(factory_module):
    from nemo_retriever.common.params import HtmlChunkParams
    from nemo_retriever.operators.extract.html.ray_data import HtmlSplitActor

    params = HtmlChunkParams(extractor=f"{factory_module}:make_extractor")
    batch = pd.DataFrame([{"bytes": b"raw", "path": "https://example.test/a.html"}])

    result = HtmlSplitActor(params=params, extractor=lambda raw: "explicit")(batch)

    assert result["text"].tolist() == ["explicit"]


@pytest.mark.parametrize(
    ("attribute", "error", "match"),
    [
        ("missing_factory", ValueError, "does not resolve"),
        ("VALUE", TypeError, "is not callable"),
        ("not_a_factory_result", TypeError, "returned a non-callable"),
    ],
)
def test_html_actor_rejects_unusable_extractor_factories(factory_module, attribute, error, match):
    from nemo_retriever.common.params import HtmlChunkParams
    from nemo_retriever.operators.extract.html.ray_data import HtmlSplitActor

    batch = pd.DataFrame([{"bytes": b"raw", "path": "https://example.test/a.html"}])
    with pytest.raises(error, match=match):
        HtmlSplitActor(params=HtmlChunkParams(extractor=f"{factory_module}:{attribute}"))(batch)


def test_html_actor_rejects_unimportable_extractor_module():
    from nemo_retriever.common.params import HtmlChunkParams
    from nemo_retriever.operators.extract.html.ray_data import HtmlSplitActor

    batch = pd.DataFrame([{"bytes": b"raw", "path": "https://example.test/a.html"}])
    with pytest.raises(ValueError, match="Cannot import HTML extractor module"):
        HtmlSplitActor(params=HtmlChunkParams(extractor="no_such_html_extractor_pkg.mod:make"))(batch)


def test_split_config_chunk_override_keeps_configured_html_extractor():
    from nemo_retriever.common.params import HtmlChunkParams, TextChunkParams
    from nemo_retriever.operators.graph_ops.multi_type_extract_operator import MultiTypeExtractCPUActor

    operator = MultiTypeExtractCPUActor(
        html_params=HtmlChunkParams(extractor="pkg.mod:make"),
        split_config={"html": TextChunkParams(max_tokens=128)},
    )

    effective = operator._effective_chunk_params("html")
    assert isinstance(effective, HtmlChunkParams)
    assert effective.max_tokens == 128
    assert effective.extractor == "pkg.mod:make"


def test_html_actor_accepts_plain_text_chunk_params():
    from nemo_retriever.common.params import TextChunkParams
    from nemo_retriever.operators.extract.html.ray_data import HtmlSplitCPUActor

    actor = HtmlSplitCPUActor(params=TextChunkParams(max_tokens=128), raise_on_error=True)
    assert actor._params.max_tokens == 128
    assert actor._params.extractor is None


def test_html_actor_empty_bytes_yield_no_chunks_without_extractor():
    from nemo_retriever.operators.extract.html.ray_data import HtmlSplitCPUActor

    batch = pd.DataFrame([{"bytes": b"", "path": "https://example.test/empty.html"}])
    out = HtmlSplitCPUActor(raise_on_error=True).process(batch)
    assert out.empty


def test_split_config_html_params_without_extractor_keep_configured_extractor():
    from nemo_retriever.common.params import HtmlChunkParams, resolve_split_params
    from nemo_retriever.operators.graph_ops.multi_type_extract_operator import MultiTypeExtractCPUActor

    operator = MultiTypeExtractCPUActor(
        html_params=HtmlChunkParams(extractor="pkg.mod:make"),
        split_config=resolve_split_params({"html": {"max_tokens": 128}}),
    )

    effective = operator._effective_chunk_params("html")
    assert effective.max_tokens == 128
    assert effective.extractor == "pkg.mod:make"
