# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Lossless admission for remote text with independent UTF-8 byte/token limits."""

from __future__ import annotations

import json
from types import SimpleNamespace

import httpx
import huggingface_hub
import pandas as pd
import pytest
from tokenizers import Tokenizer
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.models import BPE
from tokenizers.normalizers import Replace
from tokenizers.pre_tokenizers import ByteLevel

from nemo_retriever.common.modality.txt import tokenizer_provider
from nemo_retriever.common.modality.txt.tokenizer_provider import _FastTokenizer
from nemo_retriever.common.params.models import EmbedParams
from nemo_retriever.models import (
    NEMOTRON_35_EMBED_BF16_MODEL,
    NEMOTRON_35_EMBED_MODEL,
    NEMOTRON_35_EMBED_NVFP4_MODEL,
)
from nemo_retriever.models.inference import embedding_input, main_text_embed, runtime
from nemo_retriever.models.inference.embedding_input import EmbeddingInputPolicy
from nemo_retriever.models.inference.retrieval_template import load_retrieval_template
from nemo_retriever.operators.embed.cpu_operator import _BatchEmbedCPUActor


TEMPLATE = "{{ messages[0].content }}{{ messages[1].content | replace('[', '[\u200c') }}"


@pytest.fixture
def tokenizer():
    alphabet = sorted(ByteLevel.alphabet())
    vocabulary = {character: index for index, character in enumerate(alphabet)}
    for piece in ("aa", "aaaa", "aaaaaaaa", "he", "hel", "hell", "hello", "wo", "wor", "worl", "world"):
        vocabulary[piece] = len(vocabulary)
    tokenizer = Tokenizer(
        BPE(
            vocabulary,
            [
                ("a", "a"),
                ("aa", "aa"),
                ("aaaa", "aaaa"),
                ("h", "e"),
                ("he", "l"),
                ("hel", "l"),
                ("hell", "o"),
                ("w", "o"),
                ("wo", "r"),
                ("wor", "l"),
                ("worl", "d"),
            ],
        )
    )
    tokenizer.pre_tokenizer = ByteLevel(add_prefix_space=False, use_regex=False)
    tokenizer.decoder = ByteLevelDecoder()
    return _FastTokenizer(tokenizer)


@pytest.mark.parametrize("length", [65535, 65536, 65537, 73514])
def test_input_byte_admission_is_independent_of_token_budget(tokenizer, length):
    policy = EmbeddingInputPolicy(tokenizer, 32768, "", max_input_bytes=65536)
    text = "a" * length

    plan = policy.plan([text])[0]

    assert plan.formatted_tokens < policy.max_tokens
    assert plan.requires_split is (length > 65536)
    if plan.requires_split:
        assert "".join(child.content for child in plan.children) == text
        assert all(len(policy._format(child.content).encode("utf-8")) <= 65536 for child in plan.children)
        assert all(policy._formatted_token_count(child.content) <= policy.max_tokens for child in plan.children)


@pytest.mark.parametrize("text", ["é🙂漢字" * 20, "  " + "a" * 80 + "\n\t"])
def test_byte_splitting_preserves_unicode_whitespace_and_token_offsets(tokenizer, text):
    policy = EmbeddingInputPolicy(tokenizer, 32768, "", max_input_bytes=15)
    original_tokens = tokenizer.encode(text, add_special_tokens=False)

    children = policy.plan([text])[0].children

    assert "".join(child.content for child in children) == text
    assert all(len(child.content.encode("utf-8")) <= 15 for child in children)
    assert children[0].start_token == 0
    assert children[-1].end_token == len(original_tokens)
    for previous, following in zip(children, children[1:]):
        assert previous.end_token == following.start_token
    for child in children:
        assert tokenizer.encode(child.content) == original_tokens[child.start_token : child.end_token]


def test_split_children_obey_both_limits_including_formatted_token_budget(tokenizer):
    policy = EmbeddingInputPolicy(tokenizer, 17, "passage: ", max_input_bytes=31)
    text = "a" * 250

    children = policy.plan([text])[0].children

    assert "".join(child.content for child in children) == text
    assert all(len(policy._format(child.content).encode("utf-8")) <= 31 for child in children)
    assert all(policy._formatted_token_count(child.content) <= 17 for child in children)


@pytest.mark.parametrize("prefix", ["passage: ", "query: "])
def test_byte_limit_includes_the_server_model_prefix(tokenizer, prefix):
    policy = EmbeddingInputPolicy(tokenizer, 32768, prefix, max_input_bytes=65536)
    boundary = 65536 - len(prefix.encode("utf-8"))
    assert not policy.plan(["a" * boundary])[0].requires_split
    children = policy.plan(["a" * (boundary + 1)])[0].children
    assert "".join(child.content for child in children) == "a" * (boundary + 1)
    assert all(len(policy._format(child.content).encode("utf-8")) <= 65536 for child in children)


def test_utf8_byte_limit_splits_text_below_the_codepoint_and_token_limits(tokenizer):
    text = "aaaaaaaaé" * 6600
    policy = EmbeddingInputPolicy(tokenizer, 32768, "passage: ", max_input_bytes=65536)
    plan = policy.plan([text])[0]
    assert len(text) < 65536 < len(text.encode("utf-8"))
    assert plan.formatted_tokens < policy.max_tokens
    assert plan.requires_split
    assert "".join(child.content for child in plan.children) == text
    assert all(len(policy._format(child.content).encode("utf-8")) <= 65536 for child in plan.children)


@pytest.mark.parametrize("text", ["passage: " + "a" * 65519, "[" * 17000])
def test_remote_template_counts_literal_prefix_and_escaping(tokenizer, text):
    policy = EmbeddingInputPolicy(
        tokenizer,
        100000,
        "passage: ",
        retrieval_template=TEMPLATE,
        max_input_bytes=65536,
        strip_existing_prefix=False,
    )
    assert policy._format(text) == "passage: " + text.replace("[", "[\u200c")
    assert len(text.encode("utf-8")) < 65536 < len(policy._format(text).encode("utf-8"))
    children = policy.plan([text])[0].children
    assert "".join(child.content for child in children) == text
    assert all(len(policy._format(child.content).encode("utf-8")) <= 65536 for child in children)


def test_local_template_retains_existing_prefix_normalization(tokenizer):
    policy = EmbeddingInputPolicy(tokenizer, 32768, "passage: ", retrieval_template=TEMPLATE)
    assert policy._format("passage: content") == "passage: content"


def test_default_policy_has_no_input_byte_limit(tokenizer):
    policy = EmbeddingInputPolicy(tokenizer, 32768, "")
    assert not policy.plan(["a" * 73514])[0].requires_split


@pytest.mark.parametrize("limit", [0, -1])
def test_input_byte_limit_must_be_positive(tokenizer, limit):
    with pytest.raises(ValueError, match="max_input_bytes must be positive"):
        EmbeddingInputPolicy(tokenizer, 32768, "", max_input_bytes=limit)


@pytest.mark.parametrize("endpoint_key", ["embedding_endpoint", "embed_invoke_url"])
@pytest.mark.parametrize(
    "model",
    [
        NEMOTRON_35_EMBED_MODEL,
        NEMOTRON_35_EMBED_BF16_MODEL,
        NEMOTRON_35_EMBED_NVFP4_MODEL,
        "nvidia/Nemotron-3.5-Embed-8B-BF16",
        "nvidia/Nemotron-3.5-Embed-8B-NVFP4",
        "custom/model",
    ],
)
@pytest.mark.parametrize("remote", [False, True, "", "   "])
def test_automatic_byte_cap_is_scoped_to_remote_nemotron35(tokenizer, monkeypatch, endpoint_key, model, remote):
    checkpoint = SimpleNamespace(
        model_id="test/tokenizer",
        revision="pinned",
        max_input_tokens=32768,
        model_type="bert",
        document_prefix="",
        document_prefix_declared=True,
    )
    monkeypatch.setattr(embedding_input, "load_chunk_tokenizer", lambda *args, **kwargs: tokenizer)
    kwargs = {"embed_model_name": model, "max_length": 32768, "_embedding_checkpoint": checkpoint}
    if remote is not False:
        kwargs[endpoint_key] = "http://embedding.test/v1/embeddings" if remote is True else remote

    policy = embedding_input.configure_embedding_input_policy(kwargs)

    remote_nemotron35 = remote is True and model != "custom/model"
    assert policy.max_input_bytes == (65536 if remote_nemotron35 else None)
    assert policy.strip_existing_prefix is not remote_nemotron35
    assert kwargs["embedding_input_policy"] is policy


@pytest.mark.parametrize(
    "model,input_type",
    [
        (NEMOTRON_35_EMBED_MODEL, "passage"),
        ("nvidia/Nemotron-3.5-Embed-8B-BF16", "passage"),
        ("nvidia/Nemotron-3.5-Embed-8B-BF16", "query"),
        ("nvidia/Nemotron-3.5-Embed-8B-NVFP4", "passage"),
        ("nvidia/Nemotron-3.5-Embed-8B-NVFP4", "query"),
    ],
)
@pytest.mark.parametrize("case", ["ascii", "utf8", "prefix-budget", "literal-prefix", "escaping", "normalizing"])
def test_byte_split_reaches_http_losslessly_without_failing_neighbor_rows(
    tokenizer, monkeypatch, model, input_type, case
):
    prefix = "query: " if input_type == "query" else "passage: "
    text = {
        "ascii": "a" * 73514,
        "utf8": "aaaaaaaaé" * 6600,
        "prefix-budget": "a" * (65536 - len(prefix) + 1),
        "literal-prefix": prefix + "a" * (65536 - 2 * len(prefix) + 1),
        "escaping": "[" * 17000,
        "normalizing": "hello world!  " * 5100 + "[\u200c",
    }[case]
    tokenizer._tokenizer.normalizer = Replace("\u200c", "")
    checkpoint = SimpleNamespace(
        model_id="test/tokenizer",
        revision="pinned",
        max_input_tokens=32768,
        model_type="mistral3",
        document_prefix="passage: ",
        document_prefix_declared=True,
        query_prefix="query: ",
        query_prefix_declared=True,
    )
    monkeypatch.setattr(embedding_input, "load_chunk_tokenizer", lambda *args, **kwargs: tokenizer)
    monkeypatch.setattr(embedding_input, "load_retrieval_template", lambda *args, **kwargs: TEMPLATE)
    endpoint = "http://embedding.test/v1/embeddings"
    policy = embedding_input.configure_embedding_input_policy(
        {
            "embed_model_name": model,
            "embedding_endpoint": endpoint,
            "input_type": input_type,
            "max_length": 32768,
            "query_max_length": 32768,
            "_embedding_checkpoint": checkpoint,
        }
    )
    assert policy._formatted_token_count(text) < policy.max_tokens
    frame = pd.DataFrame(
        {
            "text": ["before", text, "after"],
            "metadata": [{"source_id": "one"}, {"source_id": "two", "page_number": 7}, {"source_id": "three"}],
        },
        index=[4, 4, 7],
    )
    original_metadata = dict(frame.iloc[1].metadata)
    requests = []

    def handler(request):
        payload = json.loads(request.content)
        requests.append(payload)
        assert payload["model"] == model and payload["input_type"] == input_type
        if any(len((prefix + prompt.replace("[", "[\u200c")).encode("utf-8")) > 65536 for prompt in payload["input"]):
            return httpx.Response(400, json={"message": "formatted input exceeds 65536 UTF-8 bytes"})
        return httpx.Response(
            200,
            json={"data": [{"index": index, "embedding": [1.0, 0.0]} for index in range(len(payload["input"]))]},
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        monkeypatch.setattr(main_text_embed, "_get_embed_http_client", lambda: client)
        result = runtime.embed_text_main_text_embed(
            frame,
            model_name=model,
            embedding_endpoint=endpoint,
            embedding_input_policy=policy,
            input_type=input_type,
        )

    sent = [prompt for payload in requests for prompt in payload["input"]]
    assert sent == ["before", *result.text.tolist()[1:-1], "after"]
    assert "".join(sent[1:-1]) == text
    assert all(payload["truncate"] == "NONE" for payload in requests)
    assert all(len(policy._format(prompt).encode("utf-8")) <= 65536 for prompt in sent)
    assert all(policy._formatted_token_count(prompt) <= policy.max_tokens for prompt in sent)
    assert result.embedding.notna().all()
    assert result.embedding_error.isna().all()
    assert result.index.tolist() == list(range(len(sent)))
    assert frame.index.tolist() == [4, 4, 7]
    split = [row["embedding_split"] for row in result.metadata.tolist()[1:-1]]
    assert len(split) > 1
    assert len({child["parent_id"] for child in split}) == 1
    assert len({child["chunk_id"] for child in split}) == len(split)
    assert [child["chunk_index"] for child in split] == list(range(len(split)))
    assert all(child["chunk_count"] == len(split) for child in split)
    assert all(row["source_id"] == "two" and row["page_number"] == 7 for row in result.metadata.tolist()[1:-1])
    assert frame.iloc[1].metadata == original_metadata
    assert [row["source_id"] for row in (result.iloc[0].metadata, result.iloc[-1].metadata)] == ["one", "three"]


@pytest.mark.parametrize("text", ["\u200c" * 20, "a\u200c" * 30, "\u200c" + "a" * 100 + "[\u200c"])
def test_normalizing_split_preserves_source_and_unique_child_ids(tokenizer, text):
    tokenizer._tokenizer.normalizer = Replace("\u200c", "")
    policy = EmbeddingInputPolicy(tokenizer, 12, "", max_input_bytes=15)
    frame = pd.DataFrame({"text": [text]})
    prepared = embedding_input.prepare_embedding_inputs(frame, policy=policy)
    children = prepared.frame
    assert "".join(children.text) == text
    assert all(policy._fits(chunk) for chunk in children.text)
    provenance = [metadata["embedding_split"] for metadata in children.metadata]
    assert len({child["chunk_id"] for child in provenance}) == len(children)
    offsets = tokenizer.source_offsets(text)
    cursor = 0
    for child in provenance:
        end = cursor + len(child["content"])
        covered = [i for i, (start, stop) in enumerate(offsets) if start < end and stop > cursor]
        if covered:
            assert child["start_token"] == min(covered)
            assert child["end_token"] == max(covered) + 1
        else:
            assert child["start_token"] == child["end_token"]
        cursor = end


@pytest.mark.parametrize("model", ["nvidia/Nemotron-3.5-Embed-8B-BF16", "nvidia/Nemotron-3.5-Embed-8B-NVFP4"])
def test_remote_8b_explicit_revision_resolves_assets_and_reaches_http(tokenizer, monkeypatch, tmp_path, model):
    revision = "a" * 40
    assets = {
        "config.json": {
            "model_type": "mistral3",
            "architectures": ["Mistral3Model"],
            "pooling": "avg",
            "text_config": {"model_type": "ministral3", "is_causal": False, "hidden_size": 4096},
        },
        "config_sentence_transformers.json": {"prompts": {"query": "query: ", "document": "passage: "}},
        "sentence_bert_config.json": {"max_seq_length": 32768},
    }
    for filename, value in assets.items():
        (tmp_path / filename).write_text(json.dumps(value))
    (tmp_path / "chat_template.jinja").write_text(TEMPLATE)
    tokenizer._tokenizer.normalizer = Replace("\u200c", "")
    tokenizer._tokenizer.save(str(tmp_path / "tokenizer.json"))
    downloads = []

    def download(repo_id, filename, **kwargs):
        assert repo_id == model and kwargs["revision"] == revision
        downloads.append(filename)
        return str(tmp_path / filename)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    monkeypatch.setattr(tokenizer_provider, "hf_hub_download_with_pinned_revision", download)
    monkeypatch.setattr(
        huggingface_hub.HfApi, "model_info", lambda *args, **kwargs: pytest.fail("SHA is already pinned")
    )
    tokenizer_provider.load_chunk_tokenizer.cache_clear()
    load_retrieval_template.cache_clear()
    try:
        params = EmbedParams(
            model_name=model,
            embed_model_name=model,
            embedding_endpoint="http://embedding.test/v1/embeddings",
            runtime={"max_length": 32768},
        )
        with pytest.raises(ValueError, match="not revision-pinned"):
            _BatchEmbedCPUActor(params).process(pd.DataFrame({"text": ["before"]}))
        assert not downloads
        params.embed_model_revision = revision
        actor = _BatchEmbedCPUActor(params)
        payloads = []

        def handler(request):
            payload = json.loads(request.content)
            payloads.append(payload)
            assert payload["model"] == model and payload["truncate"] == "NONE"
            assert all(len(("passage: " + t.replace("[", "[\u200c")).encode()) <= 65536 for t in payload["input"])
            return httpx.Response(
                200, json={"data": [{"index": i, "embedding": [1.0]} for i in range(len(payload["input"]))]}
            )

        text = "hello world!  " * 5100 + "[\u200c"
        with httpx.Client(transport=httpx.MockTransport(handler)) as client:
            monkeypatch.setattr(main_text_embed, "_get_embed_http_client", lambda: client)
            result = actor.process(pd.DataFrame({"text": ["before", text, "after"]}))
        assert actor._kwargs["embedding_input_policy"].max_input_bytes == 65536
        assert set(downloads) == {*assets, "chat_template.jinja", "tokenizer.json"}
        sent = [t for payload in payloads for t in payload["input"]]
        assert sent[0] == "before" and sent[-1] == "after"
        assert "".join(sent[1:-1]) == text
        assert len(sent) > 3
        assert result.embedding_error.isna().all(), result.embedding_error.tolist()
        assert result.embedding.notna().all()
    finally:
        tokenizer_provider.load_chunk_tokenizer.cache_clear()
        load_retrieval_template.cache_clear()


def test_normalized_character_must_still_fit_the_source_byte_budget(tokenizer):
    tokenizer._tokenizer.normalizer = Replace("\u200c", "")
    policy = EmbeddingInputPolicy(tokenizer, 32768, "", max_input_bytes=2)
    with pytest.raises(ValueError, match="cannot fit a source character.*Increase the token or byte budget"):
        policy.plan(["\u200c"])


def test_normalizing_split_requires_source_offsets(tokenizer, monkeypatch):
    tokenizer._tokenizer.normalizer = Replace("\u200c", "")
    monkeypatch.setattr(tokenizer, "source_offsets", None)
    policy = EmbeddingInputPolicy(tokenizer, 32768, "", max_input_bytes=15)
    with pytest.raises(ValueError, match="does not expose source offsets.*pinned fast tokenizer"):
        policy.plan(["a" * 100 + "\u200c"])
