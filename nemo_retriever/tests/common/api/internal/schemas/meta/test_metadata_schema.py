# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest
from pydantic import ValidationError

from nemo_retriever.common.api.internal.enums.common import ContentTypeEnum
from nemo_retriever.common.api.internal.schemas.meta.metadata_schema import (
    ContentMetadataSchema,
    MetadataSchema,
    validate_metadata,
)


CONTENT_TYPES = [
    (ContentTypeEnum.AUDIO, "audio_metadata", "audio_transcript", "Spoken words."),
    (ContentTypeEnum.IMAGE, "image_metadata", "caption", "A diagram."),
    (ContentTypeEnum.TEXT, "text_metadata", "summary", "A text summary."),
    (ContentTypeEnum.STRUCTURED, "table_metadata", "table_content", "A table."),
]


@pytest.fixture
def type_specific_metadata():
    return {
        "audio_metadata": {"audio_transcript": "Spoken words.", "audio_type": "wav"},
        "image_metadata": {"image_type": "png", "caption": "A diagram."},
        "text_metadata": {"text_type": "body", "summary": "A text summary."},
        "table_metadata": {"table_format": "markdown", "table_content": "A table."},
    }


@pytest.mark.parametrize("content_metadata", [{}, {"content_metadata": None}], ids=["omitted", "explicit-null"])
def test_absent_content_metadata_clears_type_specific_blocks(content_metadata, type_specific_metadata):
    metadata = validate_metadata({"content": "Extracted content.", **type_specific_metadata, **content_metadata})

    assert metadata.content == "Extracted content."
    assert metadata.content_metadata is None
    for field in type_specific_metadata:
        assert getattr(metadata, field) is None


@pytest.mark.parametrize("mode", ["python", "json"])
def test_default_metadata_roundtrip(mode):
    original = MetadataSchema()

    if mode == "python":
        restored = MetadataSchema.model_validate(original.model_dump())
    else:
        restored = MetadataSchema.model_validate_json(original.model_dump_json())

    assert restored == original


def assert_matching_metadata(metadata, type_specific_metadata, retained_field, retained_key, expected):
    for field in type_specific_metadata:
        block = getattr(metadata, field)
        if field == retained_field:
            assert block is not None
            assert getattr(block, retained_key) == expected
        else:
            assert block is None


@pytest.mark.parametrize("content_type, retained_field, retained_key, expected", CONTENT_TYPES)
def test_prevalidated_content_metadata_retains_matching_block(
    content_type, retained_field, retained_key, expected, type_specific_metadata
):
    content = ContentMetadataSchema(type=content_type, description="Extracted content.", page_number=2)

    metadata = MetadataSchema(content_metadata=content, **type_specific_metadata)

    assert metadata.content_metadata == content
    assert_matching_metadata(metadata, type_specific_metadata, retained_field, retained_key, expected)


@pytest.mark.parametrize("content_type, retained_field, retained_key, expected", CONTENT_TYPES)
def test_dictionary_content_metadata_retains_matching_block(
    content_type, retained_field, retained_key, expected, type_specific_metadata
):
    metadata = validate_metadata({"content_metadata": {"type": content_type.value}, **type_specific_metadata})

    assert metadata.content_metadata.type == content_type
    assert_matching_metadata(metadata, type_specific_metadata, retained_field, retained_key, expected)


def test_other_content_type_clears_type_specific_blocks(type_specific_metadata):
    metadata = validate_metadata({"content_metadata": {"type": "none"}, **type_specific_metadata})

    assert metadata.content_metadata.type == ContentTypeEnum.NONE
    for field in type_specific_metadata:
        assert getattr(metadata, field) is None


@pytest.mark.parametrize("content_metadata", [{}, {"type": "unsupported"}])
def test_invalid_content_metadata_type_is_rejected(content_metadata):
    with pytest.raises(ValidationError) as exc_info:
        validate_metadata({"content_metadata": content_metadata})

    assert exc_info.value.errors()[0]["loc"] == ("content_metadata", "type")
