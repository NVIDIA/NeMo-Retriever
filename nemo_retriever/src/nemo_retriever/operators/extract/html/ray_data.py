# SPDX-FileCopyrightText: Copyright (c) 2024-25, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Ray Data adapter for .html: HtmlSplitActor turns bytes+path batches into chunk rows.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, List

import pandas as pd

from nemo_retriever.common.modality.txt.tokenizer_provider import (
    TokenizerUnavailableError,
)
from nemo_retriever.common.params import HtmlChunkParams
from nemo_retriever.operators.abstract_operator import AbstractOperator
from nemo_retriever.operators.cpu_operator import CPUOperator
from nemo_retriever.graph.designer import designer_component
from nemo_retriever.operators.operator_archetype import ArchetypeOperator

from nemo_retriever.common.modality.html.convert import html_bytes_to_chunks_df, load_html_extractor


@designer_component(
    name="HTML Splitter",
    category="Text & Content",
    compute="cpu",
    description="Splits and processes HTML documents",
    category_color="#42d6a4",
)
class HtmlSplitCPUActor(AbstractOperator, CPUOperator):
    """
    Ray Data map_batches callable: DataFrame with bytes, path -> DataFrame of chunks.

    Each output row has: text, path, page_number, metadata (same shape as html_file_to_chunks_df).
    An optional extractor receives the original bytes and returns text for chunking.
    Without an explicit extractor, ``params.extractor`` names a factory that is imported
    and called when the actor is constructed.
    With raise_on_error enabled, a failed conversion or split raises to the caller.
    """

    def __init__(
        self,
        params: HtmlChunkParams | None = None,
        *,
        extractor: Callable[[bytes], str] | None = None,
        raise_on_error: bool = False,
    ) -> None:
        super().__init__()
        if params is None:
            params = HtmlChunkParams()
        elif not isinstance(params, HtmlChunkParams):
            # split_config may carry plain TextChunkParams for html; keep its chunk settings.
            params = HtmlChunkParams(**params.model_dump())
        self._params = params
        if extractor is None and self._params.extractor is not None:
            # Build configured extractors in the worker so clients and models are never pickled.
            extractor = load_html_extractor(self._params.extractor)
        self._extractor = extractor
        self._raise_on_error = raise_on_error

    def preprocess(self, data: Any, **kwargs: Any) -> Any:
        if not isinstance(data, pd.DataFrame) or data.empty:
            return pd.DataFrame(columns=["text", "path", "page_number", "metadata"])
        return data

    def process(self, data: Any, **kwargs: Any) -> Any:
        if not isinstance(data, pd.DataFrame) or data.empty:
            return data

        params = self._params
        out_dfs: List[pd.DataFrame] = []
        for _, row in data.iterrows():
            raw = row.get("bytes")
            text = row.get("text")
            path = row.get("path")
            if (raw is None and text is None) or path is None:
                continue
            path_str = str(path) if path is not None else ""
            try:
                payload = raw if raw is not None else text.encode("utf-8")
                chunk_df = html_bytes_to_chunks_df(payload, path_str, params=params, extractor=self._extractor)
                if not chunk_df.empty:
                    out_dfs.append(chunk_df)
            except TokenizerUnavailableError:
                raise
            except Exception:
                if self._raise_on_error:
                    raise
                continue
        if not out_dfs:
            return pd.DataFrame(columns=["text", "path", "page_number", "metadata"])
        return pd.concat(out_dfs, ignore_index=True)

    def postprocess(self, data: Any, **kwargs: Any) -> Any:
        return data

    def __call__(self, batch_df: pd.DataFrame) -> pd.DataFrame:
        return self.run(batch_df)


class HtmlSplitActor(ArchetypeOperator):
    _cpu_variant_class = HtmlSplitCPUActor

    def __init__(
        self,
        params: HtmlChunkParams | None = None,
        *,
        extractor: Callable[[bytes], str] | None = None,
        raise_on_error: bool = False,
    ) -> None:
        super().__init__(params=params, extractor=extractor, raise_on_error=raise_on_error)
        self._params = params
