# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Real Ray coverage for ``run_mode='live'`` actor reuse, batching, failure, and VDB writes."""

from __future__ import annotations

import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from io import BytesIO
from threading import Barrier

import pandas as pd
import pytest

ray = pytest.importorskip("ray", minversion="2.56.1")
lancedb = pytest.importorskip("lancedb", minversion="0.34.0")

from nemo_retriever.common.params import BatchTuningParams, EmbedParams, ExtractParams, TextChunkParams
from nemo_retriever.graph.live_executor import _LiveActorPools, _LiveExecutor, _rebatch, _sets_gpu_share
from nemo_retriever.graph.pipeline_graph import Graph
from nemo_retriever.ingestor.graph_ingestor import GraphIngestor
from nemo_retriever.operators.abstract_operator import AbstractOperator
from nemo_retriever.operators.embed.cpu_operator import _BatchEmbedCPUActor
from nemo_retriever.operators.vdb import IngestVdbOperator


class Tag(AbstractOperator):
    """Record the worker process and the rows of each call."""

    def __init__(self, column: str = "tag", fail_on: int | None = None) -> None:
        super().__init__(column=column, fail_on=fail_on)
        self._column = column
        self._fail_on = fail_on

    def preprocess(self, data, **kwargs):
        return data

    def process(self, data, **kwargs):
        if self._fail_on is not None and self._fail_on in set(data["n"]):
            raise RuntimeError(f"row {self._fail_on} failed")
        result = data.copy()
        result[f"{self._column}_pid"] = os.getpid()
        result[f"{self._column}_rows"] = len(data)
        return result

    def postprocess(self, data, **kwargs):
        return data


@pytest.fixture(scope="module")
def local_ray():
    if ray.is_initialized():
        ray.shutdown()
    ray.init(address="local", num_cpus=4, num_gpus=0, include_dashboard=False, log_to_driver=False)
    yield
    ray.shutdown()


@pytest.fixture
def pools(local_ray):
    pools = _LiveActorPools()
    yield pools
    pools.close()


def _rows(count: int) -> pd.DataFrame:
    return pd.DataFrame({"n": range(count), "text": [f"chunk-{i}" for i in range(count)]})


def test_rebatch_regroups_rows_without_loss() -> None:
    frames = [_rows(5), _rows(0), _rows(2), _rows(6)]
    batches = list(_rebatch(frames, 4))
    assert [len(batch) for batch in batches] == [4, 4, 4, 1]
    assert pd.concat(batches)["n"].tolist() == [0, 1, 2, 3, 4, 0, 1, 0, 1, 2, 3, 4, 5]


def test_rebatch_does_not_add_the_columns_of_a_finished_batch_to_the_next_frame() -> None:
    batches = list(_rebatch([_rows(4), pd.DataFrame({"audio": ["a"]})], 4))
    assert [list(batch.columns) for batch in batches] == [["n", "text"], ["audio"]]


@pytest.mark.integration
def test_actors_are_reused_across_calls_and_follow_the_batch_plan(pools) -> None:
    graph = Graph() >> Tag(column="a") >> Tag(column="b")
    overrides = {"Tag": {"batch_size": 4, "concurrency": 2}}

    first = _LiveExecutor(graph, pools=pools, node_overrides=overrides).ingest(_rows(10))
    second = _LiveExecutor(graph, pools=pools, node_overrides=overrides).ingest(_rows(10))

    assert sorted(first["n"]) == list(range(10))
    assert set(first["a_rows"]) == {4, 2}
    worker_pids = set(first["a_pid"])
    assert os.getpid() not in worker_pids
    assert 1 <= len(worker_pids) <= 2
    assert set(second["a_pid"]) <= worker_pids | set(first["a_pid"])
    assert len(pools.stages[0].actors) == 2


@pytest.mark.integration
def test_changed_operator_configuration_restarts_only_that_stage(pools) -> None:
    first = _LiveExecutor(Graph() >> Tag(column="a"), pools=pools).ingest(_rows(2))
    second = _LiveExecutor(Graph() >> Tag(column="c"), pools=pools).ingest(_rows(2))

    third = _LiveExecutor(Graph() >> Tag(column="c"), pools=pools).ingest(_rows(2))

    assert set(third["c_pid"]) == set(second["c_pid"])
    assert "c_pid" in second.columns
    assert set(second["c_pid"]).isdisjoint(set(first["a_pid"]))


@pytest.mark.integration
def test_stage_error_reaches_the_caller_and_the_pool_stays_usable(pools) -> None:
    with pytest.raises(Exception, match="row 3 failed"):
        _LiveExecutor(Graph() >> Tag(fail_on=3), pools=pools).ingest(_rows(8))

    assert sorted(_LiveExecutor(Graph() >> Tag(fail_on=99), pools=pools).ingest(_rows(8))["n"]) == list(range(8))


@pytest.mark.integration
def test_killed_actor_restarts_and_the_call_completes(pools) -> None:
    executor = _LiveExecutor(Graph() >> Tag(), pools=pools)
    before = executor.ingest(_rows(2))
    ray.kill(pools.stages[0].actors[0], no_restart=False)

    after = executor.ingest(_rows(2))

    assert sorted(after["n"]) == [0, 1]
    assert set(after["tag_pid"]).isdisjoint(set(before["tag_pid"]))


@pytest.mark.integration
def test_infeasible_plan_is_refused_before_actors_start(pools) -> None:
    with pytest.raises(ValueError, match="Infeasible Ray CPU/GPU plan"):
        _LiveExecutor(Graph() >> Tag(), pools=pools, node_overrides={"Tag": {"concurrency": 64}}).ingest(_rows(1))
    assert pools.stages == []


class Apply(AbstractOperator):
    """Hold a ``functools.partial`` argument, as the row-explode and dedup operators do."""

    def __init__(self, fn) -> None:
        super().__init__(fn=fn)
        self._fn = fn

    def preprocess(self, data, **kwargs):
        return data

    def process(self, data, **kwargs):
        return self._fn(data).assign(pid=os.getpid())

    def postprocess(self, data, **kwargs):
        return data


def _scaled(data: pd.DataFrame, *, factor: int) -> pd.DataFrame:
    return data.assign(n=data["n"] * factor)


@pytest.mark.integration
def test_equal_partial_arguments_reuse_the_stage(pools) -> None:
    first = _LiveExecutor(Graph() >> Apply(partial(_scaled, factor=2)), pools=pools).ingest(_rows(2))
    second = _LiveExecutor(Graph() >> Apply(partial(_scaled, factor=2)), pools=pools).ingest(_rows(2))
    third = _LiveExecutor(Graph() >> Apply(partial(_scaled, factor=3)), pools=pools).ingest(_rows(2))

    assert set(second["pid"]) == set(first["pid"])
    assert set(third["pid"]) != set(first["pid"])
    assert sorted(third["n"]) == [0, 3]


@pytest.mark.integration
def test_concurrent_calls_with_different_tuning_all_complete(pools) -> None:
    def call(batch_size: int) -> int:
        overrides = {"Tag": {"batch_size": batch_size}}
        return len(_LiveExecutor(Graph() >> Tag(), pools=pools, node_overrides=overrides).ingest(_rows(20)))

    with ThreadPoolExecutor(max_workers=3) as threads:
        assert list(threads.map(call, [2, 4, 5])) == [20, 20, 20]


@pytest.mark.integration
def test_loaded_stages_a_graph_does_not_use_are_freed_when_resources_run_short(pools) -> None:
    sizes = {"concurrency": 2, "num_cpus": 1}
    two = Graph() >> Tag() >> Tag(column="b")
    _LiveExecutor(two, pools=pools, node_overrides={"Tag": sizes}).ingest(_rows(4))

    one = Graph() >> Apply(partial(_scaled, factor=2))
    result = _LiveExecutor(one, pools=pools, node_overrides={"Apply": {"concurrency": 4, "num_cpus": 1}}).ingest(
        _rows(4)
    )

    assert len(result) == 4
    assert [stage.spec.name for stage in pools.stages] == ["Apply"]


class Tag2(Tag):
    pass


def _auto_run(pools, graph, concurrency: int, **sizes: float) -> list[int]:
    overrides = {name: {"concurrency": concurrency, **sizes} for name in ("Tag", "Tag2")}
    auto = {"Tag", "Tag2"}
    executor = _LiveExecutor(graph, pools=pools, node_overrides=overrides, auto_concurrency_nodes=auto)
    assert len(executor.ingest(_rows(4))) == 4
    return [len(stage.actors) for stage in pools.stages]


@pytest.mark.integration
def test_automatically_sized_stage_keeps_its_actors_when_a_later_call_plans_another_size(pools) -> None:
    both, one = Graph() >> Tag() >> Tag2(column="b"), Graph() >> Tag()
    assert _auto_run(pools, both, 8) == [2, 2]
    actors = pools.stages[0].actors

    assert _auto_run(pools, one, 8) == [2, 2]
    assert pools.stages[0].actors is actors


@pytest.mark.integration
def test_automatically_sized_stage_restarts_when_its_cpu_reservation_changes(pools) -> None:
    assert _auto_run(pools, Graph() >> Tag(), 2) == [2]
    actors = pools.stages[0].actors

    assert _auto_run(pools, Graph() >> Tag(), 2, num_cpus=0.5) == [2]
    assert pools.stages[0].actors is not actors


@pytest.mark.integration
def test_automatically_sized_stage_is_resized_when_the_graph_does_not_fit_beside_it(pools) -> None:
    assert _auto_run(pools, Graph() >> Tag(), 8) == [4]

    assert _auto_run(pools, Graph() >> Tag() >> Tag2(column="b"), 8) == [2, 2]


class WholeDataset(Tag):
    REQUIRES_GLOBAL_BATCH = True


@pytest.mark.integration
def test_whole_dataset_operator_is_rejected(pools) -> None:
    with pytest.raises(ValueError, match="does not support WholeDataset"):
        _LiveExecutor(Graph() >> Tag() >> WholeDataset(column="w"), pools=pools).ingest(_rows(2))


@pytest.mark.integration
def test_changed_stage_tuning_restarts_the_stage(pools) -> None:
    graph = Graph() >> Tag()
    _LiveExecutor(graph, pools=pools, node_overrides={"Tag": {"batch_size": 2}}).ingest(_rows(4))

    result = _LiveExecutor(graph, pools=pools, node_overrides={"Tag": {"batch_size": 4, "concurrency": 3}}).ingest(
        _rows(4)
    )

    assert set(result["tag_rows"]) == {4}
    assert len(pools.stages[0].actors) == 3


@pytest.mark.integration
def test_permanently_dead_actor_is_replaced_on_the_next_call(pools) -> None:
    executor = _LiveExecutor(Graph() >> Tag(), pools=pools)
    executor.ingest(_rows(2))
    ray.kill(pools.stages[0].actors[0], no_restart=True)

    with pytest.raises(ray.exceptions.RayActorError):
        executor.ingest(_rows(2))

    assert sorted(executor.ingest(_rows(2))["n"]) == [0, 1]


@pytest.mark.integration
def test_empty_glob_raises_like_batch(pools, tmp_path) -> None:
    with pytest.raises(FileNotFoundError):
        _LiveExecutor(Graph() >> Tag(), pools=pools).ingest([str(tmp_path / "*.pdf")])


@pytest.mark.integration
def test_stage_error_stops_a_non_streaming_vdb_write(pools, tmp_path) -> None:
    class RunOnly:
        def __init__(self) -> None:
            self.calls = 0

        def run(self, records):
            self.calls += 1

    vdb = RunOnly()
    graph = Graph() >> Tag(fail_on=3) >> IngestVdbOperator(vdb=vdb)

    with pytest.raises(Exception, match="row 3 failed"):
        _LiveExecutor(graph, pools=pools).ingest(_rows(8), return_results=True)

    assert vdb.calls == 0


@pytest.mark.integration
def test_stage_after_the_vdb_upload_runs_on_the_finished_rows(pools, tmp_path) -> None:
    rows = pd.DataFrame(
        {
            "n": range(3),
            "text": ["a", "b", "c"],
            "embedding": [[float(i), 1.0] for i in range(3)],
            "source_id": [f"/tmp/doc-{i}.txt" for i in range(3)],
            "page_number": [1] * 3,
            "metadata": [{"content_metadata": {"type": "text"}}] * 3,
        }
    )
    upload = IngestVdbOperator(vdb_op="lancedb", vdb_kwargs={"uri": str(tmp_path), "table_name": "t", "vector_dim": 2})
    graph = Graph() >> Tag() >> upload >> Tag2(column="notified")

    result = _LiveExecutor(graph, pools=pools).ingest(rows, return_results=True)

    assert len(result) == 3 and "notified_rows" in result.columns
    assert [stage.spec.name for stage in pools.stages] == ["Tag"]
    with pytest.raises(ValueError, match="return_results=False"):
        _LiveExecutor(graph, pools=pools).ingest(rows, return_results=False)


def test_rebatch_keeps_the_columns_of_an_all_empty_input() -> None:
    batches = list(_rebatch([_rows(0), _rows(0)], 4))

    assert len(batches) == 1
    assert batches[0].empty
    assert list(batches[0].columns) == list(_rows(0).columns)


def test_rebatch_refuses_a_batch_size_below_one() -> None:
    with pytest.raises(ValueError, match="batch_size must be at least 1"):
        list(_rebatch([_rows(2)], 0))


@pytest.mark.integration
def test_live_appends_to_lancedb_across_calls_through_the_vdb_stream(tmp_path, local_ray) -> None:
    embed = Tag  # stands in for the embedding stage; rows already carry vectors

    def embedded(count: int, offset: int) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "n": range(count),
                "text": [f"chunk-{offset + i}" for i in range(count)],
                "embedding": [[float(offset + i), 1.0] for i in range(count)],
                "source_id": [f"/tmp/doc-{offset + i}.txt" for i in range(count)],
                "page_number": [1] * count,
                "metadata": [{"content_metadata": {"type": "text"}}] * count,
            }
        )

    def graph():
        return (
            Graph()
            >> embed()
            >> IngestVdbOperator(
                vdb_op="lancedb",
                vdb_kwargs={"uri": str(tmp_path), "table_name": "memory", "vector_dim": 2, "overwrite": False},
            )
        )

    pools = _LiveActorPools()
    try:
        summary = _LiveExecutor(graph(), pools=pools).ingest(embedded(3, 0))
        rows = _LiveExecutor(graph(), pools=pools).ingest(embedded(2, 3), return_results=True)
    finally:
        pools.close()

    assert summary.to_dict("records") == [{"input_rows": 3, "submitted_records": 3}]
    assert len(rows) == 2
    assert lancedb.connect(str(tmp_path)).open_table("memory").count_rows() == 5


@pytest.mark.integration
def test_shared_appends_finish_extraction_before_the_table_lock_and_commit_independently(
    pools, tmp_path, monkeypatch
) -> None:
    from nemo_retriever.common.vdb import lancedb as backend

    def embed(rows):
        # A marker from the real actor lets the driver observe progress without pulling the stream itself.
        (tmp_path / f"{rows['path'].iat[0]}-{rows['n'].iat[0]}.ready").touch()
        return rows.assign(embedding=[[float(i), 1.0] for i in rows["n"]])

    def append(source, count, validate=None):
        options = dict(uri=str(tmp_path), table_name="memory", vector_dim=2, overwrite=False, build_index=False)
        graph = Graph() >> Apply(embed) >> IngestVdbOperator(vdb_op="lancedb", vdb_kwargs=options)
        executor = _LiveExecutor(graph, pools=pools, shared=True, batch_size=1)
        rows = _rows(count).assign(path=source)
        return executor._ingest(rows, return_results=False, validate_batch=validate).to_dict("records")

    ready = []
    lock = backend._table_mutation_lock
    writers = Barrier(2, action=lambda: ready.extend(tmp_path.glob("*.ready")), timeout=15)

    def observe_lock(uri, table_name):
        writers.wait()
        return lock(uri, table_name)

    with monkeypatch.context() as patch, ThreadPoolExecutor(max_workers=2) as threads:
        patch.setattr(backend, "_table_mutation_lock", observe_lock)
        first, second = threads.map(append, ("a", "b"), (2, 3))
    assert sorted(p.name for p in ready) == ["a-0.ready", "a-1.ready", "b-0.ready", "b-1.ready", "b-2.ready"]
    assert first == [{"input_rows": 2, "submitted_records": 2}]
    assert second == [{"input_rows": 3, "submitted_records": 3}]

    def reject_second_batch(rows):
        if rows["n"].iat[0] == 1:
            raise ValueError("late failure")

    with pytest.raises(ValueError, match="late failure"):
        append("failed", 2, reject_second_batch)
    stored = lancedb.connect(str(tmp_path)).open_table("memory").to_pandas()
    assert sorted((json.loads(r.source)["source_id"], r.text, list(r.vector)) for r in stored.itertuples()) == [
        (name, f"chunk-{i}", [float(i), 1.0]) for name, count in (("a", 2), ("b", 3)) for i in range(count)
    ]


class StubRemoteEmbed(_BatchEmbedCPUActor):
    """A remote embedding stage that returns fixed vectors without calling an endpoint."""

    def __init__(self, params: EmbedParams) -> None:
        AbstractOperator.__init__(self, params=params)
        self._params = params

    def process(self, data, **kwargs):
        result = data.copy()
        result["embedding"] = [[float(i), 1.0] for i in range(len(result))]
        return result


@pytest.mark.integration
def test_live_records_the_resolved_embedding_model_on_the_table(tmp_path, local_ray) -> None:
    params = EmbedParams(embedding_endpoint="http://embed.invalid/v1", model_name="custom/embed")
    rows = pd.DataFrame(
        {
            "text": ["chunk-0", "chunk-1"],
            "source_id": ["/tmp/doc-0.txt", "/tmp/doc-1.txt"],
            "page_number": [1, 1],
            "metadata": [{"content_metadata": {"type": "text"}}] * 2,
        }
    )
    graph = (
        Graph()
        >> StubRemoteEmbed(params=params)
        >> IngestVdbOperator(
            vdb_op="lancedb",
            vdb_kwargs={"uri": str(tmp_path), "table_name": "memory", "overwrite": False},
            _embedding_params=params,
        )
    )

    pools = _LiveActorPools()
    try:
        _LiveExecutor(graph, pools=pools).ingest(rows)
    finally:
        pools.close()

    metadata = lancedb.connect(str(tmp_path)).open_table("memory").schema.metadata
    assert metadata[b"nemo_retriever.embedding_model_name"] == b"custom/embed"


def test_live_is_an_accepted_run_mode_and_rejects_mixed_input_types(tmp_path) -> None:
    pdf, txt = tmp_path / "a.pdf", tmp_path / "b.txt"
    pdf.write_bytes(b"%PDF-1.4")
    txt.write_text("hello")

    ingestor = GraphIngestor(run_mode="live").files([str(pdf), str(txt)]).extract()

    with pytest.raises(ValueError, match="one extraction graph per call"):
        ingestor.ingest()
    ingestor.close()


@pytest.mark.integration
def test_live_rejects_buffers_mixed_with_files(tmp_path, local_ray) -> None:
    pdf = tmp_path / "a.pdf"
    pdf.write_bytes(b"%PDF-1.4")
    ingestor = GraphIngestor(run_mode="live").files([str(pdf)]).buffers([("b.pdf", BytesIO(b"%PDF-1.4"))]).extract()

    with pytest.raises(ValueError, match="separate ingest"):
        ingestor.ingest()
    ingestor.close()


def test_live_rejects_urls_before_fetching_or_writing(monkeypatch) -> None:
    monkeypatch.setattr(
        "nemo_retriever.ingestor.graph_ingestor.fetch_urls",
        lambda *_args, **_kwargs: pytest.fail("Live mode must reject URLs before fetching"),
    )
    ingestor = GraphIngestor(run_mode="live").files(["a.pdf"]).urls("https://example.com/a.pdf").extract()

    with pytest.raises(ValueError, match="URLs"):
        ingestor.ingest()


class Scale(AbstractOperator):
    """Hold a mutable params model, as the split and embed operators do."""

    def __init__(self, params: TextChunkParams) -> None:
        super().__init__(params=params)
        self._params = params

    def preprocess(self, data, **kwargs):
        return data

    def process(self, data, **kwargs):
        return data.assign(n=data["n"] * self._params.max_tokens, pid=os.getpid())

    def postprocess(self, data, **kwargs):
        return data


@pytest.mark.integration
def test_params_model_edited_in_place_restarts_the_stage(pools) -> None:
    params = TextChunkParams(max_tokens=2)
    first = _LiveExecutor(Graph() >> Scale(params), pools=pools).ingest(_rows(2))
    same = _LiveExecutor(Graph() >> Scale(TextChunkParams(max_tokens=2)), pools=pools).ingest(_rows(2))
    params.max_tokens = 3
    edited = _LiveExecutor(Graph() >> Scale(params), pools=pools).ingest(_rows(2))

    assert set(same["pid"]) == set(first["pid"])
    assert set(edited["pid"]) != set(first["pid"])
    assert sorted(edited["n"]) == [0, 3]


class RowErrors(Tag):
    """Turn a failed batch into error rows in ``__call__``, as Nemotron Parse does."""

    def __call__(self, data, **kwargs):
        try:
            return self.run(data, **kwargs)
        except RuntimeError as exc:
            return data.assign(error=str(exc))


@pytest.mark.integration
def test_operator_call_handles_a_failed_batch_as_in_batch_mode(pools) -> None:
    result = _LiveExecutor(Graph() >> RowErrors(fail_on=1), pools=pools, batch_size=4).ingest(_rows(2))

    assert list(result["error"]) == ["row 1 failed"] * 2


class ErrorRecords(Tag):
    """Return a list of error records for a failed batch, as PDF extraction does."""

    def __call__(self, data, **kwargs):
        try:
            return self.run(data, **kwargs)
        except RuntimeError as exc:
            return [{"n": -1, "error": str(exc)}]


@pytest.mark.integration
def test_error_records_returned_as_a_list_become_rows(pools) -> None:
    graph = Graph() >> ErrorRecords(fail_on=1) >> Tag2(column="after")
    result = _LiveExecutor(graph, pools=pools, batch_size=4).ingest(_rows(2))

    assert list(result["error"]) == ["row 1 failed"]
    assert list(result["after_rows"]) == [1]


def test_api_key_provenance_is_part_of_the_stage_configuration() -> None:
    from nemo_retriever.graph.live_executor import _comparable

    plain = _comparable(TextChunkParams())
    marked = TextChunkParams()
    before = _comparable(marked)
    marked._no_api_key_fields.add("api_key")
    assert _comparable(marked) != before

    assert _comparable(TextChunkParams()) == plain
    assert _comparable(marked) != plain


class Slow(Tag):
    """Record each batch in a file, then fail on row 0."""

    def __init__(self, log: str) -> None:
        AbstractOperator.__init__(self, log=log)
        self._log = log

    def process(self, data, **kwargs):
        time.sleep(0.3)
        with open(self._log, "a") as handle:
            handle.write(f"{data['n'].iloc[0]}\n")
        if 0 in set(data["n"]):
            raise RuntimeError("row 0 failed")
        return data


@pytest.mark.integration
def test_stage_error_leaves_no_call_running_on_the_actor(pools, tmp_path) -> None:
    log = tmp_path / "batches"
    executor = _LiveExecutor(Graph() >> Slow(str(log)), pools=pools, node_overrides={"Slow": {"batch_size": 1}})

    with pytest.raises(Exception, match="row 0 failed"):
        executor.ingest(_rows(8))
    finished = log.read_text()
    time.sleep(1.5)

    assert log.read_text() == finished


def test_a_gpu_share_set_by_the_caller_is_detected() -> None:
    assert not _sets_gpu_share({}, ExtractParams(), None)
    assert _sets_gpu_share({}, ExtractParams(batch_tuning=BatchTuningParams(gpu_ocr=0.5)))
    assert _sets_gpu_share({"Tag": {"num_gpus": 0.5}}, None)


@pytest.mark.integration
def test_live_rejects_an_unreadable_pdf_but_accepts_a_blank_page(local_ray):
    from fastapi.testclient import TestClient
    import pypdfium2 as pdfium

    from nemo_retriever.live import create_app

    pdf = BytesIO()
    doc = pdfium.PdfDocument.new()
    doc.new_page(100, 100)
    doc.save(pdf)
    doc.close()
    truncated = pdf.getvalue()[:32]
    graph = GraphIngestor(run_mode="live").extract(
        method="pdfium", extract_tables=False, extract_charts=False, extract_infographics=False
    )
    with TestClient(create_app(graph, api_key="key"), headers={"Authorization": "Bearer key"}) as server:
        bad = server.post("/v1/ingest", files={"files": ("bad.pdf", truncated)})
        assert bad.status_code == 422
        assert bad.json() == {"detail": "Unable to read PDF. Supply a valid PDF that does not require a password."}
        good = server.post("/v1/ingest", files={"files": ("blank.pdf", pdf.getvalue())})
        assert good.status_code == 200
        [page] = good.json()["rows"]
        assert page["page_number"] == 1 and not page["text"]


@pytest.mark.integration
@pytest.mark.parametrize("policy, return_failures", [("collect", False), ("raise", True)])
def test_live_preserves_requested_pdf_failures(local_ray, policy, return_failures):
    graph = GraphIngestor(run_mode="live", error_policy=policy).extract(
        method="pdfium", extract_tables=False, extract_charts=False, extract_infographics=False
    )
    try:
        result = graph.buffers(("bad.pdf", BytesIO(b"invalid PDF"))).ingest(return_failures=return_failures)
        if return_failures:
            result, failures = result
            assert [path for path, _ in failures] == ["bad.pdf"]
        [metadata] = result.metadata
        assert metadata["error"]["stage"] == "page_processing"
    finally:
        graph.close()


@pytest.mark.integration
def test_http_clients_share_one_real_text_worker_and_release_it_at_shutdown(local_ray, tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from tokenizers import Tokenizer, models

    from nemo_retriever.live import create_app

    tokenizer = Tokenizer(models.WordLevel({"first": 0, "second": 1}))
    tokenizer.save(str(tmp_path / "tokenizer.json"))
    pipeline = GraphIngestor(run_mode="live", node_overrides={"TxtSplitActor": {"concurrency": 1}}).extract(
        text_params=TextChunkParams(tokenizer_model_id=str(tmp_path))
    )
    headers = {"Authorization": "Bearer key"}
    calls = []
    ingest = GraphIngestor.ingest

    def observe(self, **kwargs):
        calls.append(self._inline_texts)
        return ingest(self, **kwargs)

    monkeypatch.setattr(GraphIngestor, "ingest", observe)
    app = create_app(pipeline, api_key="key", max_batch_size=2, batch_wait_ms=1000)
    with TestClient(app) as server:

        def submit(text):
            return server.post("/v1/ingest", data={"texts": text}, headers=headers).json()["rows"]

        with ThreadPoolExecutor(max_workers=2) as pool:
            first, other = pool.map(submit, ("first", "second"))
        assert len(calls) == 1 and sorted(calls[0]) == ["first", "second"]
        assert [first[0]["text"], other[0]["text"]] == ["first", "second"]
        for row in first + other:
            assert row["path"] == row["metadata"]["source_path"] == "inline://00000000"
        [stage] = pipeline._live_pools.stages
        second = server.post("/v1/ingest", files={"files": ("notes.txt", b"second")}, headers=headers)
        row = second.json()["rows"][0]
        assert row["text"] == "second"
        assert row["path"] == row["metadata"]["source_path"] == "upload://notes.txt"
        assert pipeline._live_pools.stages == [stage]
    assert not pipeline._live_pools.stages
    with pytest.raises(ray.exceptions.RayActorError):
        ray.get(stage.actors[0].ready.remote(), timeout=10)


@pytest.mark.integration
def test_short_http_call_completes_while_an_earlier_call_still_uses_the_worker(local_ray, tmp_path, monkeypatch):
    from threading import Event

    from fastapi.testclient import TestClient
    from tokenizers import Tokenizer, models

    from nemo_retriever.graph import live_executor
    from nemo_retriever.live import create_app

    Tokenizer(models.WordLevel({"first": 0, "next": 1})).save(str(tmp_path / "tokenizer.json"))
    pipeline = GraphIngestor(run_mode="live", node_overrides={"TxtSplitActor": {"concurrency": 1}}).extract(
        text_params=TextChunkParams(tokenizer_model_id=str(tmp_path))
    )
    entered, release = Event(), Event()
    finish = live_executor._finish

    def hold_first_result(frames, *args, **kwargs):
        result = finish(frames, *args, **kwargs)
        if result["text"].tolist() == ["first"]:
            entered.set()
            assert release.wait(15)
        return result

    monkeypatch.setattr(live_executor, "_finish", hold_first_result)
    app = create_app(pipeline, api_key="key", batch_wait_ms=0)
    with TestClient(app, headers={"Authorization": "Bearer key"}) as server, ThreadPoolExecutor() as threads:
        first = threads.submit(server.post, "/v1/ingest", data={"texts": "first"})
        try:
            assert entered.wait(30)
            [stage] = pipeline._live_pools.stages
            second = threads.submit(server.post, "/v1/ingest", data={"texts": "next"})
            assert second.result(timeout=10).json()["rows"][0]["text"] == "next"
            assert not first.done()
            assert pipeline._live_pools.stages == [stage]
        finally:
            release.set()
        assert first.result().json()["rows"][0]["text"] == "first"
    assert not pipeline._live_pools.stages
