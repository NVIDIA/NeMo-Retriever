# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Configuration reports must describe execution and survive later changes."""

from __future__ import annotations

import json
import logging
import sys
import traceback
from dataclasses import dataclass
from types import SimpleNamespace

import pandas as pd
import pytest

from nemo_retriever.common.params import CaptionParams, ExtractParams
from nemo_retriever.common.ray_resource_hueristics import ClusterResources, Resources
from nemo_retriever.graph import Graph
from nemo_retriever.graph.executor import RayDataExecutor, preflight_executors
from nemo_retriever.ingestor.config_report import _RunConfigReport, _json_value
from nemo_retriever.ingestor.graph_ingestor import GraphIngestor
from nemo_retriever.operators.abstract_operator import AbstractOperator
from nemo_retriever.operators.cpu_operator import CPUOperator


class Tokenizer:
    def encode(self, text, **kwargs):
        return text.split()

    def decode(self, tokens, **kwargs):
        return " ".join(tokens)


@pytest.fixture
def text_ingestor(monkeypatch):
    monkeypatch.setattr("nemo_retriever.common.modality.txt.split._get_tokenizer", lambda *a, **kw: Tokenizer())
    return (
        GraphIngestor(show_progress=False)
        .texts("one two three four")
        .extract(split_config={"text": {"max_tokens": 2, "overlap_tokens": 0}})
    )


def test_current_is_detached_and_has_no_runtime_side_effects(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("get_config must not inspect or start a runtime")

    monkeypatch.setattr("nemo_retriever.graph.operator_resolution.resolve_graph", forbidden)
    monkeypatch.setattr("nemo_retriever.graph.executor.ensure_local_ray_runtime", forbidden)
    params = ExtractParams(dpi=300)
    ingestor = (
        GraphIngestor()
        .extract(params, split_config={"pdf": False})
        .caption(CaptionParams(max_tokens=321, api_key="secret-key"))
    )
    before = ingestor.get_config()
    assert before["schema_version"] == 1
    assert before["configured"]["stages"]["extract"]["dpi"] == 300
    assert before["configured"]["stages"]["caption"]["max_tokens"] == 321
    assert before["configured"]["stages"]["caption"]["api_key"] == "[REDACTED]"
    assert before["configured"]["split_config"]["pdf"] is False
    assert before["configured"]["split_config"]["text"] is None
    assert ingestor.get_config("last_run") is None
    params.dpi = 400
    assert ingestor.get_config()["configured"]["stages"]["extract"]["dpi"] == 400
    assert before["configured"]["stages"]["extract"]["dpi"] == 300
    before["configured"]["stage_order"].clear()
    assert ingestor.get_config()["configured"]["stage_order"] == ["extract", "caption"]
    with pytest.raises(ValueError, match="scope"):
        ingestor.get_config("invalid")


def test_inprocess_report_matches_executed_graph_and_is_frozen(text_ingestor, monkeypatch, tmp_path):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    result = text_ingestor.ingest()
    assert result["text"].tolist() == ["one two", "three four"]
    report = text_ingestor.get_config("last_run")
    assert report["run"]["status"] == "succeeded"
    assert report["run"]["finished_at"] >= report["run"]["started_at"]
    assert report["execution"] == {"return_failures": False, "return_results": True}
    assert report["effective"]["plans"][0]["extraction"]["extraction_mode"] == "text"
    graph = report["effective"]["graphs"][0]
    assert graph["resolved"] is True
    split = next(node for node in graph["nodes"] if node["name"] == "TxtSplitActor")
    assert split["operator_kwargs"]["params"]["max_tokens"] == 2
    assert split["execution"]["mode"] == "inprocess"
    assert "resources" in graph
    assert report["runtime"]["driver_environment"]["HF_HUB_OFFLINE"] == "1"
    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    text_ingestor.extract(split_config={"text": {"max_tokens": 3}})
    assert text_ingestor.get_config("last_run") == report
    assert text_ingestor.get_config()["configured"]["split_config"]["text"]["max_tokens"] == 3
    encoded = json.dumps(report, allow_nan=False)
    assert "one two three four" not in encoded
    path = tmp_path / "config.json"
    path.write_text(encoded)
    assert json.loads(path.read_text()) == report
    report["effective"]["graphs"].clear()
    assert text_ingestor.get_config("last_run")["effective"]["graphs"]


def test_latest_attempt_replaces_previous_report_even_on_validation_failure(text_ingestor):
    text_ingestor.ingest()
    previous = text_ingestor.get_config("last_run")
    with pytest.raises(ValueError, match="requires run_mode"):
        text_ingestor.ingest(return_results=False)
    failed = text_ingestor.get_config("last_run")
    assert failed["run"]["id"] != previous["run"]["id"]
    assert failed["run"]["status"] == "failed"
    assert failed["effective"]["graphs"] == []
    assert failed["coverage"]["graphs"] == "not_resolved"
    assert previous["run"]["status"] == "succeeded"
    text_ingestor.ingest()
    assert text_ingestor.get_config("last_run")["run"]["status"] == "succeeded"


@pytest.mark.parametrize("boundary", ["_prepare_url_inputs", "_execute_single_graph"])
def test_failures_retain_partial_configuration(text_ingestor, monkeypatch, boundary):
    def fail(*args, **kwargs):
        raise RuntimeError("expected failure")

    monkeypatch.setattr(text_ingestor, boundary, fail)
    with pytest.raises(RuntimeError, match="expected failure"):
        text_ingestor.ingest()
    report = text_ingestor.get_config("last_run")
    assert report["run"]["status"] == "failed"
    assert report["configured"]["split_config"]["text"]["max_tokens"] == 2
    assert report["run"]["finished_at"] is not None


def test_reentrant_ingestion_does_not_replace_active_report(text_ingestor, monkeypatch):
    def run(**kwargs):
        running = text_ingestor.get_config("last_run")
        assert running["run"]["status"] == "running"
        with pytest.raises(RuntimeError, match="Concurrent"):
            text_ingestor.ingest()
        assert text_ingestor.get_config("last_run")["run"]["id"] == running["run"]["id"]
        return pd.DataFrame()

    monkeypatch.setattr(text_ingestor, "_ingest_prepared", run)
    text_ingestor.ingest()
    assert text_ingestor.get_config("last_run")["run"]["status"] == "succeeded"


def test_mixed_sources_retain_branch_and_post_graphs(text_ingestor, tmp_path):
    document = tmp_path / "source.txt"
    document.write_text("file text")
    text_ingestor.files(str(document))
    result = text_ingestor.ingest()
    assert set(result["text"]) == {"file text", "one two", "three four"}
    report = text_ingestor.get_config("last_run")
    graphs = report["effective"]["graphs"]
    assert [graph["phase"] for graph in graphs] == ["txt", "post_extract"]
    assert len({graph["graph_id"] for graph in graphs}) == len(graphs)
    assert all(graph["resolved"] for graph in graphs)
    assert str(document) not in json.dumps(report)


def test_redaction_preserves_token_configuration_and_handles_opaque_values():
    class Opaque:
        def __repr__(self):
            pytest.fail("opaque repr must not run")

    value = {
        "max_tokens": 42,
        "overlap_tokens": 7,
        "tokenizer_model_id": "tokenizer",
        "api_key": "key-secret",
        "auth_token": "auth-secret",
        "Authorization": "Bearer secret",
        "nested": [{"password": "password-secret", "headers": {"X-Custom": "custom-secret"}}],
        "storage_options": {"arbitrary": "storage-secret"},
        "endpoint": "https://user:uri-secret@example.com/path?signature=query-secret#fragment-secret",
        "opaque": Opaque(),
        "meta_dataframe": [{"customer_text": "private-sidecar-content"}],
        "not_finite": float("nan"),
    }
    value["cycle"] = value
    report = _json_value(value)
    assert report["max_tokens"] == 42
    assert report["overlap_tokens"] == 7
    assert report["tokenizer_model_id"] == "tokenizer"
    assert report["opaque"]["type"].endswith("Opaque")
    assert report["meta_dataframe"]["unavailable"] == "input data omitted"
    assert report["cycle"]["unavailable"] == "recursive value"
    encoded = json.dumps(report, allow_nan=False)
    assert "private-sidecar-content" not in encoded
    for secret in (
        "key-secret",
        "auth-secret",
        "password-secret",
        "custom-secret",
        "storage-secret",
        "uri-secret",
        "query-secret",
        "fragment-secret",
    ):
        assert secret not in encoded


class Identity(AbstractOperator, CPUOperator):
    def preprocess(self, data, **kwargs):
        return data

    def process(self, data, **kwargs):
        return data

    def postprocess(self, data, **kwargs):
        return data


@pytest.fixture
def fake_ray(monkeypatch):
    """Exercise real executor lowering and preflight without starting a cluster."""

    class Context:
        @classmethod
        def get_current(cls):
            return cls()

    class Dataset:
        def __init__(self):
            self.calls = []

        def map_batches(self, operator, **kwargs):
            self.calls.append(kwargs)
            return self

        def repartition(self, **kwargs):
            return self

    rd = SimpleNamespace(Dataset=Dataset, DataContext=Context)
    ray = SimpleNamespace(data=rd, is_initialized=lambda: True)
    monkeypatch.setitem(sys.modules, "ray", ray)
    monkeypatch.setitem(sys.modules, "ray.data", rd)
    monkeypatch.setattr("nemo_retriever.graph.executor.ensure_local_ray_runtime", lambda _: ray)
    return Dataset


def test_batch_capture_uses_shared_preflight_and_final_scheduling(fake_ray):
    ingestor = GraphIngestor(run_mode="batch")
    report = _RunConfigReport(ingestor)
    graph = Graph() >> Identity()
    first = RayDataExecutor(
        graph,
        node_overrides={"Identity": {"concurrency": (1, 8, 1), "batch_size": 17}},
        auto_concurrency_nodes={"Identity"},
    )
    second = RayDataExecutor(
        graph, node_overrides={"Identity": {"concurrency": (1, 8, 1)}}, auto_concurrency_nodes={"Identity"}
    )
    report._attach(first, "branch")
    report._attach(second, "post_extract")
    resources = Resources(cpu_count=4, gpu_count=0)
    cluster = ClusterResources(total_resources=resources, available_resources=resources)
    preflight_executors([first, second], cluster)
    data = fake_ray()
    first.build_dataset(data)
    second.build_dataset(data)
    for entry, call in zip(report.data["effective"]["graphs"], data.calls):
        node = entry["nodes"][0]
        execution = node["execution"]
        assert execution["concurrency"] == list(call["concurrency"])
        assert execution["concurrency"][1] < 8
        assert execution["batch_size"] == call["batch_size"]
        assert execution["num_cpus"] == call["num_cpus"]
        assert execution["num_gpus"] == call["num_gpus"]
        assert entry["resources"]["available_resources"]["cpu_count"] == 4
    assert data.calls[0]["batch_size"] == 17
    json.dumps(report.data, allow_nan=False)


def test_service_does_not_claim_config_reporting_support():
    from nemo_retriever.ingestor import create_ingestor

    service = create_ingestor(run_mode="service")
    with pytest.raises(NotImplementedError, match="get_config"):
        service.get_config()


def test_report_records_automatic_image_and_dedup_decisions(monkeypatch, tmp_path):
    document = tmp_path / "sample.pdf"
    document.write_bytes(b"%PDF-1.4\n")
    ingestor = GraphIngestor(show_progress=False).files(str(document)).extract().caption()
    built = {}

    def build(**kwargs):
        built.update(kwargs)
        return Graph() >> Identity()

    monkeypatch.setattr("nemo_retriever.ingestor.graph_ingestor.build_graph", build)
    ingestor.ingest()
    report = ingestor.get_config("last_run")
    assert report["configured"]["stages"]["extract"]["extract_images"] is None
    assert report["configured"]["stages"]["dedup"] is None
    plan = report["effective"]["plans"][0]
    assert plan["extraction"]["extract_params"]["extract_images"] is True
    assert plan["dedup_params"]["content_hash"] is True
    assert plan["post_extract_order"] == ["dedup", "caption"]
    assert built["extract_params"].extract_images is True
    assert built["dedup_params"].content_hash is True
    assert built["stage_order"] == ("dedup", "caption")


def test_batch_ingestor_retains_executor_report(fake_ray, monkeypatch):
    import ray

    resources = Resources(cpu_count=4, gpu_count=0)
    cluster = ClusterResources(total_resources=resources, available_resources=resources)
    ray.data.from_items = lambda rows: fake_ray()
    monkeypatch.setattr(GraphIngestor, "_ensure_batch_runtime", lambda self: (ray, cluster))
    monkeypatch.setattr("nemo_retriever.graph.executor.gather_cluster_resources", lambda _: cluster)
    monkeypatch.setattr("nemo_retriever.graph.executor.ray_dataset_to_pandas", lambda ds: pd.DataFrame({"rows": [1]}))
    monkeypatch.setattr("nemo_retriever.ingestor.graph_ingestor.build_graph", lambda **kwargs: Graph() >> Identity())
    ingestor = GraphIngestor(
        run_mode="batch", batch_size=7, node_overrides={"Identity": {"batch_size": 11, "concurrency": 2}}
    ).texts("input")
    ingestor.ingest(return_results=True)
    report = ingestor.get_config("last_run")
    assert report["run"]["status"] == "succeeded"
    assert report["configured"]["constructor"]["batch_size"] == 7
    execution = report["effective"]["graphs"][0]["nodes"][0]["execution"]
    assert execution["batch_size"] == 11
    assert execution["concurrency"] == 2
    assert execution["mode"] == "ray_map_batches"


def test_failure_after_graph_resolution_retains_nodes(text_ingestor, monkeypatch):
    class Failing(Identity):
        def process(self, data, **kwargs):
            raise RuntimeError("stage failed")

    monkeypatch.setattr("nemo_retriever.ingestor.graph_ingestor.build_graph", lambda **kwargs: Graph() >> Failing())
    with pytest.raises(RuntimeError, match="stage failed"):
        text_ingestor.ingest()
    report = text_ingestor.get_config("last_run")
    assert report["run"]["status"] == "failed"
    assert report["effective"]["graphs"][0]["nodes"][0]["name"] == "Failing"


@pytest.mark.parametrize("requires_global_batch", [False, True])
def test_batch_capture_includes_final_thread_pool_and_global_batch(fake_ray, requires_global_batch):
    import ray

    class Threaded(Identity):
        UDF_THREADS = 2
        REQUIRES_GLOBAL_BATCH = requires_global_batch

    ray.data.ActorPoolStrategy = lambda **kwargs: kwargs
    resources = Resources(cpu_count=8, gpu_count=0)
    cluster = ClusterResources(total_resources=resources, available_resources=resources)
    report = _RunConfigReport(GraphIngestor(run_mode="batch"))
    executor = RayDataExecutor(
        Graph() >> Threaded(), node_overrides={"Threaded": {"concurrency": (1, 3, 1), "batch_size": 19}}
    )
    report._attach(executor, "pipeline")
    preflight_executors([executor], cluster)
    dataset = fake_ray()
    executor.build_dataset(dataset)
    execution = report.data["effective"]["graphs"][0]["nodes"][0]["execution"]
    assert execution["actor_pool"] == {"min_size": 1, "max_size": 3, "initial_size": 1}
    assert execution["max_concurrency"] == dataset.calls[0]["max_concurrency"] == 2
    assert execution["batch_size"] == dataset.calls[0]["batch_size"] == (None if requires_global_batch else 19)
    assert execution["global_batch_num_blocks"] == (1 if requires_global_batch else None)


def test_empty_input_and_empty_output_attempts_are_reported():
    ingestor = GraphIngestor(show_progress=False)
    with pytest.raises(ValueError, match="No input sources"):
        ingestor.ingest()
    assert ingestor.get_config("last_run")["run"]["status"] == "failed"
    ingestor.texts(" ").ingest()
    report = ingestor.get_config("last_run")
    assert report["run"]["status"] == "succeeded"
    assert report["effective"]["graphs"] == []


@pytest.mark.integration
def test_real_cpu_ray_ingestion_keeps_report_on_driver(monkeypatch):
    import ray
    from nemo_retriever.operators.graph_ops.custom_operator import UDFOperator

    monkeypatch.setattr(
        "nemo_retriever.ingestor.graph_ingestor.build_graph",
        lambda **kwargs: Graph() >> UDFOperator(lambda frame: frame),
    )
    ray.init(num_cpus=4, num_gpus=0, include_dashboard=False, log_to_driver=False)
    try:
        ingestor = GraphIngestor(run_mode="batch", show_progress=False).texts("alpha beta")
        result = ingestor.ingest()
        assert result["text"].tolist() == ["alpha beta"]
        report = ingestor.get_config("last_run")
        assert report["run"]["status"] == "succeeded"
        node = report["effective"]["graphs"][0]["nodes"][0]
        assert node["operator_class"].endswith("UDFOperator")
        assert node["execution"]["mode"] == "ray_map_batches"
        assert node["execution"]["num_gpus"] == 0
        json.dumps(report, allow_nan=False)
    finally:
        ray.shutdown()


def test_redacts_credentials_in_multiple_endpoints_and_embedded_urls():
    value = _json_value(
        {
            "invoke_url": (
                "https://user:first-secret@one.example/v1," "https://user:second-secret@two.example/v1?sig=third-secret"
            ),
            "prompt": "Refer to https://user:fourth-secret@example.com/path and explain the picture.",
            "HF_TOKEN": "fifth-secret",
            "apiToken": "sixth-secret",
            "seed": 17,
        }
    )
    encoded = json.dumps(value)
    for secret in ("first-secret", "second-secret", "third-secret", "fourth-secret", "fifth-secret", "sixth-secret"):
        assert secret not in encoded
    assert value["invoke_url"].startswith("https://one.example/v1,https://two.example/v1")
    assert value["prompt"] == "Refer to https://example.com/path and explain the picture."
    assert value["seed"] == 17


def test_streaming_sink_capture_preserves_settings_across_segments():
    from nemo_retriever.ingestor.config_report import _GraphConfigCapture

    entry = {"nodes": []}
    capture = _GraphConfigCapture(entry, {})
    graph = Graph() >> Identity()
    resources = Resources(cpu_count=4, gpu_count=0)
    capture._resolved(graph, resources)
    capture._scheduling(graph.roots[0], mode="ray_map_batches", batch_size=12)
    # A second resolution uses different node objects but retains stable IDs.
    second = Graph() >> Identity()
    capture._resolved(second, resources)
    assert entry["nodes"][0]["execution"]["batch_size"] == 12
    capture._stream_sink(graph.roots[0], mode="driver_stream", prefetch_batches=1)
    assert entry["nodes"][0]["execution"] == {"mode": "driver_stream", "prefetch_batches": 1}


def test_missing_declared_field_logs_traceback_without_values(caplog):
    sensitive_message = "sensitive-runtime-configuration"

    @dataclass
    class MissingField:
        setting: int = 1

        def __getattribute__(self, name):
            if name == "setting":
                raise AttributeError(sensitive_message)
            return super().__getattribute__(name)

    with caplog.at_level(logging.WARNING, logger="nemo_retriever.ingestor.config_report"):
        report = _json_value(MissingField())

    assert report["setting"] == {"unavailable": "configuration field could not be inspected"}
    assert len(caplog.records) == 1
    record = caplog.records[0]
    assert record.exc_info is not None
    assert "__getattribute__" in caplog.text
    assert sensitive_message not in caplog.text
    assert sensitive_message not in json.dumps(report)
    assert record.exc_info[1].__context__ is None


@pytest.mark.parametrize("error_type", [RuntimeError, TypeError, ValueError, AttributeError])
def test_unexpected_mapping_errors_propagate_with_traceback(error_type, caplog):
    failure = error_type("inspection implementation failed")

    class BrokenMapping(dict):
        def items(self):
            raise failure

    active = set()
    with pytest.raises(error_type) as raised:
        _json_value({"nested": BrokenMapping()}, _active=active)

    assert raised.value is failure
    assert "items" in [frame.name for frame in traceback.extract_tb(raised.tb)]
    assert active == set()
    assert not caplog.records


def test_unexpected_field_errors_are_not_unavailable_descriptors():
    @dataclass
    class BrokenField:
        setting: int = 1

        def __getattribute__(self, name):
            if name == "setting":
                raise RuntimeError("unexpected field inspection error")
            return super().__getattribute__(name)

    with pytest.raises(RuntimeError, match="unexpected field inspection error"):
        _json_value(BrokenField())


def test_signature_default_inspection_errors_are_not_hidden(monkeypatch):
    import inspect
    from nemo_retriever.ingestor.config_report import _GraphConfigCapture

    class BrokenDefault(dict):
        def items(self):
            raise ValueError("unexpected default inspection error")

    signature = inspect.Signature(
        [inspect.Parameter("setting", inspect.Parameter.POSITIONAL_OR_KEYWORD, default=BrokenDefault())]
    )
    graph = Graph() >> Identity()
    monkeypatch.setattr("nemo_retriever.ingestor.config_report.inspect.signature", lambda _: signature)
    capture = _GraphConfigCapture({"nodes": []}, {})
    with pytest.raises(ValueError, match="unexpected default inspection error"):
        capture._resolved(graph, Resources(cpu_count=4, gpu_count=0))
