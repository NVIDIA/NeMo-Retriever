# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Webhook policy and transport agree on permitted destinations and effort."""

import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pandas as pd
import pytest

from nemo_retriever.common.policy import PipelineOverridesPolicy, PolicyError, SinkUrlAllowlist, validate_pipeline_spec
from nemo_retriever.common.schemas.pipeline_spec import PipelineSpec
from nemo_retriever.operators.graph_ops.webhook_operator import WebhookNotifyOperator


def _validate(url, prefix, **kwargs):
    return validate_pipeline_spec(
        PipelineSpec(webhook_params={"endpoint_url": url, **kwargs}),
        PipelineOverridesPolicy(sinks=SinkUrlAllowlist(webhook_url_prefixes=[prefix])),
    )


@pytest.mark.parametrize(
    "url",
    [
        "http://allowed.example@127.0.0.1/inert",
        "http://allowed.example.evil/allowed/",
        "http://allowed.example:81/allowed/",
        "http://allowed.example:0/allowed/",
        "https://allowed.example/allowed/",
        "http://allowed.example/allowed/../admin",
        "http://allowed.example/allowed/%2e%2e/admin",
        "http://allowed.example/allowed/%252e%252e/admin",
        "http://allowed.example/allowed/%2f..%2fadmin",
        "http://allowed.example/allowed/\\..\\admin",
        "http://allowed.example/allowed-other/action",
        "http://allowed.example/allowed/action#fragment",
        "http://allowed.example/allowed/\naction",
    ],
)
def test_rejects_ambiguous_or_off_allowlist_url(url):
    with pytest.raises(PolicyError) as exc:
        _validate(url, "http://allowed.example/allowed/")
    assert exc.value.status_code == 403


@pytest.mark.parametrize(
    "url",
    [
        "http://allowed.example/allowed/action",
        "http://ALLOWED.example:80/allowed/action?job=1",
    ],
)
def test_accepts_matching_origin_and_path(url):
    assert _validate(url, "http://allowed.example/allowed/").webhook_params["endpoint_url"] == url


def test_origin_prefix_does_not_accept_userinfo_or_hostname_suffix():
    for url in ("http://allowed.example@127.0.0.1/", "http://allowed.example.evil/"):
        with pytest.raises(PolicyError):
            _validate(url, "http://allowed.example")


def test_path_prefix_keeps_its_configured_separators():
    prefix = "http://allowed.example/allowed//"
    assert _validate(prefix + "action", prefix)
    with pytest.raises(PolicyError):
        _validate("http://allowed.example/allowed/action", prefix)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"timeout_s": 86400.0},
        {"timeout_s": 0},
        {"timeout_s": -1},
        {"timeout_s": 10**400},
        {"timeout_s": float("inf")},
        {"timeout_s": float("nan")},
        {"timeout_s": True},
        {"max_retries": 1000000},
        {"max_retries": -1},
        {"max_retries": 1.5},
        {"max_retries": True},
        {"headers": {"Host": "other.example"}},
        {"headers": {"hOsT": "other.example"}},
    ],
)
def test_service_delivery_settings_are_bounded_even_with_wildcard(kwargs):
    with pytest.raises(PolicyError) as exc:
        _validate("http://allowed.example/", "*", **kwargs)
    assert exc.value.status_code == 400


@pytest.fixture
def receiver():
    hits = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            hits.append((self.path, self.headers.get("X-Test")))
            self.rfile.read(int(self.headers.get("Content-Length", "0")))
            if self.path.endswith("redirect"):
                self.send_response(307)
                self.send_header("Location", "/outside")
            elif self.path.endswith("fail"):
                self.send_response(503)
                self.send_header("Retry-After", "86400")
            else:
                self.send_response(200)
            self.end_headers()

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/allowed/", hits
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


@pytest.mark.parametrize(("path", "retries", "expected_hits"), [("redirect", 0, 1), ("fail", 1, 2), ("ok", 0, 1)])
def test_real_transport_does_not_redirect_or_honor_unbounded_retry_after(receiver, path, retries, expected_hits):
    prefix, hits = receiver
    spec = _validate(prefix + path, prefix, timeout_s=1, max_retries=retries, headers={"X-Test": "inert"})
    operator = WebhookNotifyOperator(params=SimpleNamespace(**spec.webhook_params))
    retry = operator._get_session().get_adapter(prefix).max_retries
    assert retry.total == retries
    assert retry.respect_retry_after_header is False
    frame = pd.DataFrame([{"text": "inert"}])
    assert operator.process(frame) is frame
    assert hits == [("/allowed/" + path, "inert")] * expected_hits
