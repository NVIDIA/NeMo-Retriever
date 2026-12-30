# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import importlib
import signal
import sys

from retrieval_bench.pipeline_evaluation import _preempt


class _FakeStream:
    def __init__(self) -> None:
        self.line_buffering = False
        self.write_through = True

    def reconfigure(self, **kwargs) -> None:
        if "line_buffering" in kwargs:
            self.line_buffering = bool(kwargs["line_buffering"])
        if "write_through" in kwargs:
            self.write_through = bool(kwargs["write_through"])

    def flush(self) -> None:
        pass


def test_importing_cli_main_does_not_install_preempt_handlers(monkeypatch):
    _preempt.reset_for_tests()
    before = signal.getsignal(signal.SIGTERM)
    monkeypatch.delitem(sys.modules, "retrieval_bench.cli.main", raising=False)

    importlib.import_module("retrieval_bench.cli.main")

    assert signal.getsignal(signal.SIGTERM) == before
    assert not _preempt.preempt_requested()
    assert _preempt.last_signal_name() is None


def test_cli_callback_installs_preempt_handlers(monkeypatch):
    _preempt.reset_for_tests()
    monkeypatch.delenv("RETRIEVAL_BENCH_DISABLE_PREEMPT_HANDLERS", raising=False)
    cli_main = importlib.import_module("retrieval_bench.cli.main")
    calls: list[bool] = []

    def fake_install_preempt_handlers() -> None:
        calls.append(True)

    monkeypatch.setattr(_preempt, "install_preempt_handlers", fake_install_preempt_handlers)
    monkeypatch.setattr(cli_main, "setup_logging", lambda _level: None)

    cli_main.main(log_level="warning")

    assert calls == [True]


def test_default_install_handles_sigusr1_only(monkeypatch):
    _preempt.reset_for_tests()
    monkeypatch.delenv("RETRIEVAL_BENCH_DISABLE_PREEMPT_HANDLERS", raising=False)
    before_usr1 = signal.getsignal(signal.SIGUSR1)
    before_term = signal.getsignal(signal.SIGTERM)

    try:
        _preempt.install_preempt_handlers(line_buffer_stdio=False)

        assert signal.getsignal(signal.SIGUSR1) is _preempt._handler
        assert signal.getsignal(signal.SIGTERM) == before_term
    finally:
        _preempt.reset_for_tests()

    assert signal.getsignal(signal.SIGUSR1) == before_usr1
    assert signal.getsignal(signal.SIGTERM) == before_term


def test_install_can_be_disabled_by_env(monkeypatch):
    _preempt.reset_for_tests()
    before = signal.getsignal(signal.SIGTERM)
    monkeypatch.setenv("RETRIEVAL_BENCH_DISABLE_PREEMPT_HANDLERS", "1")

    _preempt.install_preempt_handlers(signals=[signal.SIGTERM], line_buffer_stdio=False)

    assert signal.getsignal(signal.SIGTERM) == before
    assert _preempt.last_signal_name() is None


def test_reset_for_tests_restores_signal_handler(monkeypatch):
    _preempt.reset_for_tests()
    monkeypatch.delenv("RETRIEVAL_BENCH_DISABLE_PREEMPT_HANDLERS", raising=False)
    sig = signal.SIGUSR1
    before = signal.getsignal(sig)

    try:
        _preempt.install_preempt_handlers(signals=[sig], line_buffer_stdio=False)
        assert signal.getsignal(sig) is _preempt._handler
    finally:
        _preempt.reset_for_tests()

    assert signal.getsignal(sig) == before


def test_reset_for_tests_restores_stdio_reconfigure(monkeypatch):
    _preempt.reset_for_tests()
    monkeypatch.delenv("RETRIEVAL_BENCH_DISABLE_PREEMPT_HANDLERS", raising=False)
    stdout = _FakeStream()
    stderr = _FakeStream()
    monkeypatch.setattr(sys, "stdout", stdout)
    monkeypatch.setattr(sys, "stderr", stderr)

    try:
        _preempt.install_preempt_handlers(signals=[signal.SIGUSR1], line_buffer_stdio=True)
        assert stdout.line_buffering is True
        assert stderr.line_buffering is True
    finally:
        _preempt.reset_for_tests()

    assert stdout.line_buffering is False
    assert stderr.line_buffering is False
