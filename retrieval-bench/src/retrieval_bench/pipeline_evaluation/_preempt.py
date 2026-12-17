# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Cooperative preemption helpers.

Slurm job preemption can deliver ``SIGUSR1`` to indicate "yield the node,
you have a short grace window before SIGKILL". This module exposes:

* :func:`install_preempt_handlers` -- idempotent installer, safe to call from
  the CLI entry point.
* :func:`preempt_requested` -- per-iteration check for long-running loops.
* :func:`flush_streams` -- best-effort flush of ``sys.stdout`` /
  ``sys.stderr`` (also called automatically inside the handler).
* Set ``RETRIEVAL_BENCH_DISABLE_PREEMPT_HANDLERS=1`` in tests that must
  guarantee no signal or stdio mutation.

Design notes:

* The handler does as little as possible (signal-safe): set a flag, flush
  ``stdout`` / ``stderr``, write a short marker line to ``stderr``. Heavier
  work happens cooperatively in the caller's loop.
* If the process is killed directly by ``SIGKILL``, the handler never runs
  but the caller's per-iteration writes are already on disk -- this module's
  contract is "graceful when possible, harmless otherwise".
* ``SIGINT`` is intentionally **not** handled here; Python's default
  ``KeyboardInterrupt`` already raises out of pure-Python sections, which is
  what we want for interactive use.
"""

from __future__ import annotations

import os
import signal
import sys
import threading
from typing import Any, Iterable, Optional

_lock = threading.Lock()
_installed = False
_preempt_event = threading.Event()
_last_signal: Optional[int] = None
_previous_handlers: dict[int, Any] = {}
_stdio_states: list[tuple[Any, Optional[bool], Optional[bool]]] = []
_DISABLE_ENV = "RETRIEVAL_BENCH_DISABLE_PREEMPT_HANDLERS"

# Default to the Slurm preemption signal (SIGUSR1) only. Normal ``SIGTERM`` should
# keep its default prompt-termination semantics unless a caller explicitly
# opts into handling it via ``install_preempt_handlers(signals=[...])``.
_DEFAULT_SIGNALS: tuple = (signal.SIGUSR1,)


def flush_streams() -> None:
    """Best-effort flush of ``sys.stdout`` and ``sys.stderr``."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.flush()
        except Exception:
            pass


def _signal_name(signum: int) -> str:
    try:
        return signal.Signals(signum).name
    except Exception:
        return f"signal#{signum}"


def _handler(signum: int, _frame) -> None:
    global _last_signal
    _last_signal = signum
    _preempt_event.set()
    try:
        sys.stderr.write(
            f"[preempt] received {_signal_name(signum)} (pid={os.getpid()}); "
            "will exit gracefully after current iteration\n"
        )
    except Exception:
        pass
    flush_streams()


def install_preempt_handlers(
    signals: Optional[Iterable[int]] = None,
    *,
    line_buffer_stdio: bool = True,
) -> None:
    """Install cooperative shutdown handlers.

    Safe to call multiple times; subsequent calls are no-ops.

    Parameters
    ----------
    signals:
        Signals to trap. Defaults to ``SIGUSR1``.
    line_buffer_stdio:
        If ``True`` (default), reconfigure ``sys.stdout`` and ``sys.stderr``
        to line-buffered mode so log output is durable on disk before any
        ``SIGKILL`` arrives. This is a no-op if the streams don't support
        ``reconfigure`` (e.g. they've been replaced with non-TextIOWrapper
        objects).
    """
    global _installed
    if str(os.environ.get(_DISABLE_ENV, "")).strip().lower() in {"1", "true", "yes", "on"}:
        return
    with _lock:
        if _installed:
            return
        for sig in signals or _DEFAULT_SIGNALS:
            try:
                previous = signal.getsignal(sig)
                signal.signal(sig, _handler)
                _previous_handlers[int(sig)] = previous
            except (ValueError, OSError):
                # Some signals can't be installed on some platforms / from
                # non-main threads. Skip silently rather than crash startup.
                pass
        if line_buffer_stdio:
            for stream in (sys.stdout, sys.stderr):
                reconfigure = getattr(stream, "reconfigure", None)
                if callable(reconfigure):
                    try:
                        _stdio_states.append(
                            (
                                stream,
                                getattr(stream, "line_buffering", None),
                                getattr(stream, "write_through", None),
                            )
                        )
                        reconfigure(line_buffering=True)
                    except Exception:
                        pass
        _installed = True


def preempt_requested() -> bool:
    """Return ``True`` once a tracked signal has been delivered."""
    return _preempt_event.is_set()


def last_signal_name() -> Optional[str]:
    """Return the name of the last preempt signal, or ``None`` if none."""
    return _signal_name(_last_signal) if _last_signal is not None else None


def reset_for_tests() -> None:
    """Restore handlers/stdio and reset module state.

    Test-only helper; do not use in production code.
    """
    global _installed, _last_signal
    with _lock:
        for sig, handler in list(_previous_handlers.items()):
            try:
                signal.signal(sig, handler)
            except (ValueError, OSError):
                pass
        _previous_handlers.clear()

        for stream, line_buffering, write_through in list(_stdio_states):
            reconfigure = getattr(stream, "reconfigure", None)
            if not callable(reconfigure):
                continue
            kwargs: dict[str, bool] = {}
            if isinstance(line_buffering, bool):
                kwargs["line_buffering"] = line_buffering
            if isinstance(write_through, bool):
                kwargs["write_through"] = write_through
            if kwargs:
                try:
                    reconfigure(**kwargs)
                except Exception:
                    pass
        _stdio_states.clear()

        _preempt_event.clear()
        _last_signal = None
        _installed = False
