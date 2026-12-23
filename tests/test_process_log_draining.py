"""Tests for AsyncioProcessSpawner's log draining (router/process_manager.py). An unread output pipe fills up and
stalls llama-server. A real asyncio.StreamReader is fed by hand, so no llama-server or GPU is needed.
"""
from __future__ import annotations

import asyncio
import logging

from router.process_manager import _drain_stdout, _label_from_cmd


def test_label_from_cmd_extracts_the_port():
    cmd = ["/bin/llama-server", "-m", "/models/x.gguf", "-c", "8192", "--host", "127.0.0.1", "--port", "18001"]
    assert _label_from_cmd(cmd) == "port 18001"


def test_label_from_cmd_falls_back_to_the_full_command_without_a_port_flag():
    cmd = ["/bin/llama-server", "-m", "/models/x.gguf"]
    assert _label_from_cmd(cmd) == "/bin/llama-server -m /models/x.gguf"


class _FakeProcess:
    """Only the one attribute _drain_stdout actually reads -- a real
    asyncio.subprocess.Process is not needed to exercise this."""

    def __init__(self, stdout) -> None:
        self.stdout = stdout


async def test_drain_stdout_logs_every_line_until_eof(caplog):
    reader = asyncio.StreamReader()
    reader.feed_data(b"loading model weights\nserver listening on 127.0.0.1:18001\n")
    reader.feed_eof()

    with caplog.at_level(logging.INFO, logger="router.process_manager"):
        await _drain_stdout(_FakeProcess(reader), "port 18001")

    messages = [r.message for r in caplog.records]
    assert any("port 18001" in m and "loading model weights" in m for m in messages)
    assert any("port 18001" in m and "server listening on 127.0.0.1:18001" in m for m in messages)


async def test_drain_stdout_strips_the_trailing_newline(caplog):
    reader = asyncio.StreamReader()
    reader.feed_data(b"hello\n")
    reader.feed_eof()

    with caplog.at_level(logging.INFO, logger="router.process_manager"):
        await _drain_stdout(_FakeProcess(reader), "port 18001")

    assert not caplog.records[-1].message.endswith("hello\n")
    assert caplog.records[-1].message.endswith("hello")


async def test_drain_stdout_returns_cleanly_on_immediate_eof():
    reader = asyncio.StreamReader()
    reader.feed_eof()  # process exited before ever writing anything

    await _drain_stdout(_FakeProcess(reader), "port 18001")  # must not hang or raise


async def test_drain_stdout_never_raises_on_an_unexpected_read_error(caplog):
    # The one hard requirement: this runs unawaited as a background task
    # for the process's whole lifetime (see AsyncioProcessSpawner.spawn) --
    # an exception escaping it must never be allowed to crash silently
    # unnoticed or look like anything request-related.
    class _BrokenStdout:
        async def readline(self) -> bytes:
            raise RuntimeError("boom")

    with caplog.at_level(logging.WARNING, logger="router.process_manager"):
        await _drain_stdout(_FakeProcess(_BrokenStdout()), "port 18001")  # must not raise

    assert any("stopped unexpectedly" in r.message and "port 18001" in r.message for r in caplog.records)


async def test_drain_stdout_survives_a_line_longer_than_the_read_limit(caplog):
    # A runaway tool-call error made llama-server log one ~65KB line; the
    # drain used to die on it (LimitOverrunError -> ValueError), after which
    # nothing read the pipe and llama-server could block on a full buffer.
    reader = asyncio.StreamReader(limit=1024)
    reader.feed_data(b"before\n" + b"x" * 5000 + b"\nafter\n")
    reader.feed_eof()

    with caplog.at_level(logging.INFO, logger="router.process_manager"):
        await _drain_stdout(_FakeProcess(reader), "port 18001")

    messages = [r.message for r in caplog.records]
    assert any("before" in m for m in messages)
    assert any("over-long log line" in m for m in messages)
    assert any(m.endswith("after") for m in messages)
    assert not any("stopped unexpectedly" in m for m in messages)
