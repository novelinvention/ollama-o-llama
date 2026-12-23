"""Request/token-flow instrumentation. Every request that passes through
router/app.py gets recorded here: start time, the prompt that went in,
each streamed chunk with its own timestamp, when/how it finished, and a
running tokens-per-second figure computed from chunk arrival times.

This is what the dashboard (Phase 4) reads from, via the /router/*
endpoints wired up in router/app.py. Kept as a plain in-memory class (a
bounded ring buffer + an optional JSONL sink, same append-only pattern
the client application's own app/llm/client.py uses for logs/llm_transcript.jsonl) --
no dependency on FastAPI, so it's unit-testable on its own.

"Tokens" here means streamed chunks, not a real tokenizer count -- each
delta llama.cpp streams is usually one token, but this is a proxy, not an
exact count. A real tokenizer isn't available without llama.cpp/the
model loaded, which per the original plan's standing constraints this repo can't
assume yet.
"""
from __future__ import annotations

import asyncio
import itertools
import json
import logging
import logging.handlers
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


@dataclass
class Chunk:
    at: float
    text: str


@dataclass
class RequestRecord:
    id: str
    kind: str  # "chat", "chat_stream", "embeddings", "generate", "pull"
    model: str
    prompt: Any
    started_at: float
    ended_at: float | None = None
    status: str = "running"  # running | done | error
    error: str | None = None
    chunks: list[Chunk] = field(default_factory=list)

    def summary(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "kind": self.kind,
            "model": self.model,
            "status": self.status,
            "started_at": self.started_at,
            "ended_at": self.ended_at,
            "chunk_count": len(self.chunks),
            "tokens_per_second": self.tokens_per_second(),
        }

    def detail(self) -> dict[str, Any]:
        d = self.summary()
        d["prompt"] = self.prompt
        d["error"] = self.error
        d["chunks"] = [{"at": c.at, "text": c.text} for c in self.chunks]
        return d

    def tokens_per_second(self) -> float | None:
        if not self.chunks:
            return None
        end = self.ended_at if self.ended_at is not None else self.chunks[-1].at
        elapsed = end - self.started_at
        if elapsed <= 0:
            return None
        return len(self.chunks) / elapsed


class Telemetry:
    def __init__(
        self,
        clock=time.time,
        max_records: int = 200,
        jsonl_path: Path | None = None,
        # Unlike max_records (the in-memory ring buffer, which is always
        # bounded), the JSONL sink defaults to genuinely unbounded growth
        # if this is left None -- every finished request appends a line
        # forever. Set it to cap total disk usage: once the current file
        # would exceed jsonl_max_bytes, it's rotated (renamed to .1, .2,
        # ... up to jsonl_backup_count) rather than left to grow further.
        # Worst-case total disk usage is jsonl_max_bytes * (jsonl_backup_count + 1).
        jsonl_max_bytes: int | None = None,
        jsonl_backup_count: int = 5,
    ) -> None:
        self._clock = clock
        self._max_records = max_records
        self._jsonl_path = jsonl_path
        self._records: dict[str, RequestRecord] = {}
        self._order: deque[str] = deque()
        self._subscribers: dict[str, list[asyncio.Queue]] = defaultdict(list)
        self._next_id = itertools.count(1)

        # A dedicated logger (not the module logger above) whose only
        # handler is a stdlib RotatingFileHandler -- reusing a
        # battle-tested rotation implementation rather than hand-rolling
        # "rename to .1, delete oldest beyond backupCount" ourselves.
        # None (the plain-append path in _write_jsonl) when no cap was
        # requested, preserving the original unbounded behavior exactly.
        self._jsonl_logger: logging.Logger | None = None
        if jsonl_path is not None and jsonl_max_bytes is not None:
            jsonl_path.parent.mkdir(parents=True, exist_ok=True)
            jsonl_logger = logging.getLogger(f"{__name__}.jsonl.{id(self)}")
            jsonl_logger.setLevel(logging.INFO)
            jsonl_logger.propagate = False  # never duplicate into the app's own logs
            handler = logging.handlers.RotatingFileHandler(
                jsonl_path, maxBytes=jsonl_max_bytes, backupCount=jsonl_backup_count, encoding="utf-8",
            )
            handler.setFormatter(logging.Formatter("%(message)s"))  # raw JSON line, nothing else
            jsonl_logger.addHandler(handler)
            self._jsonl_logger = jsonl_logger

    # ------------------------------------------------------------------
    # On-disk request log (jsonl): size and cleanup
    # ------------------------------------------------------------------

    def log_files(self) -> list[Path]:
        """The jsonl log and its rotated copies (telemetry.jsonl, .1, .2, ...) that exist on disk."""
        if self._jsonl_path is None:
            return []
        base = Path(self._jsonl_path)
        found = [base] if base.exists() else []
        found += sorted((p for p in base.parent.glob(base.name + ".*") if p.suffix[1:].isdigit()),
                        key=lambda p: int(p.suffix[1:]))
        return found

    def log_usage(self) -> dict:
        files = [{"name": p.name, "bytes": p.stat().st_size} for p in self.log_files()]
        return {"path": str(self._jsonl_path) if self._jsonl_path else None, "files": files,
                "total_bytes": sum(f["bytes"] for f in files)}

    def purge_logs(self) -> dict:
        """Delete the rotated copies and empty the live log file. The live file is truncated through the writer's own
        stream (an open append handle keeps working and its size count stays right) instead of being unlinked."""
        freed, removed = 0, 0
        if self._jsonl_path is None:
            return {"deleted_files": 0, "freed_bytes": 0}
        base = Path(self._jsonl_path)
        for p in self.log_files():
            size = p.stat().st_size
            if p == base:
                handler = self._jsonl_logger.handlers[0] if self._jsonl_logger and self._jsonl_logger.handlers else None
                if handler is not None and getattr(handler, "stream", None) is not None:
                    handler.acquire()
                    try:
                        handler.stream.flush()
                        handler.stream.seek(0)
                        handler.stream.truncate(0)
                    finally:
                        handler.release()
                else:
                    base.write_text("")
            else:
                p.unlink()
            freed += size
            removed += 1
        return {"deleted_files": removed, "freed_bytes": freed}

    # ------------------------------------------------------------------
    # Writing
    # ------------------------------------------------------------------

    def start_request(self, kind: str, model: str, prompt: Any) -> str:
        req_id = f"req_{next(self._next_id)}"
        self._records[req_id] = RequestRecord(id=req_id, kind=kind, model=model, prompt=prompt, started_at=self._clock())
        self._order.append(req_id)
        self._evict_if_needed()
        return req_id

    def record_chunk(self, req_id: str, text: str) -> None:
        record = self._records.get(req_id)
        if record is None:
            return  # evicted or unknown -- nothing to attach this to
        chunk = Chunk(at=self._clock(), text=text)
        record.chunks.append(chunk)
        self._broadcast(req_id, {"type": "chunk", "at": chunk.at, "text": chunk.text})

    def finish_request(self, req_id: str, status: str = "done", error: str | None = None) -> None:
        record = self._records.get(req_id)
        if record is None:
            return
        record.ended_at = self._clock()
        record.status = status
        record.error = error
        self._write_jsonl(record)
        self._broadcast(req_id, {"type": "done", "status": status, "error": error})

    # ------------------------------------------------------------------
    # Reading
    # ------------------------------------------------------------------

    def list_requests(self, limit: int = 50) -> list[dict[str, Any]]:
        ids = list(self._order)[-limit:]
        ids.reverse()  # most recent first
        return [self._records[i].summary() for i in ids if i in self._records]

    def get_request(self, req_id: str) -> dict[str, Any] | None:
        record = self._records.get(req_id)
        return record.detail() if record is not None else None

    def clear(self) -> int:
        """Drop every record from the in-memory ring buffer (dashboard
        "Clear History" button, router/app.py's POST /router/requests/
        clear) -- past sessions only, not the on-disk JSONL audit log
        (_write_jsonl already wrote each finished record there as it
        completed; that's the durable copy, unaffected by this). A
        currently-`running` request cleared mid-stream keeps generating
        and keeps broadcasting to any live SSE subscriber already
        attached (_subscribers is untouched) -- it just won't reappear
        in list_requests/get_request afterward, same as if it had aged
        out of the ring buffer normally. Returns how many records were
        cleared, for the endpoint's own response.
        """
        cleared = len(self._records)
        self._records.clear()
        self._order.clear()
        return cleared

    def in_flight_count(self, model_name: str) -> int:
        """How many currently-running requests are recorded against
        `model_name` (the canonical name, e.g. a load-balancer group
        member) -- what router/load_balancer.py's least-busy picker uses
        to decide where the next request in a group should go. Cheap:
        a scan over the (small, ring-buffer-bounded) record set, not a
        separate counter to keep in sync."""
        return sum(1 for r in self._records.values() if r.model == model_name and r.status == "running")

    def longest_running_seconds(self, model_name: str) -> float | None:
        """Seconds the oldest still-running request for `model_name` has been in flight, or None. The load balancer
        combines it with GPU utilization to spot a hung member."""
        now = self._clock()
        oldest_start: float | None = None
        for r in self._records.values():
            if r.model == model_name and r.status == "running":
                if oldest_start is None or r.started_at < oldest_start:
                    oldest_start = r.started_at
        return None if oldest_start is None else now - oldest_start

    def snapshot_and_subscribe(self, req_id: str) -> tuple[dict[str, Any], asyncio.Queue] | None:
        """Atomically (no `await` in this method, so nothing can race it
        on a single event loop) take a detail snapshot and start
        capturing subsequent events on a fresh queue -- used by the SSE
        live-tail endpoint so it can replay `detail["chunks"]` first and
        then follow the queue with no gap and no duplicate."""
        record = self._records.get(req_id)
        if record is None:
            return None
        detail = record.detail()
        queue: asyncio.Queue = asyncio.Queue()
        self._subscribers[req_id].append(queue)
        return detail, queue

    def metrics_prometheus(self) -> str:
        total = len(self._records)
        by_status: dict[str, int] = defaultdict(int)
        for record in self._records.values():
            by_status[record.status] += 1
        lines = [
            "# HELP ollama_o_llama_requests_total Requests currently held in the ring buffer.",
            "# TYPE ollama_o_llama_requests_total gauge",
            f"ollama_o_llama_requests_total {total}",
        ]
        for status in ("running", "done", "error"):
            lines += [
                f"# HELP ollama_o_llama_requests_{status} Requests in status {status!r}.",
                f"# TYPE ollama_o_llama_requests_{status} gauge",
                f"ollama_o_llama_requests_{status} {by_status.get(status, 0)}",
            ]
        return "\n".join(lines) + "\n"

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _broadcast(self, req_id: str, event: dict[str, Any]) -> None:
        for queue in self._subscribers.get(req_id, []):
            queue.put_nowait(event)

    def _evict_if_needed(self) -> None:
        while len(self._order) > self._max_records:
            old_id = self._order.popleft()
            self._records.pop(old_id, None)
            self._subscribers.pop(old_id, None)

    def _write_jsonl(self, record: RequestRecord) -> None:
        if self._jsonl_path is None:
            return
        try:
            line = json.dumps(record.detail(), ensure_ascii=False)
            if self._jsonl_logger is not None:
                self._jsonl_logger.info(line)  # RotatingFileHandler caps total disk usage
            else:
                self._jsonl_path.parent.mkdir(parents=True, exist_ok=True)
                with open(self._jsonl_path, "a", encoding="utf-8") as f:
                    f.write(line + "\n")
        except Exception:
            logger.warning("failed to write telemetry JSONL", exc_info=True)
