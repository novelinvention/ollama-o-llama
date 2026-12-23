from __future__ import annotations

import asyncio

import pytest

from router.telemetry import Telemetry
from tests.conftest import FakeClock


@pytest.fixture
def telemetry_clock() -> FakeClock:
    return FakeClock(start=1000.0)


def test_start_request_creates_running_record(telemetry_clock):
    t = Telemetry(clock=telemetry_clock)

    req_id = t.start_request("chat_stream", "narrator", [{"role": "user", "content": "hi"}])

    detail = t.get_request(req_id)
    assert detail["status"] == "running"
    assert detail["model"] == "narrator"
    assert detail["kind"] == "chat_stream"
    assert detail["prompt"] == [{"role": "user", "content": "hi"}]
    assert detail["chunks"] == []
    assert detail["ended_at"] is None


def test_ids_are_unique_and_stable_format():
    t = Telemetry()
    a = t.start_request("chat", "m", None)
    b = t.start_request("chat", "m", None)
    assert a != b
    assert a.startswith("req_")


def test_record_chunk_appends_and_computes_tokens_per_second(telemetry_clock):
    t = Telemetry(clock=telemetry_clock)
    req_id = t.start_request("chat_stream", "narrator", None)

    telemetry_clock.advance(1.0)
    t.record_chunk(req_id, "Hel")
    telemetry_clock.advance(1.0)
    t.record_chunk(req_id, "lo")

    detail = t.get_request(req_id)
    assert [c["text"] for c in detail["chunks"]] == ["Hel", "lo"]
    # 2 chunks over 2 elapsed seconds (from started_at to the last chunk,
    # since the request hasn't finished yet) = 1.0 tok/s.
    assert detail["tokens_per_second"] == pytest.approx(1.0)


def test_record_chunk_on_unknown_request_is_a_noop():
    t = Telemetry()
    t.record_chunk("req_nonexistent", "hi")  # must not raise
    assert t.get_request("req_nonexistent") is None


def test_finish_request_sets_status_and_error(telemetry_clock):
    t = Telemetry(clock=telemetry_clock)
    req_id = t.start_request("chat", "narrator", None)

    telemetry_clock.advance(5.0)
    t.finish_request(req_id, status="error", error="backend exploded")

    detail = t.get_request(req_id)
    assert detail["status"] == "error"
    assert detail["error"] == "backend exploded"
    assert detail["ended_at"] == 1005.0


def test_tokens_per_second_none_with_no_chunks(telemetry_clock):
    t = Telemetry(clock=telemetry_clock)
    req_id = t.start_request("embeddings", "embed", None)
    telemetry_clock.advance(2.0)
    t.finish_request(req_id)

    assert t.get_request(req_id)["tokens_per_second"] is None


def test_list_requests_most_recent_first_and_respects_limit():
    t = Telemetry()
    ids = [t.start_request("chat", "narrator", None) for _ in range(5)]

    listed = t.list_requests(limit=3)

    assert [r["id"] for r in listed] == list(reversed(ids))[:3]


def test_ring_buffer_evicts_oldest_past_max_records():
    t = Telemetry(max_records=3)
    ids = [t.start_request("chat", "narrator", None) for _ in range(5)]

    assert t.get_request(ids[0]) is None
    assert t.get_request(ids[1]) is None
    assert t.get_request(ids[2]) is not None
    assert t.get_request(ids[4]) is not None
    assert [r["id"] for r in t.list_requests(limit=10)] == list(reversed(ids[2:]))


async def test_snapshot_and_subscribe_replays_buffered_then_follows_live(telemetry_clock):
    t = Telemetry(clock=telemetry_clock)
    req_id = t.start_request("chat_stream", "narrator", None)
    t.record_chunk(req_id, "before")

    snapshot = t.snapshot_and_subscribe(req_id)
    assert snapshot is not None
    detail, queue = snapshot
    assert [c["text"] for c in detail["chunks"]] == ["before"]

    t.record_chunk(req_id, "after")
    event = queue.get_nowait()
    assert event == {"type": "chunk", "at": event["at"], "text": "after"}

    t.finish_request(req_id, status="done")
    done_event = queue.get_nowait()
    assert done_event == {"type": "done", "status": "done", "error": None}


def test_snapshot_and_subscribe_unknown_request_returns_none():
    t = Telemetry()
    assert t.snapshot_and_subscribe("req_nope") is None


def test_metrics_prometheus_counts_by_status():
    t = Telemetry()
    running = t.start_request("chat", "narrator", None)
    done = t.start_request("chat", "narrator", None)
    t.finish_request(done, status="done")
    errored = t.start_request("chat", "narrator", None)
    t.finish_request(errored, status="error", error="oops")

    text = t.metrics_prometheus()

    assert "ollama_o_llama_requests_total 3" in text
    assert "ollama_o_llama_requests_running 1" in text
    assert "ollama_o_llama_requests_done 1" in text
    assert "ollama_o_llama_requests_error 1" in text


def test_write_jsonl_appends_one_line_per_finished_request(tmp_path):
    path = tmp_path / "telemetry.jsonl"
    t = Telemetry(jsonl_path=path)  # no cap -- plain unbounded append, the original behavior

    req_id = t.start_request("chat", "narrator", "hi")
    assert not path.exists()  # nothing written until the request finishes

    t.finish_request(req_id, status="done")

    lines = path.read_text().strip().splitlines()
    assert len(lines) == 1
    import json
    record = json.loads(lines[0])
    assert record["id"] == req_id
    assert record["status"] == "done"


def test_write_jsonl_with_no_cap_grows_unbounded(tmp_path):
    # Explicit regression guard for the pre-cap default: jsonl_max_bytes
    # left unset must keep behaving exactly like before -- no rotation,
    # no size limit, one growing file.
    path = tmp_path / "telemetry.jsonl"
    t = Telemetry(jsonl_path=path)

    for _ in range(20):
        req_id = t.start_request("chat", "narrator", "x" * 500)
        t.finish_request(req_id, status="done")

    assert path.exists()
    assert not (tmp_path / "telemetry.jsonl.1").exists()  # never rotates
    assert len(path.read_text().strip().splitlines()) == 20


def test_write_jsonl_rotates_once_max_bytes_is_exceeded(tmp_path):
    path = tmp_path / "telemetry.jsonl"
    # Small enough that a handful of ~500-byte records overflow it, so
    # the test doesn't need to write megabytes to exercise rotation.
    t = Telemetry(jsonl_path=path, jsonl_max_bytes=600, jsonl_backup_count=3)

    for _ in range(10):
        req_id = t.start_request("chat", "narrator", "x" * 500)
        t.finish_request(req_id, status="done")

    assert path.exists()
    assert (tmp_path / "telemetry.jsonl.1").exists()  # rotation actually happened
    # The live file itself never grows past the cap for long -- it's
    # rotated away as soon as a write would exceed it.
    assert path.stat().st_size <= 600 + 600  # some slack for the single line that tipped it over


def test_write_jsonl_never_keeps_more_than_backup_count_old_files(tmp_path):
    path = tmp_path / "telemetry.jsonl"
    t = Telemetry(jsonl_path=path, jsonl_max_bytes=600, jsonl_backup_count=2)

    for _ in range(30):  # enough writes to rotate well past backup_count times over
        req_id = t.start_request("chat", "narrator", "x" * 500)
        t.finish_request(req_id, status="done")

    rotated = sorted(tmp_path.glob("telemetry.jsonl.*"))
    assert len(rotated) == 2  # backup_count, never more -- oldest beyond that is deleted
    assert not (tmp_path / "telemetry.jsonl.3").exists()


def test_write_jsonl_rotated_lines_are_still_valid_json(tmp_path):
    # With backup_count small relative to write count, older records get
    # purged entirely once they roll past the last kept backup -- that's
    # the whole point (see the backup_count test above) and is NOT what
    # this test checks. This only checks that whatever IS still on disk,
    # across the live file and every rotated backup, is well-formed --
    # rotation itself must never corrupt or truncate a line mid-write.
    path = tmp_path / "telemetry.jsonl"
    t = Telemetry(jsonl_path=path, jsonl_max_bytes=600, jsonl_backup_count=2)

    ids = []
    for _ in range(10):
        req_id = t.start_request("chat", "narrator", "x" * 500)
        t.finish_request(req_id, status="done")
        ids.append(req_id)

    import json
    all_lines = []
    for f in [path, *tmp_path.glob("telemetry.jsonl.*")]:
        all_lines += f.read_text().strip().splitlines()
    records = [json.loads(line) for line in all_lines]  # raises if any line is malformed
    assert records  # something survived
    assert {r["id"] for r in records} <= set(ids)  # everything present is one of the real requests


# ----------------------------------------------------------------------
# in_flight_count -- what router/load_balancer.py's pick_member() reads
# to find the least-busy member of a load-balancer group.
# ----------------------------------------------------------------------

def test_in_flight_count_counts_only_running_requests_for_that_model(telemetry_clock):
    t = Telemetry(clock=telemetry_clock)

    r1 = t.start_request("chat", "import_a", "p1")
    t.start_request("chat", "import_a", "p2")
    r3 = t.start_request("chat", "import_b", "p3")

    assert t.in_flight_count("import_a") == 2
    assert t.in_flight_count("import_b") == 1
    assert t.in_flight_count("import_c") == 0

    t.finish_request(r1, status="done")
    assert t.in_flight_count("import_a") == 1

    t.finish_request(r3, status="error", error="boom")
    assert t.in_flight_count("import_b") == 0


# ----------------------------------------------------------------------
# longest_running_seconds -- what router/load_balancer.py's stuck-member
# detection reads, combined with real GPU utilization, before excluding
# a member from being picked.
# ----------------------------------------------------------------------

def test_longest_running_seconds_is_none_with_no_running_requests(telemetry_clock):
    t = Telemetry(clock=telemetry_clock)
    assert t.longest_running_seconds("import_a") is None

    r1 = t.start_request("chat", "import_a", "p1")
    t.finish_request(r1, status="done")
    assert t.longest_running_seconds("import_a") is None


def test_longest_running_seconds_tracks_the_oldest_running_request(telemetry_clock):
    t = Telemetry(clock=telemetry_clock)

    t.start_request("chat", "import_a", "p1")
    telemetry_clock.advance(30)
    t.start_request("chat", "import_a", "p2")  # newer -- shouldn't shorten the reported duration
    telemetry_clock.advance(60)

    assert t.longest_running_seconds("import_a") == 90


def test_longest_running_seconds_ignores_finished_requests(telemetry_clock):
    t = Telemetry(clock=telemetry_clock)

    old = t.start_request("chat", "import_a", "p1")
    telemetry_clock.advance(200)
    t.finish_request(old, status="done")  # the genuinely old one finished...
    new = t.start_request("chat", "import_a", "p2")  # ...only this one is still running
    telemetry_clock.advance(5)

    assert t.longest_running_seconds("import_a") == 5
    assert new  # sanity: real id, not a stale reference


def test_longest_running_seconds_scoped_to_the_named_model(telemetry_clock):
    t = Telemetry(clock=telemetry_clock)
    t.start_request("chat", "import_a", "p1")
    telemetry_clock.advance(50)

    assert t.longest_running_seconds("import_b") is None


# ----------------------------------------------------------------------
# clear -- the dashboard's "Clear History" button (router/app.py's
# POST /router/requests/clear).
# ----------------------------------------------------------------------

def test_clear_empties_the_ring_buffer_and_returns_the_count(telemetry_clock):
    t = Telemetry(clock=telemetry_clock)
    t.start_request("chat", "narrator", "p1")
    t.start_request("chat", "narrator", "p2")

    cleared = t.clear()

    assert cleared == 2
    assert t.list_requests() == []


def test_clear_on_an_empty_telemetry_is_a_harmless_noop(telemetry_clock):
    t = Telemetry(clock=telemetry_clock)
    assert t.clear() == 0
    assert t.list_requests() == []


def test_clear_does_not_touch_the_jsonl_audit_log(tmp_path, telemetry_clock):
    path = tmp_path / "telemetry.jsonl"
    t = Telemetry(clock=telemetry_clock, jsonl_path=path)
    req_id = t.start_request("chat", "narrator", "p1")
    t.finish_request(req_id, status="done")

    t.clear()

    assert path.exists()
    assert path.read_text().strip() != ""  # the finished record's line survived the clear


def test_get_request_returns_none_after_clear(telemetry_clock):
    t = Telemetry(clock=telemetry_clock)
    req_id = t.start_request("chat", "narrator", "p1")

    t.clear()

    assert t.get_request(req_id) is None


def test_a_new_request_after_clear_still_gets_a_fresh_unique_id(telemetry_clock):
    # Confirms clear() doesn't reset the id counter -- an old id must
    # never be reissued and collide with a stale subscriber/reference.
    t = Telemetry(clock=telemetry_clock)
    first_id = t.start_request("chat", "narrator", "p1")
    t.clear()
    second_id = t.start_request("chat", "narrator", "p2")

    assert second_id != first_id


def test_purge_logs_deletes_rotated_copies_and_empties_the_live_file(tmp_path):
    path = tmp_path / "logs" / "telemetry.jsonl"
    t = Telemetry(jsonl_path=path, jsonl_max_bytes=400, jsonl_backup_count=3)
    for i in range(30):
        rid = t.start_request("chat", "m", {"i": i})
        t.finish_request(rid)
    usage = t.log_usage()
    assert len(usage["files"]) > 1 and usage["total_bytes"] > 0

    result = t.purge_logs()

    assert result["deleted_files"] == len(usage["files"]) and result["freed_bytes"] == usage["total_bytes"]
    after = t.log_usage()
    assert [f["name"] for f in after["files"]] == ["telemetry.jsonl"] and after["total_bytes"] == 0
    rid = t.start_request("chat", "m", {"after": 1})
    t.finish_request(rid)                         # the writer still works after the truncate
    assert t.log_usage()["total_bytes"] > 0


def test_purge_without_a_log_file_is_a_no_op():
    assert Telemetry().purge_logs() == {"deleted_files": 0, "freed_bytes": 0}
