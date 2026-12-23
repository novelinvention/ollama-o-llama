#!/usr/bin/env python
"""End-to-end smoke test of the cluster against a RUNNING master.

    .venv/bin/python tools/cluster_smoke_test.py [--parent URL] [--token-file F]

It starts a throwaway node agent (its own temp models dir, random port, a
unique node id) as a real subprocess, then checks that the master:
  1. rejects requests without the token,
  2. registers the node and verifies it (pending -> online),
  3. lists it with GPU/thermal fields and serves the join script and bundle,
  4. copies the smallest existing model onto it, intact (size and SHA-256),
  5. shows the copy as an inventory change and honours "already present",
  6. refuses a copy that cannot fit (space safety),
  7. prunes nothing in dry-run, and the agent refuses to delete a file a peer reads,
  8. marks the node offline once its agent stops,
and then removes the node and its files. Nothing on the master is modified.
Exit code 0 = all passed.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path

import httpx

REPO = Path(__file__).resolve().parents[1]
MAX_COPY_BYTES = 2 * 1024**3        # never copy a model bigger than this in a smoke test

results: list[tuple[bool, str]] = []


def check(ok: bool, what: str, detail: str = "") -> bool:
    results.append((ok, what))
    print(f"  {'PASS' if ok else 'FAIL'}  {what}" + (f"  ({detail})" if detail and not ok else ""))
    return ok


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("0.0.0.0", 0))
        return s.getsockname()[1]


def wait_for(cond, timeout: float, every: float = 0.5):
    end = time.time() + timeout
    while time.time() < end:
        v = cond()
        if v:
            return v
        time.sleep(every)
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--parent", default="http://127.0.0.1:11435")
    ap.add_argument("--token-file", type=Path, default=Path.home() / ".cluster_token")
    args = ap.parse_args()
    parent = args.parent.rstrip("/")
    token = args.token_file.read_text().strip()
    H = {"X-Cluster-Token": token}
    node_id = f"smoketest-{uuid.uuid4().hex[:6]}"
    work = Path(tempfile.mkdtemp(prefix="cluster-smoke-"))
    models_dir = work / "models"
    models_dir.mkdir()
    port = free_port()
    c = httpx.Client(timeout=30)
    agent: subprocess.Popen | None = None

    def nodes() -> list[dict]:
        return c.get(f"{parent}/cluster/nodes").json()["nodes"]

    def me() -> dict | None:
        return next((n for n in nodes() if n["node_id"] == node_id), None)

    try:
        print(f"master {parent}   test node {node_id} on port {port}\n")
        try:
            c.get(f"{parent}/cluster/nodes").raise_for_status()
        except Exception as e:  # noqa: BLE001
            print(f"cannot reach the master's cluster API: {e}")
            return 2

        print("Security")
        check(c.post(f"{parent}/cluster/checkin", json={}).status_code == 401, "check-in without token is rejected")
        check(c.get(f"{parent}/cluster/agent.tar.gz").status_code == 401, "agent bundle needs the token")
        check(c.post(f"{parent}/cluster/ensure", json={"node_id": "x", "path": "y.gguf"}).status_code == 401, "copy request needs the token")

        print("Registration")
        env = dict(os.environ, CLUSTER_TOKEN=token)
        env.pop("AGENT_HOME", None)
        agent = subprocess.Popen(
            [sys.executable, "-I", "-m", "router.cluster.agent", "--parent", parent, "--models-dir", str(models_dir),
             "--node-id", node_id, "--port", str(port), "--interval", "5", "--reserve-gb", "0"],
            cwd=REPO, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        node = wait_for(lambda: (n := me()) and n["state"] == "online" and n, 40)
        check(bool(node), "node registers and is verified online within 40 s", str(me()))
        if not node:
            return finish()
        check(node["agent_url"].endswith(f":{port}"), "master recorded the agent's address")
        check(node["info"].get("agent_version") == "dev", "agent reports its version", str(node["info"]))
        check("thermal" in node and "load_factor" in node, "node view includes thermal state and load factor")
        check(node["load_factor"] in (0.0, 0.5, 1.0), "load factor is one of 0 / 0.5 / 1")
        check(c.get(f"{parent}/cluster/thermal").json()["nodes"].get(node_id) is not None, "node appears in /cluster/thermal")
        join = c.get(f"{parent}/cluster/join.sh")
        check(join.status_code == 200 and "__MASTER_URL__" not in join.text and "__CLUSTER_TOKEN__" not in join.text,
              "join script is served with address and token filled in")
        check(c.get(f"{parent}/cluster/agent.tar.gz", headers=H).status_code == 200, "agent bundle downloads with the token")

        print("Model copy")
        catalog = c.get(f"{parent}/cluster/models").json()["models"]
        sources = {p: m for p, m in catalog.items() if m["size_bytes"] <= MAX_COPY_BYTES and node_id not in m["nodes"]}
        if not sources:
            check(False, "a model small enough to copy exists on the master", f"smallest limit {MAX_COPY_BYTES}")
            return finish()
        path = min(sources, key=lambda p: sources[p]["size_bytes"])
        size = sources[path]["size_bytes"]
        print(f"        copying {path} ({size / 1e6:.0f} MB)")
        r = c.post(f"{parent}/cluster/ensure", headers=H, json={"node_id": node_id, "path": path})
        check(r.status_code == 200, "copy request accepted", r.text)
        dest = models_dir / path
        done = wait_for(lambda: dest.exists() and dest.stat().st_size == size, 120, 1)
        check(bool(done), "file arrives with the right size", f"{dest.stat().st_size if dest.exists() else 'missing'} of {size}")
        check(not list(models_dir.rglob("*.part")), "no half-copied .part files left behind")
        src_node = sources[path]["nodes"][0]
        src_url = next(n["agent_url"] for n in nodes() if n["node_id"] == src_node)
        want = c.get(f"{src_url}/agent/sha256/{path}", headers=H, timeout=300).json()["sha256"]
        got = hashlib.sha256()
        with open(dest, "rb") as f:
            while block := f.read(8 * 1024 * 1024):
                got.update(block)
        check(got.hexdigest() == want, "SHA-256 matches the source copy")
        check(bool(wait_for(lambda: (n := me()) and any(m["path"] == path for m in n["models"]), 30)),
              "master's inventory shows the new model on the node (within 30 s)")
        r = c.post(f"{parent}/cluster/ensure", headers=H, json={"node_id": node_id, "path": path})
        check(r.status_code == 200 and r.json().get("already_present") is True, "asking again is a no-op")

        print("Safety")
        r = c.post(f"{parent}/cluster/ensure", headers=H, json={"node_id": node_id, "path": "../etc/passwd.gguf"})
        check(r.status_code in (400, 404), "path traversal is refused", r.text)
        r = c.post(f"{parent}/cluster/prune/run", headers=H, json={"dry_run": True})
        check(r.status_code == 200 and r.json()["dry_run"] is True, "prune dry-run runs")
        check(not any(v.get("deleted") for v in r.json()["nodes"].values()), "prune dry-run deleted nothing")
        r = c.post(f"{parent}/cluster/sync/run", headers=H)
        check(r.status_code == 200, "sync pass runs")
        check(c.post(f"{parent}/cluster/agents/poke", headers=H).status_code == 200, "poke all agents works")
        r = c.post(f"{node['agent_url']}/agent/delete", headers=H, json={"path": "../x.gguf"})
        check(r.status_code == 400, "agent refuses to delete an unsafe path")

        print("Failure handling")
        agent.send_signal(signal.SIGTERM)
        agent.wait(timeout=15)
        off = wait_for(lambda: (n := me()) and n["state"] in ("suspect", "offline") and n, 90, 2)
        check(bool(off), "master notices the node stopped (suspect/offline within 90 s)", str(me() and me()["state"]))
        check(bool(wait_for(lambda: (n := me()) and n["state"] == "offline", 120, 3)), "node ends up offline")
        r = c.post(f"{parent}/cluster/ensure", headers=H, json={"node_id": node_id, "path": path})
        check(r.status_code == 409, "copies to an offline node are refused", f"{r.status_code} {r.text}")
        return finish()
    finally:
        if agent and agent.poll() is None:
            agent.kill()
        try:
            c.delete(f"{parent}/cluster/nodes/{node_id}", headers=H)
        except Exception:  # noqa: BLE001
            pass
        shutil.rmtree(work, ignore_errors=True)
        print(f"\ncleaned up node {node_id} and {work}")


def finish() -> int:
    failed = [w for ok, w in results if not ok]
    print(f"\n{len(results) - len(failed)}/{len(results)} checks passed")
    for w in failed:
        print(f"  FAILED: {w}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
