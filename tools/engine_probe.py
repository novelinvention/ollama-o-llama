#!/usr/bin/env python3
"""Does this engine work with the router? Starts one model from router.yaml exactly as the router would (but on a
spare port), then checks /health and a real request. The running router and router.yaml are not touched.

    python tools/engine_probe.py router.yaml MODEL [--port 18990] [--timeout 300]
"""
from __future__ import annotations

import argparse
import dataclasses
import os
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from router.models import load_router_config  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", type=Path)
    ap.add_argument("model")
    ap.add_argument("--port", type=int, default=18990)
    ap.add_argument("--timeout", type=float, default=300)
    args = ap.parse_args()

    cfg = load_router_config(args.config)
    model = dataclasses.replace(cfg.model(cfg.resolve(args.model)), port=args.port, host="127.0.0.1")
    with socket.socket() as s:
        if s.connect_ex(("127.0.0.1", args.port)) == 0:
            print(f"FAIL  port {args.port} is in use; pick another with --port")
            return 1
    cmd = model.command_line(cfg.llama_server_bin)
    print("starting:", " ".join(cmd))
    log = tempfile.NamedTemporaryFile(prefix="engine_probe_", suffix=".log", delete=False)
    try:
        proc = subprocess.Popen(cmd, env=model.env(dict(os.environ)), stdout=log, stderr=subprocess.STDOUT)
    except OSError as e:
        print(f"FAIL  cannot start {cmd[0]}: {e}")
        return 1

    base = f"http://127.0.0.1:{args.port}"

    def fail(why: str) -> int:
        print(f"FAIL  {why}\n      engine output is in {log.name}; its last lines:")
        print("\n".join("      " + line for line in Path(log.name).read_text(errors="replace").splitlines()[-12:]))
        return 1

    try:
        deadline = time.monotonic() + args.timeout
        while True:
            if proc.poll() is not None:
                return fail(f"the engine exited (code {proc.returncode}); it may not accept one of the options above")
            try:
                if httpx.get(base + "/health", timeout=5).status_code == 200:
                    break
            except httpx.HTTPError:
                pass
            if time.monotonic() > deadline:
                return fail(f"GET /health did not answer 200 within {args.timeout:.0f} s")
            time.sleep(1)
        print("ok    GET /health")
        url, body, key = (("/v1/embeddings", {"input": "hello"}, "data") if model.embedding else
                          ("/v1/chat/completions", {"messages": [{"role": "user", "content": "Say hello."}],
                                                    "max_tokens": 64}, "choices"))
        try:
            r = httpx.post(base + url, json={"model": args.model, **body}, timeout=args.timeout)
            r.raise_for_status()
            assert r.json()[key]
        except Exception as e:  # noqa: BLE001
            return fail(f"POST {url}: {e}")
        print(f"ok    POST {url}")
        if not model.embedding:
            try:
                with httpx.stream("POST", base + url, json={"model": args.model, "stream": True, **body},
                                  timeout=args.timeout) as r:
                    r.raise_for_status()
                    assert any(line.startswith("data:") for line in r.iter_lines())
            except Exception as e:  # noqa: BLE001
                return fail(f"streaming: {e}")
            print("ok    streaming")
        print("PASS  the router can run this model on this engine")
        return 0
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()


if __name__ == "__main__":
    sys.exit(main())
