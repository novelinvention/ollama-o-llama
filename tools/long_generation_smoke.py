#!/usr/bin/env python3
"""Long-generation smoke test: does a model survive a long answer?

Some engine builds answer short requests and then crash only after a long stretch of generated text, which health
checks do not catch. Run this after any change to a model, the llama-server build, CUDA, the driver, the kernel or the
service environment. It asks each model for a long answer through the router and checks that it completes and that the
router log shows no CUDA error or process death.

    python tools/long_generation_smoke.py                      # every model in the active configuration
    python tools/long_generation_smoke.py chat worker-a        # just these
    python tools/long_generation_smoke.py --tokens 4000 --url http://localhost:11435

Exit code 0 = every model completed; 1 = at least one failed. Standard library only. Embedding models are skipped.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import urllib.error
import urllib.request

PROMPT = ("Write a very long, detailed story of at least 3500 words about a harbour town in winter. Do not stop "
          "early; keep adding scenes and dialogue.")
HINT = ("If this is 'illegal memory access' on a qwen35 / qwen35moe model with the KMIC fork, set "
        "GGML_CUDA_GDN_GATHER=0 for the router service (INSTALL.md).")


def _get(url: str, timeout: float = 10.0) -> dict:
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.load(r)


def _journal_faults(since_epoch: float) -> list[str]:
    """CUDA errors / process deaths the router logged since the test began (empty if journalctl is unavailable)."""
    since = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(since_epoch - 2))
    try:
        out = subprocess.run(["journalctl", "-u", "ollama-o-llama.service", "--since", since, "--no-pager"],
                             capture_output=True, text=True, timeout=30).stdout
    except Exception:
        return []
    return [ln.split(": ", 1)[-1][:160] for ln in out.splitlines() if "CUDA error:" in ln or "process died" in ln]


def test_model(url: str, model: str, tokens: int, timeout: float) -> tuple[bool, str]:
    body = json.dumps({"model": model, "stream": False, "temperature": 0.7, "max_tokens": tokens,
                       "messages": [{"role": "user", "content": PROMPT}]}).encode()
    t0 = time.time()
    try:
        req = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions", data=body,
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            d = json.load(r)
        got = d.get("usage", {}).get("completion_tokens", 0)
        faults = _journal_faults(t0)
        if faults:
            return False, f"answered ({got} tokens) but the router logged: {faults[0]}"
        note = "" if got >= tokens * 0.6 else f" (stopped early at {got} of {tokens} tokens: not a failure, but a weaker test)"
        return True, f"{got} tokens in {time.time() - t0:.0f}s{note}"
    except urllib.error.HTTPError as exc:
        faults = _journal_faults(t0)
        return False, f"HTTP {exc.code} after {time.time() - t0:.0f}s" + (f"; router log: {faults[0]}" if faults else "")
    except Exception as exc:
        faults = _journal_faults(t0)
        return False, f"{type(exc).__name__} after {time.time() - t0:.0f}s" + (f"; router log: {faults[0]}" if faults else "")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("models", nargs="*", help="model names (default: every loaded chat model)")
    ap.add_argument("--url", default="http://localhost:11435")
    ap.add_argument("--tokens", type=int, default=3000, help="answer length to ask for (long enough to reach crashes that short answers miss)")
    ap.add_argument("--timeout", type=float, default=900.0)
    a = ap.parse_args()
    models = a.models
    if not models:
        try:
            status = _get(a.url.rstrip("/") + "/router/status")
        except Exception as exc:
            print(f"cannot reach the router at {a.url}: {exc}")
            return 1
        models = [m["model"] for m in status.get("models", []) if "embed" not in m["model"]]
    if not models:
        print("no chat models to test")
        return 1
    failed = 0
    for m in models:
        ok, msg = test_model(a.url, m, a.tokens, a.timeout)
        print(f"{'PASS' if ok else 'FAIL'}  {m}: {msg}")
        failed += not ok
    if failed:
        print(HINT)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
