#!/usr/bin/env python
"""Speed test: the same prompt through each named model, one after another, then
all at once. Models can be local or on cluster nodes -- the router decides.

    .venv/bin/python tools/cluster_benchmark.py import-a import-b qwen-v100 [--tokens 256]

Prints prompt and generation speed per model (from llama-server's own timings)
and the combined throughput when all run together. Temperature 0, fixed prompt.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import time
import urllib.request

PROMPT = ("Explain, in about 150 words, why the sky is blue and why sunsets are red. "
          "Then list three everyday examples of the same effect.")


def run(base: str, model: str, max_tokens: int, timeout: float = 900):
    body = json.dumps({"model": model, "messages": [{"role": "user", "content": PROMPT}],
                       "max_tokens": max_tokens, "temperature": 0}).encode()
    t = time.time()
    r = json.load(urllib.request.urlopen(urllib.request.Request(
        f"{base}/v1/chat/completions", body, {"Content-Type": "application/json"}), timeout=timeout))
    tm = r.get("timings", {})
    return {"model": model, "wall_s": round(time.time() - t, 1), "tokens": r["usage"]["completion_tokens"],
            "prompt_tps": round(tm.get("prompt_per_second", 0), 1), "gen_tps": round(tm.get("predicted_per_second", 0), 1)}


def show(rows):
    print(f"{'model':<20}{'wall s':>8}{'tokens':>8}{'prompt t/s':>12}{'gen t/s':>10}")
    for r in rows:
        print(f"{r['model']:<20}{r['wall_s']:>8}{r['tokens']:>8}{r['prompt_tps']:>12}{r['gen_tps']:>10}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+")
    ap.add_argument("--base", default="http://localhost:11435")
    ap.add_argument("--tokens", type=int, default=256)
    a = ap.parse_args()
    print("warming up (loads each model if needed)...")
    for m in a.models:
        run(a.base, m, 16)
    print("\none at a time:")
    show([run(a.base, m, a.tokens) for m in a.models])
    print("\nall at once:")
    t = time.time()
    with cf.ThreadPoolExecutor(len(a.models)) as ex:
        rows = list(ex.map(lambda m: run(a.base, m, a.tokens), a.models))
    show(rows)
    print(f"combined generation: {sum(r['tokens'] for r in rows) / (time.time() - t):.1f} tok/s")


if __name__ == "__main__":
    main()
