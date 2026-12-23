"""Pure request/response reshaping between Ollama's wire format and
llama.cpp's OpenAI-compatible one.

No I/O in this module -- router/app.py is where these get called against
a live backend, and router/backend.py is where the actual HTTP happens.
Kept separate and pure so every shape can be unit tested with plain
dicts/strings, no HTTP server or llama.cpp installation needed (see
the original plan's standing constraints).
"""
from __future__ import annotations

import json
import time
from typing import Any

# Sentinel for parse_openai_sse_line: "this line carried no event data"
# (blank line, SSE comment, non-`data:` line) -- distinct from `None`,
# which means the line *was* an event and that event was the `[DONE]`
# sentinel.
SSE_SKIP = object()


# ----------------------------------------------------------------------
# /api/chat
# ----------------------------------------------------------------------

def ollama_chat_request_to_openai(body: dict[str, Any]) -> dict[str, Any]:
    """Ollama's POST /api/chat body -> an OpenAI /v1/chat/completions body.

    Ollama nests sampling params under "options"; OpenAI's are top-level.
    `num_ctx` has no per-request OpenAI/llama-server equivalent -- context
    size is fixed when the backing llama-server process is launched (see
    ModelConfig.ctx_size) -- so it's silently dropped here rather than
    forwarded to a field that would be ignored anyway.
    """
    options = body.get("options") or {}
    payload: dict[str, Any] = {
        "model": body["model"],
        "messages": body["messages"],
        "stream": body.get("stream", True),
    }
    if "temperature" in options:
        payload["temperature"] = options["temperature"]
    return payload


def parse_openai_sse_line(line: str) -> Any:
    """One raw line from an OpenAI SSE stream -> SSE_SKIP (not an event),
    None (the `[DONE]` event), or the parsed JSON payload (a normal
    event)."""
    line = line.strip()
    if not line.startswith("data:"):
        return SSE_SKIP
    payload = line[len("data:"):].strip()
    if payload == "[DONE]":
        return None
    return json.loads(payload)


def openai_sse_data_to_ollama_ndjson(data: dict[str, Any] | None, model: str) -> dict[str, Any]:
    """One parsed OpenAI streaming chunk -> one Ollama /api/chat NDJSON
    line. `data=None` is the `[DONE]` sentinel (parse_openai_sse_line's
    return for it) -- produces the final `"done": true` line for callers
    that reach it, though in practice the chunk carrying a non-null
    `finish_reason` usually already reports done=True first (OpenAI sets
    finish_reason on its last content chunk, before the `[DONE]` line),
    so most streams never need this branch.
    """
    created_at = _now_iso()
    if data is None:
        return {
            "model": model,
            "created_at": created_at,
            "message": {"role": "assistant", "content": ""},
            "done": True,
        }
    choices = data.get("choices") or [{}]
    delta = choices[0].get("delta") or {}
    content = delta.get("content") or ""
    finish_reason = choices[0].get("finish_reason")
    return {
        "model": model,
        "created_at": created_at,
        "message": {"role": "assistant", "content": content},
        "done": finish_reason is not None,
    }


def openai_chat_response_to_ollama(resp: dict[str, Any], model: str) -> dict[str, Any]:
    """Non-streaming OpenAI /v1/chat/completions body -> Ollama /api/chat
    body."""
    content = resp["choices"][0]["message"]["content"]
    return {
        "model": model,
        "created_at": _now_iso(),
        "message": {"role": "assistant", "content": content},
        "done": True,
    }


# ----------------------------------------------------------------------
# /api/tags
# ----------------------------------------------------------------------

def openai_models_response(model_names: list[str]) -> dict[str, Any]:
    """Declared router models (real names, aliases and groups) -> OpenAI's GET /v1/models shape."""
    created = int(time.time())
    return {"object": "list", "data": [openai_model_object(n, created) for n in model_names]}


def openai_model_object(name: str, created: int | None = None) -> dict[str, Any]:
    """One entry of GET /v1/models, also the body of GET /v1/models/{id}."""
    return {"id": name, "object": "model", "created": created if created is not None else int(time.time()),
            "owned_by": "ollama-o-llama"}


def show_response(name: str, ctx_size: int, embedding: bool = False) -> dict[str, Any]:
    """Ollama's POST /api/show shape. Coding harnesses read the context limit from `model_info`
    (`<architecture>.context_length`); the router only knows the configured ctx_size, so that is what it reports."""
    arch = "ollama-o-llama"
    return {
        "modelfile": "", "parameters": f"num_ctx {ctx_size}", "template": "",
        "details": {"parent_model": "", "format": "gguf", "family": arch, "families": [arch],
                    "parameter_size": "", "quantization_level": ""},
        "model_info": {"general.architecture": arch, f"{arch}.context_length": ctx_size},
        "capabilities": ["embedding"] if embedding else ["completion", "tools"],
        "modified_at": _now_iso(),
    }


def tags_response(model_names: list[str]) -> dict[str, Any]:
    """Declared router models -> Ollama's GET /api/tags shape. Only the
    field the client's Ollama library.list_models() actually reads ("name") is
    populated meaningfully; the rest are present-but-inert so a caller
    expecting Ollama's full schema doesn't KeyError on a missing field.
    """
    now = _now_iso()
    return {
        "models": [
            {
                "name": name,
                "model": name,
                "modified_at": now,
                "size": 0,
                "digest": "",
                "details": {},
            }
            for name in model_names
        ]
    }


# ----------------------------------------------------------------------
# /api/embeddings
# ----------------------------------------------------------------------

def ollama_embeddings_request_to_openai(body: dict[str, Any]) -> dict[str, Any]:
    return {"model": body["model"], "input": body.get("prompt", "")}


def openai_embeddings_response_to_ollama(resp: dict[str, Any]) -> dict[str, Any]:
    embedding = resp["data"][0]["embedding"]
    return {"embedding": embedding}


# ----------------------------------------------------------------------
# /api/pull, /api/generate
# ----------------------------------------------------------------------

def pull_unsupported_response(model: str) -> dict[str, Any]:
    """v1 doesn't implement real pulling -- there's no registry to pull
    from, only GGUFs declared in router.yaml (see the README
    real-download follow-up). Still a single well-formed Ollama
    pull-progress-shaped line so a caller streaming this reports a clean
    failure instead of choking on an unexpected body shape."""
    return {
        "status": "error",
        "error": (
            f"ollama-o-llama does not support pulling {model!r} -- "
            "download the GGUF yourself and add it to router.yaml"
        ),
    }


def generate_preload_response(model: str) -> dict[str, Any]:
    """Ollama /api/generate response shape for the empty-prompt preload
    trick the client's Ollama library.preload_model sends. By the time this is
    called, ensure_loaded() has already blocked until the model was
    healthy, so there's no real generation to report -- just a
    well-formed empty completion."""
    return {
        "model": model,
        "created_at": _now_iso(),
        "response": "",
        "done": True,
    }


def ollama_generate_request_to_openai(body: dict[str, Any]) -> dict[str, Any]:
    """A non-empty Ollama POST /api/generate body -> an OpenAI /v1/chat/completions body: the prompt becomes one user
    message, with no history.

    num_ctx is dropped for the same reason as in ollama_chat_request_to_openai (context size is fixed at launch).
    """
    options = body.get("options") or {}
    payload: dict[str, Any] = {
        "model": body["model"],
        "messages": [{"role": "user", "content": body.get("prompt", "")}],
        "stream": False,
    }
    if "temperature" in options:
        payload["temperature"] = options["temperature"]
    if body.get("format") == "json":
        payload["response_format"] = {"type": "json_object"}
    # Not Ollama fields: llama-server's per-request cap on reasoning, used by the client application's importer when a call reasons
    # to the length limit without answering.
    for key in ("thinking_budget_tokens", "reasoning_budget_message"):
        if key in body:
            payload[key] = body[key]
    return payload


def openai_chat_response_to_ollama_generate(resp: dict[str, Any], model: str) -> dict[str, Any]:
    """Non-streaming OpenAI /v1/chat/completions body -> Ollama /api/
    generate body. done_reason/prompt_eval_count/eval_count are real
    diagnostics an import pipeline's ollama_generate() only reads
    on an EMPTY response (to explain why) -- populated here whenever the
    backend actually reports them (llama-server's OpenAI-compatible
    `usage` block), so that diagnostic path stays meaningful now that
    this endpoint does real generation instead of always showing '?'.
    """
    choice = resp["choices"][0]
    usage = resp.get("usage") or {}
    return {
        "model": model,
        "created_at": _now_iso(),
        "response": choice["message"]["content"],
        "done": True,
        "done_reason": choice.get("finish_reason") or "stop",
        "prompt_eval_count": usage.get("prompt_tokens"),
        "eval_count": usage.get("completion_tokens"),
    }


def _now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
