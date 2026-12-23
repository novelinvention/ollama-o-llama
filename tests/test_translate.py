from __future__ import annotations

from router import translate


def test_ollama_chat_request_to_openai_maps_temperature_and_drops_num_ctx():
    body = {
        "model": "narrator",
        "messages": [{"role": "user", "content": "hi"}],
        "stream": True,
        "options": {"temperature": 0.7, "num_ctx": 8192},
    }

    openai = translate.ollama_chat_request_to_openai(body)

    assert openai == {
        "model": "narrator",
        "messages": [{"role": "user", "content": "hi"}],
        "stream": True,
        "temperature": 0.7,
    }


def test_ollama_chat_request_to_openai_defaults_stream_true_and_omits_missing_temperature():
    body = {"model": "narrator", "messages": []}

    openai = translate.ollama_chat_request_to_openai(body)

    assert openai == {"model": "narrator", "messages": [], "stream": True}


def test_parse_openai_sse_line_skips_blank_and_non_data_lines():
    assert translate.parse_openai_sse_line("") is translate.SSE_SKIP
    assert translate.parse_openai_sse_line("   ") is translate.SSE_SKIP
    assert translate.parse_openai_sse_line(": this is a comment") is translate.SSE_SKIP


def test_parse_openai_sse_line_done_sentinel_returns_none():
    assert translate.parse_openai_sse_line("data: [DONE]") is None
    assert translate.parse_openai_sse_line("data:[DONE]") is None


def test_parse_openai_sse_line_parses_json_payload():
    parsed = translate.parse_openai_sse_line('data: {"choices":[{"delta":{"content":"hi"}}]}')
    assert parsed == {"choices": [{"delta": {"content": "hi"}}]}


def test_openai_sse_data_to_ollama_ndjson_extracts_delta_content():
    line = translate.openai_sse_data_to_ollama_ndjson(
        {"choices": [{"delta": {"content": "hel"}, "finish_reason": None}]}, "narrator"
    )

    assert line["message"]["content"] == "hel"
    assert line["done"] is False
    assert line["model"] == "narrator"


def test_openai_sse_data_to_ollama_ndjson_empty_delta_is_empty_content():
    line = translate.openai_sse_data_to_ollama_ndjson({"choices": [{"delta": {}, "finish_reason": None}]}, "narrator")
    assert line["message"]["content"] == ""


def test_openai_sse_data_to_ollama_ndjson_done_on_finish_reason():
    line = translate.openai_sse_data_to_ollama_ndjson({"choices": [{"delta": {}, "finish_reason": "stop"}]}, "narrator")

    assert line["done"] is True
    assert line["message"]["content"] == ""


def test_openai_sse_data_to_ollama_ndjson_none_is_the_done_sentinel_line():
    line = translate.openai_sse_data_to_ollama_ndjson(None, "narrator")

    assert line["done"] is True
    assert line["model"] == "narrator"
    assert line["message"]["content"] == ""


def test_openai_chat_response_to_ollama():
    resp = {"choices": [{"message": {"content": "full answer"}}]}

    ollama = translate.openai_chat_response_to_ollama(resp, "narrator")

    assert ollama["message"]["content"] == "full answer"
    assert ollama["message"]["role"] == "assistant"
    assert ollama["done"] is True
    assert ollama["model"] == "narrator"


def test_tags_response_shape():
    tags = translate.tags_response(["narrator", "embed"])

    names = [m["name"] for m in tags["models"]]
    assert names == ["narrator", "embed"]
    assert all("digest" in m and "details" in m and "modified_at" in m for m in tags["models"])


def test_ollama_embeddings_request_to_openai():
    body = {"model": "embed", "prompt": "hello world"}
    assert translate.ollama_embeddings_request_to_openai(body) == {"model": "embed", "input": "hello world"}


def test_ollama_embeddings_request_to_openai_missing_prompt_defaults_empty():
    assert translate.ollama_embeddings_request_to_openai({"model": "embed"}) == {"model": "embed", "input": ""}


def test_openai_embeddings_response_to_ollama():
    resp = {"data": [{"embedding": [1.0, 2.0, 3.0]}]}
    assert translate.openai_embeddings_response_to_ollama(resp) == {"embedding": [1.0, 2.0, 3.0]}


def test_pull_unsupported_response_mentions_model_name_and_reports_error_status():
    resp = translate.pull_unsupported_response("cool-model")

    assert resp["status"] == "error"
    assert "cool-model" in resp["error"]


def test_generate_preload_response_shape():
    resp = translate.generate_preload_response("embed")

    assert resp["model"] == "embed"
    assert resp["response"] == ""
    assert resp["done"] is True
    assert "created_at" in resp


# ----------------------------------------------------------------------
# ollama_generate_request_to_openai / openai_chat_response_to_ollama_generate
# -- a REAL (non-empty-prompt) /api/generate call, wrapped as a single-
# user-message OpenAI chat completion. Distinct from generate_preload_
# response above, which only covers the EMPTY-prompt preload trick.
# ----------------------------------------------------------------------

def test_ollama_generate_request_to_openai_wraps_prompt_as_one_user_message():
    body = {
        "model": "import",
        "prompt": "Extract every NPC from this chunk.",
        "options": {"temperature": 0.1, "num_ctx": 8192},
    }

    openai = translate.ollama_generate_request_to_openai(body)

    assert openai == {
        "model": "import",
        "messages": [{"role": "user", "content": "Extract every NPC from this chunk."}],
        "stream": False,
        "temperature": 0.1,
    }


def test_ollama_generate_request_to_openai_missing_prompt_defaults_empty():
    openai = translate.ollama_generate_request_to_openai({"model": "import"})
    assert openai["messages"] == [{"role": "user", "content": ""}]


def test_ollama_generate_request_to_openai_maps_json_format_to_response_format():
    body = {"model": "import", "prompt": "x", "format": "json"}
    openai = translate.ollama_generate_request_to_openai(body)
    assert openai["response_format"] == {"type": "json_object"}


def test_ollama_generate_request_to_openai_omits_response_format_by_default():
    openai = translate.ollama_generate_request_to_openai({"model": "import", "prompt": "x"})
    assert "response_format" not in openai


def test_openai_chat_response_to_ollama_generate_shape():
    resp = {
        "choices": [{"message": {"content": "## LOCATIONS\n- The Tower"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 512, "completion_tokens": 64},
    }

    ollama = translate.openai_chat_response_to_ollama_generate(resp, "import")

    assert ollama["model"] == "import"
    assert ollama["response"] == "## LOCATIONS\n- The Tower"
    assert ollama["done"] is True
    assert ollama["done_reason"] == "stop"
    assert ollama["prompt_eval_count"] == 512
    assert ollama["eval_count"] == 64
    assert "created_at" in ollama


def test_openai_chat_response_to_ollama_generate_defaults_when_usage_missing():
    resp = {"choices": [{"message": {"content": "x"}, "finish_reason": None}]}
    ollama = translate.openai_chat_response_to_ollama_generate(resp, "import")
    assert ollama["done_reason"] == "stop"  # None finish_reason falls back to "stop"
    assert ollama["prompt_eval_count"] is None
    assert ollama["eval_count"] is None


def test_generate_request_passes_reasoning_cap_through():
    from router.translate import ollama_generate_request_to_openai
    body = {"model": "m", "prompt": "p", "thinking_budget_tokens": 4000, "reasoning_budget_message": "stop"}
    payload = ollama_generate_request_to_openai(body)
    assert payload["thinking_budget_tokens"] == 4000 and payload["reasoning_budget_message"] == "stop"
    assert "thinking_budget_tokens" not in ollama_generate_request_to_openai({"model": "m", "prompt": "p"})
