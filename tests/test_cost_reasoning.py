"""Streamed usage + cost_usd, /v1/models pricing, and reasoning/thinking
passthrough, through the HTTP API. Providers are mocked at LiteLLM's HTTP
client, so LiteLLM's real request/response translation runs."""

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import httpx
import pytest
from litellm.llms.custom_httpx.http_handler import HTTPHandler

from app import create_flask_application
from app.services.llm_router import LLMRouterService

ANCHOR_CONFIG = Path(__file__).parent.parent / "config" / "anchor" / "models.yaml"
R1 = "openrouter/deepseek/deepseek-r1"
CATALOG = {"data": [
    {"id": "deepseek/deepseek-r1", "name": "R1", "pricing": {"prompt": "0.000001", "completion": "0.000002"}},
    {"id": "openrouter/auto", "name": "Auto", "pricing": {"prompt": "-1", "completion": "-1"}},
]}
# LiteLLM's prices for anthropic/claude-haiku-5-5: 1e-07 in, 5e-07 out per token
HAIKU_COST = round(100 * 1e-07 + 50 * 5e-07, 6)

ANTHROPIC_STREAM = [
    {"type": "message_start", "message": {
        "id": "m1", "type": "message", "role": "assistant", "model": "claude-haiku-5-5",
        "content": [], "stop_reason": None, "usage": {"input_tokens": 100, "output_tokens": 1}}},
    {"type": "content_block_start", "index": 0, "content_block": {"type": "thinking", "thinking": "", "signature": ""}},
    {"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": "hmm"}},
    {"type": "content_block_delta", "index": 0, "delta": {"type": "signature_delta", "signature": "SIG"}},
    {"type": "content_block_stop", "index": 0},
    {"type": "content_block_start", "index": 1, "content_block": {"type": "text", "text": ""}},
    {"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": "hi"}},
    {"type": "content_block_stop", "index": 1},
    {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 50}},
    {"type": "message_stop"},
]
ANTHROPIC_REPLY = {
    "id": "m1", "type": "message", "role": "assistant", "model": "claude-haiku-5-5",
    "content": [{"type": "thinking", "thinking": "hmm", "signature": "SIG"}, {"type": "text", "text": "hi"}],
    "stop_reason": "end_turn", "usage": {"input_tokens": 100, "output_tokens": 50}}
OPENROUTER_STREAM = [
    {"id": "g1", "created": 1, "model": "deepseek/deepseek-r1",
     "choices": [{"index": 0, "delta": {"role": "assistant", "content": "", "reasoning": "think"}}]},
    {"id": "g1", "created": 1, "model": "deepseek/deepseek-r1",
     "choices": [{"index": 0, "delta": {"content": "ans"}, "finish_reason": "stop"}]},
    {"id": "g1", "created": 1, "model": "deepseek/deepseek-r1", "choices": [],
     "usage": {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30}},
]
OPENROUTER_REPLY = {
    "id": "g1", "created": 1, "model": "deepseek/deepseek-r1", "object": "chat.completion",
    "choices": [{"index": 0, "finish_reason": "stop",
                 "message": {"role": "assistant", "content": "ans", "reasoning": "think"}}],
    "usage": {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30, "cost": 0.0042}}


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test-key")
    catalog = httpx.Response(200, json=CATALOG, request=httpx.Request("GET", "https://x"))
    with patch("app.services.openrouter.httpx.get", return_value=catalog):
        flask_app = create_flask_application()
        flask_app.llm_router = LLMRouterService(str(ANCHOR_CONFIG))
        monkeypatch.setattr(flask_app.llm_router.gateway_settings, "openrouter_api_key", "sk-or-test-key")
        flask_app.usage_tracker.log_request = MagicMock()
        flask_app.llm_router.get_available_models_list()  # warm the catalog
        yield flask_app.test_client()


@pytest.fixture
def provider():
    """Fake provider HTTP: set `.stream` (SSE events) or `.reply` (JSON); read `.sent`."""
    fake = MagicMock(sent=None)

    def post(self, url, data=None, json=None, headers=None, stream=False, **kwargs):
        import json as json_module
        fake.sent = json_module.loads(data) if data else json
        request = httpx.Request("POST", url)
        if not stream:
            return httpx.Response(200, json=fake.reply, request=request)
        if "anthropic" in url:
            body = "".join(f"event: {e['type']}\ndata: {json_module.dumps(e)}\n\n" for e in fake.stream)
        else:
            body = "".join(f"data: {json_module.dumps(e)}\n\n" for e in fake.stream) + "data: [DONE]\n\n"
        return httpx.Response(200, content=body.encode(), request=request)

    with patch.object(HTTPHandler, "post", post):
        yield fake


def _chat(client, model, **body):
    return client.post("/v1/chat/completions", json={
        "model": model, "messages": [{"role": "user", "content": "q"}], **body})


def _sse(response):
    text = response.get_data(as_text=True)
    assert text.endswith("data: [DONE]\n\n"), text
    return [json.loads(line[6:]) for line in text.split("\n\n") if line.startswith("data: {")]


def _deltas(chunks, key):
    return [c["choices"][0]["delta"][key] for c in chunks if c["choices"] and key in c["choices"][0]["delta"]]


def test_anthropic_stream_thinking_round_trip_and_usage_cost(client, provider):
    provider.stream = ANTHROPIC_STREAM
    history = [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "a",
         "thinking_blocks": [{"type": "thinking", "thinking": "t", "signature": "S0"}]},
        {"role": "user", "content": "q2"},
    ]
    response = client.post("/v1/chat/completions", json={
        "model": "claude-haiku", "messages": history, "stream": True,
        "thinking": {"type": "enabled", "budget_tokens": 1024},
        "stream_options": {"include_usage": True}})
    assert response.status_code == 200
    chunks = _sse(response)

    assert provider.sent["thinking"] == {"type": "enabled", "budget_tokens": 1024}
    assert {"type": "thinking", "thinking": "t", "signature": "S0"} in provider.sent["messages"][1]["content"]
    assert "".join(_deltas(chunks, "reasoning_content")) == "hmm"
    assert {"type": "thinking", "thinking": "", "signature": "SIG"} in sum(_deltas(chunks, "thinking_blocks"), [])
    assert "".join(_deltas(chunks, "content")) == "hi"

    usage = chunks[-1]["usage"]
    assert usage == {"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150, "cost_usd": HAIKU_COST}
    assert not any("usage" in c for c in chunks[:-1])
    logged = client.application.usage_tracker.log_request.call_args.kwargs
    assert (logged["prompt_tokens"], logged["completion_tokens"], logged["cost_usd"]) == (100, 50, HAIKU_COST)


def test_stream_without_include_usage_has_no_usage_chunk(client, provider):
    provider.stream = ANTHROPIC_STREAM
    chunks = _sse(_chat(client, "claude-haiku", stream=True))
    assert not any("usage" in c for c in chunks)
    assert "stream_options" not in provider.sent


def test_anthropic_non_stream_reasoning_effort(client, provider):
    provider.reply = ANTHROPIC_REPLY
    body = _chat(client, "claude-haiku", reasoning_effort="low").get_json()
    assert provider.sent["thinking"]["type"] == "enabled"
    message = body["choices"][0]["message"]
    assert message["content"] == "hi" and message["reasoning_content"] == "hmm"
    assert message["thinking_blocks"] == [{"type": "thinking", "thinking": "hmm", "signature": "SIG"}]
    assert body["usage"]["cost_usd"] == HAIKU_COST


def test_openrouter_stream_reasoning_and_usage_cost(client, provider):
    provider.stream = OPENROUTER_STREAM
    chunks = _sse(_chat(client, R1, stream=True, reasoning_effort="high",
                        stream_options={"include_usage": True}))
    assert provider.sent["reasoning"] == {"effort": "high"} and "reasoning_effort" not in provider.sent
    assert "".join(_deltas(chunks, "reasoning_content")) == "think"
    assert "".join(_deltas(chunks, "content")) == "ans"
    # OpenRouter's own token counts, priced from its catalog
    assert chunks[-1]["usage"] == {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30,
                                   "cost_usd": 0.00005}


def test_openrouter_non_stream_prefers_reported_cost(client, provider):
    provider.reply = OPENROUTER_REPLY
    body = _chat(client, R1).get_json()
    assert body["choices"][0]["message"]["reasoning_content"] == "think"
    assert body["usage"]["cost_usd"] == 0.0042


def test_models_carry_pricing(client):
    models = {m["id"]: m for m in client.get("/v1/models").get_json()["data"]}
    assert models["claude-haiku"]["pricing"] == {"prompt": 1e-07, "completion": 5e-07}
    assert models[R1]["pricing"] == {"prompt": 0.000001, "completion": 0.000002}
    assert models["openrouter/openrouter/auto"]["pricing"] is None
    assert client.get("/v1/models/claude-haiku").get_json()["pricing"]["completion"] == 5e-07
