"""Streamed usage + cost_usd, /v1/models pricing, and reasoning/thinking
passthrough, through the HTTP API. Providers are mocked at LiteLLM's HTTP
client, so LiteLLM's real request/response translation runs."""

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import httpx
import litellm
import pytest
from litellm.llms.custom_httpx.http_handler import HTTPHandler
from litellm.llms.openrouter.chat.transformation import OpenRouterChatCompletionStreamingHandler

from app import create_flask_application
from app.services.llm_router import LLMRouterService

ANCHOR_CONFIG = Path(__file__).parent.parent / "config" / "anchor" / "models.yaml"
R1 = "openrouter/deepseek/deepseek-r1"
CATALOG = {"data": [
    {"id": "deepseek/deepseek-r1", "name": "R1", "pricing": {"prompt": "0.000001", "completion": "0.000002"}},
    {"id": "openrouter/auto", "name": "Auto", "pricing": {"prompt": "-1", "completion": "-1"}},
]}
# config/anchor pricing for claude-haiku-5-5, USD per million tokens: 0.10 in, 0.50 out,
# cache read 0.01, cache write 0.125; above 100K prompt tokens 0.50 in, 2.50 out
HAIKU_COST = round((100 * 0.10 + 50 * 0.50) / 1e6, 6)
HAIKU_CACHED_COST = round((100 * 0.10 + 1000 * 0.01 + 200 * 0.125 + 50 * 0.50) / 1e6, 6)
CACHE_USAGE = {"cache_read_input_tokens": 1000, "cache_creation_input_tokens": 200}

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

    fake.fail = {}  # model -> HTTP status
    fake.models_sent = []

    def post(self, url, data=None, json=None, headers=None, stream=False, **kwargs):
        import json as json_module
        fake.sent = json_module.loads(data) if data else json
        request = httpx.Request("POST", url)
        fake.models_sent.append(fake.sent["model"])
        if fake.sent["model"] in fake.fail:
            return httpx.Response(fake.fail[fake.sent["model"]],
                                  json={"type": "error", "error": {"type": "api_error", "message": "down"}},
                                  request=request)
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


def _anthropic_stream(**usage):
    start = {**ANTHROPIC_STREAM[0], "message": {**ANTHROPIC_STREAM[0]["message"],
                                                "usage": {**ANTHROPIC_STREAM[0]["message"]["usage"], **usage}}}
    return [start, *ANTHROPIC_STREAM[1:]]


def _anthropic_reply(**usage):
    return {**ANTHROPIC_REPLY, "usage": {**ANTHROPIC_REPLY["usage"], **usage}}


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

    # claude-haiku is adaptive_thinking: the budget becomes an effort band
    assert provider.sent["thinking"] == {"type": "adaptive", "display": "summarized"}
    assert provider.sent["output_config"] == {"effort": "low"}
    assert {"type": "thinking", "thinking": "t", "signature": "S0"} in provider.sent["messages"][1]["content"]
    assert "".join(_deltas(chunks, "reasoning_content")) == "hmm"
    assert {"type": "thinking", "thinking": "", "signature": "SIG"} in sum(_deltas(chunks, "thinking_blocks"), [])
    assert "".join(_deltas(chunks, "content")) == "hi"

    usage = chunks[-1]["usage"]
    assert usage == {"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150, "cost_usd": HAIKU_COST}
    assert not any("usage" in c for c in chunks[:-1])
    logged = client.application.usage_tracker.log_request.call_args.kwargs
    assert (logged["prompt_tokens"], logged["completion_tokens"], logged["cost_usd"]) == (100, 50, HAIKU_COST)


def test_stream_usage_always_requested_but_only_sent_when_asked(client, provider):
    provider.stream = ANTHROPIC_STREAM
    chunks = _sse(_chat(client, "claude-haiku", stream=True, stream_options={"include_usage": False}))
    assert not any("usage" in c for c in chunks)
    assert chunks[-1]["choices"][0]["finish_reason"] == "stop"
    logged = client.application.usage_tracker.log_request.call_args.kwargs
    assert (logged["prompt_tokens"], logged["completion_tokens"], logged["cost_usd"]) == (100, 50, HAIKU_COST)


def test_stream_cache_tokens_priced(client, provider):
    provider.stream = _anthropic_stream(**CACHE_USAGE)
    chunks = _sse(_chat(client, "claude-haiku", stream=True, stream_options={"include_usage": True}))
    assert chunks[-1]["usage"]["cost_usd"] == HAIKU_CACHED_COST


def test_non_stream_cache_tokens_priced(client, provider):
    provider.reply = _anthropic_reply(**CACHE_USAGE)
    assert _chat(client, "claude-haiku").get_json()["usage"]["cost_usd"] == HAIKU_CACHED_COST


def test_haiku_long_context_tier(client, provider):
    provider.reply = _anthropic_reply(input_tokens=150_000)
    cost = _chat(client, "claude-haiku").get_json()["usage"]["cost_usd"]
    assert cost == round((150_000 * 0.50 + 50 * 2.50) / 1e6, 6)


def test_non_stream_fallback_priced_as_the_model_that_answered(client, provider):
    provider.reply = ANTHROPIC_REPLY
    provider.fail = {"claude-sonnet-5-5": 500}
    body = _chat(client, "claude-sonnet").get_json()
    assert provider.sent["model"] == "claude-haiku-5-5"
    assert body["usage"]["cost_usd"] == HAIKU_COST
    assert body["gateway_metadata"]["provider_model"] == "anthropic/claude-haiku-5-5"


def test_thinking_not_sent_to_non_anthropic_fallback(client):
    client.application.llm_router.global_fallback_models = ["gemini-flash"]
    reply = litellm.ModelResponse(choices=[{"message": {"role": "assistant", "content": "ok"}}],
                                  usage={"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2})
    with patch("litellm.completion", side_effect=[RuntimeError("claude down"), reply]) as completion:
        response = _chat(client, "claude-haiku", thinking={"type": "adaptive"})
    assert response.status_code == 200
    first, second = (call.kwargs for call in completion.call_args_list)
    assert first["thinking"] == {"type": "adaptive", "display": "summarized"}
    assert first["allowed_openai_params"] == ["thinking"]
    assert second["model"] == "gemini/gemini-3.8-flash"
    assert "thinking" not in second and "allowed_openai_params" not in second


def test_null_price_means_unknown(client, provider):
    provider.stream = [{**chunk, "model": "openrouter/auto"} for chunk in OPENROUTER_STREAM]
    chunks = _sse(_chat(client, "openrouter/openrouter/auto", stream=True,
                        stream_options={"include_usage": True}))
    assert chunks[-1]["usage"]["prompt_tokens"] == 10 and "cost_usd" not in chunks[-1]["usage"]


def test_anthropic_non_stream_reasoning_effort_is_adaptive(client, provider):
    provider.reply = ANTHROPIC_REPLY
    body = _chat(client, "claude-haiku", reasoning_effort="low").get_json()
    # Claude 5.5 models reject budget_tokens: adaptive thinking, effort in output_config
    assert provider.sent["thinking"] == {"type": "adaptive", "display": "summarized"}
    assert provider.sent["output_config"] == {"effort": "low"}
    message = body["choices"][0]["message"]
    assert message["content"] == "hi" and message["reasoning_content"] == "hmm"
    assert message["thinking_blocks"] == [{"type": "thinking", "thinking": "hmm", "signature": "SIG"}]
    assert body["usage"]["cost_usd"] == HAIKU_COST


@pytest.mark.parametrize("budget, effort", [(1024, "low"), (4096, "low"), (8000, "medium"),
                                            (16384, "medium"), (50000, "high")])
def test_adaptive_models_map_thinking_budget_to_effort(client, provider, budget, effort):
    provider.reply = ANTHROPIC_REPLY
    _chat(client, "claude-sonnet", thinking={"type": "enabled", "budget_tokens": budget})
    assert provider.sent["thinking"] == {"type": "adaptive", "display": "summarized"}
    assert provider.sent["output_config"] == {"effort": effort}


def test_adaptive_models_keep_client_display_and_omit_disabled(client, provider):
    provider.reply = ANTHROPIC_REPLY
    _chat(client, "claude-opus", thinking={"type": "adaptive", "display": "omitted"})
    assert provider.sent["thinking"] == {"type": "adaptive", "display": "omitted"}
    assert "output_config" not in provider.sent
    _chat(client, "claude-opus", thinking={"type": "disabled"})
    assert "thinking" not in provider.sent and "output_config" not in provider.sent


def test_primary_400_and_401_are_not_cascaded(client, provider):
    provider.reply = ANTHROPIC_REPLY
    provider.fail = {"claude-sonnet-5-5": 400}
    assert _chat(client, "claude-sonnet").status_code == 400
    provider.fail = {"claude-sonnet-5-5": 401}
    provider.models_sent.clear()
    assert _chat(client, "claude-sonnet").status_code == 502  # our key: not the caller's error
    assert "claude-haiku-5-5" not in provider.models_sent


def test_all_candidates_failing_returns_the_primary_error(client, provider):
    provider.fail = {"claude-sonnet-5-5": 429, "claude-haiku-5-5": 500}
    response = _chat(client, "claude-sonnet")
    assert "claude-haiku-5-5" in provider.models_sent
    assert response.status_code == 429


def test_gemini_cost_from_config_pricing(client):
    reply = litellm.ModelResponse(choices=[{"message": {"role": "assistant", "content": "ok"}}],
                                  usage={"prompt_tokens": 1000, "completion_tokens": 100, "total_tokens": 1100})
    with patch("litellm.completion", return_value=reply):
        body = _chat(client, "gemini-4-neon").get_json()
    assert body["usage"]["cost_usd"] == round((1000 * 3.00 + 100 * 15.00) / 1e6, 6)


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
    assert models["claude-sonnet"]["pricing"] == pytest.approx(
        {"prompt": 2e-06, "completion": 1e-05, "cache_read": 1e-07, "cache_write": 2.5e-06})
    assert models["claude-opus"]["pricing"] == pytest.approx(
        {"prompt": 4e-06, "completion": 2e-05, "cache_read": 2e-07, "cache_write": 5e-06})
    assert models["claude-haiku"]["pricing"] == pytest.approx(
        {"prompt": 1e-07, "completion": 5e-07, "cache_read": 1e-08, "cache_write": 1.25e-07,
         "long_context_threshold": 100_000, "long_prompt": 5e-07, "long_completion": 2.5e-06})
    # Gemini: Google's paid-tier prices (aistudio.google.com/docs/pricing, 2026-12-23)
    assert models["gemini-flash"]["pricing"] == pytest.approx(
        {"prompt": 7.5e-07, "completion": 3.75e-06, "cache_read": 7.5e-08, "cache_write": 7.5e-07})
    assert models["gemini-pro"]["pricing"] == pytest.approx(
        {"prompt": 2e-06, "completion": 1.2e-05, "cache_read": 2e-07, "cache_write": 2e-06,
         "long_context_threshold": 200_000, "long_prompt": 4e-06, "long_completion": 1.8e-05})
    assert models["gemini-4-hydrogen"]["pricing"]["prompt"] == pytest.approx(1.5e-06)
    assert models["gemini-4-carbon"]["pricing"]["completion"] == pytest.approx(2e-05)
    assert models["gemini-4-argon"]["pricing"] is None  # not on Google's page: unknown, not free
    assert models["gemini-embedding"]["pricing"]["prompt"] == pytest.approx(1.5e-07)
    assert models[R1]["pricing"] == {"prompt": 0.000001, "completion": 0.000002}
    assert models["openrouter/openrouter/auto"]["pricing"] is None
    assert client.get("/v1/models/claude-haiku").get_json()["pricing"]["completion"] == pytest.approx(5e-07)


@pytest.mark.parametrize("extra", [
    {"reasoning_effort": "max"},
    {"thinking": {"type": "enabled"}},
    {"thinking": {"type": "enabled", "budget_tokens": 10**9}},
    {"thinking": {"type": "sometimes"}},
    {"thinking": "on"},
    {"stream_options": "yes"},
])
def test_reasoning_params_validated(client, provider, extra):
    provider.reply = ANTHROPIC_REPLY
    response = _chat(client, "claude-haiku", **extra)
    assert response.status_code == 400
    assert response.get_json()["error"]["code"] == "invalid_parameter"
    assert provider.sent is None


def test_stream_options_keeps_only_include_usage(client, provider):
    provider.stream = OPENROUTER_STREAM
    chunks = _sse(_chat(client, R1, stream=True,
                        stream_options={"include_usage": True, "include_obfuscation": True}))
    assert provider.sent["stream_options"] == {"include_usage": True}
    assert "usage" in chunks[-1]


def test_openrouter_stream_requests_usage_even_when_not_asked(client, provider):
    provider.stream = OPENROUTER_STREAM
    chunks = _sse(_chat(client, R1, stream=True))
    assert provider.sent["stream_options"] == {"include_usage": True}
    assert not any("usage" in c for c in chunks)
    assert client.application.usage_tracker.log_request.call_args.kwargs["cost_usd"] == 0.00005


def test_openrouter_usage_patch_applied_and_falls_back(client):
    parser = OpenRouterChatCompletionStreamingHandler.chunk_parser
    assert parser._gateway_keeps_usage is True
    chunk = {**OPENROUTER_STREAM[2], "usage": {"prompt_tokens": 10}}
    with patch("litellm.types.utils.Usage", side_effect=TypeError("bad usage")):
        parsed = parser(OpenRouterChatCompletionStreamingHandler(iter([]), sync_stream=True), chunk)
    assert parsed.id == "g1"  # the unpatched parse, usage left out


def test_custom_openai_stream_gets_no_injected_stream_options():
    from types import SimpleNamespace
    chunk = SimpleNamespace(id="c1", choices=[SimpleNamespace(
        delta=SimpleNamespace(content="hi", role=None, tool_calls=None), finish_reason=None)])
    flask_app = create_flask_application()  # config/models.yaml: local-llama is custom_openai
    flask_app.usage_tracker.log_request = MagicMock()
    with patch("litellm.completion", return_value=iter([chunk])) as completion:
        _sse(_chat(flask_app.test_client(), "local-llama", stream=True))
    assert "stream_options" not in completion.call_args.kwargs
    flask_app.llm_router.available_models["local-llama"]["stream_usage"] = True
    with patch("litellm.completion", return_value=iter([chunk])) as completion:
        _sse(_chat(flask_app.test_client(), "local-llama", stream=True))
    assert completion.call_args.kwargs["stream_options"] == {"include_usage": True}
