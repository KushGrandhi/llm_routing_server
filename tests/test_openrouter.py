"""OpenRouter passthrough and catalog, verified through the gateway's HTTP API.

No real network: OpenRouter's catalog (httpx.get) and LiteLLM's completion
are mocked.
"""

import json
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import httpx
import litellm
import pytest

from app import create_flask_application
from app.config.settings import get_gateway_settings
from app.services.usage_tracker import UsageTrackerService


CATALOG_PAYLOAD = {
    "data": [
        {
            "id": "deepseek/deepseek-chat",
            "name": "DeepSeek: DeepSeek V3",
            "context_length": 163840,
            "pricing": {"prompt": "0.0000003", "completion": "0.0000012"},
            "architecture": {"input_modalities": ["text"], "output_modalities": ["text"]},
            "top_provider": {"max_completion_tokens": 8192},
            "supported_parameters": ["tools", "tool_choice", "temperature"],
            "description": "long text not exposed",
        },
        {
            "id": "anthropic/claude-sonnet-4.5",
            "name": "Anthropic: Claude Sonnet 4.5",
            "context_length": 1000000,
            "pricing": {"prompt": "0.000003", "completion": "0.000015"},
        },
        {
            "id": "meta-llama/llama-3.3-70b-instruct:free",
            "name": "Meta: Llama 3.3 70B (free)",
            "context_length": 131072,
            "pricing": {"prompt": "0", "completion": "0"},
        },
    ]
}

OR_DEEPSEEK = "openrouter/deepseek/deepseek-chat"
USER_MESSAGES = [{"role": "user", "content": "Hi"}]


def _catalog_response(payload=CATALOG_PAYLOAD, status_code=200):
    return httpx.Response(
        status_code,
        json=payload,
        request=httpx.Request("GET", "https://openrouter.ai/api/v1/models"),
    )


def _chat_response(content="Hello from OpenRouter", tool_calls=None):
    message = {"role": "assistant", "content": content}
    if tool_calls:
        message["tool_calls"] = tool_calls
    return litellm.ModelResponse(
        id="gen-123",
        model="deepseek/deepseek-chat",
        choices=[{
            "index": 0,
            "message": message,
            "finish_reason": "tool_calls" if tool_calls else "stop",
        }],
        usage={"prompt_tokens": 1000, "completion_tokens": 500, "total_tokens": 1500},
    )


def _stream_chunk(content=None, tool_calls=None, finish_reason=None):
    delta = SimpleNamespace(content=content, role=None, tool_calls=tool_calls)
    return SimpleNamespace(
        id="gen-stream",
        choices=[SimpleNamespace(delta=delta, finish_reason=finish_reason)],
    )


def _make_app(monkeypatch, tmp_path, api_key="or-test-key", allow=None):
    if api_key is None:
        monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    else:
        monkeypatch.setenv("OPENROUTER_API_KEY", api_key)
    if allow is None:
        monkeypatch.delenv("OPENROUTER_MODEL_ALLOW", raising=False)
    else:
        monkeypatch.setenv("OPENROUTER_MODEL_ALLOW", allow)
    get_gateway_settings.cache_clear()
    flask_app = create_flask_application()
    flask_app.config["TESTING"] = True
    flask_app.usage_tracker = UsageTrackerService(database_path=str(tmp_path / "usage.db"))
    return flask_app


@pytest.fixture(autouse=True)
def clear_settings_cache():
    get_gateway_settings.cache_clear()
    yield
    get_gateway_settings.cache_clear()


@pytest.fixture
def catalog_get():
    with patch("app.services.openrouter.httpx.get", return_value=_catalog_response()) as mock_get:
        yield mock_get


@pytest.fixture
def client(monkeypatch, tmp_path, catalog_get):
    return _make_app(monkeypatch, tmp_path).test_client()


def _ids(response):
    return [model["id"] for model in response.get_json()["data"]]


class TestModelsList:

    def test_lists_registry_and_openrouter_models(self, client, catalog_get):
        response = client.get("/v1/models")
        assert response.status_code == 200
        ids = _ids(response)
        assert "gemini-flash" in ids  # registry untouched
        assert OR_DEEPSEEK in ids
        assert "openrouter/anthropic/claude-sonnet-4.5" in ids
        entry = next(m for m in response.get_json()["data"] if m["id"] == OR_DEEPSEEK)
        assert entry["provider"] == "openrouter"
        assert entry["mode"] == "chat"
        assert entry["openrouter"]["name"] == "DeepSeek: DeepSeek V3"
        assert entry["openrouter"]["context_length"] == 163840
        assert entry["openrouter"]["pricing"]["prompt"] == "0.0000003"
        assert "tools" in entry["openrouter"]["supported_parameters"]
        # Sends the key to OpenRouter
        assert catalog_get.call_args.kwargs["headers"]["Authorization"] == "Bearer or-test-key"

    def test_catalog_is_cached(self, client, catalog_get):
        client.get("/v1/models")
        client.get("/v1/models")
        client.post("/v1/chat/completions", json={"model": "openrouter/nope/nope", "messages": USER_MESSAGES})
        assert catalog_get.call_count == 1

    def test_no_key_lists_registry_only_and_never_fetches(self, monkeypatch, tmp_path, catalog_get):
        client = _make_app(monkeypatch, tmp_path, api_key=None).test_client()
        ids = _ids(client.get("/v1/models"))
        assert "gemini-flash" in ids
        assert not [i for i in ids if i.startswith("openrouter/")]
        catalog_get.assert_not_called()

    def test_fetch_failure_keeps_serving_registry(self, monkeypatch, tmp_path):
        with patch("app.services.openrouter.httpx.get", side_effect=httpx.ConnectError("down")):
            client = _make_app(monkeypatch, tmp_path).test_client()
            response = client.get("/v1/models")
        assert response.status_code == 200
        ids = _ids(response)
        assert "gemini-flash" in ids
        assert not [i for i in ids if i.startswith("openrouter/")]

    def test_http_error_from_openrouter_keeps_serving_registry(self, monkeypatch, tmp_path):
        with patch("app.services.openrouter.httpx.get",
                   return_value=_catalog_response({"error": "nope"}, 500)):
            client = _make_app(monkeypatch, tmp_path).test_client()
            response = client.get("/v1/models")
        assert response.status_code == 200
        assert "gemini-flash" in _ids(response)

    def test_allowlist_limits_listed_models(self, monkeypatch, tmp_path, catalog_get):
        client = _make_app(monkeypatch, tmp_path, allow="deepseek/*, *:free").test_client()
        or_ids = [i for i in _ids(client.get("/v1/models")) if i.startswith("openrouter/")]
        assert sorted(or_ids) == [
            OR_DEEPSEEK, "openrouter/meta-llama/llama-3.3-70b-instruct:free"
        ]

    def test_model_details_for_slashed_id(self, client):
        response = client.get(f"/v1/models/{OR_DEEPSEEK}")
        assert response.status_code == 200
        assert response.get_json()["id"] == OR_DEEPSEEK
        assert client.get("/v1/models/gemini-flash").status_code == 200
        assert client.get("/v1/models/openrouter/nope/nope").status_code == 404


class TestChatPassthrough:

    def test_non_streaming_goes_to_openrouter_with_key(self, client):
        with patch("app.services.llm_router.litellm.completion",
                   return_value=_chat_response()) as mock_completion:
            response = client.post("/v1/chat/completions", json={
                "model": OR_DEEPSEEK, "messages": USER_MESSAGES, "max_tokens": 50,
            })
        assert response.status_code == 200, response.get_json()
        body = response.get_json()
        assert body["model"] == OR_DEEPSEEK
        assert body["choices"][0]["message"]["content"] == "Hello from OpenRouter"
        assert body["gateway_metadata"]["provider_model"] == OR_DEEPSEEK
        call_kwargs = mock_completion.call_args.kwargs
        assert call_kwargs["model"] == OR_DEEPSEEK
        assert call_kwargs["api_key"] == "or-test-key"
        assert call_kwargs["max_tokens"] == 50
        # The client chose this exact model: no fallback to registry models
        assert "fallbacks" not in call_kwargs
        assert "cache" not in call_kwargs

    def test_tool_calls_pass_through(self, client):
        tools = [{"type": "function", "function": {
            "name": "get_weather", "parameters": {"type": "object", "properties": {}}}}]
        tool_calls = [{"id": "call_1", "type": "function",
                       "function": {"name": "get_weather", "arguments": "{\"city\": \"Pune\"}"}}]
        with patch("app.services.llm_router.litellm.completion",
                   return_value=_chat_response(content=None, tool_calls=tool_calls)) as mock_completion:
            response = client.post("/v1/chat/completions", json={
                "model": OR_DEEPSEEK, "messages": USER_MESSAGES,
                "tools": tools, "tool_choice": "auto",
            })
        assert response.status_code == 200
        assert mock_completion.call_args.kwargs["tools"] == tools
        assert mock_completion.call_args.kwargs["tool_choice"] == "auto"
        returned = response.get_json()["choices"][0]["message"]["tool_calls"]
        assert returned[0]["function"]["name"] == "get_weather"
        assert returned[0]["function"]["arguments"] == "{\"city\": \"Pune\"}"
        assert response.get_json()["choices"][0]["finish_reason"] == "tool_calls"

    def test_streaming(self, client):
        tool_delta = [SimpleNamespace(
            index=0, id="call_1", type="function",
            function=SimpleNamespace(name="get_weather", arguments="{}"),
        )]
        chunks = [_stream_chunk("Hel"), _stream_chunk("lo"),
                  _stream_chunk(tool_calls=tool_delta, finish_reason="tool_calls")]
        with patch("app.services.llm_router.litellm.completion",
                   return_value=iter(chunks)) as mock_completion:
            response = client.post("/v1/chat/completions", json={
                "model": OR_DEEPSEEK, "messages": USER_MESSAGES, "stream": True,
            })
            body = response.get_data(as_text=True)
        assert response.status_code == 200
        events = [line[len("data: "):] for line in body.splitlines() if line.startswith("data: ")]
        assert events[-1] == "[DONE]"
        payloads = [json.loads(event) for event in events[:-1]]
        assert "".join(p["choices"][0]["delta"].get("content", "") for p in payloads) == "Hello"
        assert payloads[-1]["choices"][0]["delta"]["tool_calls"][0]["function"]["name"] == "get_weather"
        assert all(p["model"] == OR_DEEPSEEK for p in payloads)
        assert mock_completion.call_count == 1  # no fallback candidates
        assert mock_completion.call_args.kwargs["stream"] is True
        assert mock_completion.call_args.kwargs["api_key"] == "or-test-key"

    def test_no_key_returns_503(self, monkeypatch, tmp_path, catalog_get):
        client = _make_app(monkeypatch, tmp_path, api_key=None).test_client()
        with patch("app.services.llm_router.litellm.completion") as mock_completion:
            for stream in (False, True):
                response = client.post("/v1/chat/completions", json={
                    "model": OR_DEEPSEEK, "messages": USER_MESSAGES, "stream": stream,
                })
                assert response.status_code == 503
                error = response.get_json()["error"]
                assert error["code"] == "provider_not_configured"
                assert "OPENROUTER_API_KEY" in error["message"]
        mock_completion.assert_not_called()
        catalog_get.assert_not_called()

    def test_registry_models_unchanged_without_key(self, monkeypatch, tmp_path):
        client = _make_app(monkeypatch, tmp_path, api_key=None).test_client()
        with patch("app.services.llm_router.litellm.completion",
                   return_value=_chat_response()) as mock_completion:
            response = client.post("/v1/chat/completions", json={
                "model": "gemini-flash", "messages": USER_MESSAGES,
            })
        assert response.status_code == 200
        assert "api_key" not in mock_completion.call_args.kwargs

    def test_unknown_openrouter_id_is_400(self, client):
        with patch("app.services.llm_router.litellm.completion") as mock_completion:
            response = client.post("/v1/chat/completions", json={
                "model": "openrouter/nope/does-not-exist", "messages": USER_MESSAGES,
            })
        assert response.status_code == 400
        assert response.get_json()["error"]["code"] == "invalid_model"
        mock_completion.assert_not_called()

    def test_catalog_down_still_passes_through(self, monkeypatch, tmp_path):
        with patch("app.services.openrouter.httpx.get", side_effect=httpx.ConnectError("down")), \
             patch("app.services.llm_router.litellm.completion",
                   return_value=_chat_response()) as mock_completion:
            client = _make_app(monkeypatch, tmp_path).test_client()
            response = client.post("/v1/chat/completions", json={
                "model": "openrouter/some/new-model", "messages": USER_MESSAGES,
            })
        assert response.status_code == 200
        assert mock_completion.call_args.kwargs["model"] == "openrouter/some/new-model"

    def test_allowlist_blocks_chat(self, monkeypatch, tmp_path, catalog_get):
        client = _make_app(monkeypatch, tmp_path, allow="deepseek/*").test_client()
        with patch("app.services.llm_router.litellm.completion",
                   return_value=_chat_response()) as mock_completion:
            blocked = client.post("/v1/chat/completions", json={
                "model": "openrouter/anthropic/claude-sonnet-4.5", "messages": USER_MESSAGES,
            })
            allowed = client.post("/v1/chat/completions", json={
                "model": OR_DEEPSEEK, "messages": USER_MESSAGES,
            })
        assert blocked.status_code == 400
        assert "OPENROUTER_MODEL_ALLOW" in blocked.get_json()["error"]["message"]
        assert allowed.status_code == 200
        assert mock_completion.call_count == 1

    def test_embeddings_rejected_for_openrouter(self, client):
        response = client.post("/v1/embeddings", json={"model": OR_DEEPSEEK, "input": "hi"})
        assert response.status_code == 400


class TestUsageTracking:

    @pytest.fixture
    def client(self, monkeypatch, tmp_path, catalog_get):
        monkeypatch.setenv("REQUEST_LOGGING_ENABLED", "true")
        return _make_app(monkeypatch, tmp_path).test_client()

    def test_usage_and_cost_recorded_under_openrouter_id(self, client):
        client.get("/v1/models")  # warm the catalog (pricing for cost)
        with patch("app.services.llm_router.litellm.completion", return_value=_chat_response()), \
             patch("app.services.llm_router.completion_cost", side_effect=Exception("unmapped")):
            response = client.post("/v1/chat/completions", json={
                "model": OR_DEEPSEEK, "messages": USER_MESSAGES,
            })
        # 1000 * 0.0000003 + 500 * 0.0000012
        assert response.get_json()["usage"]["cost_usd"] == pytest.approx(0.0009)

        usage = client.get(f"/v1/usage?model={OR_DEEPSEEK}").get_json()
        assert usage["totals"]["requests"] == 1
        assert usage["totals"]["total_tokens"] == 1500
        assert usage["by_model"][0]["model_name"] == OR_DEEPSEEK
        assert usage["by_model"][0]["cost_usd"] == pytest.approx(0.0009)

        recent = client.get("/v1/usage/recent").get_json()["requests"][0]
        assert recent["provider_model"] == OR_DEEPSEEK

    def test_streaming_usage_recorded(self, client):
        with patch("app.services.llm_router.litellm.completion",
                   return_value=iter([_stream_chunk("Hi", finish_reason="stop")])):
            client.post("/v1/chat/completions", json={
                "model": OR_DEEPSEEK, "messages": USER_MESSAGES, "stream": True,
            }).get_data()
        usage = client.get(f"/v1/usage?model={OR_DEEPSEEK}").get_json()
        assert usage["totals"]["requests"] == 1
        assert usage["totals"]["error_requests"] == 0
