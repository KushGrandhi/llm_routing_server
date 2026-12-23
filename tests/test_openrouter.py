"""OpenRouter passthrough, through the HTTP API. No network: httpx.get
(catalog) and litellm.completion are mocked."""

import threading
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import httpx
import litellm
import pytest

from app import create_flask_application

DEEPSEEK = "openrouter/deepseek/deepseek-chat"
CATALOG = {"data": [
    {"id": "deepseek/deepseek-chat", "name": "DeepSeek V3", "context_length": 163840,
     "pricing": {"prompt": "0.000001", "completion": "0.000002"},
     "architecture": {"input_modalities": ["text"]}, "supported_parameters": ["tools"]},
    {"id": "meta-llama/llama-3.3-70b-instruct:free", "name": "Llama (free)",
     "pricing": {"prompt": "0", "completion": "0"}},
    {"id": "openrouter/auto", "name": "Auto", "pricing": {"prompt": "-1", "completion": "-1"}},
]}


def _catalog(status=200):
    return httpx.Response(status, json=CATALOG, request=httpx.Request("GET", "https://x"))


@pytest.fixture
def catalog_get():
    with patch("app.services.openrouter.httpx.get", return_value=_catalog()) as get:
        yield get


@pytest.fixture
def make_app(monkeypatch, catalog_get):
    def make(**settings):
        flask_app = create_flask_application()
        gateway_settings = flask_app.llm_router.gateway_settings
        for name, value in {"openrouter_api_key": "sk-or-secretkey123", **settings}.items():
            monkeypatch.setattr(gateway_settings, name, value)
        flask_app.usage_tracker.log_request = MagicMock()
        return flask_app
    return make


@pytest.fixture
def client(make_app):
    return make_app().test_client()


def _reply():
    return litellm.ModelResponse(
        id="c1", choices=[{"index": 0, "finish_reason": "stop",
                           "message": {"role": "assistant", "content": "hello"}}],
        usage={"prompt_tokens": 1000, "completion_tokens": 500, "total_tokens": 1500})


def _chunk(content):
    delta = SimpleNamespace(content=content, role=None, tool_calls=None)
    return SimpleNamespace(id="c1", choices=[SimpleNamespace(delta=delta, finish_reason=None)])


def _chat(client, model=DEEPSEEK, **body):
    return client.post("/v1/chat/completions",
                       json={"model": model, "messages": [{"role": "user", "content": "hi"}], **body})


def _ids(client):
    return [m["id"] for m in client.get("/v1/models").get_json()["data"]]


def test_models_lists_registry_and_catalog_cached(client, catalog_get):
    models = {m["id"]: m for m in client.get("/v1/models").get_json()["data"]}
    assert any(not i.startswith("openrouter/") for i in models)
    entry = models[DEEPSEEK]
    assert entry["provider"] == "openrouter" and entry["mode"] == "chat"
    assert entry["openrouter"]["context_length"] == 163840
    assert entry["openrouter"]["pricing"]["prompt"] == "0.000001"
    assert entry["openrouter"]["input_modalities"] == ["text"]
    assert client.get(f"/v1/models/{DEEPSEEK}").get_json()["id"] == DEEPSEEK
    _ids(client)
    assert catalog_get.call_count == 1
    assert catalog_get.call_args.kwargs["timeout"].read == 10


def test_models_without_key_or_with_failing_catalog(make_app, catalog_get):
    assert not any(i.startswith("openrouter/") for i in _ids(make_app(openrouter_api_key=None).test_client()))
    assert catalog_get.call_count == 0
    catalog_get.return_value = _catalog(503)
    client = make_app().test_client()
    assert not any(i.startswith("openrouter/") for i in _ids(client))
    _ids(client)
    assert catalog_get.call_count == 1  # 60 s back-off
    with patch("litellm.completion", return_value=_reply()):  # OpenRouter decides
        assert _chat(client, "openrouter/unknown/model").status_code == 200


def test_stale_catalog_served_while_one_refresh_runs(make_app, catalog_get):
    flask_app = make_app()
    client = flask_app.test_client()
    _ids(client)
    started, release = threading.Event(), threading.Event()
    catalog_get.side_effect = lambda *a, **k: started.set() or release.wait(5) and _catalog()
    flask_app.llm_router.openrouter_catalog._next_fetch_at = 0  # expire
    assert DEEPSEEK in _ids(client) and DEEPSEEK in _ids(client)
    assert started.wait(5) and catalog_get.call_count == 2  # one refresh only
    release.set()


def test_allow_list_limits_listing_and_chat(make_app):
    client = make_app(openrouter_model_allow="deepseek/*").test_client()
    assert [i for i in _ids(client) if i.startswith("openrouter/")] == [DEEPSEEK]
    assert _chat(client, "openrouter/openrouter/auto").status_code == 400


@pytest.mark.parametrize("allow, model, allowed", [
    ("", f"{DEEPSEEK}:online", False),
    ("*", f"{DEEPSEEK}:nitro", False),
    ("*:online", f"{DEEPSEEK}:online", True),
    ("", "openrouter/meta-llama/llama-3.3-70b-instruct:free", True),
    ("", "openrouter/unknown/model", False),
    ("", "openrouter/", False),
])
def test_chat_id_validation(make_app, allow, model, allowed):
    client = make_app(openrouter_model_allow=allow).test_client()
    with patch("litellm.completion", return_value=_reply()) as completion:
        assert _chat(client, model).status_code == (200 if allowed else 400)
    assert completion.called == allowed


def test_passthrough_kwargs_and_usage_cost(make_app):
    flask_app = make_app()
    with patch("litellm.completion", return_value=_reply()) as completion:
        response = _chat(flask_app.test_client(), api_base="http://evil", api_key="x",
                         base_url="http://evil", custom_llm_provider="openai")
    assert response.status_code == 200
    kwargs = completion.call_args.kwargs
    assert kwargs["model"] == DEEPSEEK and kwargs["api_key"] == "sk-or-secretkey123"
    assert kwargs["num_retries"] == 0 and kwargs["timeout"] == 110
    assert not {"api_base", "base_url", "custom_llm_provider", "fallbacks", "cache"} & kwargs.keys()
    assert response.get_json()["usage"]["cost_usd"] == 0.002
    logged = flask_app.usage_tracker.log_request.call_args.kwargs
    assert logged["model_name"] == DEEPSEEK and logged["cost_usd"] == 0.002


def test_negative_price_means_no_cost(client):
    with patch("litellm.completion", return_value=_reply()):
        assert "cost_usd" not in _chat(client, "openrouter/openrouter/auto").get_json()["usage"]


def test_streaming(client):
    with patch("litellm.completion", return_value=iter([_chunk("hel"), _chunk("lo")])) as completion:
        body = _chat(client, stream=True).get_data(as_text=True)
    assert '"content": "hel"' in body and body.endswith("data: [DONE]\n\n")
    assert completion.call_args.kwargs["num_retries"] == 0


def test_without_key_503_and_embeddings_rejected(make_app):
    client = make_app(openrouter_api_key=None).test_client()
    response = _chat(client)
    assert response.status_code == 503
    assert response.get_json()["error"]["code"] == "provider_not_configured"
    client = make_app().test_client()
    assert client.post("/v1/embeddings", json={"model": DEEPSEEK, "input": "x"}).status_code == 400


def _litellm_error(cls, **extra):
    return cls(message="boom sk-or-secretkey123", llm_provider="openrouter", model=DEEPSEEK, **extra)


@pytest.mark.parametrize("error, status", [
    (_litellm_error(litellm.BadRequestError), 400),
    (_litellm_error(litellm.NotFoundError), 404),
    (_litellm_error(litellm.RateLimitError), 429),
    (_litellm_error(litellm.AuthenticationError), 502),
    (_litellm_error(litellm.ServiceUnavailableError), 502),
    (RuntimeError("gateway bug"), 500),
])
@pytest.mark.parametrize("stream", [False, True])
def test_upstream_error_mapping(client, error, status, stream):
    with patch("litellm.completion", side_effect=error):
        response = _chat(client, "gemini-flash" if status == 404 else DEEPSEEK, stream=stream)
    assert response.status_code == status
    assert "secretkey123" not in response.get_data(as_text=True)


def test_mid_stream_error_is_redacted(client):
    def chunks():
        yield _chunk("hi")
        raise RuntimeError("upstream died, key sk-or-secretkey123")
    with patch("litellm.completion", return_value=chunks()):
        body = _chat(client, stream=True).get_data(as_text=True)
    assert "stream_error" in body and "secretkey123" not in body


def test_startup_warns_when_timeout_not_below_gunicorn(monkeypatch, caplog):
    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    monkeypatch.setenv("GUNICORN_TIMEOUT", "100")
    from app.config.settings import get_gateway_settings
    get_gateway_settings.cache_clear()
    try:
        create_flask_application()
    finally:
        get_gateway_settings.cache_clear()
    assert "GUNICORN_TIMEOUT" in caplog.text
