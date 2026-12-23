# LLM Gateway

A unified API for accessing multiple LLM providers (OpenAI, Claude, Gemini, Groq, and more) through a single, OpenAI-compatible interface.

## 🚀 Two Ways to Use

### Option 1: Use Our Hosted API

Get instant access without any setup:

```python
from openai import OpenAI

client = OpenAI(
    base_url="https://llm.kgai.pro/v1",  # Our hosted endpoint
    api_key="your-api-key"                     # Get yours at llmgateway.io
)

response = client.chat.completions.create(
    model="gpt-4o",  # or "claude-sonnet", "gemini-flash", etc.
    messages=[{"role": "user", "content": "Hello!"}]
)

print(response.choices[0].message.content)
```

**Benefits:**
- ✅ No infrastructure to manage
- ✅ Access to all major LLM providers
- ✅ Pay-as-you-go pricing
- ✅ Built-in caching saves you money
- ✅ Automatic fallbacks for reliability

[**Get Your API Key →**](https://kgai.pro)

---

### Option 2: Self-Host

Run your own gateway for full control:

```bash
# Clone the repository
git clone https://github.com/yourusername/llm-gateway.git
cd llm-gateway

# Configure your provider API keys
cp env.example .env
# Edit .env with your OpenAI, Anthropic, etc. keys

# Run with Docker
docker-compose up -d

# Or run locally
pip install -r requirements.txt
python run.py
```

Your gateway is now running at `http://localhost:5000`

#### Deploy on a server with TLS

`deploy/` runs the gateway, Redis, and Caddy (automatic HTTPS) on one host:

```bash
cp deploy/.env.example deploy/.env   # set DOMAIN, GATEWAY_API_KEYS, provider keys
docker compose -f deploy/docker-compose.yml up -d --build
```

Caddy serves `llm.<DOMAIN>`, so point an A record for `llm.<DOMAIN>` at the server first; ports 80 and 443 must be open. Check it with:

```bash
GATEWAY_KEY=<key> SMOKE_MODEL=<model> scripts/smoke.sh https://llm.<DOMAIN>
```

---

## 📖 Quick Start

### Basic Usage

```python
from openai import OpenAI

# Point to your gateway (hosted or self-hosted)
client = OpenAI(
    base_url="http://localhost:5000/v1",
    api_key="your-gateway-key"
)

# Use any supported model
response = client.chat.completions.create(
    model="gpt-4o",
    messages=[
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "What is the capital of France?"}
    ],
    temperature=0.7
)

print(response.choices[0].message.content)
```

### Streaming

```python
stream = client.chat.completions.create(
    model="claude-sonnet",
    messages=[{"role": "user", "content": "Write a haiku about coding"}],
    stream=True
)

for chunk in stream:
    if chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="")
```

### JavaScript/TypeScript

```typescript
import OpenAI from 'openai';

const client = new OpenAI({
  baseURL: 'http://localhost:5000/v1',
  apiKey: 'your-gateway-key'
});

const response = await client.chat.completions.create({
  model: 'gemini-flash',
  messages: [{ role: 'user', content: 'Hello!' }]
});

console.log(response.choices[0].message.content);
```

### cURL

```bash
curl http://localhost:5000/v1/chat/completions \
  -H "Authorization: Bearer your-gateway-key" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "gpt-4o",
    "messages": [{"role": "user", "content": "Hello!"}]
  }'
```

### Embeddings

`POST /v1/embeddings` takes the OpenAI request shape. Use any model declared with
`mode: embedding` in `config/models.yaml` (`GET /v1/models` shows each model's `mode`):

```python
from openai import OpenAI

client = OpenAI(base_url="https://llm.kgai.pro/v1", api_key="your-gateway-key")

result = client.embeddings.create(
    model="qwen3-embedding",          # open weights, self-hosted (or "text-embedding-3-small", "gemini-embedding")
    input=["first document", "second document"],
)
vectors = [item.embedding for item in result.data]
print(len(vectors), len(vectors[0]), result.usage.prompt_tokens)
```

`input` can be a string, a list of strings, or token id lists (at most 2048 items).
Optional: `dimensions` (if the model supports it), `encoding_format` (`float` or
`base64`, default `float`; the openai client handles this for you), `user`.

```bash
curl https://llm.kgai.pro/v1/embeddings \
  -H "Authorization: Bearer your-gateway-key" \
  -H "Content-Type: application/json" \
  -d '{"model": "qwen3-embedding", "input": "Hello!"}'
```

Embedding requests share chat's auth, rate limits, usage log (`/v1/usage`) and metrics.
They never fall back to another model, because vectors from different models can't be compared.

---

## 🤖 Available Models

| Model | Provider | Best For |
|-------|----------|----------|
| `gpt-4o` | OpenAI | General purpose, high quality |
| `gpt-4o-mini` | OpenAI | Fast, cost-effective |
| `claude-sonnet` | Anthropic | Long context, coding |
| `claude-haiku` | Anthropic | Fast, lightweight |
| `gemini-flash` | Google | Very fast, free tier |
| `gemini-pro` | Google | High quality, long context |
| `llama-groq` | Groq | Ultra-fast inference |
| `reliable-gpt` | Multi | GPT-4o with auto-fallbacks |
| `reliable-fast` | Multi | Fast model with fallbacks |
| `text-embedding-3-small` | OpenAI | Embeddings |
| `gemini-embedding` | Google | Embeddings |
| `qwen3-embedding`, `bge-m3` | Self-hosted (Ollama, vLLM, TEI, ...) | Open-weight embeddings |
| `openrouter/<vendor>/<model>` | OpenRouter | Any OpenRouter chat model, no config needed |

### OpenRouter models

With `OPENROUTER_API_KEY` set, any OpenRouter chat model works as `openrouter/<OpenRouter id>` (e.g. `openrouter/deepseek/deepseek-chat`) without a registry entry; a registry entry with the same name wins. Without the key such requests get `503 provider_not_configured`.

- No fallbacks, no response cache, no retries (each attempt may be billed). Timeout `OPENROUTER_TIMEOUT_SECONDS` (default 110); keep it below `GUNICORN_TIMEOUT` (a startup warning says so).
- `GET /v1/models` appends OpenRouter's catalog, each entry with an `openrouter` field (name, context_length, pricing, modalities, max_completion_tokens, supported_parameters). Cached for an hour per worker and refreshed in the background (the old copy is served meanwhile); the first fetch waits at most 15 s; a failed fetch is retried after 60 s, and only registry models are listed until then.
- Ids not in the catalog get 400 while it is available. `OPENROUTER_MODEL_ALLOW` (globs such as `deepseek/*,*:free`; empty = all) limits listing and chat. The paid `:online`, `:nitro` and `:floor` variants need a pattern naming them (e.g. `*:online`).
- Usage and cost are recorded under the `openrouter/...` id (cost from the catalog's prices when LiteLLM has none; none for variable prices).
- Provider errors keep their status for every model: 400, 402, 404, 413, 422, 429 pass through (keys stripped from messages), other provider failures return 502, also for streams failing before the first chunk.

---

## ✨ Features

### Unified API
One interface for all providers. Switch models by changing a single string.

### Automatic Fallbacks
Configure backup models. If GPT-4o fails, automatically try Claude, then Gemini.

### Response Caching
Identical prompts return cached responses instantly—saves time and money.

### Cost Tracking
Every response includes cost estimation:
```json
{
  "usage": {
    "prompt_tokens": 50,
    "completion_tokens": 100,
    "cost_usd": 0.00045
  }
}
```

### Rate Limiting
Built-in protection against runaway costs and abuse.

### OpenAI Compatible
Works with any OpenAI SDK—Python, JavaScript, Go, Rust, or raw HTTP.

---

## 📚 API Reference

### Chat Completions

```
POST /v1/chat/completions
```

| Parameter | Type | Required | Description |
|-----------|------|----------|-------------|
| `model` | string | Yes | Model name (e.g., "gpt-4o") |
| `messages` | array | Yes | Conversation messages |
| `temperature` | float | No | Randomness (0-2, default: 0.7) |
| `max_tokens` | int | No | Max response length |
| `stream` | bool | No | Enable streaming (default: false) |
| `stream_options` | object | No | Only `include_usage` is kept. `{"include_usage": true}`: the stream ends with a chunk carrying `usage` (with `cost_usd`) |
| `reasoning_effort` | string | No | `low` / `medium` / `high`. Sent to OpenRouter as `reasoning.effort`, and to models with `adaptive_thinking: true` as adaptive thinking with `output_config.effort` |
| `thinking` | object | No | Anthropic only (dropped for other providers, fallbacks included). `type` is `enabled` (with `budget_tokens` up to `MAX_THINKING_BUDGET_TOKENS`, default 64000), `disabled` or `adaptive` |

Models with `adaptive_thinking: true` (Claude 5.5, which rejects `budget_tokens`) always get adaptive thinking: `reasoning_effort` becomes `output_config.effort`, and `thinking.budget_tokens` becomes an effort band (up to 4096 `low`, up to 16384 `medium`, above `high`). **Effort is capped at `high`**; `xhigh` and `max` can't be requested. `thinking: {"type": "disabled"}` omits `thinking`, so the model runs at its default. Unless the client sets `thinking.display`, it is `summarized`, so `reasoning_content` and `thinking_blocks` aren't empty.

Reasoning comes back as `reasoning_content` (and, for Anthropic, signed `thinking_blocks`) on the message, or on stream deltas. In tool loops, send `thinking_blocks` back on the assistant message; Anthropic requires them.

The gateway asks Anthropic, OpenAI, OpenRouter and Gemini/Vertex for streamed usage on every stream (other providers, e.g. `custom_openai` servers, only with `stream_usage: true` in their model config), so streams are logged with real tokens and cost; the usage chunk reaches the client only with `include_usage`.

**A missing `cost_usd` or a `null` pricing means the price is unknown, never that the request was free.** Cost comes from the provider's reported cost (OpenRouter), then the model's `pricing` override in the config, then OpenRouter's catalog, then LiteLLM's bundled price map (`LITELLM_LOCAL_MODEL_COST_MAP=True`, set in the Dockerfile: no fetch at startup).

`pricing` override in `config/models.yaml`, USD per million tokens: `prompt`, `completion`, optional `cache_read` (default `prompt`), `cache_write` (default 1.25x `prompt`), and a long-context tier `long_context_threshold` (prompt tokens, cache included), `long_prompt`, `long_completion`.

### Embeddings

```
POST /v1/embeddings
```

| Parameter | Type | Required | Description |
|-----------|------|----------|-------------|
| `model` | string | Yes | An embedding model name from config |
| `input` | string / array | Yes | Text, list of texts, or token id list(s) |
| `dimensions` | int | No | Output size, if the model supports it |
| `encoding_format` | string | No | `float` (default) or `base64` |
| `user` | string | No | End-user id passed to the provider |

### List Models

```
GET /v1/models
```

Returns all available models with their configurations (plus OpenRouter's catalog when enabled). Each has `pricing` in USD per token (`{prompt, completion}`, plus `cache_read`, `cache_write` and the long-context tier when the config sets them; `long_context_threshold` is in tokens), from the config, OpenRouter's catalog or LiteLLM; `null` means unknown, never free. `GET /v1/models/<id>` works for ids with slashes.

### Health Check

```
GET /health
```

Returns gateway status.

---

## 🔧 Self-Hosting Configuration

### Environment Variables

Create a `.env` file:

```bash
# Your provider API keys
OPENAI_API_KEY=sk-...
ANTHROPIC_API_KEY=sk-ant-...
GEMINI_API_KEY=...
GROQ_API_KEY=gsk_...
OPENROUTER_API_KEY=sk-or-...        # optional: OpenRouter models as openrouter/<id>

# Gateway authentication (for your apps/customers)
GATEWAY_API_KEYS=key1,key2,key3

# Optional features
CACHE_ENABLED=true
RATE_LIMIT_ENABLED=true
```

### Model Configuration

Edit `config/models.yaml` to customize available models:

```yaml
models:
  - name: "my-gpt"
    provider: "openai"
    model_id: "gpt-4o"
    fallbacks: ["claude-sonnet", "gemini-pro"]
    timeout_seconds: 60
    cache_enabled: true

  - name: "claude-haiku"
    provider: "anthropic"
    model_id: "anthropic/claude-haiku-5-5"
    # Params this model rejects; stripped even if a client sends them
    unsupported_params: ["temperature"]

  # Embedding models: same keys plus `mode: embedding`
  - name: "my-embedder"
    mode: "embedding"
    provider: "openai"
    model_id: "text-embedding-3-small"   # or "gemini/gemini-embedding-001", "voyage/voyage-3", ...

  - name: "open-embedder"                # any OpenAI-compatible server
    mode: "embedding"
    provider: "custom_openai"
    model_id: "bge-m3"
    api_base: "http://localhost:11434/v1"

default_model: "my-gpt"
```

Hot-reload without restart:
```bash
curl -X POST http://localhost:5000/v1/models/reload
```

---

## 🆘 Support

- **Website:** [kgai.pro](https://kgai.pro)
- **Issues:** [GitHub Issues](https://github.com/kushgrandhi/llm_routing_server/issues)

---

## 📄 License

MIT License - use it however you want.

