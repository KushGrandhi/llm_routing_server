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
| `openrouter/<vendor>/<model>` | OpenRouter | Any model on OpenRouter, no config needed |

### OpenRouter models

With `OPENROUTER_API_KEY` set, every chat model on [OpenRouter](https://openrouter.ai/models) works through the gateway as `openrouter/<OpenRouter id>`, without a registry entry:

```python
client.chat.completions.create(
    model="openrouter/deepseek/deepseek-chat",   # or "openrouter/anthropic/claude-sonnet-4.5", ...
    messages=[{"role": "user", "content": "Hello!"}],
)
```

- Streaming and tool calls work as with any other model. There are no fallbacks (you get the model you asked for), no response cache and no retries (each attempt may be billed).
- Each request has `OPENROUTER_TIMEOUT_SECONDS` (default 110). Keep it below `GUNICORN_TIMEOUT` (anchor: 300).
- `GET /v1/models` appends OpenRouter's catalog as `openrouter/...` entries with an extra `openrouter` field (`name`, `context_length`, `pricing`, modalities, `max_completion_tokens`, `supported_parameters`) for model pickers. The catalog is fetched on first use (a request waits at most 15 s for that first fetch) and cached for an hour per worker; after that it is refreshed in the background while the old copy keeps being served. If OpenRouter can't be reached, the registry models are still listed (a failed fetch is retried after 60 s).
- Ids OpenRouter doesn't list are rejected with 400 while the catalog is available. When it is down, unlisted ids pass through to OpenRouter, which decides. Embeddings are not available through OpenRouter.
- `OPENROUTER_MODEL_ALLOW` (optional, comma-separated globs such as `deepseek/*,anthropic/*,*:free`) limits which ids are listed and allowed; empty means all. The `:online`, `:nitro` and `:floor` variants (web search, provider sorting) are refused unless a pattern names them, e.g. `*:online`.
- Without `OPENROUTER_API_KEY`, `openrouter/...` requests get `503 provider_not_configured` and nothing else changes.
- A registry model whose `name` starts with `openrouter/` takes precedence over the passthrough.
- Usage, cost (from OpenRouter's prices when LiteLLM has none; none for variable-priced models such as `openrouter/openrouter/auto`) and metrics are recorded under the `openrouter/...` id. Streaming requests, for every model, record approximate completion tokens and no cost.
- Provider errors keep their status for every model: 400, 402 (no credits), 404, 413, 422 and 429 are passed through with the provider's message (keys stripped); other provider failures return 502. Streaming requests get these too when the error comes before the first chunk. 500 means a gateway bug.

Check a deployment with `GATEWAY_KEY=<key> scripts/smoke_openrouter.sh https://llm.<DOMAIN>` (lists models, then one tiny chat call; `OPENROUTER_SMOKE_MODEL` picks the model).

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

Returns all available models with their configurations, plus OpenRouter's catalog as `openrouter/...` entries when `OPENROUTER_API_KEY` is set. `GET /v1/models/<id>` returns one model (ids may contain slashes).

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
OPENROUTER_API_KEY=sk-or-...        # optional: every OpenRouter model as openrouter/<id>
OPENROUTER_MODEL_ALLOW=             # optional globs, e.g. deepseek/*,anthropic/*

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

