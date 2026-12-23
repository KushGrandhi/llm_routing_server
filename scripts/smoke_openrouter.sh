#!/usr/bin/env bash
# Live check of the OpenRouter passthrough on a deployed gateway (run after deploy).
# Usage: GATEWAY_KEY=<gateway key> scripts/smoke_openrouter.sh https://llm.kgai.pro
# Optional env: OPENROUTER_SMOKE_MODEL (an openrouter/ id; default: the first listed of a few cheap ones)
# Costs a fraction of a cent: one chat call with max_tokens=5.
set -euo pipefail
base_url="${1:?usage: smoke_openrouter.sh <base-url>}"
gateway_key="${GATEWAY_KEY:?set GATEWAY_KEY to a gateway API key}"
auth_header="Authorization: Bearer ${gateway_key}"

models_body=$(curl -sS --fail-with-body -H "$auth_header" "$base_url/v1/models") \
  || { echo "FAIL /v1/models: $models_body"; exit 1; }

smoke_model=$(printf '%s' "$models_body" | OPENROUTER_SMOKE_MODEL="${OPENROUTER_SMOKE_MODEL:-}" python3 -c '
import json, os, sys
ids = [m["id"] for m in json.load(sys.stdin).get("data", [])]
or_ids = [i for i in ids if i.startswith("openrouter/")]
if not or_ids:
    sys.exit("FAIL /v1/models lists no openrouter/ ids (OPENROUTER_API_KEY unset, or catalog fetch failing)")
print(f"{len(or_ids)} openrouter/ models listed", file=sys.stderr)
wanted = os.environ.get("OPENROUTER_SMOKE_MODEL")
candidates = [wanted] if wanted else [
    "openrouter/openai/gpt-4o-mini",
    "openrouter/meta-llama/llama-3.1-8b-instruct",
    "openrouter/deepseek/deepseek-chat",
]
for candidate in candidates:
    if candidate in or_ids:
        print(candidate)
        sys.exit(0)
sys.exit(f"FAIL none of {candidates} is listed; set OPENROUTER_SMOKE_MODEL")
')
echo "chat via $smoke_model"

chat_body=$(curl -sS -w '\n%{http_code}' -H "$auth_header" -H "Content-Type: application/json" \
  -d "{\"model\":\"$smoke_model\",\"messages\":[{\"role\":\"user\",\"content\":\"Reply with: pong\"}],\"max_tokens\":5}" \
  "$base_url/v1/chat/completions")
chat_code="${chat_body##*$'\n'}"
chat_json="${chat_body%$'\n'*}"
[[ "$chat_code" == "200" ]] || { echo "FAIL chat $chat_code: $chat_json"; exit 1; }
printf '%s' "$chat_json" | python3 -c '
import json, sys
body = json.load(sys.stdin)
print("reply:", repr(body["choices"][0]["message"]["content"]), "usage:", body.get("usage"))
'
echo "OK"
