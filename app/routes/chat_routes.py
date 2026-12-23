"""Chat completion routes for LLM Gateway."""

import hashlib
import json
import re
import time
from typing import Optional

from flask import Blueprint, request, jsonify, Response, current_app, stream_with_context

from app.config.settings import get_gateway_settings
from app.middleware.auth_middleware import require_api_key_authentication
from app.services.metrics_service import metrics_service
from app.services.openrouter import ProviderNotConfiguredError


chat_blueprint = Blueprint("chat", __name__)

# Parameters we handle explicitly (not passed through as additional_params)
HANDLED_PARAMETERS = {
    "model", "messages", "temperature", "max_tokens", "stream"
}

# OpenAI-compatible parameters to pass through
PASSTHROUGH_PARAMETERS = {
    "response_format",      # JSON mode, structured outputs
    "tools",                # Function calling
    "tool_choice",          # Function calling control
    "top_p",                # Nucleus sampling
    "presence_penalty",     # Repetition control
    "frequency_penalty",    # Repetition control
    "stop",                 # Stop sequences
    "logprobs",             # Log probabilities
    "top_logprobs",         # Top log probabilities
    "n",                    # Number of completions
    "seed",                 # Reproducibility
    "user",                 # End-user tracking
    "logit_bias",           # Token biasing
    "parallel_tool_calls",  # Parallel function calls
    "reasoning_effort",     # Reasoning: low/medium/high
    "thinking",             # Anthropic extended thinking
    "stream_options",       # {"include_usage": true}: final usage chunk with cost_usd
}
REASONING_EFFORTS = {"low", "medium", "high"}
THINKING_TYPES = {"enabled", "disabled", "adaptive"}


# Provider (LiteLLM) error statuses passed through to the caller; any other
# provider status (401/403 = our key, 5xx, ...) becomes 502
UPSTREAM_ERROR_TYPES = {
    400: "invalid_request_error",
    402: "insufficient_quota",
    404: "not_found_error",
    413: "invalid_request_error",
    422: "invalid_request_error",
    429: "rate_limit_error",
}
_SECRET_PATTERN = re.compile(r"(sk-[A-Za-z0-9_\-]{8,}|Bearer\s+\S+)")


def _redact_secrets(message: str) -> str:
    """Strip configured keys and key-shaped strings from an error message."""
    settings = get_gateway_settings()
    secrets = [value for name, value in settings.model_dump().items() if name.endswith("_api_key")]
    for secret in secrets + settings.gateway_api_keys.split(","):
        if isinstance(secret, str) and len(secret.strip()) >= 8:
            message = message.replace(secret.strip(), "[redacted]")
    return _SECRET_PATTERN.sub("[redacted]", message)


def _get_api_key_hash() -> str:
    """Get hash of API key for logging."""
    auth_header = request.headers.get("Authorization", "")
    if auth_header.startswith("Bearer "):
        # sha256, not hash(): hash() is randomized per process
        return hashlib.sha256(auth_header[7:].encode("utf-8")).hexdigest()[:32]
    return "anonymous"


def _reasoning_parameter_error(params: dict) -> Optional[str]:
    """Check reasoning_effort, thinking and stream_options (trimmed to
    include_usage); the error message, or None when they are fine."""
    if "reasoning_effort" in params and params["reasoning_effort"] not in REASONING_EFFORTS:
        return f"reasoning_effort must be one of {sorted(REASONING_EFFORTS)}"
    if "thinking" in params:
        thinking, cap = params["thinking"], get_gateway_settings().max_thinking_budget_tokens
        if not isinstance(thinking, dict) or thinking.get("type") not in THINKING_TYPES:
            return f"thinking.type must be one of {sorted(THINKING_TYPES)}"
        budget = thinking.get("budget_tokens")
        if (thinking["type"] == "enabled" or budget is not None) and not (type(budget) is int and 0 < budget <= cap):
            return f"thinking.budget_tokens must be an integer from 1 to {cap}"
    if "stream_options" in params:
        if not isinstance(params["stream_options"], dict):
            return "stream_options must be an object"
        params["stream_options"] = {"include_usage": params["stream_options"].get("include_usage") is True}
    return None


def _extract_additional_parameters(request_payload: dict) -> dict:
    """Extract additional OpenAI-compatible parameters from request."""
    additional_params = {}
    
    for param_name in PASSTHROUGH_PARAMETERS:
        if param_name in request_payload:
            additional_params[param_name] = request_payload[param_name]
    
    return additional_params


@chat_blueprint.route("/chat/completions", methods=["POST"])
@require_api_key_authentication
def create_chat_completion():
    """
    Create a chat completion using the specified model.
    
    OpenAI-compatible endpoint that routes to various LLM providers.
    
    Request Body:
        model: str - Model name from config (optional, uses default)
        messages: list - List of message objects with 'role' and 'content'
        temperature: float - Sampling temperature (optional; provider default if omitted)
        max_tokens: int - Maximum tokens to generate (optional)
        stream: bool - Whether to stream the response (default: false)
        
        Additional supported parameters:
        response_format: dict - Output format (e.g., {"type": "json_object"})
        tools: list - Function definitions for function calling
        tool_choice: str/dict - Control function calling behavior
        top_p: float - Nucleus sampling parameter
        presence_penalty: float - Presence penalty (-2.0 to 2.0)
        frequency_penalty: float - Frequency penalty (-2.0 to 2.0)
        stop: str/list - Stop sequences
        seed: int - Random seed for reproducibility
    """
    request_start_time = time.time()
    model_name = None
    
    try:
        request_payload = request.get_json(silent=True)

        if not isinstance(request_payload, dict) or not request_payload:
            return jsonify({
                "error": {
                    "message": "Request body must be a JSON object",
                    "type": "invalid_request_error",
                    "code": "missing_body"
                }
            }), 400
        
        messages_list = request_payload.get("messages")
        if not messages_list:
            return jsonify({
                "error": {
                    "message": "messages field is required",
                    "type": "invalid_request_error",
                    "code": "missing_messages"
                }
            }), 400
        
        # Core parameters
        model_name = request_payload.get("model")
        temperature_value = request_payload.get("temperature")
        max_tokens_value = request_payload.get("max_tokens")
        stream_enabled = request_payload.get("stream", False)
        
        # Extract additional parameters (response_format, tools, etc.)
        additional_params = _extract_additional_parameters(request_payload)
        parameter_error = _reasoning_parameter_error(additional_params)
        if parameter_error is not None:
            return jsonify({
                "error": {
                    "message": parameter_error,
                    "type": "invalid_request_error",
                    "code": "invalid_parameter"
                }
            }), 400
        
        # Get services from app context
        llm_router_service = current_app.llm_router
        usage_tracker_service = current_app.usage_tracker

        # Validate the model before any response starts, so streaming
        # requests get a 400 instead of a 200 that breaks mid-stream
        model_error_message, unconfigured = None, False
        if model_name is not None and not isinstance(model_name, str):
            model_error_message = "model must be a string"
        else:
            try:
                llm_router_service._resolve_model_identifier(model_name)
            except ValueError as unknown_model_error:
                model_error_message = str(unknown_model_error)
                unconfigured = isinstance(unknown_model_error, ProviderNotConfiguredError)
        if model_error_message is not None:
            model_error_status = 503 if unconfigured else 400
            _log_error_request(
                usage_tracker_service,
                str(model_name),
                model_error_status,
                model_error_message,
                request_start_time
            )
            return jsonify({
                "error": {
                    "message": model_error_message,
                    "type": "service_unavailable_error" if unconfigured else "invalid_request_error",
                    "code": "provider_not_configured" if unconfigured else "invalid_model"
                }
            }), model_error_status

        # Track active requests
        effective_model = model_name or llm_router_service.default_model_name
        metrics_service.increment_active_requests(effective_model)
        
        try:
            if stream_enabled:
                return _handle_streaming_response(
                    llm_router_service,
                    usage_tracker_service,
                    messages_list,
                    model_name,
                    temperature_value,
                    max_tokens_value,
                    request_start_time,
                    additional_params
                )
            
            # Non-streaming response
            completion_response = llm_router_service.generate_chat_completion(
                messages=messages_list,
                model=model_name,
                temperature=temperature_value,
                max_tokens=max_tokens_value,
                stream=False,
                **additional_params
            )
            
            # Log the request
            _log_successful_request(
                usage_tracker_service,
                completion_response,
                effective_model,
                request_start_time
            )
            
            return jsonify(completion_response)
        
        finally:
            metrics_service.decrement_active_requests(effective_model)
    
    except ValueError as validation_error:
        _log_error_request(
            current_app.usage_tracker,
            model_name,
            400,
            str(validation_error),
            request_start_time
        )
        return jsonify({
            "error": {
                "message": str(validation_error),
                "type": "invalid_request_error",
                "code": "invalid_model"
            }
        }), 400
    
    except Exception as unexpected_error:
        # LiteLLM errors carry the provider's HTTP status; others are gateway bugs
        error_status = getattr(unexpected_error, "status_code", None)
        error_message = _redact_secrets(str(unexpected_error))
        if type(error_status) is not int:
            error_status, error_type, error_code = 500, "server_error", "internal_error"
            error_message = f"Internal server error: {error_message}"
        else:
            error_status = error_status if error_status in UPSTREAM_ERROR_TYPES else 502
            error_type = UPSTREAM_ERROR_TYPES.get(error_status, "upstream_error")
            error_code = "provider_error"
        _log_error_request(
            current_app.usage_tracker,
            model_name,
            error_status,
            error_message,
            request_start_time
        )
        return jsonify({
            "error": {"message": error_message, "type": error_type, "code": error_code}
        }), error_status


def _log_successful_request(
    usage_tracker_service,
    completion_response: dict,
    model_name: str,
    request_start_time: float
):
    """Log a successful request to usage tracker and metrics."""
    usage_data = completion_response.get("usage", {})
    gateway_metadata = completion_response.get("gateway_metadata", {})
    
    latency_seconds = time.time() - request_start_time
    latency_ms = int(latency_seconds * 1000)
    
    # Log to usage tracker
    usage_tracker_service.log_request(
        model_name=model_name,
        prompt_tokens=usage_data.get("prompt_tokens", 0),
        completion_tokens=usage_data.get("completion_tokens", 0),
        total_tokens=usage_data.get("total_tokens", 0),
        cost_usd=usage_data.get("cost_usd"),
        latency_ms=latency_ms,
        status_code=200,
        cached=gateway_metadata.get("cached", False),
        api_key_hash=_get_api_key_hash(),
        provider_model=gateway_metadata.get("provider_model")
    )
    
    # Record metrics
    metrics_service.record_request(
        model_name=model_name,
        status="success",
        cached=gateway_metadata.get("cached", False),
        latency_seconds=latency_seconds,
        prompt_tokens=usage_data.get("prompt_tokens", 0),
        completion_tokens=usage_data.get("completion_tokens", 0),
        cost_usd=usage_data.get("cost_usd")
    )


def _log_error_request(
    usage_tracker_service,
    model_name: str,
    status_code: int,
    error_message: str,
    request_start_time: float
):
    """Log a failed request."""
    latency_seconds = time.time() - request_start_time
    latency_ms = int(latency_seconds * 1000)
    
    usage_tracker_service.log_request(
        model_name=model_name or "unknown",
        latency_ms=latency_ms,
        status_code=status_code,
        api_key_hash=_get_api_key_hash(),
        error_message=error_message
    )
    
    metrics_service.record_request(
        model_name=model_name or "unknown",
        status="error",
        cached=False,
        latency_seconds=latency_seconds,
        prompt_tokens=0,
        completion_tokens=0,
        cost_usd=None
    )


def _handle_streaming_response(
    llm_router_service,
    usage_tracker_service,
    messages_list: list,
    model_name: str,
    temperature_value,
    max_tokens_value: int,
    request_start_time: float,
    additional_params=None
) -> Response:
    """Handle streaming response using Server-Sent Events."""
    
    effective_model = model_name or llm_router_service.default_model_name
    additional_params = additional_params or {}
    # Usage is always requested (for logging); the client sees it only if asked
    send_usage = additional_params.get("stream_options", {}).get("include_usage", False)

    # Opened (up to the first chunk) before the response starts, so a
    # provider error there gets a real HTTP status instead of a 200
    stream_generator = llm_router_service.generate_chat_completion(
        messages=messages_list,
        model=model_name,
        temperature=temperature_value,
        max_tokens=max_tokens_value,
        stream=True,
        **additional_params
    )
    
    def generate_sse_stream():
        """Generator for SSE streaming."""
        total_completion_tokens = 0
        usage_data = {}  # the provider's, from the final usage chunk
        
        try:
            for chunk_data in stream_generator:
                usage_data = chunk_data.get("usage") or usage_data
                if "usage" in chunk_data and not send_usage:
                    chunk_data = {key: value for key, value in chunk_data.items() if key != "usage"}
                    if not any(c["delta"] or c["finish_reason"] for c in chunk_data["choices"]):
                        continue
                # Count tokens (approximate for streaming)
                content = (chunk_data["choices"] or [{}])[0].get("delta", {}).get("content", "")
                if content:
                    total_completion_tokens += len(content.split()) // 4 + 1
                
                sse_formatted_data = f"data: {json.dumps(chunk_data)}\n\n"
                yield sse_formatted_data
            
            # Send done signal
            yield "data: [DONE]\n\n"
            
            # Log streaming request (approximate tokens)
            latency_seconds = time.time() - request_start_time
            prompt_tokens = usage_data.get("prompt_tokens", 0)
            total_completion_tokens = usage_data.get("completion_tokens", total_completion_tokens)
            usage_tracker_service.log_request(
                model_name=effective_model,
                prompt_tokens=prompt_tokens,
                completion_tokens=total_completion_tokens,
                total_tokens=prompt_tokens + total_completion_tokens,
                cost_usd=usage_data.get("cost_usd"),
                latency_ms=int(latency_seconds * 1000),
                status_code=200,
                api_key_hash=_get_api_key_hash()
            )
            
            metrics_service.record_request(
                model_name=effective_model,
                status="success",
                cached=False,
                latency_seconds=latency_seconds,
                prompt_tokens=prompt_tokens,
                completion_tokens=total_completion_tokens,
                cost_usd=usage_data.get("cost_usd")
            )
        
        except Exception as stream_error:
            error_payload = {
                "error": {
                    "message": _redact_secrets(str(stream_error)),
                    "type": "stream_error"
                }
            }
            yield f"data: {json.dumps(error_payload)}\n\n"
            
            # Log error
            _log_error_request(
                usage_tracker_service,
                effective_model,
                500,
                str(stream_error),
                request_start_time
            )
        
        finally:
            metrics_service.decrement_active_requests(effective_model)
    
    return Response(
        stream_with_context(generate_sse_stream()),
        mimetype="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no"
        }
    )
