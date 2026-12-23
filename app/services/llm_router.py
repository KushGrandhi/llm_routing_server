"""LLM Router Service - Unified interface to multiple LLM providers."""

import itertools
import logging
import os
import time
from pathlib import Path
from typing import Any, Generator, Optional, Union

import yaml
import litellm
from litellm import completion_cost

from app.config.settings import get_gateway_settings
from app.services import openrouter


logger = logging.getLogger(__name__)

# Model kinds a config entry can declare with `mode:` (LiteLLM's own terms).
CHAT_MODE = "chat"
EMBEDDING_MODE = "embedding"
MODEL_MODES = {CHAT_MODE, EMBEDDING_MODE}


class LLMRouterService:
    """Service for routing requests to different LLM providers via LiteLLM."""
    
    def __init__(self, config_file_path: Optional[str] = None):
        """Initialize the LLM Router with model configuration."""
        if config_file_path is None:
            config_file_path = str(
                Path(__file__).parent.parent.parent / "config" / "models.yaml"
            )
        
        self.config_file_path = Path(config_file_path)
        self.available_models: dict[str, dict] = {}
        self.default_model_name: Optional[str] = None
        self.global_fallback_models: list[str] = []
        self.gateway_settings = get_gateway_settings()
        self.openrouter_catalog = openrouter.OpenRouterCatalog()
        gunicorn_timeout = os.environ.get("GUNICORN_TIMEOUT", "")
        if (
            self.gateway_settings.openrouter_api_key and gunicorn_timeout.isdigit()
            and self.gateway_settings.openrouter_timeout_seconds >= int(gunicorn_timeout)
        ):
            logger.warning(
                "OPENROUTER_TIMEOUT_SECONDS is not below GUNICORN_TIMEOUT; "
                "slow OpenRouter requests may be cut off"
            )
        
        # Configure LiteLLM settings
        litellm.drop_params = True  # Drop unsupported params instead of erroring
        litellm.set_verbose = False  # Reduce noise in logs
        litellm.suppress_debug_info = True  # No "Provider List" prints for unpriced models
        # Include provider-specific params (e.g. passthrough_params such as
        # task_type) in cache keys; otherwise requests that differ only in
        # them would share one cached response.
        litellm.enable_caching_on_provider_specific_optional_params = True
        
        self._load_model_configuration()
        self._setup_caching()
    
    def _setup_caching(self):
        """Configure LiteLLM caching based on settings."""
        if not self.gateway_settings.cache_enabled:
            logger.info("Caching disabled via settings")
            return
        
        try:
            if self.gateway_settings.cache_type == "redis":
                litellm.cache = litellm.Cache(
                    type="redis",
                    host=self.gateway_settings.redis_host,
                    port=self.gateway_settings.redis_port,
                    password=self.gateway_settings.redis_password,
                )
                logger.info(
                    f"Redis cache enabled at "
                    f"{self.gateway_settings.redis_host}:{self.gateway_settings.redis_port}"
                )
            else:
                litellm.cache = litellm.Cache(type="local")
                logger.info("Local in-memory cache enabled")
        except Exception as cache_error:
            logger.warning(f"Failed to setup cache, continuing without: {cache_error}")
    
    def _load_model_configuration(self):
        """Load model configuration from YAML file."""
        if not self.config_file_path.exists():
            raise FileNotFoundError(f"Config file not found: {self.config_file_path}")
        
        with open(self.config_file_path, "r") as config_file:
            config_data = yaml.safe_load(config_file)
        
        self.available_models = {}
        for model_config in config_data.get("models", []):
            model_name = model_config.get("name")
            if model_name:
                if model_config.get("mode", CHAT_MODE) not in MODEL_MODES:
                    logger.warning(
                        f"Model '{model_name}' has unknown mode "
                        f"'{model_config.get('mode')}'; expected one of {sorted(MODEL_MODES)}"
                    )
                self.available_models[model_name] = model_config
        
        self.default_model_name = config_data.get("default_model")
        self.global_fallback_models = config_data.get("global_fallbacks", [])
        
        logger.info(
            f"Loaded {len(self.available_models)} models, "
            f"default: {self.default_model_name}"
        )
    
    def reload_configuration(self) -> dict:
        """Hot-reload model configuration without server restart."""
        self._load_model_configuration()
        return {
            "status": "reloaded",
            "models_count": len(self.available_models),
            "default_model": self.default_model_name
        }
    
    def get_available_models_list(self) -> list[dict]:
        """Registry models, then OpenRouter's catalog (when enabled) as
        `openrouter/<id>` entries with an extra `openrouter` field."""
        model_configs = dict(self.available_models)
        if self.gateway_settings.openrouter_api_key:
            for bare_id, raw in (self.openrouter_catalog.get() or {}).items():
                model_name = openrouter.PREFIX + bare_id
                if model_name not in model_configs and openrouter.is_allowed(
                    model_name, self.gateway_settings.openrouter_model_allow
                ):
                    model_configs[model_name] = {
                        **self._openrouter_model_config(model_name),
                        "description": raw.get("name") or "",
                        "openrouter": openrouter.catalog_entry_extra(raw),
                    }
        models_list = []
        for model_name, model_config in model_configs.items():
            models_list.append({
                "id": model_name,
                "mode": model_config.get("mode", CHAT_MODE),
                "provider": model_config.get("provider"),
                "model_id": model_config.get("model_id"),
                "is_default": model_name == self.default_model_name,
                "has_fallbacks": bool(model_config.get("fallbacks")),
                "cache_enabled": model_config.get("cache_enabled", True),
                "timeout_seconds": model_config.get(
                    "timeout_seconds",
                    self.gateway_settings.default_timeout_seconds
                ),
                "description": model_config.get("description", ""),
                "pricing": self._model_pricing(model_config),
                **({"openrouter": model_config["openrouter"]} if "openrouter" in model_config else {}),
            })
        return models_list

    @staticmethod
    def _model_pricing(model_config: dict) -> Optional[dict]:
        """USD per token {prompt, completion}, for clients estimating cost
        when a response has no cost_usd; None when unknown."""
        if "openrouter" in model_config:
            return openrouter.per_token_prices(model_config["openrouter"].get("pricing"))
        if model_config.get("provider") == "custom_openai":
            return None
        try:
            model_info = litellm.get_model_info(model_config.get("model_id"))
            return {"prompt": model_info["input_cost_per_token"],
                    "completion": model_info["output_cost_per_token"]}
        except Exception:
            return None

    def _openrouter_model_config(self, model_name: str) -> dict:
        """Synthesized config for an `openrouter/<id>` model with no registry entry."""
        return {
            "mode": CHAT_MODE,
            "provider": "openrouter",
            "model_id": model_name,
            # "regenerate" should not return the cached answer
            "cache_enabled": False,
            # The client picked this exact model: never answer from another
            "passthrough": True,
            # Each attempt may be billed, and one attempt must finish inside
            # gunicorn's worker timeout
            "max_retries": 0,
            "timeout_seconds": self.gateway_settings.openrouter_timeout_seconds,
        }

    def _validate_openrouter_model(self, model_name: str, mode: str):
        """Raise for an `openrouter/<id>` request the gateway won't send."""
        settings = self.gateway_settings
        if mode != CHAT_MODE:
            raise ValueError(f"Model '{model_name}': OpenRouter passthrough is chat only")
        if not settings.openrouter_api_key:
            raise openrouter.ProviderNotConfiguredError(
                f"Model '{model_name}' needs OpenRouter, which is not configured "
                f"on this gateway (OPENROUTER_API_KEY is not set)"
            )
        if model_name == openrouter.PREFIX:
            raise ValueError("Model 'openrouter/' needs an OpenRouter model id after the prefix")
        if not openrouter.is_allowed(model_name, settings.openrouter_model_allow):
            raise ValueError(
                f"Model '{model_name}' is not allowed by OPENROUTER_MODEL_ALLOW "
                f"(:online, :nitro and :floor need a pattern naming them, e.g. '*:online')"
            )
        # Reject ids OpenRouter doesn't list while the catalog is available;
        # when it is down, OpenRouter itself decides
        bare_id, _, variant = model_name[len(openrouter.PREFIX):].rpartition(":")
        if variant not in openrouter.PAID_VARIANTS:
            bare_id = model_name[len(openrouter.PREFIX):]
        catalog = self.openrouter_catalog.get()
        if catalog is not None and bare_id not in catalog:
            raise ValueError(
                f"Model '{model_name}' not found on OpenRouter (see GET /v1/models)"
            )
    
    def _resolve_model_identifier(
        self,
        requested_model: str,
        mode: str = CHAT_MODE
    ) -> tuple[str, dict]:
        """
        Resolve the requested model name to LiteLLM model identifier.

        Raises ValueError if the model is unknown or is not a `mode` model
        (e.g. an embedding model requested for chat).

        Returns:
            Tuple of (litellm_model_id, model_config)
        """
        # Use default if no model specified
        if not requested_model:
            requested_model = self.default_model_name

        if requested_model not in self.available_models and str(requested_model).startswith(openrouter.PREFIX):
            self._validate_openrouter_model(requested_model, mode)
            return requested_model, self._openrouter_model_config(requested_model)

        if requested_model not in self.available_models:
            available_names = list(self.available_models.keys())
            raise ValueError(
                f"Model '{requested_model}' not found. Available: {available_names}"
            )
        
        model_config = self.available_models[requested_model]
        model_mode = model_config.get("mode", CHAT_MODE)
        if model_mode != mode:
            raise ValueError(
                f"Model '{requested_model}' is a '{model_mode}' model "
                f"and cannot be used for '{mode}' requests"
            )
        provider_name = model_config.get("provider")
        model_identifier = model_config.get("model_id")
        
        # Build LiteLLM model string based on provider
        if provider_name == "custom_openai":
            litellm_model_id = f"openai/{model_identifier}"
        else:
            litellm_model_id = model_identifier
        
        return litellm_model_id, model_config
    
    def _fallback_model_names(
        self,
        model_config: dict,
        primary_model_name: Optional[str] = None
    ) -> list[str]:
        """
        Ordered, de-duplicated fallback model names for a model: its own
        fallbacks first, then global fallbacks. Never includes the primary
        model itself (a model falling back to itself only adds latency).
        """
        if model_config.get("passthrough"):
            return []
        fallback_names = []
        candidate_names = (
            list(model_config.get("fallbacks", []))
            + list(self.global_fallback_models)
        )
        for candidate_name in candidate_names:
            if (
                candidate_name in self.available_models
                and self.available_models[candidate_name].get("mode", CHAT_MODE) == CHAT_MODE
                and candidate_name != primary_model_name
                and candidate_name not in fallback_names
            ):
                fallback_names.append(candidate_name)
        return fallback_names

    def _build_fallback_model_list(
        self,
        model_config: dict,
        primary_model_name: Optional[str] = None
    ) -> list[str]:
        """Build list of fallback model IDs for LiteLLM."""
        fallback_model_ids = []
        for fallback_name in self._fallback_model_names(model_config, primary_model_name):
            fallback_id, _ = self._resolve_model_identifier(fallback_name)
            if fallback_id not in fallback_model_ids:
                fallback_model_ids.append(fallback_id)
        return fallback_model_ids

    def _base_call_kwargs(self, litellm_model_id: str, model_config: dict) -> dict:
        """LiteLLM kwargs shared by chat and embeddings: timeout, cache, endpoint."""
        call_kwargs = {
            "model": litellm_model_id,
            "timeout": model_config.get(
                "timeout_seconds",
                self.gateway_settings.default_timeout_seconds
            ),
        }

        if model_config.get("cache_enabled", True) and self.gateway_settings.cache_enabled:
            cache_ttl = model_config.get(
                "cache_ttl_seconds",
                self.gateway_settings.cache_default_ttl_seconds
            )
            call_kwargs["cache"] = {"ttl": cache_ttl}

        # Handle custom OpenAI-compatible endpoints
        if model_config.get("provider") == "custom_openai":
            api_base_url = model_config.get("api_base")
            if api_base_url:
                call_kwargs["api_base"] = api_base_url
                call_kwargs["api_key"] = model_config.get("api_key", "not-needed")
        elif model_config.get("provider") == "openrouter" and self.gateway_settings.openrouter_api_key:
            # LiteLLM's openrouter provider, its default api base
            call_kwargs["api_key"] = self.gateway_settings.openrouter_api_key

        return call_kwargs

    def _drop_unsupported_params(
        self,
        model_name: str,
        model_config: dict,
        call_kwargs: dict
    ) -> dict:
        """
        Strip params this model rejects (config: unsupported_params), so
        clients that always send e.g. temperature/top_p still work.
        """
        for unsupported_param in model_config.get("unsupported_params", []):
            if call_kwargs.pop(unsupported_param, None) is not None:
                logger.debug(
                    f"Dropped unsupported param '{unsupported_param}' "
                    f"for model '{model_name}'"
                )
        return call_kwargs

    def _build_completion_kwargs(
        self,
        model_name: str,
        litellm_model_id: str,
        model_config: dict,
        messages: list[dict],
        temperature: Optional[float],
        max_tokens: Optional[int],
        stream: bool,
        additional_params: dict
    ) -> dict:
        """Build the LiteLLM kwargs for one model (without fallbacks)."""
        completion_kwargs = self._base_call_kwargs(litellm_model_id, model_config)
        completion_kwargs.update({
            "messages": messages,
            "stream": stream,
            "num_retries": model_config.get(
                "max_retries",
                self.gateway_settings.default_max_retries
            ),
        })

        # Only send temperature when the client asked for one. Some newer
        # models (e.g. recent Claude models) reject the parameter entirely.
        if temperature is not None:
            completion_kwargs["temperature"] = temperature

        if max_tokens:
            completion_kwargs["max_tokens"] = max_tokens

        # Add any extra params
        completion_kwargs.update(additional_params)

        # With drop_params, the pinned LiteLLM drops `thinking` for Claude
        # models after 3.7, and `reasoning_effort` for OpenRouter (whose own
        # param is `reasoning`)
        if model_config.get("provider") == "anthropic" and "thinking" in completion_kwargs:
            completion_kwargs["allowed_openai_params"] = ["thinking"]
        if model_config.get("provider") == "openrouter" and "reasoning_effort" in completion_kwargs:
            completion_kwargs["reasoning"] = {"effort": completion_kwargs.pop("reasoning_effort")}
            completion_kwargs["allowed_openai_params"] = ["reasoning"]

        return self._drop_unsupported_params(model_name, model_config, completion_kwargs)

    def _open_stream_with_fallbacks(self, candidates: list[tuple[str, dict]]):
        """
        Open a streaming completion, trying each (model_name, kwargs)
        candidate in order.

        LiteLLM's built-in `fallbacks` breaks sync streaming in the pinned
        version ('async_generator' object has no attribute '__next__'), so
        streaming fallbacks are handled here instead. A candidate counts as
        successful once its first chunk arrives; errors after that point are
        not retried, because part of the answer has already been sent.

        Returns (chunk iterator, LiteLLM model id of the candidate used).
        """
        last_error = None
        for candidate_name, candidate_kwargs in candidates:
            try:
                chunk_iterator = iter(litellm.completion(**candidate_kwargs))
                first_chunk = next(chunk_iterator)
            except StopIteration:
                return iter(()), candidate_kwargs["model"]
            except Exception as stream_error:
                last_error = stream_error
                logger.warning(
                    f"Streaming via '{candidate_name}' failed before first "
                    f"chunk, trying next fallback: {stream_error}"
                )
                continue
            return itertools.chain([first_chunk], chunk_iterator), candidate_kwargs["model"]

        raise last_error
    
    def _calculate_request_cost(
        self,
        response,
        model_identifier: str
    ) -> Optional[float]:
        """The provider's reported cost (OpenRouter), else LiteLLM's prices,
        else OpenRouter's catalog prices."""
        reported_cost = getattr(getattr(response, "usage", None), "cost", None)
        if type(reported_cost) in (int, float):
            return round(reported_cost, 6)
        try:
            cost_value = completion_cost(completion_response=response)
            return round(cost_value, 6)
        except Exception as cost_error:
            if model_identifier.startswith(openrouter.PREFIX):
                # LiteLLM has no prices for most OpenRouter ids: use the
                # cached catalog's (never fetches here)
                raw = (self.openrouter_catalog.models or {}).get(
                    model_identifier[len(openrouter.PREFIX):]
                ) or {}
                cost_value = openrouter.cost_from_pricing(raw.get("pricing"), response.usage)
                if cost_value is not None:
                    return cost_value
            logger.debug(f"Could not calculate cost for {model_identifier}: {cost_error}")
            return None
    
    def generate_chat_completion(
        self,
        messages: list[dict],
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        stream: bool = False,
        **additional_params
    ) -> Union[dict, Generator]:
        """
        Generate chat completion using the specified model.
        
        Args:
            messages: List of message dicts with 'role' and 'content'
            model: Model name from config (uses default if not specified)
            temperature: Sampling temperature (omitted when None, so the
                provider's default applies)
            max_tokens: Maximum tokens to generate
            stream: Whether to stream the response
            **additional_params: Additional parameters passed to LiteLLM
        
        Returns:
            Chat completion response or generator for streaming
        """
        request_start_time = time.time()

        requested_model_name = model or self.default_model_name
        litellm_model_id, model_config = self._resolve_model_identifier(model)

        completion_kwargs = self._build_completion_kwargs(
            requested_model_name,
            litellm_model_id,
            model_config,
            messages,
            temperature,
            max_tokens,
            stream,
            additional_params
        )

        fallback_names = self._fallback_model_names(model_config, requested_model_name)

        if stream:
            # Streaming: the gateway walks the fallback chain itself, building
            # full per-model kwargs (api_base, unsupported_params, ...).
            stream_candidates = [(requested_model_name, completion_kwargs)]
            for fallback_name in fallback_names:
                fallback_id, fallback_config = self._resolve_model_identifier(fallback_name)
                stream_candidates.append((
                    fallback_name,
                    self._build_completion_kwargs(
                        fallback_name,
                        fallback_id,
                        fallback_config,
                        messages,
                        temperature,
                        max_tokens,
                        True,
                        additional_params
                    )
                ))

            return self._stream_response_generator(
                *self._open_stream_with_fallbacks(stream_candidates),
                requested_model_name
            )

        # Non-streaming: LiteLLM's built-in fallbacks work fine here
        fallback_model_ids = self._build_fallback_model_list(
            model_config, requested_model_name
        )
        if fallback_model_ids:
            completion_kwargs["fallbacks"] = fallback_model_ids

        response = litellm.completion(**completion_kwargs)

        request_duration_ms = int((time.time() - request_start_time) * 1000)

        return self._format_completion_response(
            response,
            requested_model_name,
            litellm_model_id,
            request_duration_ms
        )
    
    def _stream_response_generator(
        self,
        stream_response,
        litellm_model_id: str,
        model_name: str
    ) -> Generator[dict, None, None]:
        """Generate streaming response chunks."""
        for chunk in stream_response:
            delta_data = {}
            choice = chunk.choices[0] if chunk.choices else None
            
            if choice and choice.delta:
                delta = choice.delta
                
                # Content
                if hasattr(delta, "content") and delta.content:
                    delta_data["content"] = delta.content
                
                # Role (usually only in first chunk)
                if hasattr(delta, "role") and delta.role:
                    delta_data["role"] = delta.role
                
                # Tool calls (function calling in streaming)
                if hasattr(delta, "tool_calls") and delta.tool_calls:
                    delta_data["tool_calls"] = [
                        {
                            "index": tc.index if hasattr(tc, "index") else 0,
                            "id": tc.id if hasattr(tc, "id") else None,
                            "type": tc.type if hasattr(tc, "type") else "function",
                            "function": {
                                "name": tc.function.name if hasattr(tc.function, "name") else None,
                                "arguments": tc.function.arguments if hasattr(tc.function, "arguments") else ""
                            }
                        }
                        for tc in delta.tool_calls
                    ]

                delta_data.update(self._reasoning_fields(delta))
            
            chunk_data = {
                "id": chunk.id if hasattr(chunk, "id") else "chatcmpl-stream",
                "object": "chat.completion.chunk",
                "model": model_name,
                "choices": [{
                    "index": 0,
                    "delta": delta_data,
                    "finish_reason": choice.finish_reason
                }] if choice else []
            }
            # Only present when the client set stream_options.include_usage
            if getattr(chunk, "usage", None):
                chunk_data["usage"] = self._usage_data(
                    litellm.ModelResponse(model=litellm_model_id, usage=chunk.usage),
                    litellm_model_id
                )
            yield chunk_data

    @staticmethod
    def _reasoning_fields(message) -> dict:
        """reasoning_content, and Anthropic's signed thinking_blocks, which
        clients must send back on the assistant message in tool loops."""
        return {
            field: getattr(message, field) for field in ("reasoning_content", "thinking_blocks")
            if getattr(message, field, None)
        }

    def _usage_data(self, response, litellm_model_id: str) -> dict:
        """OpenAI usage fields plus cost_usd (when known)."""
        usage = response.usage
        usage_data = {
            "prompt_tokens": usage.prompt_tokens if usage else 0,
            "completion_tokens": usage.completion_tokens if usage else 0,
            "total_tokens": usage.total_tokens if usage else 0,
        }
        cost_usd = self._calculate_request_cost(response, litellm_model_id)
        if cost_usd is not None:
            usage_data["cost_usd"] = cost_usd
        return usage_data
    
    def _format_completion_response(
        self,
        response,
        model_name: str,
        litellm_model_id: str,
        latency_milliseconds: int
    ) -> dict:
        """Format the completion response with cost and metadata."""
        usage_data = self._usage_data(response, litellm_model_id)
        
        # Build message object with all possible fields
        response_message = response.choices[0].message
        message_data = {
            "role": "assistant",
            "content": response_message.content
        }
        
        # Include tool_calls if present (function calling)
        if hasattr(response_message, "tool_calls") and response_message.tool_calls:
            message_data["tool_calls"] = [
                {
                    "id": tool_call.id,
                    "type": tool_call.type,
                    "function": {
                        "name": tool_call.function.name,
                        "arguments": tool_call.function.arguments
                    }
                }
                for tool_call in response_message.tool_calls
            ]
        
        # Include refusal if present (safety)
        if hasattr(response_message, "refusal") and response_message.refusal:
            message_data["refusal"] = response_message.refusal

        message_data.update(self._reasoning_fields(response_message))
        
        return {
            "id": response.id,
            "object": "chat.completion",
            "model": model_name,
            "choices": [{
                "index": 0,
                "message": message_data,
                "finish_reason": response.choices[0].finish_reason
            }],
            "usage": usage_data,
            "gateway_metadata": {
                "latency_ms": latency_milliseconds,
                "provider_model": litellm_model_id,
                "cached": getattr(response, "_hidden_params", {}).get("cache_hit", False)
            }
        }

    def generate_embeddings(
        self,
        input_data: Union[str, list],
        model: str,
        **additional_params
    ) -> dict:
        """
        Create embeddings with a configured `mode: embedding` model.

        Provider selection is the same as chat (model_id / api_base from
        config). There are no fallbacks: vectors from another model live in a
        different space, so answering from a fallback would corrupt indexes.

        Args:
            input_data: A string, list of strings, or token id list(s)
            model: Embedding model name from config
            **additional_params: e.g. dimensions, user

        Returns:
            OpenAI-style embedding list response (float vectors)
        """
        request_start_time = time.time()
        litellm_model_id, model_config = self._resolve_model_identifier(
            model, mode=EMBEDDING_MODE
        )

        embedding_kwargs = self._base_call_kwargs(litellm_model_id, model_config)
        embedding_kwargs["input"] = input_data
        # LiteLLM only runs its num_retries loop for completion(); for
        # embedding() it forwards max_retries to the provider client.
        embedding_kwargs["max_retries"] = model_config.get(
            "max_retries",
            self.gateway_settings.default_max_retries
        )
        embedding_kwargs.update(additional_params)
        embedding_kwargs = self._drop_unsupported_params(
            model, model_config, embedding_kwargs
        )

        response = litellm.embedding(**embedding_kwargs)

        return self._format_embedding_response(
            response,
            model,
            litellm_model_id,
            int((time.time() - request_start_time) * 1000)
        )

    def _format_embedding_response(
        self,
        response,
        model_name: str,
        litellm_model_id: str,
        latency_milliseconds: int
    ) -> dict:
        """Format a LiteLLM EmbeddingResponse as an OpenAI embedding list."""
        # `index` is the item's position in the input list. Providers return
        # vectors in input order, but some LiteLLM paths (e.g. Gemini batch
        # embeddings) report index=0 for every item, so never trust theirs.
        embedding_items = []
        for position, item in enumerate(response.data or []):
            if isinstance(item, dict):
                vector = item.get("embedding")
            else:
                vector = getattr(item, "embedding", None)
            embedding_items.append({
                "object": "embedding",
                "index": position,
                "embedding": list(vector or []),
            })

        usage = getattr(response, "usage", None)
        prompt_tokens = (getattr(usage, "prompt_tokens", 0) or 0) if usage else 0
        usage_data = {
            "prompt_tokens": prompt_tokens,
            "total_tokens": (getattr(usage, "total_tokens", 0) or prompt_tokens) if usage else 0,
        }
        cost_usd = self._calculate_request_cost(response, litellm_model_id)
        if cost_usd is not None:
            usage_data["cost_usd"] = cost_usd

        return {
            "object": "list",
            "data": embedding_items,
            "model": model_name,
            "usage": usage_data,
            "gateway_metadata": {
                "latency_ms": latency_milliseconds,
                "provider_model": litellm_model_id,
                "cached": (getattr(response, "_hidden_params", None) or {}).get(
                    "cache_hit", False
                ) or False,
            }
        }
