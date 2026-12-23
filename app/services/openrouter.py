"""OpenRouter passthrough: any `openrouter/<id>` model without a registry entry.

Chat requests for `openrouter/<vendor>/<model>` go to LiteLLM's openrouter
provider with OPENROUTER_API_KEY. /v1/models lists OpenRouter's catalog
(fetched lazily, cached for an hour) next to the registry models.
"""

import fnmatch
import logging
import threading
import time
from typing import Optional

import httpx


logger = logging.getLogger(__name__)

OPENROUTER_PREFIX = "openrouter/"
OPENROUTER_MODELS_URL = "https://openrouter.ai/api/v1/models"
CATALOG_TTL_SECONDS = 3600
# After a failed fetch, wait this long before trying again (keeps serving
# the last good catalog, or none, meanwhile)
CATALOG_RETRY_SECONDS = 60
CATALOG_FETCH_TIMEOUT = httpx.Timeout(10, connect=5)
# Longest a request waits for the very first catalog fetch (no copy yet);
# later refreshes run in the background and never block requests
CATALOG_FIRST_FETCH_DEADLINE_SECONDS = 15
# Suffixes OpenRouter accepts on any id that change routing or add paid
# features (web search, fastest/cheapest provider). They are not catalog ids,
# so they are allowed only when an OPENROUTER_MODEL_ALLOW pattern names them.
DYNAMIC_VARIANTS = ("online", "nitro", "floor")


class ProviderNotConfiguredError(ValueError):
    """The request needs a provider whose API key is not set (HTTP 503)."""


def is_openrouter_model(model_name: Optional[str]) -> bool:
    return isinstance(model_name, str) and model_name.startswith(OPENROUTER_PREFIX)


def parse_allow_patterns(allow_setting: Optional[str]) -> list[str]:
    """OPENROUTER_MODEL_ALLOW: comma/whitespace-separated globs; empty = all."""
    if not allow_setting:
        return []
    return [pattern for pattern in allow_setting.replace(",", " ").split() if pattern]


def is_allowed(model_name: str, allow_patterns: list[str]) -> bool:
    """
    Whether `openrouter/<id>` passes the allowlist. Patterns may be written
    with or without the `openrouter/` prefix (`deepseek/*` or
    `openrouter/deepseek/*`).
    """
    if not allow_patterns:
        return True
    bare_id = model_name[len(OPENROUTER_PREFIX):]
    return any(
        fnmatch.fnmatchcase(bare_id, pattern) or fnmatch.fnmatchcase(model_name, pattern)
        for pattern in allow_patterns
    )


def dynamic_variant(model_name: str) -> Optional[str]:
    """`online` for `openrouter/x/y:online`, else None."""
    _, separator, suffix = model_name.rpartition(":")
    return suffix if separator and suffix in DYNAMIC_VARIANTS else None


def is_variant_explicitly_allowed(model_name: str, allow_patterns: list[str]) -> bool:
    """A dynamic variant needs an allow pattern that spells out its suffix."""
    variant = dynamic_variant(model_name)
    if variant is None:
        return True
    return any(
        f":{variant}" in pattern and is_allowed(model_name, [pattern])
        for pattern in allow_patterns
    )


def _catalog_entry_extra(raw_model: dict) -> dict:
    """The parts of an OpenRouter catalog entry useful to a model picker."""
    architecture = raw_model.get("architecture") or {}
    top_provider = raw_model.get("top_provider") or {}
    return {
        "name": raw_model.get("name"),
        "context_length": raw_model.get("context_length"),
        "pricing": raw_model.get("pricing"),
        "input_modalities": architecture.get("input_modalities"),
        "output_modalities": architecture.get("output_modalities"),
        "max_completion_tokens": top_provider.get("max_completion_tokens"),
        "supported_parameters": raw_model.get("supported_parameters"),
    }


class OpenRouterCatalog:
    """
    Lazily fetched, TTL-cached copy of OpenRouter's model list.

    Fetches run in a background thread, one at a time. While a copy exists,
    requests get it at once, even when stale and a refresh is running; only
    the very first fetch makes callers wait, at most first_fetch_deadline.
    """

    def __init__(
        self,
        models_url: str = OPENROUTER_MODELS_URL,
        ttl_seconds: int = CATALOG_TTL_SECONDS,
        retry_seconds: int = CATALOG_RETRY_SECONDS,
        first_fetch_deadline: float = CATALOG_FIRST_FETCH_DEADLINE_SECONDS,
    ):
        self.models_url = models_url
        self.ttl_seconds = ttl_seconds
        self.retry_seconds = retry_seconds
        self.first_fetch_deadline = first_fetch_deadline
        self._models: Optional[dict[str, dict]] = None  # bare id -> extra fields
        self._next_fetch_at = 0.0
        self._refresh_done: Optional[threading.Event] = None  # set while a fetch runs
        self._state_lock = threading.Lock()

    def _fetch(self, api_key: str) -> dict[str, dict]:
        response = httpx.get(
            self.models_url,
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=CATALOG_FETCH_TIMEOUT,
        )
        response.raise_for_status()
        models = {}
        for raw_model in response.json().get("data") or []:
            if isinstance(raw_model, dict) and isinstance(raw_model.get("id"), str):
                models[raw_model["id"]] = _catalog_entry_extra(raw_model)
        if not models:
            raise ValueError("OpenRouter returned an empty model list")
        return models

    def _refresh(self, api_key: str, done: threading.Event):
        try:
            models = self._fetch(api_key)
            with self._state_lock:
                self._models = models
                self._next_fetch_at = time.monotonic() + self.ttl_seconds
            logger.info(f"Fetched OpenRouter catalog: {len(models)} models")
        except Exception as fetch_error:
            with self._state_lock:
                self._next_fetch_at = time.monotonic() + self.retry_seconds
            logger.warning(f"OpenRouter catalog fetch failed: {fetch_error}")
        finally:
            with self._state_lock:
                self._refresh_done = None
            done.set()

    def get_models(self, api_key: str) -> Optional[dict[str, dict]]:
        """
        The catalog (bare OpenRouter id -> extra fields), refreshed in the
        background when stale. Returns the last good copy, or None if there
        has never been one (first fetch failed or missed the deadline).
        """
        with self._state_lock:
            if self._refresh_done is None and time.monotonic() >= self._next_fetch_at:
                self._refresh_done = threading.Event()
                threading.Thread(
                    target=self._refresh,
                    args=(api_key, self._refresh_done),
                    name="openrouter-catalog",
                    daemon=True,
                ).start()
            models, refresh_done = self._models, self._refresh_done
        if models is None and refresh_done is not None:
            refresh_done.wait(self.first_fetch_deadline)
            models = self._models
        return models

    def wait_for_refresh(self, timeout: float) -> bool:
        """Wait for a running fetch to finish (for tests); True if none is running."""
        refresh_done = self._refresh_done
        return refresh_done.wait(timeout) if refresh_done is not None else True

    def cached_entry(self, bare_id: str) -> Optional[dict]:
        """Catalog entry from the cache only (never fetches)."""
        return (self._models or {}).get(bare_id)


def openrouter_cost_from_pricing(pricing: Optional[dict], usage) -> Optional[float]:
    """Request cost from OpenRouter's per-token USD prices (strings in their API)."""
    if not pricing or usage is None:
        return None
    try:
        prompt_price = float(pricing.get("prompt") or 0)
        completion_price = float(pricing.get("completion") or 0)
        if prompt_price < 0 or completion_price < 0:
            return None  # OpenRouter's "-1": price varies (e.g. openrouter/auto)
        prompt_tokens = getattr(usage, "prompt_tokens", 0) or 0
        completion_tokens = getattr(usage, "completion_tokens", 0) or 0
        return round(prompt_tokens * prompt_price + completion_tokens * completion_price, 6)
    except (TypeError, ValueError):
        return None
