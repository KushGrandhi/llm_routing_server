"""OpenRouter passthrough: `openrouter/<vendor>/<model>` chat with no registry
entry (LiteLLM's openrouter provider), and OpenRouter's catalog for /v1/models."""

import fnmatch
import logging
import threading
import time
from typing import Optional

import httpx


logger = logging.getLogger(__name__)

PREFIX = "openrouter/"
MODELS_URL = "https://openrouter.ai/api/v1/models"
# Suffixes OpenRouter accepts on any id that add paid features (web search,
# provider sorting); allowed only when an OPENROUTER_MODEL_ALLOW pattern names them
PAID_VARIANTS = ("online", "nitro", "floor")


class ProviderNotConfiguredError(ValueError):
    """The request needs a provider whose API key is not set (HTTP 503)."""


def is_allowed(model_name: str, allow_setting: str) -> bool:
    """OPENROUTER_MODEL_ALLOW: comma/space-separated globs, with or without
    the `openrouter/` prefix; empty allows all but the paid variants."""
    patterns = allow_setting.replace(",", " ").split()
    variant = model_name.rpartition(":")[2]
    if variant in PAID_VARIANTS:
        patterns = [pattern for pattern in patterns if f":{variant}" in pattern]
        if not patterns:
            return False
    elif not patterns:
        return True
    return any(
        fnmatch.fnmatchcase(model_name, pattern)
        or fnmatch.fnmatchcase(model_name[len(PREFIX):], pattern)
        for pattern in patterns
    )


def catalog_entry_extra(raw: dict) -> dict:
    """The parts of an OpenRouter catalog entry useful to a model picker."""
    architecture, top_provider = raw.get("architecture") or {}, raw.get("top_provider") or {}
    return {
        "name": raw.get("name"),
        "context_length": raw.get("context_length"),
        "pricing": raw.get("pricing"),
        "input_modalities": architecture.get("input_modalities"),
        "output_modalities": architecture.get("output_modalities"),
        "max_completion_tokens": top_provider.get("max_completion_tokens"),
        "supported_parameters": raw.get("supported_parameters"),
    }


def per_token_prices(pricing: Optional[dict]) -> Optional[dict]:
    """OpenRouter's per-token USD price strings as floats; None when one is
    negative ("-1": varies, e.g. openrouter/auto) or unreadable."""
    try:
        prices = {key: float(pricing.get(key) or 0) for key in ("prompt", "completion")}
    except (AttributeError, TypeError, ValueError):
        return None
    return None if min(prices.values()) < 0 else prices


def cost_from_pricing(pricing: Optional[dict], usage) -> Optional[float]:
    """Cost from OpenRouter's per-token USD prices; None when unknown."""
    prices = per_token_prices(pricing)
    try:
        return round(usage.prompt_tokens * prices["prompt"] + usage.completion_tokens * prices["completion"], 6)
    except (AttributeError, TypeError):
        return None


class OpenRouterCatalog:
    """OpenRouter's model list (bare id -> raw entry), cached for `ttl` seconds.

    One background fetch at a time; a stale copy is served meanwhile. Only
    the first fetch (no copy yet) makes requests wait, at most `first_wait`.
    After a failure the next fetch waits `retry` seconds.
    """

    def __init__(self, ttl: int = 3600, retry: int = 60, first_wait: float = 15):
        self.ttl, self.retry, self.first_wait = ttl, retry, first_wait
        self.models: Optional[dict[str, dict]] = None
        self._next_fetch_at = 0.0
        self._fetching: Optional[threading.Event] = None
        self._lock = threading.Lock()

    def _fetch(self, done: threading.Event):
        next_in = self.retry
        try:
            response = httpx.get(MODELS_URL, timeout=httpx.Timeout(10, connect=5))
            response.raise_for_status()
            models = {
                raw["id"]: raw for raw in response.json().get("data") or []
                if isinstance(raw, dict) and isinstance(raw.get("id"), str)
            }
            if not models:
                raise ValueError("empty model list")
            next_in = self.ttl
        except Exception as fetch_error:
            models = self.models
            logger.warning(f"OpenRouter catalog fetch failed: {fetch_error}")
        with self._lock:
            self.models, self._fetching = models, None
            self._next_fetch_at = time.monotonic() + next_in
        done.set()

    def get(self) -> Optional[dict[str, dict]]:
        """The catalog, or None if there has never been a good copy."""
        with self._lock:
            if self._fetching is None and time.monotonic() >= self._next_fetch_at:
                self._fetching = threading.Event()
                threading.Thread(target=self._fetch, args=(self._fetching,), daemon=True).start()
            fetching = self._fetching
        if self.models is None and fetching is not None:
            fetching.wait(self.first_wait)
        return self.models
