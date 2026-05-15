"""
Response cache that mirrors Anthropic's ephemeral prompt-caching behaviour.

How it works
------------
* Any request that has at least one content block marked with
  ``"cache_control": {"type": "ephemeral"}`` is eligible for caching.
* Cache key  = SHA-256 of the canonicalised request (model + system +
  messages + tools + generation params), with cache_control markers
  stripped so they don't affect the key.
* TTL        = CACHE_TTL_SECONDS env var (default 300 s — matches
  Anthropic's ephemeral cache window).
* On a miss  : the caller gets ``cache_creation_input_tokens`` populated.
* On a hit   : the full response is returned from memory;
  ``cache_read_input_tokens`` is populated and ``input_tokens`` /
  ``output_tokens`` are zeroed (no Groq call was made).
* Streaming  : cache hits replay as a minimal SSE burst so the client
  interface stays identical regardless of cache state.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from copy import deepcopy
from typing import Any

from .models import (
    ImageBlock,
    MessagesRequest,
    TextBlock,
    Tool,
    ToolResultBlock,
    ToolUseBlock,
)

_CACHE_TTL = float(os.getenv("CACHE_TTL_SECONDS", "300"))


# ---------------------------------------------------------------------------
# In-memory TTL store
# ---------------------------------------------------------------------------

class _TTLCache:
    def __init__(self, ttl: float) -> None:
        self._ttl = ttl
        self._store: dict[str, tuple[Any, float]] = {}

    def get(self, key: str) -> Any | None:
        entry = self._store.get(key)
        if entry is None:
            return None
        value, expires_at = entry
        if time.monotonic() > expires_at:
            del self._store[key]
            return None
        return value

    def set(self, key: str, value: Any) -> None:
        self._evict()
        self._store[key] = (value, time.monotonic() + self._ttl)

    def _evict(self) -> None:
        now = time.monotonic()
        stale = [k for k, (_, exp) in self._store.items() if now > exp]
        for k in stale:
            del self._store[k]

    @property
    def size(self) -> int:
        return len(self._store)


response_cache = _TTLCache(ttl=_CACHE_TTL)


# ---------------------------------------------------------------------------
# Cache-control detection
# ---------------------------------------------------------------------------

def _block_has_cc(block: Any) -> bool:
    return getattr(block, "cache_control", None) is not None


def request_is_cacheable(req: MessagesRequest) -> bool:
    """Return True if any content block carries cache_control."""
    if isinstance(req.system, list):
        if any(_block_has_cc(b) for b in req.system):
            return True
    if req.tools and any(_block_has_cc(t) for t in req.tools):
        return True
    for msg in req.messages:
        if isinstance(msg.content, list):
            if any(_block_has_cc(b) for b in msg.content):
                return True
    return False


# ---------------------------------------------------------------------------
# Token estimation for cached blocks
# (4 chars ≈ 1 token — rough but consistent)
# ---------------------------------------------------------------------------

def _estimate_tokens(text: str) -> int:
    return max(1, len(text) // 4)


def count_cached_tokens(req: MessagesRequest) -> int:
    total = 0

    if isinstance(req.system, list):
        for b in req.system:
            if _block_has_cc(b) and isinstance(b, TextBlock):
                total += _estimate_tokens(b.text)

    if req.tools:
        for t in req.tools:
            if _block_has_cc(t):
                total += _estimate_tokens(
                    (t.description or "") + t.name + json.dumps(t.input_schema)
                )

    for msg in req.messages:
        if isinstance(msg.content, list):
            for b in msg.content:
                if not _block_has_cc(b):
                    continue
                if isinstance(b, TextBlock):
                    total += _estimate_tokens(b.text)
                elif isinstance(b, (ToolUseBlock, ToolResultBlock)):
                    total += _estimate_tokens(json.dumps(b.model_dump()))

    return total


# ---------------------------------------------------------------------------
# Cache key
# ---------------------------------------------------------------------------

def _strip_cache_control(obj: Any) -> Any:
    """Recursively remove cache_control keys from a plain dict/list."""
    if isinstance(obj, dict):
        return {k: _strip_cache_control(v) for k, v in obj.items() if k != "cache_control"}
    if isinstance(obj, list):
        return [_strip_cache_control(i) for i in obj]
    return obj


def build_cache_key(req: MessagesRequest) -> str:
    # Exclude stream and metadata — they don't affect the generated content.
    canonical = req.model_dump(exclude={"stream", "metadata"})
    canonical = _strip_cache_control(canonical)
    blob = json.dumps(canonical, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode()).hexdigest()


# ---------------------------------------------------------------------------
# Response helpers
# ---------------------------------------------------------------------------

def make_cache_miss_response(resp: dict[str, Any], cached_tokens: int) -> dict[str, Any]:
    out = deepcopy(resp)
    out.setdefault("usage", {})
    out["usage"]["cache_creation_input_tokens"] = cached_tokens
    out["usage"]["cache_read_input_tokens"] = 0
    return out


def make_cache_hit_response(
    cached_resp: dict[str, Any],
    cached_tokens: int,
) -> dict[str, Any]:
    out = deepcopy(cached_resp)
    out.setdefault("usage", {})
    # We didn't call Groq, so token costs are zero except for the cache read.
    out["usage"]["input_tokens"] = 0
    out["usage"]["output_tokens"] = 0
    out["usage"]["cache_read_input_tokens"] = cached_tokens
    out["usage"]["cache_creation_input_tokens"] = 0
    return out
