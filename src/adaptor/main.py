"""
FastAPI adapter: accepts Anthropic Messages API requests,
proxies them to Groq, and returns Anthropic-shaped responses.

Run with:
    uv run uvicorn adaptor.main:app --reload --port 8082
or:
    uv run serve
"""
from __future__ import annotations

import json
import os
import uuid
from typing import Any

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse

from .cache import (
    build_cache_key,
    count_cached_tokens,
    make_cache_hit_response,
    make_cache_miss_response,
    request_is_cacheable,
    response_cache,
)
from .converter import (
    anthropic_request_to_groq,
    cached_response_to_stream_events,
    groq_chunk_to_anthropic_events,
    groq_response_to_anthropic,
    resolve_model,
)
from .anthropic_client import AnthropicClient
from .groq_client import GroqClient
from .models import ErrorDetail, ErrorResponse, MessagesRequest

load_dotenv()

# Fixed upper bound for max_tokens — clamped before cache-key computation
# and backend dispatch so every backend and the cache see the same value.
MAX_TOKEN_WINDOW = 8000

BACKENDS = ("groq", "anthropic")

app = FastAPI(
    title="Anthropic → Groq Adapter",
    description="Drop-in Anthropic Messages API backed by Groq",
    version="0.1.0",
)

# ---------------------------------------------------------------------------
# Startup: validate config
# ---------------------------------------------------------------------------

@app.on_event("startup")
async def _startup() -> None:
    key = os.getenv("GROQ_API_KEY", "")
    if not key:
        import warnings
        warnings.warn("GROQ_API_KEY is not set — requests will fail.")


def _key_from_authorization(authorization: str) -> str:
    # Accept both "Bearer <key>" and a raw key in the Authorization header
    value = authorization.strip()
    if value.lower().startswith("bearer "):
        return value[len("bearer "):].strip()
    return value


def _resolve_backend(header_value: str) -> str:
    # Per-request x-adapter-backend header wins over the ADAPTER_BACKEND env var
    raw = (header_value or "").strip() or os.getenv("ADAPTER_BACKEND", "groq")
    backend = raw.strip().lower()
    if backend not in BACKENDS:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid backend '{raw}' — must be one of: {', '.join(BACKENDS)}",
        )
    return backend


def _groq_client(api_key_header: str = "", authorization: str = "") -> GroqClient:
    # Header takes priority — lets callers pass their Groq key as x-api-key
    key = (
        api_key_header.strip()
        or _key_from_authorization(authorization)
        or os.getenv("GROQ_API_KEY", "")
    )
    if not key:
        raise HTTPException(status_code=401, detail="No API key provided — set GROQ_API_KEY or pass x-api-key header")
    return GroqClient(api_key=key)


def _anthropic_client(api_key_header: str = "", authorization: str = "") -> AnthropicClient:
    # Header takes priority — lets callers pass their Anthropic key as x-api-key
    key = (
        api_key_header.strip()
        or _key_from_authorization(authorization)
        or os.getenv("ANTHROPIC_API_KEY", "")
    )
    if not key:
        raise HTTPException(status_code=401, detail="No API key provided — set ANTHROPIC_API_KEY or pass x-api-key header")
    return AnthropicClient(api_key=key)


def _default_model() -> str:
    return os.getenv("GROQ_DEFAULT_MODEL", "llama-3.3-70b-versatile")


# ---------------------------------------------------------------------------
# Health
# ---------------------------------------------------------------------------

@app.get("/")
async def root() -> dict[str, str]:
    return {"message": "Anthropic → Groq Adapter is running"}

@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok", "cache_entries": str(response_cache.size)}


# ---------------------------------------------------------------------------
# POST /v1/messages  (Anthropic Messages API)
# ---------------------------------------------------------------------------

@app.post("/v1/messages")
async def messages(
    req: MessagesRequest,                           # FastAPI validates + 422s automatically
    x_api_key: str = Header(default=""),           # Anthropic SDK sends this
    authorization: str = Header(default=""),        # some clients use Bearer
    x_adapter_backend: str = Header(default=""),    # per-request backend override
) -> Any:

    # Clamp before cache-key computation and backend dispatch so the cache
    # key and both backends all see the same max_tokens value.
    req.max_tokens = min(req.max_tokens, MAX_TOKEN_WINDOW)

    backend = _resolve_backend(x_adapter_backend)

    cacheable = request_is_cacheable(req)
    cache_key = build_cache_key(req) if cacheable else None
    cached_tokens = count_cached_tokens(req) if cacheable else 0

    # -------------------------------------------------------------------
    # Cache HIT
    # -------------------------------------------------------------------
    if cache_key:
        cached = response_cache.get(cache_key)
        if cached is not None:
            hit_resp = make_cache_hit_response(cached, cached_tokens)

            if req.stream:
                events = cached_response_to_stream_events(hit_resp)

                async def cached_stream():
                    for event_name, data in events:
                        yield f"event: {event_name}\ndata: {json.dumps(data)}\n\n"

                return StreamingResponse(
                    cached_stream(),
                    media_type="text/event-stream",
                    headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no",
                             "X-Cache": "HIT"},
                )

            return JSONResponse(
                content=hit_resp,
                headers={"X-Cache": "HIT"},
            )

    # -------------------------------------------------------------------
    # Cache MISS — native Anthropic backend (near-passthrough)
    # -------------------------------------------------------------------
    if backend == "anthropic":
        client = _anthropic_client(x_api_key, authorization)
        payload = req.model_dump(exclude={"stream"})

        if req.stream:
            # For streaming cache misses we accumulate the full response in
            # memory so we can store it in the cache after the stream ends.
            accumulated: dict[str, Any] = {}

            async def anthropic_event_stream():
                content_blocks: dict[int, dict] = {}
                text_parts: dict[int, list[str]] = {}
                json_parts: dict[int, list[str]] = {}
                state: dict = {}

                try:
                    async for event in client.messages_stream(payload):
                        event_name = event.get("type", "message")
                        yield f"event: {event_name}\ndata: {json.dumps(event)}\n\n"

                        # Accumulate events into a full response for caching
                        if event_name == "message_start":
                            msg = event.get("message", {})
                            accumulated["id"] = msg.get("id", "")
                            accumulated["model"] = msg.get("model", req.model)
                            usage = msg.get("usage", {})
                            accumulated["input_tokens"] = usage.get("input_tokens", 0)
                        elif event_name == "content_block_start":
                            idx = event.get("index", 0)
                            content_blocks[idx] = dict(event.get("content_block", {}))
                        elif event_name == "content_block_delta":
                            idx = event.get("index", 0)
                            delta = event.get("delta", {})
                            if delta.get("type") == "text_delta":
                                text_parts.setdefault(idx, []).append(delta.get("text", ""))
                            elif delta.get("type") == "input_json_delta":
                                json_parts.setdefault(idx, []).append(delta.get("partial_json", ""))
                        elif event_name == "message_delta":
                            delta = event.get("delta", {})
                            if delta.get("stop_reason"):
                                state["stop_reason"] = delta["stop_reason"]
                            usage = event.get("usage", {})
                            if "output_tokens" in usage:
                                state["output_tokens"] = usage["output_tokens"]

                except httpx.HTTPStatusError as exc:
                    err = {
                        "type": "error",
                        "error": {
                            "type": "api_error",
                            "message": f"Anthropic API error {exc.response.status_code}: {exc.response.text}",
                        },
                    }
                    yield f"event: error\ndata: {json.dumps(err)}\n\n"
                    return

                # Store in cache after stream completes
                if cacheable and cache_key:
                    blocks: list[dict] = []
                    for idx in sorted(content_blocks):
                        block = content_blocks[idx]
                        if block.get("type") == "text":
                            block["text"] = "".join(text_parts.get(idx, []))
                        elif block.get("type") == "tool_use":
                            try:
                                block["input"] = json.loads("".join(json_parts.get(idx, [])))
                            except json.JSONDecodeError:
                                block["input"] = {"_raw": "".join(json_parts.get(idx, []))}
                        blocks.append(block)
                    full_resp = {
                        "id": accumulated.get("id", f"msg_{uuid.uuid4().hex[:24]}"),
                        "type": "message",
                        "role": "assistant",
                        "content": blocks,
                        "model": accumulated.get("model", req.model),
                        "stop_reason": state.get("stop_reason", "end_turn"),
                        "stop_sequence": None,
                        "usage": {
                            "input_tokens": accumulated.get("input_tokens", 0),
                            "output_tokens": state.get("output_tokens", 0),
                        },
                    }
                    cacheable_resp = make_cache_miss_response(full_resp, cached_tokens)
                    response_cache.set(cache_key, cacheable_resp)

            return StreamingResponse(
                anthropic_event_stream(),
                media_type="text/event-stream",
                headers={
                    "Cache-Control": "no-cache",
                    "X-Accel-Buffering": "no",
                    "X-Cache": "MISS" if cacheable else "BYPASS",
                },
            )

        try:
            upstream_resp = await client.messages(payload)
        except httpx.HTTPStatusError as exc:
            status = exc.response.status_code
            try:
                detail = exc.response.json()
            except Exception:
                detail = exc.response.text
            raise HTTPException(status_code=status, detail=detail)

        if cacheable and cache_key:
            cacheable_resp = make_cache_miss_response(upstream_resp, cached_tokens)
            response_cache.set(cache_key, cacheable_resp)
            return JSONResponse(content=cacheable_resp, headers={"X-Cache": "MISS"})

        return JSONResponse(content=upstream_resp, headers={"X-Cache": "BYPASS"})

    # -------------------------------------------------------------------
    # Cache MISS — call Groq
    # -------------------------------------------------------------------
    groq_model = resolve_model(req.model, _default_model())
    payload = anthropic_request_to_groq(req, groq_model)
    client = _groq_client(x_api_key, authorization)

    # -----------------------------------------------------------------------
    # Streaming response
    # -----------------------------------------------------------------------
    if req.stream:
        msg_id = f"msg_{uuid.uuid4().hex[:24]}"
        # For streaming cache misses we accumulate the full response in memory
        # so we can store it in the cache after the stream ends.
        accumulated: dict[str, Any] = {}

        async def event_stream():
            state: dict = {}
            # Track full content for caching
            text_parts: list[str] = []
            tool_calls_acc: dict[int, dict] = {}

            try:
                async for chunk in client.chat_stream(payload):
                    events = groq_chunk_to_anthropic_events(
                        chunk,
                        msg_id=msg_id,
                        original_model=req.model,
                        state=state,
                    )
                    for event_name, data in events:
                        yield f"event: {event_name}\ndata: {json.dumps(data)}\n\n"

                    # Accumulate text/tool deltas for caching
                    for choice in chunk.get("choices", []):
                        delta = choice.get("delta", {})
                        if delta.get("content"):
                            text_parts.append(delta["content"])
                        for tc in delta.get("tool_calls") or []:
                            i = tc.get("index", 0)
                            if i not in tool_calls_acc:
                                tool_calls_acc[i] = {
                                    "id": tc.get("id", f"call_{uuid.uuid4().hex[:8]}"),
                                    "name": tc.get("function", {}).get("name", ""),
                                    "args": "",
                                }
                            tool_calls_acc[i]["args"] += tc.get("function", {}).get("arguments", "")

                    if chunk.get("usage"):
                        accumulated["usage"] = chunk["usage"]

            except httpx.HTTPStatusError as exc:
                err = {
                    "type": "error",
                    "error": {
                        "type": "api_error",
                        "message": f"Groq API error {exc.response.status_code}: {exc.response.text}",
                    },
                }
                yield f"event: error\ndata: {json.dumps(err)}\n\n"
                return

            # Store in cache after stream completes
            if cacheable and cache_key:
                usage = accumulated.get("usage", {})
                content_blocks: list[dict] = []
                if text_parts:
                    content_blocks.append({"type": "text", "text": "".join(text_parts)})
                for tc in tool_calls_acc.values():
                    try:
                        inp = json.loads(tc["args"])
                    except json.JSONDecodeError:
                        inp = {"_raw": tc["args"]}
                    content_blocks.append(
                        {"type": "tool_use", "id": tc["id"], "name": tc["name"], "input": inp}
                    )
                full_resp = {
                    "id": msg_id,
                    "type": "message",
                    "role": "assistant",
                    "content": content_blocks,
                    "model": req.model,
                    "stop_reason": state.get("stop_reason", "end_turn"),
                    "stop_sequence": None,
                    "usage": {
                        "input_tokens": usage.get("prompt_tokens", 0),
                        "output_tokens": usage.get("completion_tokens", 0),
                    },
                }
                cacheable_resp = make_cache_miss_response(full_resp, cached_tokens)
                response_cache.set(cache_key, cacheable_resp)

        return StreamingResponse(
            event_stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
                "X-Cache": "MISS" if cacheable else "BYPASS",
            },
        )

    # -----------------------------------------------------------------------
    # Non-streaming response
    # -----------------------------------------------------------------------
    try:
        groq_resp = await client.chat(payload)
    except httpx.HTTPStatusError as exc:
        status = exc.response.status_code
        try:
            detail = exc.response.json()
        except Exception:
            detail = exc.response.text
        raise HTTPException(status_code=status, detail=detail)

    anthropic_resp = groq_response_to_anthropic(groq_resp, req.model)

    if cacheable and cache_key:
        cacheable_resp = make_cache_miss_response(anthropic_resp, cached_tokens)
        response_cache.set(cache_key, cacheable_resp)
        return JSONResponse(content=cacheable_resp, headers={"X-Cache": "MISS"})

    return JSONResponse(content=anthropic_resp, headers={"X-Cache": "BYPASS"})


# ---------------------------------------------------------------------------
# Global error handler → Anthropic error shape
# ---------------------------------------------------------------------------

@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    body = ErrorResponse(
        error=ErrorDetail(type="api_error", message=str(exc.detail))
    )
    return JSONResponse(status_code=exc.status_code, content=body.model_dump())


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    errors = exc.errors()
    parts = []
    for e in errors:
        loc = " → ".join(str(p) for p in e["loc"])
        parts.append(f"{loc}: {e['msg']}")
    message = "; ".join(parts) if parts else "Request validation failed"
    body = ErrorResponse(error=ErrorDetail(type="invalid_request_error", message=message))
    return JSONResponse(status_code=422, content=body.model_dump())


# ---------------------------------------------------------------------------
# Entry point for `uv run serve`
# ---------------------------------------------------------------------------

def start() -> None:
    import uvicorn

    uvicorn.run(
        "adaptor.main:app",
        host=os.getenv("HOST", "0.0.0.0"),
        port=int(os.getenv("PORT", "8082")),
        reload=False,
    )
