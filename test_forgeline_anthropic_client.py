"""Tests for AnthropicClient (native Anthropic Messages API)."""
from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).parent / "src"))

from adaptor.anthropic_client import MESSAGES_ENDPOINT, AnthropicClient

API_KEY = "sk-ant-test-key"

PAYLOAD = {
    "model": "claude-sonnet-4-5",
    "max_tokens": 64,
    "messages": [{"role": "user", "content": "Hello"}],
}


def _request_handler(request: httpx.Request) -> httpx.Response:
    assert request.url == MESSAGES_ENDPOINT
    return httpx.Response(200, json={"id": "msg_123", "type": "message"})


def _make_client(handler) -> AnthropicClient:
    transport = httpx.MockTransport(handler)
    return AnthropicClient(api_key=API_KEY, timeout=5.0, transport=transport)


def test_messages_posts_and_returns_json():
    async def run():
        client = _make_client(_request_handler)
        return await client.messages(PAYLOAD)

    result = asyncio.run(run())
    assert result == {"id": "msg_123", "type": "message"}


def test_messages_sends_anthropic_headers_and_payload():
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["headers"] = dict(request.headers)
        captured["body"] = json.loads(request.content.decode())
        return httpx.Response(200, json={"ok": True})

    async def run():
        client = _make_client(handler)
        await client.messages(PAYLOAD)

    asyncio.run(run())

    assert captured["headers"]["x-api-key"] == API_KEY
    assert captured["headers"]["anthropic-version"] == "2023-06-01"
    assert captured["headers"]["content-type"] == "application/json"
    assert captured["body"] == PAYLOAD


def test_messages_error_propagates():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"type": "error", "error": {"type": "authentication_error", "message": "bad key"}})

    async def run():
        client = _make_client(handler)
        await client.messages(PAYLOAD)

    with pytest.raises(httpx.HTTPStatusError) as exc_info:
        asyncio.run(run())
    assert exc_info.value.response.status_code == 401


def test_messages_stream_yields_parsed_sse_events():
    events = [
        {"type": "message_start", "message": {"id": "msg_1"}},
        {"type": "content_block_delta", "delta": {"type": "text_delta", "text": "Hi"}},
        {"type": "message_delta", "delta": {"stop_reason": "end_turn"}},
    ]
    sse_body = "".join(f"data: {json.dumps(e)}\n\n" for e in events) + "data: [DONE]\n\n"

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=sse_body, headers={"Content-Type": "text/event-stream"})

    async def run():
        client = _make_client(handler)
        return [event async for event in client.messages_stream(PAYLOAD)]

    received = asyncio.run(run())
    assert received == events


def test_messages_stream_sends_headers_and_skips_done():
    captured: dict = {}
    sse_body = "event: message_start\ndata: {\"type\": \"message_start\"}\n\ndata: [DONE]\n\n"

    def handler(request: httpx.Request) -> httpx.Response:
        captured["headers"] = dict(request.headers)
        captured["body"] = json.loads(request.content.decode())
        return httpx.Response(200, content=sse_body, headers={"Content-Type": "text/event-stream"})

    async def run():
        client = _make_client(handler)
        return [event async for event in client.messages_stream(PAYLOAD)]

    received = asyncio.run(run())

    assert received == [{"type": "message_start"}]
    assert captured["headers"]["x-api-key"] == API_KEY
    assert captured["headers"]["anthropic-version"] == "2023-06-01"
    assert captured["body"] == PAYLOAD


def test_messages_stream_error_propagates():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, json={"type": "error"})

    async def run():
        client = _make_client(handler)
        async for _ in client.messages_stream(PAYLOAD):
            pass

    with pytest.raises(httpx.HTTPStatusError) as exc_info:
        asyncio.run(run())
    assert exc_info.value.response.status_code == 429


def test_messages_posts_to_anthropic_messages_endpoint():
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["method"] = request.method
        return httpx.Response(200, json={"ok": True})

    async def run():
        client = _make_client(handler)
        await client.messages(PAYLOAD)

    asyncio.run(run())
    assert captured["method"] == "POST"
    assert captured["url"] == "https://api.anthropic.com/v1/messages"


def test_messages_stream_skips_blank_event_and_malformed_lines():
    sse_body = (
        "\n"
        "event: message_start\n"
        'data: {"type": "message_start"}\n'
        "\n"
        "data: not-json{{{\n"
        "\n"
        'data: {"type": "message_stop"}\n'
        "\n"
        "data: [DONE]\n"
        "\n"
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=sse_body, headers={"Content-Type": "text/event-stream"})

    async def run():
        client = _make_client(handler)
        return [event async for event in client.messages_stream(PAYLOAD)]

    received = asyncio.run(run())
    assert received == [{"type": "message_start"}, {"type": "message_stop"}]
