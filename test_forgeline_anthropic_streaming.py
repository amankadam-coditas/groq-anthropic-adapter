"""Tests for anthropic-backend streaming passthrough and cache interplay."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).parent / "src"))

from adaptor import main
from adaptor.cache import build_cache_key, count_cached_tokens, make_cache_hit_response, response_cache
from adaptor.main import app
from adaptor.models import MessagesRequest

ANTHROPIC_KEY = "sk-ant-test-key"

BASE_PAYLOAD = {
    "model": "claude-sonnet-4-5",
    "max_tokens": 64,
    "messages": [{"role": "user", "content": "Hello"}],
    "stream": True,
}

CACHEABLE_PAYLOAD = {
    "model": "claude-sonnet-4-5",
    "max_tokens": 64,
    "system": [
        {"type": "text", "text": "You are a helpful assistant.", "cache_control": {"type": "ephemeral"}}
    ],
    "messages": [{"role": "user", "content": "Hello"}],
    "stream": True,
}

STREAM_EVENTS = [
    {
        "type": "message_start",
        "message": {
            "id": "msg_stream_1",
            "type": "message",
            "role": "assistant",
            "content": [],
            "model": "claude-sonnet-4-5",
            "stop_reason": None,
            "stop_sequence": None,
            "usage": {"input_tokens": 12, "output_tokens": 1},
        },
    },
    {
        "type": "content_block_start",
        "index": 0,
        "content_block": {"type": "text", "text": ""},
    },
    {
        "type": "content_block_delta",
        "index": 0,
        "delta": {"type": "text_delta", "text": "Hi "},
    },
    {
        "type": "content_block_delta",
        "index": 0,
        "delta": {"type": "text_delta", "text": "there"},
    },
    {"type": "content_block_stop", "index": 0},
    {
        "type": "message_delta",
        "delta": {"stop_reason": "end_turn", "stop_sequence": None},
        "usage": {"output_tokens": 4},
    },
    {"type": "message_stop"},
]


class FakeAnthropicClient:
    instances: list["FakeAnthropicClient"] = []
    fail_with: httpx.HTTPStatusError | None = None

    def __init__(self, api_key: str) -> None:
        self.api_key = api_key
        self.stream_calls: list[dict] = []
        FakeAnthropicClient.instances.append(self)

    async def messages(self, payload: dict) -> dict:
        raise AssertionError("messages() should not be called in streaming tests")

    async def messages_stream(self, payload: dict):
        self.stream_calls.append(payload)
        if FakeAnthropicClient.fail_with is not None:
            raise FakeAnthropicClient.fail_with
        for event in STREAM_EVENTS:
            yield event


@pytest.fixture(autouse=True)
def _patched_client(monkeypatch):
    FakeAnthropicClient.instances = []
    FakeAnthropicClient.fail_with = None
    response_cache._store.clear()
    monkeypatch.setattr(main, "AnthropicClient", FakeAnthropicClient)
    monkeypatch.setattr(main, "GroqClient", lambda api_key: (_ for _ in ()).throw(AssertionError("groq must not be used")))
    monkeypatch.delenv("ADAPTER_BACKEND", raising=False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", ANTHROPIC_KEY)
    yield


@pytest.fixture
def client():
    return TestClient(app)


def _parse_sse(body: str) -> list[tuple[str, dict]]:
    events: list[tuple[str, dict]] = []
    for block in body.strip().split("\n\n"):
        if not block.strip():
            continue
        lines = block.splitlines()
        name = ""
        data = ""
        for line in lines:
            if line.startswith("event:"):
                name = line[len("event:"):].strip()
            elif line.startswith("data:"):
                data = line[len("data:"):].strip()
        events.append((name, json.loads(data)))
    return events


def test_anthropic_stream_passthrough_replays_upstream_events(client, monkeypatch):
    monkeypatch.setenv("ADAPTER_BACKEND", "anthropic")
    resp = client.post("/v1/messages", json=BASE_PAYLOAD)

    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/event-stream")
    assert resp.headers["X-Cache"] == "BYPASS"

    events = _parse_sse(resp.text)
    assert [name for name, _ in events] == [e["type"] for e in STREAM_EVENTS]
    assert [data for _, data in events] == STREAM_EVENTS

    # Raw body uses the exact SSE framing `event: <name>\ndata: <json>\n\n`
    first = STREAM_EVENTS[0]
    assert f"event: {first['type']}\ndata: {json.dumps(first)}\n\n" in resp.text

    assert len(FakeAnthropicClient.instances) == 1
    sent = FakeAnthropicClient.instances[0].stream_calls[0]
    assert "stream" not in sent
    assert sent["model"] == "claude-sonnet-4-5"


def test_anthropic_stream_via_header_override(client):
    resp = client.post(
        "/v1/messages",
        json=BASE_PAYLOAD,
        headers={"x-adapter-backend": "anthropic"},
    )
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/event-stream")
    events = _parse_sse(resp.text)
    assert events[0][0] == "message_start"
    assert events[-1][0] == "message_stop"


def test_anthropic_stream_cache_miss_then_hit(client, monkeypatch):
    monkeypatch.setenv("ADAPTER_BACKEND", "anthropic")

    first = client.post("/v1/messages", json=CACHEABLE_PAYLOAD)
    assert first.status_code == 200
    assert first.headers["X-Cache"] == "MISS"
    assert first.headers["content-type"].startswith("text/event-stream")
    miss_events = _parse_sse(first.text)
    assert [name for name, _ in miss_events] == [e["type"] for e in STREAM_EVENTS]

    second = client.post("/v1/messages", json=CACHEABLE_PAYLOAD)
    assert second.status_code == 200
    assert second.headers["X-Cache"] == "HIT"
    assert second.headers["content-type"].startswith("text/event-stream")

    # HIT replays via cached_response_to_stream_events (message_start → … → message_stop)
    hit_events = _parse_sse(second.text)
    names = [name for name, _ in hit_events]
    assert names[0] == "message_start"
    assert names[-1] == "message_stop"
    assert "content_block_start" in names
    assert "content_block_delta" in names

    hit_by_name = {name: data for name, data in hit_events}
    start = hit_by_name["message_start"]["message"]
    assert start["id"] == "msg_stream_1"
    assert start["usage"]["input_tokens"] == 0  # no upstream call was made
    delta = next(d for n, d in hit_events if n == "content_block_delta")
    assert delta["delta"]["text"] == "Hi there"
    msg_delta = hit_by_name["message_delta"]
    assert msg_delta["delta"]["stop_reason"] == "end_turn"

    # The HIT is built by make_cache_hit_response, which populates
    # cache_read_input_tokens on the served response.
    req = MessagesRequest(**CACHEABLE_PAYLOAD)
    cached = response_cache.get(build_cache_key(req))
    assert cached is not None
    hit_resp = make_cache_hit_response(cached, count_cached_tokens(req))
    assert hit_resp["usage"]["cache_read_input_tokens"] > 0
    assert hit_resp["usage"]["input_tokens"] == 0
    assert hit_resp["usage"]["output_tokens"] == 0

    # Only one upstream Anthropic call was made across both requests
    assert len(FakeAnthropicClient.instances) == 1
    assert len(FakeAnthropicClient.instances[0].stream_calls) == 1


def test_anthropic_stream_error_event_on_upstream_http_status_error(client, monkeypatch):
    monkeypatch.setenv("ADAPTER_BACKEND", "anthropic")
    request = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    FakeAnthropicClient.fail_with = httpx.HTTPStatusError(
        "upstream 500", request=request, response=httpx.Response(500, text="boom", request=request)
    )

    resp = client.post("/v1/messages", json=BASE_PAYLOAD)
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/event-stream")

    events = _parse_sse(resp.text)
    assert len(events) == 1
    name, data = events[0]
    assert name == "error"
    assert data["type"] == "error"
    assert data["error"]["type"] == "api_error"
    assert "500" in data["error"]["message"]


def test_anthropic_stream_header_override_wins_over_env_groq(client, monkeypatch):
    monkeypatch.setenv("ADAPTER_BACKEND", "groq")
    monkeypatch.setenv("GROQ_API_KEY", "gsk-test-key")
    resp = client.post(
        "/v1/messages",
        json=BASE_PAYLOAD,
        headers={"x-adapter-backend": "anthropic", "x-api-key": ANTHROPIC_KEY},
    )
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/event-stream")
    events = _parse_sse(resp.text)
    assert [name for name, _ in events] == [e["type"] for e in STREAM_EVENTS]
    assert len(FakeAnthropicClient.instances) == 1


def test_anthropic_stream_media_type_is_text_event_stream(client, monkeypatch):
    # AC-2: response media_type is exactly text/event-stream
    monkeypatch.setenv("ADAPTER_BACKEND", "anthropic")
    resp = client.post("/v1/messages", json=BASE_PAYLOAD)
    assert resp.headers["content-type"].split(";")[0].strip() == "text/event-stream"


def test_anthropic_stream_missing_key_returns_401(client, monkeypatch):
    monkeypatch.setenv("ADAPTER_BACKEND", "anthropic")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    resp = client.post("/v1/messages", json=BASE_PAYLOAD)
    assert resp.status_code == 401
    assert resp.json()["type"] == "error"
    assert FakeAnthropicClient.instances == []
