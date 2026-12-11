"""Tests for the fixed 8000-token max window (MAX_TOKEN_WINDOW) on POST /v1/messages."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).parent / "src"))

from adaptor import main
from adaptor.cache import build_cache_key, response_cache
from adaptor.main import app
from adaptor.models import MessagesRequest

GROQ_KEY = "gsk-test-key"
ANTHROPIC_KEY = "sk-ant-test-key"

BASE_PAYLOAD = {
    "model": "claude-sonnet-4-5",
    "max_tokens": 64,
    "messages": [{"role": "user", "content": "Hello"}],
}

CACHEABLE_PAYLOAD = {
    "model": "claude-sonnet-4-5",
    "max_tokens": 64,
    "system": [
        {"type": "text", "text": "You are a helpful assistant.", "cache_control": {"type": "ephemeral"}}
    ],
    "messages": [{"role": "user", "content": "Hello"}],
}

GROQ_RESP = {
    "id": "chatcmpl-1",
    "choices": [
        {
            "message": {"role": "assistant", "content": "Hi from Groq"},
            "finish_reason": "stop",
        }
    ],
    "usage": {"prompt_tokens": 5, "completion_tokens": 2},
}

GROQ_CHUNK = {
    "choices": [{"delta": {"content": "Hi"}, "finish_reason": "stop"}],
    "usage": {"prompt_tokens": 5, "completion_tokens": 2},
}

ANTHROPIC_RESP = {
    "id": "msg_123",
    "type": "message",
    "role": "assistant",
    "content": [{"type": "text", "text": "Hi from Anthropic"}],
    "model": "claude-sonnet-4-5",
    "stop_reason": "end_turn",
    "stop_sequence": None,
    "usage": {"input_tokens": 5, "output_tokens": 2},
}

ANTHROPIC_STREAM_EVENTS = [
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
    {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
    {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Hi"}},
    {"type": "content_block_stop", "index": 0},
    {
        "type": "message_delta",
        "delta": {"stop_reason": "end_turn", "stop_sequence": None},
        "usage": {"output_tokens": 4},
    },
    {"type": "message_stop"},
]


class FakeGroqClient:
    instances: list["FakeGroqClient"] = []

    def __init__(self, api_key: str) -> None:
        self.api_key = api_key
        self.chat_calls: list[dict] = []
        self.stream_calls: list[dict] = []
        FakeGroqClient.instances.append(self)

    async def chat(self, payload: dict) -> dict:
        self.chat_calls.append(payload)
        return GROQ_RESP

    async def chat_stream(self, payload: dict):
        self.stream_calls.append(payload)
        yield GROQ_CHUNK


class FakeAnthropicClient:
    instances: list["FakeAnthropicClient"] = []

    def __init__(self, api_key: str) -> None:
        self.api_key = api_key
        self.messages_calls: list[dict] = []
        self.stream_calls: list[dict] = []
        FakeAnthropicClient.instances.append(self)

    async def messages(self, payload: dict) -> dict:
        self.messages_calls.append(payload)
        return ANTHROPIC_RESP

    async def messages_stream(self, payload: dict):
        self.stream_calls.append(payload)
        for event in ANTHROPIC_STREAM_EVENTS:
            yield event


@pytest.fixture(autouse=True)
def _patched_clients(monkeypatch):
    FakeGroqClient.instances = []
    FakeAnthropicClient.instances = []
    response_cache._store.clear()
    monkeypatch.setattr(main, "GroqClient", FakeGroqClient)
    monkeypatch.setattr(main, "AnthropicClient", FakeAnthropicClient)
    monkeypatch.delenv("ADAPTER_BACKEND", raising=False)
    monkeypatch.setenv("GROQ_API_KEY", GROQ_KEY)
    monkeypatch.setenv("ANTHROPIC_API_KEY", ANTHROPIC_KEY)
    yield


@pytest.fixture
def client():
    return TestClient(app)


def test_max_token_window_constant_is_8000():
    assert main.MAX_TOKEN_WINDOW == 8000


# ---------------------------------------------------------------------------
# Non-streaming clamping
# ---------------------------------------------------------------------------

def test_groq_nonstream_clamps_max_tokens_over_window(client):
    payload = {**BASE_PAYLOAD, "max_tokens": 100000}
    resp = client.post("/v1/messages", json=payload)
    assert resp.status_code == 200
    assert len(FakeGroqClient.instances) == 1
    assert FakeGroqClient.instances[0].chat_calls[0]["max_tokens"] == 8000
    assert FakeAnthropicClient.instances == []


def test_anthropic_nonstream_clamps_max_tokens_over_window(client):
    payload = {**BASE_PAYLOAD, "max_tokens": 100000}
    resp = client.post(
        "/v1/messages", json=payload, headers={"x-adapter-backend": "anthropic"}
    )
    assert resp.status_code == 200
    assert len(FakeAnthropicClient.instances) == 1
    sent = FakeAnthropicClient.instances[0].messages_calls[0]
    assert sent["max_tokens"] == 8000
    assert "stream" not in sent
    assert FakeGroqClient.instances == []


def test_anthropic_env_backend_clamps_max_tokens_over_window(client, monkeypatch):
    monkeypatch.setenv("ADAPTER_BACKEND", "anthropic")
    payload = {**BASE_PAYLOAD, "max_tokens": 65536}
    resp = client.post("/v1/messages", json=payload)
    assert resp.status_code == 200
    assert FakeAnthropicClient.instances[0].messages_calls[0]["max_tokens"] == 8000


# ---------------------------------------------------------------------------
# Pass-through at or below the window
# ---------------------------------------------------------------------------

def test_groq_max_tokens_within_window_unchanged(client):
    payload = {**BASE_PAYLOAD, "max_tokens": 4096}
    resp = client.post("/v1/messages", json=payload)
    assert resp.status_code == 200
    assert FakeGroqClient.instances[0].chat_calls[0]["max_tokens"] == 4096


def test_anthropic_max_tokens_within_window_unchanged(client):
    payload = {**BASE_PAYLOAD, "max_tokens": 4096}
    resp = client.post(
        "/v1/messages", json=payload, headers={"x-adapter-backend": "anthropic"}
    )
    assert resp.status_code == 200
    assert FakeAnthropicClient.instances[0].messages_calls[0]["max_tokens"] == 4096


def test_max_tokens_exactly_at_window_unchanged(client):
    payload = {**BASE_PAYLOAD, "max_tokens": 8000}
    resp = client.post("/v1/messages", json=payload)
    assert resp.status_code == 200
    assert FakeGroqClient.instances[0].chat_calls[0]["max_tokens"] == 8000


# ---------------------------------------------------------------------------
# Cache key uses the clamped value
# ---------------------------------------------------------------------------

def test_cache_key_same_for_different_max_tokens_above_window_groq(client):
    first = client.post("/v1/messages", json={**CACHEABLE_PAYLOAD, "max_tokens": 100000})
    assert first.status_code == 200
    assert first.headers["X-Cache"] == "MISS"

    second = client.post("/v1/messages", json={**CACHEABLE_PAYLOAD, "max_tokens": 999999})
    assert second.status_code == 200
    assert second.headers["X-Cache"] == "HIT"

    assert len(FakeGroqClient.instances) == 1
    assert len(FakeGroqClient.instances[0].chat_calls) == 1
    assert FakeGroqClient.instances[0].chat_calls[0]["max_tokens"] == 8000


def test_cache_key_same_for_different_max_tokens_above_window_anthropic(client):
    headers = {"x-adapter-backend": "anthropic"}
    first = client.post(
        "/v1/messages", json={**CACHEABLE_PAYLOAD, "max_tokens": 100000}, headers=headers
    )
    assert first.status_code == 200
    assert first.headers["X-Cache"] == "MISS"

    second = client.post(
        "/v1/messages", json={**CACHEABLE_PAYLOAD, "max_tokens": 999999}, headers=headers
    )
    assert second.status_code == 200
    assert second.headers["X-Cache"] == "HIT"

    assert len(FakeAnthropicClient.instances) == 1
    assert len(FakeAnthropicClient.instances[0].messages_calls) == 1
    assert FakeAnthropicClient.instances[0].messages_calls[0]["max_tokens"] == 8000


def test_cache_key_matches_explicitly_clamped_request():
    over = MessagesRequest(**{**CACHEABLE_PAYLOAD, "max_tokens": 100000})
    over.max_tokens = min(over.max_tokens, main.MAX_TOKEN_WINDOW)
    at_window = MessagesRequest(**{**CACHEABLE_PAYLOAD, "max_tokens": 8000})
    assert build_cache_key(over) == build_cache_key(at_window)


def test_different_max_tokens_below_window_do_not_share_cache_entry(client):
    first = client.post("/v1/messages", json={**CACHEABLE_PAYLOAD, "max_tokens": 100})
    assert first.headers["X-Cache"] == "MISS"
    second = client.post("/v1/messages", json={**CACHEABLE_PAYLOAD, "max_tokens": 200})
    assert second.headers["X-Cache"] == "MISS"
    total_calls = sum(len(i.chat_calls) for i in FakeGroqClient.instances)
    assert total_calls == 2


# ---------------------------------------------------------------------------
# Streaming clamping
# ---------------------------------------------------------------------------

def test_groq_stream_clamps_max_tokens_over_window(client):
    payload = {**BASE_PAYLOAD, "max_tokens": 100000, "stream": True}
    resp = client.post("/v1/messages", json=payload)
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/event-stream")
    assert len(FakeGroqClient.instances) == 1
    assert FakeGroqClient.instances[0].stream_calls[0]["max_tokens"] == 8000
    assert FakeAnthropicClient.instances == []


def test_anthropic_stream_clamps_max_tokens_over_window(client):
    payload = {**BASE_PAYLOAD, "max_tokens": 100000, "stream": True}
    resp = client.post(
        "/v1/messages", json=payload, headers={"x-adapter-backend": "anthropic"}
    )
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/event-stream")
    assert len(FakeAnthropicClient.instances) == 1
    sent = FakeAnthropicClient.instances[0].stream_calls[0]
    assert sent["max_tokens"] == 8000
    assert "stream" not in sent
    assert FakeGroqClient.instances == []


def test_groq_stream_max_tokens_within_window_unchanged(client):
    payload = {**BASE_PAYLOAD, "max_tokens": 512, "stream": True}
    resp = client.post("/v1/messages", json=payload)
    assert resp.status_code == 200
    assert FakeGroqClient.instances[0].stream_calls[0]["max_tokens"] == 512


def test_anthropic_stream_max_tokens_within_window_unchanged(client):
    payload = {**BASE_PAYLOAD, "max_tokens": 512, "stream": True}
    resp = client.post(
        "/v1/messages", json=payload, headers={"x-adapter-backend": "anthropic"}
    )
    assert resp.status_code == 200
    assert FakeAnthropicClient.instances[0].stream_calls[0]["max_tokens"] == 512


def test_stream_cache_key_same_for_different_max_tokens_above_window_groq(client):
    first = client.post(
        "/v1/messages", json={**CACHEABLE_PAYLOAD, "max_tokens": 100000, "stream": True}
    )
    assert first.status_code == 200
    assert first.headers["X-Cache"] == "MISS"

    second = client.post(
        "/v1/messages", json={**CACHEABLE_PAYLOAD, "max_tokens": 999999, "stream": True}
    )
    assert second.status_code == 200
    assert second.headers["X-Cache"] == "HIT"
    assert second.headers["content-type"].startswith("text/event-stream")

    assert len(FakeGroqClient.instances) == 1
    assert len(FakeGroqClient.instances[0].stream_calls) == 1
    assert FakeGroqClient.instances[0].stream_calls[0]["max_tokens"] == 8000


def test_stream_cache_key_same_for_different_max_tokens_above_window_anthropic(client):
    headers = {"x-adapter-backend": "anthropic"}
    first = client.post(
        "/v1/messages",
        json={**CACHEABLE_PAYLOAD, "max_tokens": 100000, "stream": True},
        headers=headers,
    )
    assert first.status_code == 200
    assert first.headers["X-Cache"] == "MISS"

    second = client.post(
        "/v1/messages",
        json={**CACHEABLE_PAYLOAD, "max_tokens": 999999, "stream": True},
        headers=headers,
    )
    assert second.status_code == 200
    assert second.headers["X-Cache"] == "HIT"
    assert second.headers["content-type"].startswith("text/event-stream")

    assert len(FakeAnthropicClient.instances) == 1
    assert len(FakeAnthropicClient.instances[0].stream_calls) == 1
    assert FakeAnthropicClient.instances[0].stream_calls[0]["max_tokens"] == 8000
