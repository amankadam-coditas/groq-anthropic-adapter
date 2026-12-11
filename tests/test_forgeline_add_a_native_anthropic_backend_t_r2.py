"""Factory tests (r2) for the native Anthropic backend feature.

Covers AC-1..AC-6 of the inception spec from the spec only:
backend selection, native passthrough, SSE streaming, 401 ErrorResponse,
cache interplay, and the fixed 8000-token max window (cr-1).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from adaptor import main
from adaptor.anthropic_client import ANTHROPIC_VERSION, MESSAGES_ENDPOINT, AnthropicClient
from adaptor.cache import response_cache
from adaptor.main import app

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
        {"message": {"role": "assistant", "content": "Hi from Groq"}, "finish_reason": "stop"}
    ],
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
        FakeGroqClient.instances.append(self)

    async def chat(self, payload: dict) -> dict:
        self.chat_calls.append(payload)
        return GROQ_RESP

    async def chat_stream(self, payload: dict):
        self.chat_calls.append(payload)
        yield {"choices": [{"delta": {"content": "Hi"}, "finish_reason": "stop"}],
               "usage": {"prompt_tokens": 5, "completion_tokens": 2}}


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
        for event in STREAM_EVENTS:
            yield event


@pytest.fixture(autouse=True)
def _patched_clients(monkeypatch):
    FakeGroqClient.instances = []
    FakeAnthropicClient.instances = []
    response_cache._store.clear()
    monkeypatch.setattr(main, "GroqClient", FakeGroqClient)
    monkeypatch.setattr(main, "AnthropicClient", FakeAnthropicClient)
    monkeypatch.delenv("ADAPTER_BACKEND", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    yield


@pytest.fixture
def client():
    return TestClient(app)


def _parse_sse(body: str) -> list[tuple[str, dict]]:
    events: list[tuple[str, dict]] = []
    for block in body.strip().split("\n\n"):
        if not block.strip():
            continue
        name = ""
        data = ""
        for line in block.splitlines():
            if line.startswith("event:"):
                name = line[len("event:"):].strip()
            elif line.startswith("data:"):
                data = line[len("data:"):].strip()
        events.append((name, json.loads(data)))
    return events


# ---------------------------------------------------------------------------
# AC-1: non-streaming passthrough to the anthropic backend
# ---------------------------------------------------------------------------

def test_ac1_env_backend_anthropic_passthrough_with_x_cache(client, monkeypatch):
    monkeypatch.setenv("ADAPTER_BACKEND", "anthropic")
    monkeypatch.setenv("ANTHROPIC_API_KEY", ANTHROPIC_KEY)
    resp = client.post("/v1/messages", json=BASE_PAYLOAD)
    assert resp.status_code == 200
    assert resp.headers["X-Cache"] in ("MISS", "BYPASS", "HIT")
    body = resp.json()
    assert body == ANTHROPIC_RESP  # native JSON returned as-is
    assert len(FakeAnthropicClient.instances) == 1
    assert FakeAnthropicClient.instances[0].api_key == ANTHROPIC_KEY
    assert FakeGroqClient.instances == []
    sent = FakeAnthropicClient.instances[0].messages_calls[0]
    assert sent["model"] == "claude-sonnet-4-5"  # verbatim, no model mapping
    assert sent["max_tokens"] == 64
    assert "stream" not in sent


def test_ac1_header_backend_override_and_x_api_key(client, monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", GROQ_KEY)  # env says groq, header wins
    resp = client.post(
        "/v1/messages",
        json=BASE_PAYLOAD,
        headers={"x-adapter-backend": "anthropic", "x-api-key": ANTHROPIC_KEY},
    )
    assert resp.status_code == 200
    assert resp.json()["id"] == "msg_123"
    assert len(FakeAnthropicClient.instances) == 1
    assert FakeAnthropicClient.instances[0].api_key == ANTHROPIC_KEY
    assert FakeGroqClient.instances == []


# ---------------------------------------------------------------------------
# AC-2: streaming passthrough replays the upstream SSE event sequence
# ---------------------------------------------------------------------------

def test_ac2_anthropic_stream_replays_upstream_sse(client, monkeypatch):
    monkeypatch.setenv("ADAPTER_BACKEND", "anthropic")
    monkeypatch.setenv("ANTHROPIC_API_KEY", ANTHROPIC_KEY)
    resp = client.post("/v1/messages", json={**BASE_PAYLOAD, "stream": True})
    assert resp.status_code == 200
    assert resp.headers["content-type"].split(";")[0].strip() == "text/event-stream"
    events = _parse_sse(resp.text)
    assert [name for name, _ in events] == [e["type"] for e in STREAM_EVENTS]
    assert [data for _, data in events] == STREAM_EVENTS
    assert len(FakeAnthropicClient.instances[0].stream_calls) == 1


# ---------------------------------------------------------------------------
# AC-3: default backend remains groq, unchanged
# ---------------------------------------------------------------------------

def test_ac3_default_backend_is_groq_unchanged(client, monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", GROQ_KEY)
    resp = client.post("/v1/messages", json=BASE_PAYLOAD)
    assert resp.status_code == 200
    assert resp.headers["X-Cache"] == "BYPASS"
    body = resp.json()
    assert body["type"] == "message"
    assert body["content"][0]["text"] == "Hi from Groq"
    assert body["model"] == "claude-sonnet-4-5"  # requested model echoed
    assert len(FakeGroqClient.instances) == 1
    assert FakeAnthropicClient.instances == []


def test_ac3_groq_path_still_applies_model_map(client, monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", GROQ_KEY)
    resp = client.post("/v1/messages", json={**BASE_PAYLOAD, "model": "claude-haiku-4-5"})
    assert resp.status_code == 200
    sent = FakeGroqClient.instances[0].chat_calls[0]
    assert sent["model"] == "llama-3.1-8b-instant"  # resolve_model via MODEL_MAP


# ---------------------------------------------------------------------------
# AC-4: anthropic backend without any API key → 401 Anthropic ErrorResponse
# ---------------------------------------------------------------------------

def test_ac4_anthropic_backend_missing_key_401_error_response(client, monkeypatch):
    monkeypatch.setenv("ADAPTER_BACKEND", "anthropic")
    resp = client.post("/v1/messages", json=BASE_PAYLOAD)
    assert resp.status_code == 401
    body = resp.json()
    assert body["type"] == "error"
    assert set(body["error"].keys()) == {"type", "message"}
    assert FakeAnthropicClient.instances == []


def test_ac4_header_backend_missing_key_401(client):
    resp = client.post(
        "/v1/messages", json=BASE_PAYLOAD, headers={"x-adapter-backend": "anthropic"}
    )
    assert resp.status_code == 401
    assert resp.json()["type"] == "error"


# ---------------------------------------------------------------------------
# AC-5: cacheable request twice → second is a HIT with no upstream call
# ---------------------------------------------------------------------------

def test_ac5_cacheable_second_request_is_hit_no_upstream_call(client, monkeypatch):
    monkeypatch.setenv("ADAPTER_BACKEND", "anthropic")
    monkeypatch.setenv("ANTHROPIC_API_KEY", ANTHROPIC_KEY)

    first = client.post("/v1/messages", json=CACHEABLE_PAYLOAD)
    assert first.status_code == 200
    assert first.headers["X-Cache"] == "MISS"

    second = client.post("/v1/messages", json=CACHEABLE_PAYLOAD)
    assert second.status_code == 200
    assert second.headers["X-Cache"] == "HIT"
    usage = second.json()["usage"]
    assert usage["cache_read_input_tokens"] > 0
    assert usage["input_tokens"] == 0
    assert usage["output_tokens"] == 0

    assert len(FakeAnthropicClient.instances) == 1
    assert len(FakeAnthropicClient.instances[0].messages_calls) == 1


# ---------------------------------------------------------------------------
# AC-6 / cr-1: fixed 8000-token window clamped before cache key and dispatch
# ---------------------------------------------------------------------------

def test_ac6_max_token_window_constant_is_fixed_8000():
    assert main.MAX_TOKEN_WINDOW == 8000


def test_ac6_anthropic_payload_clamped_to_8000(client, monkeypatch):
    monkeypatch.setenv("ADAPTER_BACKEND", "anthropic")
    monkeypatch.setenv("ANTHROPIC_API_KEY", ANTHROPIC_KEY)
    resp = client.post("/v1/messages", json={**BASE_PAYLOAD, "max_tokens": 1_000_000})
    assert resp.status_code == 200
    assert FakeAnthropicClient.instances[0].messages_calls[0]["max_tokens"] == 8000


def test_ac6_groq_payload_clamped_to_8000(client, monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", GROQ_KEY)
    resp = client.post("/v1/messages", json={**BASE_PAYLOAD, "max_tokens": 1_000_000})
    assert resp.status_code == 200
    assert FakeGroqClient.instances[0].chat_calls[0]["max_tokens"] == 8000


def test_ac6_within_window_forwarded_unchanged(client, monkeypatch):
    monkeypatch.setenv("ADAPTER_BACKEND", "anthropic")
    monkeypatch.setenv("ANTHROPIC_API_KEY", ANTHROPIC_KEY)
    for value in (1, 64, 7999, 8000):
        resp = client.post("/v1/messages", json={**BASE_PAYLOAD, "max_tokens": value})
        assert resp.status_code == 200
        assert FakeAnthropicClient.instances[-1].messages_calls[-1]["max_tokens"] == value


def test_ac6_cache_key_computed_from_clamped_value(client, monkeypatch):
    monkeypatch.setenv("ADAPTER_BACKEND", "anthropic")
    monkeypatch.setenv("ANTHROPIC_API_KEY", ANTHROPIC_KEY)
    first = client.post("/v1/messages", json={**CACHEABLE_PAYLOAD, "max_tokens": 100_000})
    assert first.headers["X-Cache"] == "MISS"
    second = client.post("/v1/messages", json={**CACHEABLE_PAYLOAD, "max_tokens": 999_999})
    assert second.headers["X-Cache"] == "HIT"  # same clamped key
    assert len(FakeAnthropicClient.instances[0].messages_calls) == 1


def test_ac6_stream_clamped_for_both_backends(client, monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", GROQ_KEY)
    monkeypatch.setenv("ANTHROPIC_API_KEY", ANTHROPIC_KEY)
    resp = client.post("/v1/messages", json={**BASE_PAYLOAD, "max_tokens": 50_000, "stream": True})
    assert resp.headers["content-type"].startswith("text/event-stream")
    assert FakeGroqClient.instances[0].chat_calls[0]["max_tokens"] == 8000

    resp = client.post(
        "/v1/messages",
        json={**BASE_PAYLOAD, "max_tokens": 50_000, "stream": True},
        headers={"x-adapter-backend": "anthropic"},
    )
    assert resp.headers["content-type"].startswith("text/event-stream")
    assert FakeAnthropicClient.instances[0].stream_calls[0]["max_tokens"] == 8000


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------

def test_edge_invalid_backend_value_400(client, monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", GROQ_KEY)
    resp = client.post(
        "/v1/messages", json=BASE_PAYLOAD, headers={"x-adapter-backend": "bogus"}
    )
    assert resp.status_code == 400
    assert resp.json()["type"] == "error"


def test_edge_invalid_request_body_422_error_response(client, monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", GROQ_KEY)
    resp = client.post("/v1/messages", json={"model": "claude-sonnet-4-5"})
    assert resp.status_code == 422
    body = resp.json()
    assert body["type"] == "error"
    assert body["error"]["type"] == "invalid_request_error"


def test_edge_empty_messages_anthropic_backend(client, monkeypatch):
    monkeypatch.setenv("ADAPTER_BACKEND", "anthropic")
    monkeypatch.setenv("ANTHROPIC_API_KEY", ANTHROPIC_KEY)
    resp = client.post("/v1/messages", json={**BASE_PAYLOAD, "messages": []})
    assert resp.status_code == 200
    assert FakeAnthropicClient.instances[0].messages_calls[0]["messages"] == []


def test_edge_anthropic_key_from_authorization_bearer(client, monkeypatch):
    monkeypatch.setenv("ADAPTER_BACKEND", "anthropic")
    resp = client.post(
        "/v1/messages",
        json=BASE_PAYLOAD,
        headers={"authorization": f"Bearer {ANTHROPIC_KEY}"},
    )
    assert resp.status_code == 200
    assert FakeAnthropicClient.instances[0].api_key == ANTHROPIC_KEY


# ---------------------------------------------------------------------------
# AnthropicClient contract (endpoint + headers), via mock transport
# ---------------------------------------------------------------------------

def test_anthropic_client_posts_to_messages_endpoint_with_headers():
    import asyncio

    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["method"] = request.method
        captured["headers"] = dict(request.headers)
        captured["body"] = json.loads(request.content.decode())
        return httpx.Response(200, json=ANTHROPIC_RESP)

    async def run():
        client = AnthropicClient(
            api_key=ANTHROPIC_KEY, transport=httpx.MockTransport(handler)
        )
        return await client.messages(BASE_PAYLOAD)

    result = asyncio.run(run())
    assert result == ANTHROPIC_RESP
    assert captured["method"] == "POST"
    assert captured["url"] == MESSAGES_ENDPOINT == "https://api.anthropic.com/v1/messages"
    assert captured["headers"]["x-api-key"] == ANTHROPIC_KEY
    assert captured["headers"]["anthropic-version"] == ANTHROPIC_VERSION
    assert captured["body"] == BASE_PAYLOAD


def test_anthropic_client_stream_yields_parsed_events_and_stops_at_done():
    import asyncio

    sse_body = "".join(f"data: {json.dumps(e)}\n\n" for e in STREAM_EVENTS) + "data: [DONE]\n\n"

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=sse_body, headers={"Content-Type": "text/event-stream"})

    async def run():
        client = AnthropicClient(
            api_key=ANTHROPIC_KEY, transport=httpx.MockTransport(handler)
        )
        return [event async for event in client.messages_stream(BASE_PAYLOAD)]

    assert asyncio.run(run()) == STREAM_EVENTS
