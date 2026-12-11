"""Tests for backend selection (groq|anthropic) in the FastAPI app."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).parent / "src"))

from adaptor import main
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
        {
            "message": {"role": "assistant", "content": "Hi from Groq"},
            "finish_reason": "stop",
        }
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
        yield {}


class FakeAnthropicClient:
    instances: list["FakeAnthropicClient"] = []

    def __init__(self, api_key: str) -> None:
        self.api_key = api_key
        self.messages_calls: list[dict] = []
        FakeAnthropicClient.instances.append(self)

    async def messages(self, payload: dict) -> dict:
        self.messages_calls.append(payload)
        return ANTHROPIC_RESP

    async def messages_stream(self, payload: dict):
        yield {}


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


def test_default_backend_is_groq(client, monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", GROQ_KEY)
    resp = client.post("/v1/messages", json=BASE_PAYLOAD)
    assert resp.status_code == 200
    assert resp.headers["X-Cache"] == "BYPASS"
    assert resp.json()["content"][0]["text"] == "Hi from Groq"
    assert len(FakeGroqClient.instances) == 1
    assert FakeGroqClient.instances[0].api_key == GROQ_KEY
    assert FakeAnthropicClient.instances == []


def test_anthropic_backend_via_env(client, monkeypatch):
    monkeypatch.setenv("ADAPTER_BACKEND", "anthropic")
    monkeypatch.setenv("ANTHROPIC_API_KEY", ANTHROPIC_KEY)
    resp = client.post("/v1/messages", json=BASE_PAYLOAD)
    assert resp.status_code == 200
    assert "X-Cache" in resp.headers
    assert resp.json()["id"] == "msg_123"
    assert len(FakeAnthropicClient.instances) == 1
    assert FakeAnthropicClient.instances[0].api_key == ANTHROPIC_KEY
    sent = FakeAnthropicClient.instances[0].messages_calls[0]
    assert "stream" not in sent
    assert sent["model"] == "claude-sonnet-4-5"
    assert FakeGroqClient.instances == []


def test_header_override_selects_anthropic(client, monkeypatch):
    monkeypatch.setenv("ADAPTER_BACKEND", "groq")
    monkeypatch.setenv("GROQ_API_KEY", GROQ_KEY)
    monkeypatch.setenv("ANTHROPIC_API_KEY", ANTHROPIC_KEY)
    resp = client.post(
        "/v1/messages",
        json=BASE_PAYLOAD,
        headers={"x-adapter-backend": "anthropic", "x-api-key": ANTHROPIC_KEY},
    )
    assert resp.status_code == 200
    assert resp.json()["id"] == "msg_123"
    assert len(FakeAnthropicClient.instances) == 1
    assert FakeGroqClient.instances == []


def test_header_override_selects_groq(client, monkeypatch):
    monkeypatch.setenv("ADAPTER_BACKEND", "anthropic")
    monkeypatch.setenv("ANTHROPIC_API_KEY", ANTHROPIC_KEY)
    monkeypatch.setenv("GROQ_API_KEY", GROQ_KEY)
    resp = client.post(
        "/v1/messages",
        json=BASE_PAYLOAD,
        headers={"x-adapter-backend": "groq"},
    )
    assert resp.status_code == 200
    assert resp.json()["content"][0]["text"] == "Hi from Groq"
    assert len(FakeGroqClient.instances) == 1
    assert FakeAnthropicClient.instances == []


def test_invalid_backend_rejected_with_400(client, monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", GROQ_KEY)
    resp = client.post(
        "/v1/messages",
        json=BASE_PAYLOAD,
        headers={"x-adapter-backend": "bogus"},
    )
    assert resp.status_code == 400
    body = resp.json()
    assert body["type"] == "error"
    assert "bogus" in body["error"]["message"]


def test_invalid_backend_via_env_rejected_with_400(client, monkeypatch):
    monkeypatch.setenv("ADAPTER_BACKEND", "bogus")
    monkeypatch.setenv("GROQ_API_KEY", GROQ_KEY)
    resp = client.post("/v1/messages", json=BASE_PAYLOAD)
    assert resp.status_code == 400
    assert resp.json()["type"] == "error"


def test_anthropic_missing_key_returns_401(client, monkeypatch):
    monkeypatch.setenv("ADAPTER_BACKEND", "anthropic")
    resp = client.post("/v1/messages", json=BASE_PAYLOAD)
    assert resp.status_code == 401
    body = resp.json()
    assert body["type"] == "error"
    assert "ANTHROPIC_API_KEY" in body["error"]["message"]
    assert FakeAnthropicClient.instances == []


def test_groq_missing_key_returns_401(client):
    resp = client.post("/v1/messages", json=BASE_PAYLOAD)
    assert resp.status_code == 401
    assert resp.json()["type"] == "error"


def test_anthropic_key_from_x_api_key_header(client, monkeypatch):
    monkeypatch.setenv("ADAPTER_BACKEND", "anthropic")
    resp = client.post(
        "/v1/messages", json=BASE_PAYLOAD, headers={"x-api-key": ANTHROPIC_KEY}
    )
    assert resp.status_code == 200
    assert FakeAnthropicClient.instances[0].api_key == ANTHROPIC_KEY


def test_anthropic_key_from_authorization_header(client, monkeypatch):
    monkeypatch.setenv("ADAPTER_BACKEND", "anthropic")
    resp = client.post(
        "/v1/messages",
        json=BASE_PAYLOAD,
        headers={"authorization": f"Bearer {ANTHROPIC_KEY}"},
    )
    assert resp.status_code == 200
    assert FakeAnthropicClient.instances[0].api_key == ANTHROPIC_KEY


def test_anthropic_cache_hit_on_second_request(client, monkeypatch):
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

    # Only one upstream Anthropic call was made
    assert len(FakeAnthropicClient.instances[0].messages_calls) == 1


def test_max_tokens_clamped_to_window(client, monkeypatch):
    monkeypatch.setenv("ADAPTER_BACKEND", "anthropic")
    monkeypatch.setenv("ANTHROPIC_API_KEY", ANTHROPIC_KEY)
    payload = {**BASE_PAYLOAD, "max_tokens": 100000}
    resp = client.post("/v1/messages", json=payload)
    assert resp.status_code == 200
    assert FakeAnthropicClient.instances[0].messages_calls[0]["max_tokens"] == main.MAX_TOKEN_WINDOW == 8000


# ---------------------------------------------------------------------------
# AC-1 / AC-3 / AC-4 edge cases
# ---------------------------------------------------------------------------

def test_anthropic_passthrough_uses_model_verbatim_no_mapping(client, monkeypatch):
    # claude-opus-4-7 is in MODEL_MAP (would become a llama id on the groq path);
    # the anthropic backend must forward the requested model verbatim.
    monkeypatch.setenv("ADAPTER_BACKEND", "anthropic")
    monkeypatch.setenv("ANTHROPIC_API_KEY", ANTHROPIC_KEY)
    payload = {**BASE_PAYLOAD, "model": "claude-opus-4-7"}
    resp = client.post("/v1/messages", json=payload)
    assert resp.status_code == 200
    sent = FakeAnthropicClient.instances[0].messages_calls[0]
    assert sent["model"] == "claude-opus-4-7"
    assert resp.json()["model"] == "claude-sonnet-4-5"  # native upstream response returned as-is


def test_anthropic_nonstream_x_cache_header_present(client, monkeypatch):
    monkeypatch.setenv("ADAPTER_BACKEND", "anthropic")
    monkeypatch.setenv("ANTHROPIC_API_KEY", ANTHROPIC_KEY)
    resp = client.post("/v1/messages", json=BASE_PAYLOAD)
    assert resp.headers["X-Cache"] in ("MISS", "BYPASS", "HIT")
    assert resp.headers["X-Cache"] == "BYPASS"  # no cache_control block

    resp_cached = client.post("/v1/messages", json=CACHEABLE_PAYLOAD)
    assert resp_cached.headers["X-Cache"] == "MISS"


def test_groq_path_unchanged_resolve_model_and_converter(client, monkeypatch):
    # AC-3: default backend still maps the model and converts the payload
    monkeypatch.setenv("GROQ_API_KEY", GROQ_KEY)
    payload = {**BASE_PAYLOAD, "model": "claude-haiku-4-5"}
    resp = client.post("/v1/messages", json=payload)
    assert resp.status_code == 200
    sent = FakeGroqClient.instances[0].chat_calls[0]
    assert sent["model"] == "llama-3.1-8b-instant"  # resolve_model via MODEL_MAP
    assert sent["messages"] == [{"role": "user", "content": "Hello"}]  # converted shape
    # response is Anthropic-shaped with the original requested model
    body = resp.json()
    assert body["type"] == "message"
    assert body["model"] == "claude-haiku-4-5"
    assert FakeAnthropicClient.instances == []


def test_anthropic_401_body_is_anthropic_shaped_error_response(client, monkeypatch):
    # AC-4: ErrorResponse = {"type": "error", "error": {"type": ..., "message": ...}}
    monkeypatch.setenv("ADAPTER_BACKEND", "anthropic")
    resp = client.post("/v1/messages", json=BASE_PAYLOAD)
    assert resp.status_code == 401
    body = resp.json()
    assert body["type"] == "error"
    assert set(body["error"].keys()) == {"type", "message"}
    assert isinstance(body["error"]["type"], str)
    assert "ANTHROPIC_API_KEY" in body["error"]["message"]


def test_invalid_request_returns_422_error_response(client, monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", GROQ_KEY)
    resp = client.post("/v1/messages", json={"model": "claude-sonnet-4-5"})  # missing max_tokens/messages
    assert resp.status_code == 422
    body = resp.json()
    assert body["type"] == "error"
    assert body["error"]["type"] == "invalid_request_error"


def test_empty_messages_edge_case_groq(client, monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", GROQ_KEY)
    payload = {**BASE_PAYLOAD, "messages": []}
    resp = client.post("/v1/messages", json=payload)
    assert resp.status_code == 200
    assert resp.headers["X-Cache"] == "BYPASS"
    assert len(FakeGroqClient.instances) == 1
    assert FakeAnthropicClient.instances == []


def test_empty_messages_edge_case_anthropic(client, monkeypatch):
    monkeypatch.setenv("ADAPTER_BACKEND", "anthropic")
    monkeypatch.setenv("ANTHROPIC_API_KEY", ANTHROPIC_KEY)
    payload = {**BASE_PAYLOAD, "messages": []}
    resp = client.post("/v1/messages", json=payload)
    assert resp.status_code == 200
    sent = FakeAnthropicClient.instances[0].messages_calls[0]
    assert sent["messages"] == []
