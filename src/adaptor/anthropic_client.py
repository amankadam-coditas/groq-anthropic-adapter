"""Thin async HTTP client for the native Anthropic Messages API."""
from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any

import httpx

ANTHROPIC_BASE_URL = "https://api.anthropic.com/v1"
MESSAGES_ENDPOINT = f"{ANTHROPIC_BASE_URL}/messages"
ANTHROPIC_VERSION = "2023-06-01"


class AnthropicClient:
    def __init__(
        self,
        api_key: str,
        timeout: float = 120.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._headers = {
            "x-api-key": api_key,
            "anthropic-version": ANTHROPIC_VERSION,
            "Content-Type": "application/json",
        }
        self._timeout = timeout
        self._transport = transport

    async def messages(self, payload: dict[str, Any]) -> dict[str, Any]:
        async with httpx.AsyncClient(
            timeout=self._timeout, transport=self._transport
        ) as client:
            resp = await client.post(
                MESSAGES_ENDPOINT, headers=self._headers, json=payload
            )
            resp.raise_for_status()
            return resp.json()

    async def messages_stream(
        self, payload: dict[str, Any]
    ) -> AsyncIterator[dict[str, Any]]:
        async with httpx.AsyncClient(
            timeout=self._timeout, transport=self._transport
        ) as client:
            async with client.stream(
                "POST", MESSAGES_ENDPOINT, headers=self._headers, json=payload
            ) as resp:
                resp.raise_for_status()
                async for line in resp.aiter_lines():
                    line = line.strip()
                    if not line or not line.startswith("data:"):
                        continue
                    raw = line[len("data:"):].strip()
                    if raw == "[DONE]":
                        return
                    try:
                        yield json.loads(raw)
                    except json.JSONDecodeError:
                        continue
