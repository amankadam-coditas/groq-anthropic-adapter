"""Thin async HTTP client for the Groq Chat Completions endpoint."""
from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any

import httpx

GROQ_BASE_URL = "https://api.groq.com/openai/v1"
CHAT_ENDPOINT = f"{GROQ_BASE_URL}/chat/completions"


class GroqClient:
    def __init__(self, api_key: str, timeout: float = 120.0) -> None:
        self._headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        self._timeout = timeout

    async def chat(self, payload: dict[str, Any]) -> dict[str, Any]:
        async with httpx.AsyncClient(timeout=self._timeout) as client:
            resp = await client.post(
                CHAT_ENDPOINT, headers=self._headers, json=payload
            )
            resp.raise_for_status()
            return resp.json()

    async def chat_stream(
        self, payload: dict[str, Any]
    ) -> AsyncIterator[dict[str, Any]]:
        async with httpx.AsyncClient(timeout=self._timeout) as client:
            async with client.stream(
                "POST", CHAT_ENDPOINT, headers=self._headers, json=payload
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
