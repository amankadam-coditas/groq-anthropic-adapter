"""
Bidirectional translation between the Anthropic Messages API format
and the Groq / OpenAI Chat Completions format.
"""
from __future__ import annotations

import json
import uuid
from typing import Any

from .models import (
    ContentBlock,
    DocumentBlock,
    ImageBlock,
    Message,
    MessagesRequest,
    TextBlock,
    Tool,
    ToolChoice,
    ToolResultBlock,
    ToolUseBlock,
)

# ---------------------------------------------------------------------------
# Model name mapping  (Anthropic model id → Groq model id)
# Add / override as needed; unknown names fall back to GROQ_DEFAULT_MODEL.
# ---------------------------------------------------------------------------
MODEL_MAP: dict[str, str] = {
    # Claude 4.x
    "claude-opus-4-7":          "llama-3.3-70b-versatile",
    "claude-sonnet-4-6":        "llama-3.3-70b-versatile",
    "claude-haiku-4-5":         "llama-3.1-8b-instant",
    # Claude 3.x aliases still in the wild
    "claude-3-5-sonnet-20241022": "llama-3.3-70b-versatile",
    "claude-3-5-haiku-20241022":  "llama-3.1-8b-instant",
    "claude-3-opus-20240229":     "llama-3.3-70b-versatile",
    "claude-3-sonnet-20240229":   "llama-3.3-70b-versatile",
    "claude-3-haiku-20240307":    "llama-3.1-8b-instant",
}

FINISH_REASON_MAP: dict[str, str] = {
    "stop":           "end_turn",
    "length":         "max_tokens",
    "tool_calls":     "tool_use",
    "content_filter": "end_turn",
}


def resolve_model(anthropic_model: str, default: str) -> str:
    return MODEL_MAP.get(anthropic_model, default)


# ---------------------------------------------------------------------------
# Request: Anthropic → Groq
# ---------------------------------------------------------------------------

def _system_text(system: str | list[TextBlock] | None) -> str | None:
    if system is None:
        return None
    if isinstance(system, str):
        return system
    return "\n".join(b.text for b in system if b.type == "text")


def _content_blocks_to_groq(
    blocks: list[ContentBlock],
    role: str,
) -> tuple[list[dict], list[dict]]:
    """
    Returns (groq_messages, tool_call_dicts).

    A single Anthropic message can expand into multiple Groq messages when
    tool_result blocks are present (each becomes a separate "tool" role msg).
    """
    text_blocks = [b for b in blocks if isinstance(b, TextBlock)]
    image_blocks = [b for b in blocks if isinstance(b, ImageBlock)]
    tool_use_blocks = [b for b in blocks if isinstance(b, ToolUseBlock)]
    tool_result_blocks = [b for b in blocks if isinstance(b, ToolResultBlock)]
    document_blocks = [b for b in blocks if isinstance(b, DocumentBlock)]

    # Convert document blocks to text and merge into text_blocks list
    if document_blocks:
        from .pdf import document_block_to_text
        for doc in document_blocks:
            extracted = document_block_to_text(doc)
            text_blocks = [TextBlock(type="text", text=extracted)] + text_blocks

    messages: list[dict] = []

    if tool_result_blocks:
        # user message returning tool results → one "tool" msg per result
        for tr in tool_result_blocks:
            if isinstance(tr.content, str):
                content = tr.content
            else:
                content = "\n".join(
                    b.text for b in tr.content if isinstance(b, TextBlock)
                )
            messages.append(
                {"role": "tool", "tool_call_id": tr.tool_use_id, "content": content}
            )
        # any stray text alongside tool results becomes a plain user message
        if text_blocks:
            messages.append(
                {"role": "user", "content": " ".join(b.text for b in text_blocks)}
            )
        return messages, []

    if tool_use_blocks:
        # assistant message that issued tool calls
        text = " ".join(b.text for b in text_blocks) or None
        tool_calls = [
            {
                "id": b.id,
                "type": "function",
                "function": {"name": b.name, "arguments": json.dumps(b.input)},
            }
            for b in tool_use_blocks
        ]
        msg: dict[str, Any] = {"role": "assistant", "tool_calls": tool_calls}
        if text:
            msg["content"] = text
        messages.append(msg)
        return messages, []

    # Plain text / multimodal message
    if image_blocks:
        parts: list[dict] = []
        for b in blocks:
            if isinstance(b, TextBlock):
                parts.append({"type": "text", "text": b.text})
            elif isinstance(b, ImageBlock):
                src = b.source
                if src.type == "base64":
                    url = f"data:{src.media_type};base64,{src.data}"
                else:
                    url = src.url or ""
                parts.append({"type": "image_url", "image_url": {"url": url}})
        messages.append({"role": role, "content": parts})
    else:
        text = " ".join(b.text for b in text_blocks)
        messages.append({"role": role, "content": text})

    return messages, []


def build_groq_messages(request: MessagesRequest) -> list[dict]:
    groq_messages: list[dict] = []

    system_text = _system_text(request.system)
    if system_text:
        groq_messages.append({"role": "system", "content": system_text})

    for msg in request.messages:
        if isinstance(msg.content, str):
            groq_messages.append({"role": msg.role, "content": msg.content})
        else:
            expanded, _ = _content_blocks_to_groq(msg.content, msg.role)
            groq_messages.extend(expanded)

    return groq_messages


def build_groq_tools(tools: list[Tool] | None) -> list[dict] | None:
    if not tools:
        return None
    return [
        {
            "type": "function",
            "function": {
                "name": t.name,
                "description": t.description or "",
                "parameters": t.input_schema,
            },
        }
        for t in tools
    ]


def build_groq_tool_choice(tc: ToolChoice | None) -> str | dict | None:
    if tc is None:
        return None
    if tc.type == "auto":
        return "auto"
    if tc.type == "any":
        return "required"
    # type == "tool"
    return {"type": "function", "function": {"name": tc.name}}  # type: ignore[attr-defined]


def anthropic_request_to_groq(
    request: MessagesRequest,
    groq_model: str,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": groq_model,
        "max_tokens": request.max_tokens,
        "messages": build_groq_messages(request),
    }

    tools = build_groq_tools(request.tools)
    if tools:
        payload["tools"] = tools

    tc = build_groq_tool_choice(request.tool_choice)
    if tc is not None:
        payload["tool_choice"] = tc

    if request.temperature is not None:
        payload["temperature"] = request.temperature
    if request.top_p is not None:
        payload["top_p"] = request.top_p
    if request.stop_sequences:
        payload["stop"] = request.stop_sequences
    if request.stream:
        payload["stream"] = True

    return payload


# ---------------------------------------------------------------------------
# Response: Groq → Anthropic
# ---------------------------------------------------------------------------

def groq_response_to_anthropic(
    groq_resp: dict[str, Any],
    original_model: str,
) -> dict[str, Any]:
    choice = groq_resp["choices"][0]
    message = choice["message"]
    finish_reason = choice.get("finish_reason", "stop")
    usage = groq_resp.get("usage", {})

    content_blocks: list[dict] = []

    raw_content = message.get("content") or ""
    if raw_content:
        content_blocks.append({"type": "text", "text": raw_content})

    for tc in message.get("tool_calls") or []:
        fn = tc["function"]
        try:
            inp = json.loads(fn["arguments"])
        except json.JSONDecodeError:
            inp = {"_raw": fn["arguments"]}
        content_blocks.append(
            {"type": "tool_use", "id": tc["id"], "name": fn["name"], "input": inp}
        )

    return {
        "id": groq_resp.get("id", f"msg_{uuid.uuid4().hex[:24]}"),
        "type": "message",
        "role": "assistant",
        "content": content_blocks,
        "model": original_model,
        "stop_reason": FINISH_REASON_MAP.get(finish_reason, "end_turn"),
        "stop_sequence": None,
        "usage": {
            "input_tokens": usage.get("prompt_tokens", 0),
            "output_tokens": usage.get("completion_tokens", 0),
        },
    }


# ---------------------------------------------------------------------------
# Streaming: convert Groq SSE chunks → Anthropic SSE events
# ---------------------------------------------------------------------------

def groq_chunk_to_anthropic_events(
    chunk: dict[str, Any],
    *,
    msg_id: str,
    original_model: str,
    # mutable state shared across calls for this stream
    state: dict[str, Any],
) -> list[tuple[str, dict]]:
    """
    Returns a list of (event_name, data_dict) pairs.
    `state` must be a dict passed by the caller; it tracks accumulated counts.
    """
    events: list[tuple[str, dict]] = []
    choices = chunk.get("choices", [])
    usage = chunk.get("usage")  # Groq sends usage on the final chunk

    # First chunk: emit message_start + content_block_start
    if not state.get("started"):
        state["started"] = True
        state["input_tokens"] = 0
        state["output_tokens"] = 0
        state["text_index"] = 0
        state["tool_index"] = None
        state["has_text"] = False

        events.append((
            "message_start",
            {
                "type": "message_start",
                "message": {
                    "id": msg_id,
                    "type": "message",
                    "role": "assistant",
                    "content": [],
                    "model": original_model,
                    "stop_reason": None,
                    "stop_sequence": None,
                    "usage": {"input_tokens": 0, "output_tokens": 0},
                },
            },
        ))

    if not choices:
        # Could be a usage-only final chunk
        if usage:
            state["input_tokens"] = usage.get("prompt_tokens", 0)
            state["output_tokens"] = usage.get("completion_tokens", 0)
        return events

    delta = choices[0].get("delta", {})
    finish_reason = choices[0].get("finish_reason")
    text_delta = delta.get("content") or ""
    tool_calls_delta = delta.get("tool_calls") or []

    # Text delta
    if text_delta:
        if not state.get("has_text"):
            state["has_text"] = True
            events.append((
                "content_block_start",
                {
                    "type": "content_block_start",
                    "index": state["text_index"],
                    "content_block": {"type": "text", "text": ""},
                },
            ))
        events.append((
            "content_block_delta",
            {
                "type": "content_block_delta",
                "index": state["text_index"],
                "delta": {"type": "text_delta", "text": text_delta},
            },
        ))

    # Tool call deltas
    for tc_delta in tool_calls_delta:
        tc_index = tc_delta.get("index", 0)
        # Each new tool call index gets its own content block
        block_index = state["text_index"] + 1 + tc_index
        if state.get("tool_index") != tc_index:
            state["tool_index"] = tc_index
            fn = tc_delta.get("function", {})
            events.append((
                "content_block_start",
                {
                    "type": "content_block_start",
                    "index": block_index,
                    "content_block": {
                        "type": "tool_use",
                        "id": tc_delta.get("id", f"call_{uuid.uuid4().hex[:8]}"),
                        "name": fn.get("name", ""),
                        "input": {},
                    },
                },
            ))
        fn_args = tc_delta.get("function", {}).get("arguments", "")
        if fn_args:
            events.append((
                "content_block_delta",
                {
                    "type": "content_block_delta",
                    "index": block_index,
                    "delta": {"type": "input_json_delta", "partial_json": fn_args},
                },
            ))

    # Stream finished
    if finish_reason:
        # Close text block if we opened one
        if state.get("has_text"):
            events.append((
                "content_block_stop",
                {"type": "content_block_stop", "index": state["text_index"]},
            ))
        # Close any open tool block
        if state.get("tool_index") is not None:
            block_index = state["text_index"] + 1 + state["tool_index"]
            events.append((
                "content_block_stop",
                {"type": "content_block_stop", "index": block_index},
            ))

        if usage:
            state["input_tokens"] = usage.get("prompt_tokens", 0)
            state["output_tokens"] = usage.get("completion_tokens", 0)

        events.append((
            "message_delta",
            {
                "type": "message_delta",
                "delta": {
                    "stop_reason": FINISH_REASON_MAP.get(finish_reason, "end_turn"),
                    "stop_sequence": None,
                },
                "usage": {
                    "output_tokens": state.get("output_tokens", 0),
                },
            },
        ))
        events.append(("message_stop", {"type": "message_stop"}))

    return events


# ---------------------------------------------------------------------------
# Cache-hit SSE replay: turn a full cached response dict into SSE events
# ---------------------------------------------------------------------------

def cached_response_to_stream_events(
    resp: dict[str, Any],
) -> list[tuple[str, dict]]:
    """
    Converts a complete Anthropic response dict (as returned by
    groq_response_to_anthropic / make_cache_hit_response) into the sequence
    of SSE (event_name, data) pairs that a streaming client expects.
    Used when a streaming request is served from cache.
    """
    msg_id = resp.get("id", f"msg_{uuid.uuid4().hex[:24]}")
    model = resp.get("model", "")
    usage = resp.get("usage", {})
    stop_reason = resp.get("stop_reason", "end_turn")
    content_blocks: list[dict] = resp.get("content", [])

    events: list[tuple[str, dict]] = []

    events.append((
        "message_start",
        {
            "type": "message_start",
            "message": {
                "id": msg_id,
                "type": "message",
                "role": "assistant",
                "content": [],
                "model": model,
                "stop_reason": None,
                "stop_sequence": None,
                "usage": {
                    "input_tokens": usage.get("input_tokens", 0),
                    "output_tokens": 0,
                },
            },
        },
    ))

    for idx, block in enumerate(content_blocks):
        events.append((
            "content_block_start",
            {"type": "content_block_start", "index": idx, "content_block": block},
        ))

        if block.get("type") == "text":
            events.append((
                "content_block_delta",
                {
                    "type": "content_block_delta",
                    "index": idx,
                    "delta": {"type": "text_delta", "text": block.get("text", "")},
                },
            ))
        elif block.get("type") == "tool_use":
            events.append((
                "content_block_delta",
                {
                    "type": "content_block_delta",
                    "index": idx,
                    "delta": {
                        "type": "input_json_delta",
                        "partial_json": json.dumps(block.get("input", {})),
                    },
                },
            ))

        events.append((
            "content_block_stop",
            {"type": "content_block_stop", "index": idx},
        ))

    events.append((
        "message_delta",
        {
            "type": "message_delta",
            "delta": {"stop_reason": stop_reason, "stop_sequence": None},
            "usage": {"output_tokens": usage.get("output_tokens", 0)},
        },
    ))
    events.append(("message_stop", {"type": "message_stop"}))

    return events
