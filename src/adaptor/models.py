"""Pydantic models that mirror the Anthropic Messages API surface."""
from __future__ import annotations

from typing import Any, Literal, Optional, Union
from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Content block types (request side)
# ---------------------------------------------------------------------------

class CacheControl(BaseModel):
    type: Literal["ephemeral"] = "ephemeral"


class TextBlock(BaseModel):
    type: Literal["text"]
    text: str
    cache_control: Optional[CacheControl] = None


class ImageSource(BaseModel):
    type: Literal["base64", "url"]
    media_type: Optional[str] = None  # e.g. "image/png"
    data: Optional[str] = None        # base64-encoded bytes
    url: Optional[str] = None


class ImageBlock(BaseModel):
    type: Literal["image"]
    source: ImageSource
    cache_control: Optional[CacheControl] = None


class ToolUseBlock(BaseModel):
    """Assistant emitting a tool call."""
    type: Literal["tool_use"]
    id: str
    name: str
    input: dict[str, Any]
    cache_control: Optional[CacheControl] = None


class ToolResultBlock(BaseModel):
    """User returning a tool result."""
    type: Literal["tool_result"]
    tool_use_id: str
    content: Union[str, list[Union[TextBlock, ImageBlock]]]
    is_error: Optional[bool] = None
    cache_control: Optional[CacheControl] = None


class DocumentSource(BaseModel):
    type: Literal["base64", "url"]
    media_type: str          # "application/pdf", "text/plain", etc.
    data: Optional[str] = None   # base64-encoded bytes (for type="base64")
    url: Optional[str] = None    # (for type="url", future use)


class DocumentBlock(BaseModel):
    """An inline document (PDF, plain text, …) passed as a content block."""
    type: Literal["document"]
    source: DocumentSource
    title: Optional[str] = None
    context: Optional[str] = None  # extra instructions about this doc
    cache_control: Optional[CacheControl] = None


ContentBlock = Union[TextBlock, ImageBlock, ToolUseBlock, ToolResultBlock, DocumentBlock]


# ---------------------------------------------------------------------------
# Message
# ---------------------------------------------------------------------------

class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: Union[str, list[ContentBlock]]


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------

class Tool(BaseModel):
    name: str
    description: Optional[str] = None
    input_schema: dict[str, Any]  # JSON Schema object
    cache_control: Optional[CacheControl] = None


class ToolChoiceAuto(BaseModel):
    type: Literal["auto"]


class ToolChoiceAny(BaseModel):
    type: Literal["any"]


class ToolChoiceTool(BaseModel):
    type: Literal["tool"]
    name: str


ToolChoice = Union[ToolChoiceAuto, ToolChoiceAny, ToolChoiceTool]


# ---------------------------------------------------------------------------
# Request
# ---------------------------------------------------------------------------

class MessagesRequest(BaseModel):
    model: str
    max_tokens: int
    messages: list[Message]
    system: Optional[Union[str, list[TextBlock]]] = None
    tools: Optional[list[Tool]] = None
    tool_choice: Optional[ToolChoice] = None
    temperature: Optional[float] = None
    top_p: Optional[float] = None
    top_k: Optional[int] = None
    stop_sequences: Optional[list[str]] = None
    stream: Optional[bool] = False
    metadata: Optional[dict[str, Any]] = None


# ---------------------------------------------------------------------------
# Response
# ---------------------------------------------------------------------------

class Usage(BaseModel):
    input_tokens: int
    output_tokens: int


class MessagesResponse(BaseModel):
    id: str
    type: Literal["message"] = "message"
    role: Literal["assistant"] = "assistant"
    content: list[Union[TextBlock, ToolUseBlock]]
    model: str
    stop_reason: Optional[str] = None
    stop_sequence: Optional[str] = None
    usage: Usage


# ---------------------------------------------------------------------------
# Streaming event types (Anthropic SSE)
# ---------------------------------------------------------------------------

class StreamMessageStart(BaseModel):
    type: Literal["message_start"] = "message_start"
    message: dict[str, Any]


class StreamContentBlockStart(BaseModel):
    type: Literal["content_block_start"] = "content_block_start"
    index: int
    content_block: dict[str, Any]


class StreamContentBlockDelta(BaseModel):
    type: Literal["content_block_delta"] = "content_block_delta"
    index: int
    delta: dict[str, Any]


class StreamContentBlockStop(BaseModel):
    type: Literal["content_block_stop"] = "content_block_stop"
    index: int


class StreamMessageDelta(BaseModel):
    type: Literal["message_delta"] = "message_delta"
    delta: dict[str, Any]
    usage: dict[str, Any]


class StreamMessageStop(BaseModel):
    type: Literal["message_stop"] = "message_stop"


# ---------------------------------------------------------------------------
# Error
# ---------------------------------------------------------------------------

class ErrorDetail(BaseModel):
    type: str
    message: str


class ErrorResponse(BaseModel):
    type: Literal["error"] = "error"
    error: ErrorDetail
