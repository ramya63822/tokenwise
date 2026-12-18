"""OpenAI-compatible request models (permissive: unknown fields are passed through)."""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class ChatMessage(BaseModel):
    model_config = ConfigDict(extra="allow")

    role: str
    content: str | list[dict[str, Any]] | None = None
    name: str | None = None


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    model: str = "auto"
    messages: list[ChatMessage] = Field(min_length=1)
    temperature: float | None = None
    top_p: float | None = None
    max_tokens: int | None = None
    stream: bool = False
    response_format: dict[str, Any] | None = None
    tools: list[dict[str, Any]] | None = None
    tool_choice: Any | None = None
    n: int | None = None
    seed: int | None = None
    stop: str | list[str] | None = None
    user: str | None = None

    def upstream_payload(self, model: str) -> dict[str, Any]:
        data = self.model_dump(exclude_none=True)
        data["model"] = model
        return data


Tier = Literal["small", "large", "fallback"]


def message_text(msg: ChatMessage) -> str:
    """Flatten a message's content to plain text (ignores non-text parts)."""
    if msg.content is None:
        return ""
    if isinstance(msg.content, str):
        return msg.content
    return " ".join(p.get("text", "") for p in msg.content if p.get("type") == "text")


def has_non_text_content(messages: list[ChatMessage]) -> bool:
    for m in messages:
        if isinstance(m.content, list) and any(p.get("type") != "text" for p in m.content):
            return True
    return False


def openai_error(message: str, type_: str, code: str | None = None) -> dict[str, Any]:
    return {"error": {"message": message, "type": type_, "code": code}}
