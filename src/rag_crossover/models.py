"""The one interface approaches use to call a model, plus the Anthropic implementation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

from rag_crossover.costs import Usage

MAX_OUTPUT_TOKENS = 16_000


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class Reply:
    text: str
    usage: Usage
    stop_reason: str
    tool_calls: tuple[ToolCall, ...] = ()
    # Provider content blocks, sent back unchanged on the next turn.
    raw_content: Any = field(default=None, repr=False)


class Model(Protocol):
    def send(
        self,
        system: str,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        allow_tools: bool = True,
        schema: dict[str, Any] | None = None,
    ) -> Reply: ...


class AnthropicModel:
    """Claude through the official SDK. Credentials come from the environment.

    Refusal fallbacks are deliberately off: a benchmark must not silently switch models. A refusal
    is recorded and counts as a wrong answer.
    """

    def __init__(self, name: str, effort: str) -> None:
        import anthropic

        self.name = name
        self.effort = effort
        self.client = anthropic.Anthropic()

    def send(
        self,
        system: str,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        allow_tools: bool = True,
        schema: dict[str, Any] | None = None,
    ) -> Reply:
        output_config: dict[str, Any] = {"effort": self.effort}
        if schema:
            output_config["format"] = {"type": "json_schema", "schema": schema}
        request: dict[str, Any] = {
            "model": self.name,
            "max_tokens": MAX_OUTPUT_TOKENS,
            "output_config": output_config,
            "system": [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
            "messages": messages,
        }
        if tools:
            request["tools"] = tools
            request["tool_choice"] = {"type": "auto" if allow_tools else "none"}
            # Caches the growing conversation, so each step rereads earlier results cheaply.
            request["cache_control"] = {"type": "ephemeral"}
        with self.client.messages.stream(**request) as stream:
            message = stream.get_final_message()
        usage = message.usage
        return Reply(
            text="".join(block.text for block in message.content if block.type == "text"),
            usage=Usage(
                usage.input_tokens,
                usage.output_tokens,
                usage.cache_creation_input_tokens or 0,
                usage.cache_read_input_tokens or 0,
            ),
            stop_reason=message.stop_reason or "",
            tool_calls=tuple(
                ToolCall(block.id, block.name, dict(block.input))
                for block in message.content if block.type == "tool_use"
            ),
            raw_content=message.content,
        )

    def count_tokens(self, text: str) -> int:
        counted = self.client.messages.count_tokens(
            model=self.name, messages=[{"role": "user", "content": text}]
        )
        return counted.input_tokens
