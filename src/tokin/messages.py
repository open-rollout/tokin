from __future__ import annotations

from openai.types.chat import (
    ChatCompletionAssistantMessageParam as _AssistantMessage,
    ChatCompletionDeveloperMessageParam as DeveloperMessage,
    ChatCompletionMessageFunctionToolCallParam as FunctionToolCall,
    ChatCompletionMessageToolCallUnionParam as ToolCall,
    ChatCompletionSystemMessageParam as SystemMessage,
    ChatCompletionToolMessageParam as ToolMessage,
    ChatCompletionToolParam as ToolSchema,
    ChatCompletionUserMessageParam as UserMessage,
)


class AssistantMessage(_AssistantMessage, total=False):
    """OpenAI's assistant message plus the field reasoning models keep their thinking in."""

    reasoning_content: str


type PromptMessage = DeveloperMessage | SystemMessage | UserMessage | ToolMessage
type Message = PromptMessage | AssistantMessage


def join_text_parts(content: object) -> object:
    if isinstance(content, list) and all(part["type"] == "text" for part in content):
        return "".join(part["text"] for part in content)
    return content


__all__ = [
    "AssistantMessage",
    "DeveloperMessage",
    "FunctionToolCall",
    "Message",
    "PromptMessage",
    "SystemMessage",
    "ToolCall",
    "ToolMessage",
    "ToolSchema",
    "UserMessage",
    "join_text_parts",
]
