"""LLM provider abstractions and concrete streaming implementations."""

from app.llm.base import (
    BaseLLMProvider,
    LLMChunk,
    LLMMessage,
    LLMModelInfo,
    LLMToolCall,
)
from app.llm.mock_provider import MockLLMProvider
from app.llm.ollama_provider import OllamaProvider
from app.llm.tool_parser import (
    MAX_TOOL_ITERATIONS,
    ToolArgumentParseError,
    build_fallback_choices,
    extract_fenced_charts,
    repair_tool_arguments,
    sanitize_markdown_images,
)
from app.llm.tools import (
    ToolExecutionResult,
    execute_tool,
    get_tool_definitions,
)

__all__ = [
    "BaseLLMProvider",
    "LLMChunk",
    "LLMMessage",
    "LLMModelInfo",
    "LLMToolCall",
    "MAX_TOOL_ITERATIONS",
    "MockLLMProvider",
    "OllamaProvider",
    "ToolArgumentParseError",
    "ToolExecutionResult",
    "build_fallback_choices",
    "execute_tool",
    "extract_fenced_charts",
    "get_tool_definitions",
    "repair_tool_arguments",
    "sanitize_markdown_images",
]
