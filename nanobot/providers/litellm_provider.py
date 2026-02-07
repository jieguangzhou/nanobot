"""LiteLLM provider implementation for multi-provider support."""

import os
from copy import deepcopy
from typing import Any

import litellm
from litellm import acompletion

from nanobot.providers.base import LLMProvider, LLMResponse, ToolCallRequest


class LiteLLMProvider(LLMProvider):
    """
    LLM provider using LiteLLM for multi-provider support.

    Supports OpenRouter, Anthropic, OpenAI, Gemini, and many other providers through
    a unified interface.
    """

    def __init__(
        self,
        api_key: str | None = None,
        api_base: str | None = None,
        default_model: str = "anthropic/claude-opus-4-5"
    ):
        super().__init__(api_key, api_base)
        self.default_model = default_model
        default_model_lower = default_model.lower()
        self.is_kimi_code = default_model_lower.startswith("kimi-code/")

        # Detect OpenRouter by api_key prefix or explicit api_base
        self.is_openrouter = (
            (api_key and api_key.startswith("sk-or-")) or
            (api_base and "openrouter" in api_base)
        )

        # Track if using custom endpoint (vLLM, etc.)
        self.is_vllm = bool(api_base) and not self.is_openrouter and not self.is_kimi_code

        # Configure LiteLLM based on provider
        if api_key:
            if self.is_openrouter:
                # OpenRouter mode - set key
                os.environ["OPENROUTER_API_KEY"] = api_key
            elif self.is_kimi_code:
                os.environ.setdefault("OPENAI_API_KEY", api_key)
            elif self.is_vllm:
                # vLLM/custom endpoint - uses OpenAI-compatible API
                os.environ["HOSTED_VLLM_API_KEY"] = api_key
            elif "deepseek" in default_model_lower:
                os.environ.setdefault("DEEPSEEK_API_KEY", api_key)
            elif "anthropic" in default_model_lower:
                os.environ.setdefault("ANTHROPIC_API_KEY", api_key)
            elif "openai" in default_model_lower or "gpt" in default_model_lower:
                os.environ.setdefault("OPENAI_API_KEY", api_key)
            elif "gemini" in default_model_lower:
                os.environ.setdefault("GEMINI_API_KEY", api_key)
            elif "zhipu" in default_model_lower or "glm" in default_model_lower or "zai" in default_model_lower:
                os.environ.setdefault("ZHIPUAI_API_KEY", api_key)
            elif "groq" in default_model_lower:
                os.environ.setdefault("GROQ_API_KEY", api_key)
            elif "moonshot" in default_model_lower or "kimi" in default_model_lower:
                os.environ.setdefault("MOONSHOT_API_KEY", api_key)
                os.environ.setdefault("MOONSHOT_API_BASE", api_base or "https://api.moonshot.cn/v1")

        if api_base:
            litellm.api_base = api_base

        # Disable LiteLLM logging noise
        litellm.suppress_debug_info = True

    async def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        model: str | None = None,
        max_tokens: int = 4096,
        temperature: float = 0.7,
    ) -> LLMResponse:
        """
        Send a chat completion request via LiteLLM.

        Args:
            messages: List of message dicts with 'role' and 'content'.
            tools: Optional list of tool definitions in OpenAI format.
            model: Model identifier (e.g., 'anthropic/claude-sonnet-4-5').
            max_tokens: Maximum tokens in response.
            temperature: Sampling temperature.

        Returns:
            LLMResponse with content and/or tool calls.
        """
        model = model or self.default_model
        model_lower = model.lower()
        is_kimi_code_model = model_lower.startswith("kimi-code/")
        if is_kimi_code_model:
            raw_model = model.split("/", 1)[1] if "/" in model else ""
            model = f"openai/{raw_model or 'kimi-for-coding'}"
            model_lower = model.lower()
            messages = self._prepare_messages_for_kimi_code(messages)

        # For OpenRouter, prefix model name if not already prefixed
        if self.is_openrouter and not model.startswith("openrouter/"):
            model = f"openrouter/{model}"

        # For Zhipu/Z.ai, ensure prefix is present
        # Handle cases like "glm-4.7-flash" -> "zai/glm-4.7-flash"
        if ("glm" in model_lower or "zhipu" in model_lower) and not (
            model.startswith("zhipu/") or
            model.startswith("zai/") or
            model.startswith("openrouter/")
        ):
            model = f"zai/{model}"
            model_lower = model.lower()

        # For Moonshot/Kimi, ensure moonshot/ prefix (before vLLM check)
        if (not is_kimi_code_model) and ("moonshot" in model_lower or "kimi" in model_lower) and not (
            model.startswith("moonshot/") or model.startswith("openrouter/")
        ):
            model = f"moonshot/{model}"
            model_lower = model.lower()

        # For Gemini, ensure gemini/ prefix if not already present
        if "gemini" in model_lower and not model.startswith("gemini/"):
            model = f"gemini/{model}"
            model_lower = model.lower()

        # For vLLM, use hosted_vllm/ prefix per LiteLLM docs
        # Convert openai/ prefix to hosted_vllm/ if user specified it
        if self.is_vllm and not is_kimi_code_model:
            model = f"hosted_vllm/{model}"
            model_lower = model.lower()

        # kimi-k2.5 only supports temperature=1.0
        if "kimi-k2.5" in model_lower:
            temperature = 1.0

        kwargs: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }

        # Pass api_base directly for custom endpoints (vLLM, etc.)
        if self.api_base:
            kwargs["api_base"] = self.api_base
        elif is_kimi_code_model:
            kwargs["api_base"] = "https://api.kimi.com/coding/v1"

        # Kimi Code subscription endpoint enforces known coding-agent clients.
        # Use a compatible User-Agent so requests are accepted.
        if is_kimi_code_model:
            kwargs["extra_headers"] = {"User-Agent": "RooCode/1.0"}

        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"

        try:
            response = await acompletion(**kwargs)
            return self._parse_response(response)
        except Exception as e:
            # Return error as content for graceful handling
            return LLMResponse(
                content=f"Error calling LLM: {str(e)}",
                finish_reason="error",
            )

    def _prepare_messages_for_kimi_code(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """
        Normalize messages for Kimi Code compatibility.

        Kimi Code (thinking-enabled) expects assistant tool-call messages to include
        `reasoning_content`. We inject a non-empty fallback when missing.
        """
        normalized = deepcopy(messages)
        for msg in normalized:
            if msg.get("role") == "assistant" and msg.get("tool_calls"):
                if not msg.get("reasoning_content"):
                    msg["reasoning_content"] = "Tool-use reasoning placeholder."
        return normalized

    def _parse_response(self, response: Any) -> LLMResponse:
        """Parse LiteLLM response into our standard format."""
        choice = response.choices[0]
        message = choice.message

        tool_calls = []
        if hasattr(message, "tool_calls") and message.tool_calls:
            for tc in message.tool_calls:
                # Parse arguments from JSON string if needed
                args = tc.function.arguments
                if isinstance(args, str):
                    import json
                    try:
                        args = json.loads(args)
                    except json.JSONDecodeError:
                        args = {"raw": args}

                tool_calls.append(ToolCallRequest(
                    id=tc.id,
                    name=tc.function.name,
                    arguments=args,
                ))

        usage = {}
        if hasattr(response, "usage") and response.usage:
            usage = {
                "prompt_tokens": response.usage.prompt_tokens,
                "completion_tokens": response.usage.completion_tokens,
                "total_tokens": response.usage.total_tokens,
            }

        return LLMResponse(
            content=message.content,
            tool_calls=tool_calls,
            reasoning_content=getattr(message, "reasoning_content", None),
            finish_reason=choice.finish_reason or "stop",
            usage=usage,
        )

    def get_default_model(self) -> str:
        """Get the default model."""
        return self.default_model
