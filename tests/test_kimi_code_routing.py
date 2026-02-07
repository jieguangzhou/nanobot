from types import SimpleNamespace

from nanobot.config.schema import Config
from nanobot.providers.litellm_provider import LiteLLMProvider


def _mock_response() -> SimpleNamespace:
    message = SimpleNamespace(content="ok", tool_calls=None)
    choice = SimpleNamespace(message=message, finish_reason="stop")
    usage = SimpleNamespace(prompt_tokens=1, completion_tokens=1, total_tokens=2)
    return SimpleNamespace(choices=[choice], usage=usage)


def test_config_routes_kimi_code_to_dedicated_provider() -> None:
    cfg = Config.model_validate(
        {
            "providers": {
                "moonshot": {"api_key": "sk-moonshot"},
                "kimi_code": {"api_key": "sk-kimi-code"},
            },
            "agents": {"defaults": {"model": "kimi-code/kimi-for-coding"}},
        }
    )

    assert cfg.get_api_key() == "sk-kimi-code"
    assert cfg.get_api_base() == "https://api.kimi.com/coding/v1"


def test_config_kimi_code_does_not_fallback_to_moonshot_key() -> None:
    cfg = Config.model_validate(
        {
            "providers": {
                "moonshot": {"api_key": "sk-moonshot"},
                "kimi_code": {"api_key": ""},
            },
            "agents": {"defaults": {"model": "kimi-code/kimi-for-coding"}},
        }
    )

    assert cfg.get_api_key() is None


def test_config_default_model_does_not_fallback_to_kimi_code_key() -> None:
    cfg = Config.model_validate(
        {
            "providers": {
                "anthropic": {"api_key": ""},
                "kimi_code": {"api_key": "sk-kimi-code"},
            },
            "agents": {"defaults": {"model": "anthropic/claude-opus-4-5"}},
        }
    )

    assert cfg.get_api_key() is None


def test_config_openrouter_fallback_still_works_for_anthropic_model() -> None:
    cfg = Config.model_validate(
        {
            "providers": {
                "openrouter": {"api_key": "sk-or-v1-test"},
                "anthropic": {"api_key": ""},
            },
            "agents": {"defaults": {"model": "anthropic/claude-opus-4-5"}},
        }
    )

    assert cfg.get_api_key() == "sk-or-v1-test"


async def test_litellm_kimi_code_uses_openai_compatible_endpoint(monkeypatch) -> None:
    captured: dict = {}

    async def fake_acompletion(**kwargs):
        captured.update(kwargs)
        return _mock_response()

    monkeypatch.setattr("nanobot.providers.litellm_provider.acompletion", fake_acompletion)

    provider = LiteLLMProvider(
        api_key="sk-kimi-subscription",
        api_base="https://api.kimi.com/coding/v1",
        default_model="kimi-code/kimi-for-coding",
    )
    await provider.chat([{"role": "user", "content": "hi"}], model="kimi-code/kimi-for-coding")

    assert captured["model"] == "openai/kimi-for-coding"
    assert captured["api_base"] == "https://api.kimi.com/coding/v1"
    assert captured["extra_headers"]["User-Agent"] == "RooCode/1.0"


async def test_litellm_regular_kimi_keeps_existing_moonshot_logic(monkeypatch) -> None:
    captured: dict = {}

    async def fake_acompletion(**kwargs):
        captured.update(kwargs)
        return _mock_response()

    monkeypatch.setattr("nanobot.providers.litellm_provider.acompletion", fake_acompletion)

    provider = LiteLLMProvider(
        api_key="sk-kimi-api",
        default_model="kimi-k2.5",
    )
    await provider.chat([{"role": "user", "content": "hi"}], model="kimi-k2.5")

    assert captured["model"] == "moonshot/kimi-k2.5"
    assert captured["temperature"] == 1.0


async def test_kimi_code_injects_reasoning_content_for_assistant_tool_calls(monkeypatch) -> None:
    captured: dict = {}

    async def fake_acompletion(**kwargs):
        captured.update(kwargs)
        return _mock_response()

    monkeypatch.setattr("nanobot.providers.litellm_provider.acompletion", fake_acompletion)

    provider = LiteLLMProvider(
        api_key="sk-kimi-subscription",
        api_base="https://api.kimi.com/coding/v1",
        default_model="kimi-code/kimi-for-coding",
    )
    await provider.chat(
        [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "list files"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "list_dir", "arguments": "{\"path\":\".\"}"},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_1", "name": "list_dir", "content": "[]"},
        ],
        model="kimi-code/kimi-for-coding",
    )

    assistant_with_tool_calls = [m for m in captured["messages"] if m.get("role") == "assistant" and m.get("tool_calls")]
    assert assistant_with_tool_calls
    assert assistant_with_tool_calls[0]["reasoning_content"] == "Tool-use reasoning placeholder."
