"""Unit tests for Settings aliases and DeepSeekProvider request options."""

from __future__ import annotations

import json

import httpx
import pytest
from pydantic import SecretStr

from app.config.settings import Settings
from app.providers.deepseek import DeepSeekProvider


def test_settings_accepts_generic_llm_aliases(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in (
        "DEEPSEEK_API_KEY",
        "DEEPSEEK_BASE_URL",
        "DEEPSEEK_MODEL",
        "LLM_API_KEY",
        "LLM_BASE_URL",
        "LLM_MODEL",
        "LLM_ENABLE_THINKING",
    ):
        monkeypatch.delenv(key, raising=False)

    monkeypatch.setenv("LLM_API_KEY", "sk-generic")
    monkeypatch.setenv("LLM_BASE_URL", "https://example.invalid/v1")
    monkeypatch.setenv("LLM_MODEL", "Qwen3.5-122B-A10B")
    monkeypatch.setenv("LLM_ENABLE_THINKING", "false")

    settings = Settings(_env_file=None)
    assert settings.llm_configured is True
    assert settings.deepseek_api_key.get_secret_value() == "sk-generic"
    assert settings.deepseek_base_url == "https://example.invalid/v1"
    assert settings.deepseek_model == "Qwen3.5-122B-A10B"
    assert settings.llm_enable_thinking is False


def test_settings_prefers_deepseek_env_over_generic_alias(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-primary")
    monkeypatch.setenv("LLM_API_KEY", "sk-fallback")
    monkeypatch.setenv("DEEPSEEK_MODEL", "deepseek-chat")
    monkeypatch.setenv("LLM_MODEL", "qwen-fallback")

    settings = Settings(_env_file=None)
    assert settings.deepseek_api_key.get_secret_value() == "sk-primary"
    assert settings.deepseek_model == "deepseek-chat"


@pytest.mark.asyncio
async def test_provider_generate_sends_enable_thinking_only_when_configured() -> None:
    captured: list[dict[str, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": '{"status":"ok"}'}}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8},
            },
        )

    client = httpx.AsyncClient(
        base_url="https://example.invalid/v1",
        transport=httpx.MockTransport(handler),
    )
    try:
        s_off = Settings(
            _env_file=None,
            deepseek_api_key=SecretStr("sk-test"),
            deepseek_model="Qwen3.5-122B-A10B",
            llm_enable_thinking=False,
        )
        resp = await DeepSeekProvider(s_off, client=client).generate(
            [{"role": "user", "content": "hi"}]
        )
        assert resp.model == "Qwen3.5-122B-A10B"
        assert captured[0]["chat_template_kwargs"] == {"enable_thinking": False}

        s_default = Settings(
            _env_file=None,
            deepseek_api_key=SecretStr("sk-test"),
            llm_enable_thinking=None,
        )
        await DeepSeekProvider(s_default, client=client).generate(
            [{"role": "user", "content": "hi"}]
        )
        assert "chat_template_kwargs" not in captured[1]
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_provider_stream_sends_enable_thinking_when_configured() -> None:
    captured: list[dict[str, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(json.loads(request.content.decode("utf-8")))
        body = 'data: {"choices":[{"delta":{"content":"ok"}}]}\n\n' "data: [DONE]\n\n"
        return httpx.Response(200, text=body, headers={"content-type": "text/event-stream"})

    client = httpx.AsyncClient(
        base_url="https://example.invalid/v1",
        transport=httpx.MockTransport(handler),
    )
    try:
        settings = Settings(
            _env_file=None,
            deepseek_api_key=SecretStr("sk-test"),
            llm_enable_thinking=False,
        )
        chunks = [
            chunk
            async for chunk in DeepSeekProvider(settings, client=client).stream(
                [{"role": "user", "content": "hi"}]
            )
        ]
        assert "".join(chunks) == "ok"
        assert captured[0]["stream"] is True
        assert captured[0]["chat_template_kwargs"] == {"enable_thinking": False}
    finally:
        await client.aclose()
