"""Unit tests for OpenAI-compatible schema sanitization, 429 retry backoff, and JSON extraction."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import patch

import httpx
from openai import BadRequestError, RateLimitError

from app.config import SECTION_A_DIR, Settings
from app.llm_client import CaseLLMClient, extract_json_object
from app.mcp_client import _sanitize_json_schema


def test_sanitize_json_schema_removes_anyof_null_and_defaults() -> None:
    raw = {
        "type": "object",
        "title": "required_docsArguments",
        "properties": {
            "product_code": {"title": "Product Code", "type": "string"},
            "present_doc_types": {
                "anyOf": [{"items": {"type": "string"}, "type": "array"}, {"type": "null"}],
                "default": None,
                "title": "Present Doc Types",
            },
        },
        "required": ["product_code"],
    }
    cleaned = _sanitize_json_schema(raw)
    assert "title" not in cleaned
    prop = cleaned["properties"]["present_doc_types"]
    assert "anyOf" not in prop
    assert "default" not in prop
    assert prop == {"items": {"type": "string"}, "type": "array"}


def test_extract_json_object_strips_think_and_fences() -> None:
    raw = "<think>reasoning here</think>\n```json\n{\"action\": \"delegate\", \"case_id\": \"C0601\"}\n```"
    parsed = extract_json_object(raw)
    assert parsed == {"action": "delegate", "case_id": "C0601"}


def test_case_llm_client_retries_429_without_consuming_extra_budget() -> None:
    attempts = 0

    class _FakeCompletions:
        async def create(self, **kwargs):
            nonlocal attempts
            attempts += 1
            if attempts < 3:
                req = httpx.Request("POST", "https://example.com/v1/chat/completions")
                resp = httpx.Response(429, headers={"Retry-After": "0.01"}, request=req)
                raise RateLimitError("Rate limited", response=resp, body=None)
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content='{"ok": true}', tool_calls=[]))]
            )

    settings = Settings(
        data_db=SECTION_A_DIR / "data" / "kosh.db",
        docs_dir=SECTION_A_DIR / "data" / "docs",
        llm_base_url="https://example.com/v1",
        llm_api_key="test",
        llm_model="test-model",
        llm_max_retries=4,
        llm_min_interval_sec=0.0,
    )
    client = CaseLLMClient(settings)
    client._is_mock = False
    client._client = SimpleNamespace(chat=SimpleNamespace(completions=_FakeCompletions()))

    async def _run() -> None:
        with patch("app.llm_client.asyncio.sleep", return_value=None):
            msg = await client.chat(messages=[{"role": "user", "content": "hi"}])
        assert msg.content == '{"ok": true}'
        assert attempts == 3
        assert client.calls_used == 1

    asyncio.run(_run())


def test_case_llm_client_recovers_from_tool_choice_none_bad_request() -> None:
    calls: list[dict] = []

    class _FakeCompletions:
        async def create(self, **kwargs):
            calls.append(kwargs)
            if len(calls) == 1:
                req = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
                resp = httpx.Response(400, request=req)
                raise BadRequestError(
                    "Tool choice is none, but model called a tool",
                    response=resp,
                    body={"error": {"message": "Tool choice is none, but model called a tool"}},
                )
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content='{"doc_types": {"D0001": "id_card"}}', tool_calls=[]))]
            )

    settings = Settings(
        data_db=SECTION_A_DIR / "data" / "kosh.db",
        docs_dir=SECTION_A_DIR / "data" / "docs",
        llm_base_url="https://api.groq.com/openai/v1",
        llm_api_key="test",
        llm_model="openai/gpt-oss-120b",
        llm_max_retries=3,
        llm_min_interval_sec=0.0,
    )
    client = CaseLLMClient(settings)
    client._is_mock = False
    client._client = SimpleNamespace(chat=SimpleNamespace(completions=_FakeCompletions()))

    msgs = [
        {"role": "system", "content": "You are classifier_agent."},
        {"role": "user", "content": "Classify C0601"},
        {
            "role": "assistant",
            "tool_calls": [
                {"id": "call_1", "type": "function", "function": {"name": "doc_get_text", "arguments": '{"doc_id": "D0001"}'}}
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": '{"doc_id": "D0001", "text": "PAN Card"}'},
    ]

    async def _run() -> None:
        msg = await client.chat(messages=msgs, tools=None)
        assert msg.content == '{"doc_types": {"D0001": "id_card"}}'
        assert len(calls) == 2
        assert "tools" not in calls[0]
        assert "tool_choice" not in calls[0]
        assert "tools" not in calls[1]
        assert "tool_choice" not in calls[1]
        # Tool history was flattened into plain text roles so Harmony/Groq won't re-emit a tool call
        assert all(m["role"] != "tool" and "tool_calls" not in m for m in calls[1]["messages"])
        assert client.calls_used == 1

    asyncio.run(_run())


def test_case_llm_client_recovers_from_tool_schema_validation_bad_request() -> None:
    calls: list[dict] = []

    class _FakeCompletions:
        async def create(self, **kwargs):
            calls.append(kwargs)
            if len(calls) == 1:
                req = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
                resp = httpx.Response(400, request=req)
                raise BadRequestError(
                    "tool call validation failed: parameters for tool case_get did not match schema: errors: [missing properties: 'case_id']",
                    response=resp,
                    body=None,
                )
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content='{"ok": true}', tool_calls=[]))]
            )

    settings = Settings(
        data_db=SECTION_A_DIR / "data" / "kosh.db",
        docs_dir=SECTION_A_DIR / "data" / "docs",
        llm_base_url="https://api.groq.com/openai/v1",
        llm_api_key="test",
        llm_model="qwen/qwen3.8-27b",
        llm_max_retries=3,
        llm_min_interval_sec=0.0,
    )
    client = CaseLLMClient(settings)
    client._is_mock = False
    client._client = SimpleNamespace(chat=SimpleNamespace(completions=_FakeCompletions()))

    async def _run() -> None:
        msg = await client.chat(
            messages=[{"role": "user", "content": "Check C0602"}],
            tools=[{"type": "function", "function": {"name": "case_get", "parameters": {"type": "object"}}}],
        )
        assert msg.content == '{"ok": true}'
        assert len(calls) == 2
        assert "failed validation" in calls[1]["messages"][-1]["content"]
        assert client.calls_used == 1

    asyncio.run(_run())
