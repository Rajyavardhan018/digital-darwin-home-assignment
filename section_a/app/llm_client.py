"""OpenAI-compatible LLM client with strict per-case call budget (<= 10 calls), pacing, and 429 backoff."""

from __future__ import annotations

import asyncio
import json
import random
import re
import time
from typing import Any

from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AsyncOpenAI,
    BadRequestError,
    RateLimitError,
)

from app.config import Settings


class LLMBudgetExceeded(RuntimeError):
    """Raised when a case exceeds the maximum allowed LLM calls (10)."""


class _AsyncRateLimiter:
    """Enforces a minimum interval between outbound LLM requests."""

    def __init__(self) -> None:
        self._lock = asyncio.Lock()
        self._last_call = 0.0

    async def wait(self, min_interval_sec: float) -> None:
        if min_interval_sec <= 0.0:
            return
        async with self._lock:
            now = time.monotonic()
            elapsed = now - self._last_call
            if elapsed < min_interval_sec:
                await asyncio.sleep(min_interval_sec - elapsed)
            self._last_call = time.monotonic()


_GLOBAL_LIMITER = _AsyncRateLimiter()


def extract_json_object(text: str) -> dict[str, Any]:
    """Parse a JSON object from raw model text, stripping <think> tags and markdown fences."""
    cleaned = re.sub(r"<think>[\s\S]*?</think>", "", text).strip()
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", cleaned)
    if fence:
        cleaned = fence.group(1).strip()
    try:
        obj = json.loads(cleaned)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    # Fallback: slice outermost braces
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        obj = json.loads(cleaned[start : end + 1])
        if isinstance(obj, dict):
            return obj
    raise ValueError(f"Could not parse JSON object from LLM response: {text[:200]}")


def _retry_after_seconds(exc: Exception) -> float | None:
    resp = getattr(exc, "response", None)
    if resp is not None:
        headers = getattr(resp, "headers", None) or {}
        val = headers.get("retry-after") or headers.get("Retry-After")
        if val is not None:
            try:
                return max(0.5, float(val))
            except (TypeError, ValueError):
                pass
    # Groq embeds "Please try again in 19.56s" or "try again in 450ms" in the error body
    msg = str(exc)
    m_sec = re.search(r"try again in\s+([0-9]+(?:\.[0-9]+)?)s\b", msg, re.IGNORECASE)
    if m_sec:
        return max(0.5, float(m_sec.group(1)) + 0.5)
    m_ms = re.search(r"try again in\s+([0-9]+(?:\.[0-9]+)?)ms\b", msg, re.IGNORECASE)
    if m_ms:
        return max(0.5, float(m_ms.group(1)) / 1000.0 + 0.5)
    return None


def _flatten_tool_history(
    messages: list[dict[str, Any]],
    force_json_instruction: bool = True,
) -> list[dict[str, Any]]:
    """Convert tool_calls/tool messages to plain text turns when tools are disabled.

    Some OpenAI-compatible servers (e.g., Groq gpt-oss-120b) reject or mis-emit
    tool-call tokens when `tools` is omitted (`tool_choice=none`) after prior tool turns.
    """
    has_tool_msgs = any(m.get("role") == "tool" or m.get("tool_calls") for m in messages)
    if not has_tool_msgs and not force_json_instruction:
        return messages

    flattened: list[dict[str, Any]] = []
    for m in messages:
        role = m.get("role")
        if role == "assistant" and m.get("tool_calls"):
            calls_desc = ", ".join(
                f"{tc['function']['name']}({tc['function'].get('arguments', '{}')})"
                for tc in m["tool_calls"]
                if isinstance(tc, dict) and isinstance(tc.get("function"), dict)
            )
            prefix = f"{m.get('content', '').strip()}\n" if m.get("content") else ""
            flattened.append(
                {"role": "assistant", "content": f"{prefix}[Called tools: {calls_desc}]"}
            )
        elif role == "tool":
            tc_id = m.get("tool_call_id", "tool")
            flattened.append(
                {"role": "user", "content": f"[Tool result ({tc_id})]: {m.get('content', '')}"}
            )
        else:
            flattened.append(dict(m))

    if force_json_instruction:
        last = flattened[-1] if flattened else {}
        if "Do NOT call any tools" not in str(last.get("content", "")):
            flattened.append(
                {
                    "role": "user",
                    "content": (
                        "All required tool outputs are provided above. "
                        "Do NOT call any tools. Respond ONLY with the requested final JSON object."
                    ),
                }
            )
    return flattened


class CaseLLMClient:
    """Tracks LLM call count for a single case and calls an OpenAI-compatible chat endpoint."""

    def __init__(
        self,
        settings: Settings,
        client: Any | None = None,
    ) -> None:
        self.settings = settings
        self.max_calls = settings.max_llm_calls_per_case
        self.calls_used = 0
        self._is_mock = client is not None
        if client is not None:
            self._client = client
        else:
            api_key = settings.llm_api_key or "ollama"
            self._client = AsyncOpenAI(
                base_url=settings.llm_base_url,
                api_key=api_key,
                max_retries=0,
            )

    @property
    def remaining_calls(self) -> int:
        return max(0, self.max_calls - self.calls_used)

    async def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.0,
        tool_choice: str | None = None,
    ) -> Any:
        if self.calls_used >= self.max_calls:
            raise LLMBudgetExceeded(
                f"Exceeded maximum LLM calls per case ({self.max_calls})"
            )
        self.calls_used += 1

        use_tools = bool(tools) and tool_choice != "none"
        prepared_messages = messages
        if not self._is_mock and not use_tools:
            prepared_messages = _flatten_tool_history(
                messages,
                force_json_instruction=any(
                    m.get("role") == "tool" or m.get("tool_calls") for m in messages
                ),
            )

        kwargs: dict[str, Any] = {
            "model": self.settings.llm_model,
            "messages": prepared_messages,
            "temperature": temperature,
            "max_tokens": 512,
        }
        if use_tools and tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = tool_choice or "auto"

        max_attempts = 1 + (0 if self._is_mock else max(0, self.settings.llm_max_retries))
        retried_no_tools = False
        tool_schema_retries = 0
        for attempt in range(max_attempts):
            if not self._is_mock:
                await _GLOBAL_LIMITER.wait(self.settings.llm_min_interval_sec)
            try:
                resp = await self._client.chat.completions.create(**kwargs)
                return resp.choices[0].message
            except BadRequestError as exc:
                err_low = str(exc).lower()
                if (
                    not retried_no_tools
                    and (
                        "tool choice is none" in err_low
                        or "called a tool" in err_low
                        or "tool_use_failed" in err_low
                    )
                ):
                    retried_no_tools = True
                    kwargs.pop("tools", None)
                    kwargs.pop("tool_choice", None)
                    kwargs["messages"] = _flatten_tool_history(
                        messages, force_json_instruction=True
                    )
                    continue
                if (
                    tool_schema_retries < 2
                    and (
                        "tool call validation failed" in err_low
                        or "did not match schema" in err_low
                        or "missing properties" in err_low
                        or "not in request.tools" in err_low
                        or "attempted to call tool" in err_low
                    )
                ):
                    tool_schema_retries += 1
                    valid_names = [
                        t["function"]["name"]
                        for t in (kwargs.get("tools") or [])
                        if isinstance(t, dict) and isinstance(t.get("function"), dict)
                    ]
                    kwargs["messages"] = list(kwargs["messages"]) + [
                        {
                            "role": "user",
                            "content": (
                                f"Your previous tool call failed validation ({exc}). "
                                f"Use ONLY tool names from {valid_names} and include ALL required arguments "
                                "(for example case_id, doc_id, applicant_id, or product_code)."
                            ),
                        }
                    ]
                    continue
                raise
            except (RateLimitError, APITimeoutError, APIConnectionError) as exc:
                if attempt >= max_attempts - 1:
                    raise
                delay = _retry_after_seconds(exc)
                if delay is None:
                    delay = min(60.0, (2.0 ** (attempt + 1)) + random.uniform(0.2, 1.2))
                await asyncio.sleep(delay)
            except APIStatusError as exc:
                status = getattr(exc, "status_code", 0)
                if status in (429, 500, 502, 503, 504) and attempt < max_attempts - 1:
                    delay = _retry_after_seconds(exc)
                    if delay is None:
                        delay = min(60.0, (2.0 ** (attempt + 1)) + random.uniform(0.2, 1.2))
                    await asyncio.sleep(delay)
                    continue
                raise
