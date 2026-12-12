"""Stdio MCP client manager for doc_store, case_db, and kyc_rules servers."""

from __future__ import annotations

import json
import os
import sys
import time
from contextlib import AsyncExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from mcp import ClientSession, StdioServerParameters, stdio_client
from mcp.types import TextContent

from app.config import SECTION_A_DIR, Settings
from app.trace import TraceWriter


class MCPToolFailure(RuntimeError):
    """Raised when an MCP tool call fails even after retry."""

    def __init__(self, tool_name: str, reason: str) -> None:
        super().__init__(f"Tool '{tool_name}' failed after retry: {reason}")
        self.tool_name = tool_name
        self.reason = reason


def _sanitize_json_schema(node: Any) -> Any:
    """Simplify Pydantic v2 JSON Schema (e.g. anyOf[..., null], default, title) for strict OpenAI-compat providers."""
    if isinstance(node, list):
        return [_sanitize_json_schema(x) for x in node]
    if not isinstance(node, dict):
        return node

    cleaned: dict[str, Any] = {}
    if "anyOf" in node and isinstance(node["anyOf"], list):
        non_null = [opt for opt in node["anyOf"] if not (isinstance(opt, dict) and opt.get("type") == "null")]
        if len(non_null) == 1:
            merged = dict(non_null[0])
            if "description" in node and "description" not in merged:
                merged["description"] = node["description"]
            return _sanitize_json_schema(merged)

    for k, v in node.items():
        if k in {"default", "title"}:
            continue
        cleaned[k] = _sanitize_json_schema(v)
    return cleaned


@dataclass
class RegisteredTool:
    server_name: str
    name: str
    description: str
    input_schema: dict[str, Any]
    session: ClientSession

    def to_openai_tool(self) -> dict[str, Any]:
        params = _sanitize_json_schema(self.input_schema or {"type": "object", "properties": {}})
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description or f"MCP tool {self.name} on {self.server_name}",
                "parameters": params,
            },
        }


class MCPToolbox:
    """Manages stdio connections to the 3 MCP servers and executes tool calls with retry."""

    SERVER_MODULES = {
        "doc_store": "servers.doc_store_server",
        "case_db": "servers.case_db_server",
        "kyc_rules": "servers.kyc_rules_server",
    }

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._exit_stack = AsyncExitStack()
        self.sessions: dict[str, ClientSession] = {}
        self.tools: dict[str, RegisteredTool] = {}

    async def __aenter__(self) -> MCPToolbox:
        env = os.environ.copy()
        env["DATA_DB"] = str(self.settings.data_db)
        env["DOCS_DIR"] = str(self.settings.docs_dir)
        env["PYTHONPATH"] = str(SECTION_A_DIR)
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONUTF8"] = "1"

        for server_name, module in self.SERVER_MODULES.items():
            params = StdioServerParameters(
                command=sys.executable,
                args=["-m", module],
                env=env,
                cwd=str(SECTION_A_DIR),
            )
            read_stream, write_stream = await self._exit_stack.enter_async_context(
                stdio_client(params)
            )
            session = await self._exit_stack.enter_async_context(
                ClientSession(read_stream, write_stream)
            )
            await session.initialize()
            self.sessions[server_name] = session

            list_resp = await session.list_tools()
            for tool in list_resp.tools:
                self.tools[tool.name] = RegisteredTool(
                    server_name=server_name,
                    name=tool.name,
                    description=tool.description or "",
                    input_schema=tool.input_schema,
                    session=session,
                )
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await self._exit_stack.aclose()

    def openai_tools_for_servers(self, server_names: list[str] | None = None) -> list[dict[str, Any]]:
        selected = []
        for t in self.tools.values():
            if server_names is None or t.server_name in server_names:
                selected.append(t.to_openai_tool())
        return selected

    def _extract_result_payload(self, result: Any) -> tuple[bool, Any]:
        is_err = bool(getattr(result, "is_error", False))
        structured = getattr(result, "structured_content", None)
        if not is_err and structured is not None:
            return False, structured

        text_parts: list[str] = []
        for block in getattr(result, "content", []) or []:
            if isinstance(block, TextContent):
                text_parts.append(block.text)
            elif hasattr(block, "text"):
                text_parts.append(str(block.text))
        raw_text = "\n".join(text_parts).strip()
        if is_err:
            return True, raw_text or "Tool returned is_error=True"
        if not raw_text:
            return False, {}
        try:
            return False, json.loads(raw_text)
        except json.JSONDecodeError:
            return False, {"text": raw_text}

    async def call_tool(
        self,
        agent_name: str,
        tool_name: str,
        arguments: dict[str, Any],
        trace: TraceWriter,
    ) -> Any:
        if tool_name not in self.tools:
            trace.log(
                agent=agent_name,
                event="error",
                tool=tool_name,
                args=arguments,
                status="unknown_tool",
                latency_ms=0.0,
            )
            raise MCPToolFailure(tool_name, f"Unknown tool '{tool_name}'")

        reg = self.tools[tool_name]
        max_attempts = 1 + max(0, self.settings.mcp_tool_retries)
        last_error = "unknown error"

        for attempt in range(1, max_attempts + 1):
            trace.log(
                agent=agent_name,
                event="tool_call",
                tool=tool_name,
                args=arguments,
                status=f"attempt_{attempt}",
                latency_ms=0.0,
            )
            t0 = time.perf_counter()
            try:
                result = await reg.session.call_tool(tool_name, arguments)
                latency_ms = (time.perf_counter() - t0) * 1000.0
                is_err, payload = self._extract_result_payload(result)
                if is_err:
                    last_error = str(payload)
                    trace.log(
                        agent=agent_name,
                        event="error",
                        tool=tool_name,
                        args={"attempt": attempt, "error": last_error},
                        status="retrying" if attempt < max_attempts else "failed",
                        latency_ms=latency_ms,
                    )
                    continue

                trace.log(
                    agent=agent_name,
                    event="tool_result",
                    tool=tool_name,
                    args={"attempt": attempt},
                    status="ok",
                    latency_ms=latency_ms,
                )
                return payload
            except Exception as exc:
                latency_ms = (time.perf_counter() - t0) * 1000.0
                last_error = f"{type(exc).__name__}: {exc}"
                trace.log(
                    agent=agent_name,
                    event="error",
                    tool=tool_name,
                    args={"attempt": attempt, "error": last_error},
                    status="retrying" if attempt < max_attempts else "failed",
                    latency_ms=latency_ms,
                )

        raise MCPToolFailure(tool_name, last_error)
