"""Shared sub-agent runner handling MCP tool discovery, tool loops, and SharedCaseNotes updates."""

from __future__ import annotations

import json
from typing import Any

from app.llm_client import CaseLLMClient, extract_json_object
from app.mcp_client import MCPToolbox
from app.models import HandoffMessage, SharedCaseNotes
from app.trace import TraceWriter


def _sync_notes_from_tool(
    tool_name: str,
    args: dict[str, Any],
    payload: Any,
    notes: SharedCaseNotes,
) -> None:
    """Record retrieved factual evidence into SharedCaseNotes without hard-coding tool selection."""
    notes.add_tool_called(tool_name)
    if not isinstance(payload, dict):
        return

    if tool_name == "case_docs":
        for did in payload.get("doc_ids") or []:
            if did not in notes.doc_ids:
                notes.doc_ids.append(did)
        if payload.get("case_id"):
            notes.add_citation(f"cases:{payload['case_id']}")

    elif tool_name == "doc_get_text":
        did = payload.get("doc_id") or args.get("doc_id")
        txt = payload.get("text")
        if did and isinstance(txt, str):
            notes.doc_texts[did] = txt
            notes.add_citation(did)

    elif tool_name == "case_get":
        notes.case_record = payload
        cid = payload.get("case_id")
        if cid:
            notes.add_citation(f"cases:{cid}")

    elif tool_name == "applicant_get":
        notes.applicant_record = payload

    elif tool_name == "case_history":
        notes.history_record = payload
        for rr in payload.get("recent_rejections") or []:
            rcid = rr.get("case_id")
            if rcid:
                notes.add_citation(f"cases:{rcid}")


async def run_tool_agent(
    *,
    agent_name: str,
    system_prompt: str,
    handoff: HandoffMessage,
    notes: SharedCaseNotes,
    tools: list[dict[str, Any]],
    llm: CaseLLMClient,
    toolbox: MCPToolbox,
    trace: TraceWriter,
    max_turns: int = 3,
) -> dict[str, Any]:
    """Execute a sub-agent loop allowing the LLM to choose MCP tools autonomously."""
    notes.add_subagent_called(agent_name)

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system_prompt},
        {
            "role": "user",
            "content": json.dumps(
                {
                    "handoff": handoff.to_wire_dict(),
                    "shared_notes_summary": {
                        "case_id": notes.case_id,
                        "as_of": notes.as_of,
                        "doc_ids": notes.doc_ids,
                        "doc_types": notes.doc_types,
                        "doc_texts": notes.doc_texts,
                        "extracted": notes.extracted,
                        "case_record": notes.case_record,
                        "applicant_record": notes.applicant_record,
                        "history_record": notes.history_record,
                        "prior_notes": notes.notes,
                    },
                },
                ensure_ascii=False,
            ),
        },
    ]

    for turn in range(max_turns):
        # On the last allowed turn, force final JSON answer by withholding tools if needed
        use_tools = tools if (turn < max_turns - 1 and llm.remaining_calls > 1) else None
        msg = await llm.chat(messages=messages, tools=use_tools)

        tool_calls = getattr(msg, "tool_calls", None) or []
        if tool_calls and use_tools is not None:
            normalized_calls: list[tuple[str, str, str]] = []
            for idx, tc in enumerate(tool_calls):
                tc_id = getattr(tc, "id", None) or f"call_{turn}_{idx}"
                tname = tc.function.name
                raw_args = tc.function.arguments
                if isinstance(raw_args, dict):
                    args_str = json.dumps(raw_args, ensure_ascii=False)
                else:
                    args_str = str(raw_args or "{}")
                normalized_calls.append((tc_id, tname, args_str))

            assistant_msg: dict[str, Any] = {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": tc_id,
                        "type": "function",
                        "function": {
                            "name": tname,
                            "arguments": args_str,
                        },
                    }
                    for tc_id, tname, args_str in normalized_calls
                ],
            }
            if getattr(msg, "content", None):
                assistant_msg["content"] = msg.content
            messages.append(assistant_msg)

            for tc_id, tname, args_str in normalized_calls:
                try:
                    parsed_args = json.loads(args_str)
                    if not isinstance(parsed_args, dict):
                        parsed_args = {}
                except json.JSONDecodeError:
                    parsed_args = {}

                payload = await toolbox.call_tool(agent_name, tname, parsed_args, trace)
                _sync_notes_from_tool(tname, parsed_args, payload, notes)
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc_id,
                        "content": json.dumps(payload, ensure_ascii=False),
                    }
                )
            continue

        content = msg.content or "{}"
        return extract_json_object(content)

    # Should not reach here unless last turn still returned no content
    return {}
