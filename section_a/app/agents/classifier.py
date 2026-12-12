"""classifier_agent: identifies document types for a Kosh Finance loan case."""

from __future__ import annotations

from typing import Any

from app.agents.base import run_tool_agent
from app.llm_client import CaseLLMClient
from app.mcp_client import MCPToolbox
from app.models import HandoffMessage, SharedCaseNotes
from app.trace import TraceWriter

CLASSIFIER_SYSTEM_PROMPT = """You are classifier_agent for Kosh Finance loan KYC processing.
Your job:
1. Call case_docs(case_id) to list all document IDs for the case.
2. Call doc_get_text(doc_id) for EVERY document ID in a single parallel batch in one turn.
3. Classify every document ID into exactly one of: "id_card", "address_proof", "salary_slip", "other".
   Note: Documents may contain mixed Hindi and English text (e.g., पहचान पत्र / PAN / Aadhaar = id_card; पता प्रमाण / बिजली का बिल / Electricity Bill / Bharat Gas / Utility Statement / Rental Agreement = address_proof; वेतन पर्ची / Payslip = salary_slip; cover letters = other).
4. Do NOT guess. Only classify documents you actually read via tools.

Return ONLY valid JSON with this structure:
{
  "doc_types": {"<doc_id>": "id_card|address_proof|salary_slip|other"},
  "summary": "brief note on documents found"
}"""


async def run_classifier(
    handoff: HandoffMessage,
    notes: SharedCaseNotes,
    llm: CaseLLMClient,
    toolbox: MCPToolbox,
    trace: TraceWriter,
) -> dict[str, Any]:
    tools = toolbox.openai_tools_for_servers(["doc_store"])
    result = await run_tool_agent(
        agent_name="classifier_agent",
        system_prompt=CLASSIFIER_SYSTEM_PROMPT,
        handoff=handoff,
        notes=notes,
        tools=tools,
        llm=llm,
        toolbox=toolbox,
        trace=trace,
        max_turns=3,
    )
    doc_types = result.get("doc_types") or {}
    if isinstance(doc_types, dict):
        notes.doc_types.update({str(k): str(v) for k, v in doc_types.items()})
    notes.add_note("classifier_agent", result.get("summary", "Classified case documents"), {"doc_types": notes.doc_types})
    return result
