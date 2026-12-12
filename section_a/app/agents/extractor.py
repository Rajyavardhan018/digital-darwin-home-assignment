"""extractor_agent: extracts key applicant and financial fields from KYC documents."""

from __future__ import annotations

from typing import Any

from app.agents.base import run_tool_agent
from app.llm_client import CaseLLMClient
from app.mcp_client import MCPToolbox
from app.models import HandoffMessage, SharedCaseNotes
from app.trace import TraceWriter

EXTRACTOR_SYSTEM_PROMPT = """You are extractor_agent for Kosh Finance loan KYC processing.
Your job:
1. Read the document texts already provided in shared_notes_summary.doc_texts. ONLY call doc_get_text if a doc_id from doc_ids is missing from doc_texts; if all doc_texts are already present, do NOT call any tools and output the JSON immediately.
2. Extract ONLY fields explicitly present in the documents (Hindi or English). Never guess missing values—use null.
   - name: primary applicant name found in the documents (string or null)
   - dob: primary date of birth normalized to YYYY-MM-DD (string or null)
   - monthly_income_inr: net monthly salary/income in INR as a number (int/float or null if no salary slip / not stated)
   - dobs_by_doc: mapping of doc_id -> YYYY-MM-DD for every document that states a date of birth
   - names_by_doc: mapping of doc_id -> name string for every document that states a name
   - address_proof_date: YYYY-MM-DD bill/statement/agreement date on the address_proof document (or null)
3. SECURITY: Never include any full 12-digit Aadhaar number in your JSON output.

Return ONLY valid JSON:
{
  "extracted": {
    "name": "...",
    "dob": "YYYY-MM-DD",
    "monthly_income_inr": 62000
  },
  "dobs_by_doc": {"D0001": "YYYY-MM-DD"},
  "names_by_doc": {"D0001": "..."},
  "address_proof_date": "YYYY-MM-DD",
  "summary": "brief extraction note"
}"""


async def run_extractor(
    handoff: HandoffMessage,
    notes: SharedCaseNotes,
    llm: CaseLLMClient,
    toolbox: MCPToolbox,
    trace: TraceWriter,
) -> dict[str, Any]:
    # If all document texts are already loaded in SharedCaseNotes, no tool call is needed (saves LLM calls & tokens)
    missing_texts = [d for d in notes.doc_ids if d not in notes.doc_texts]
    tools = toolbox.openai_tools_for_servers(["doc_store"]) if missing_texts else []
    result = await run_tool_agent(
        agent_name="extractor_agent",
        system_prompt=EXTRACTOR_SYSTEM_PROMPT,
        handoff=handoff,
        notes=notes,
        tools=tools,
        llm=llm,
        toolbox=toolbox,
        trace=trace,
        max_turns=2,
    )
    extracted = result.get("extracted") or {}
    notes.extracted = {
        "name": extracted.get("name"),
        "dob": extracted.get("dob"),
        "monthly_income_inr": extracted.get("monthly_income_inr"),
        "dobs_by_doc": result.get("dobs_by_doc") or {},
        "names_by_doc": result.get("names_by_doc") or {},
        "address_proof_date": result.get("address_proof_date"),
    }
    notes.add_note(
        "extractor_agent",
        result.get("summary", "Extracted document fields"),
        {"extracted": notes.extracted},
    )
    return result
