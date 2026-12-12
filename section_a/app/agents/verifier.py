"""verifier_agent: validates cross-document consistency and loan KYC rules K01-K07."""

from __future__ import annotations

from typing import Any

from app.agents.base import run_tool_agent
from app.llm_client import CaseLLMClient
from app.mcp_client import MCPToolbox
from app.models import HandoffMessage, SharedCaseNotes
from app.trace import TraceWriter

VERIFIER_SYSTEM_PROMPT = """You are verifier_agent for Kosh Finance loan KYC compliance.
You MUST choose the appropriate MCP tools to check the database and rule tools (e.g., case_get, applicant_get, case_history, required_docs, validate_id_format, name_match_score) rather than guessing.
Batch independent tool calls together in a single turn whenever possible (for example, call applicant_get, case_history, required_docs, and validate_id_format together in one turn after case_get).
Always count all date windows back from as_of in shared_notes_summary.

Rules (evaluate EVERY rule and list EVERY code that applies):
- K01: A required document for the case's product_code is missing (compare product required_docs vs present doc_types; "other" does not satisfy required docs).
- K02: The applicant was rejected in the last 60 days from as_of (check case_history with as_of).
- K03: Address proof is older than 90 days from as_of (strictly > 90 days between address_proof_date and as_of date).
- K04: Date of birth does not match across documents (or differs from the applicant's DOB in applicant_get).
- K05: For a personal loan (product_code == "PL" ONLY), monthly_income_inr is strictly less than 3 * emi_inr. (Does NOT apply to BL or GL.)
- K06: Name match score between applicant's registered name and document name is below 0.85 (verify using name_match_score tool).
- K07: Any document contains a full, unmasked 12-digit Aadhaar number (verify using validate_id_format tool on document text). NEVER include the 12-digit number in any output.

Decision logic:
- "reject" if ANY of K04, K05, K06, K07 applies.
- Otherwise "escalate" if ANY of K01, K02, K03 applies.
- Otherwise "approve".

If required information to make a decision is unavailable (e.g., case not found or an essential field cannot be verified), set "abstain": true and explain in "abstain_reason".

Return ONLY valid JSON:
{
  "abstain": false,
  "abstain_reason": null,
  "decision": "approve|reject|escalate",
  "reason_codes": ["K01"],
  "missing_docs": ["salary_slip"],
  "citations": ["D0001", "cases:C0001"],
  "summary": "concise verification summary"
}"""


async def run_verifier(
    handoff: HandoffMessage,
    notes: SharedCaseNotes,
    llm: CaseLLMClient,
    toolbox: MCPToolbox,
    trace: TraceWriter,
) -> dict[str, Any]:
    tools = toolbox.openai_tools_for_servers(["case_db", "kyc_rules"])
    result = await run_tool_agent(
        agent_name="verifier_agent",
        system_prompt=VERIFIER_SYSTEM_PROMPT,
        handoff=handoff,
        notes=notes,
        tools=tools,
        llm=llm,
        toolbox=toolbox,
        trace=trace,
        max_turns=4,
    )
    notes.verification = result
    for c in result.get("citations") or []:
        notes.add_citation(str(c))
    notes.add_note(
        "verifier_agent",
        result.get("summary", "Verified rules K01-K07"),
        {
            "decision": result.get("decision"),
            "reason_codes": result.get("reason_codes", []),
            "missing_docs": result.get("missing_docs", []),
        },
    )
    return result
