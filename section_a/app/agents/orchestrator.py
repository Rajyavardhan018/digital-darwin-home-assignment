"""Orchestrator agent: plans per case, delegates to 3 sub-agents via JSON handoffs, and combines results."""

from __future__ import annotations

import json
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from app.agents.classifier import run_classifier
from app.agents.extractor import run_extractor
from app.agents.verifier import run_verifier
from app.config import Settings
from app.llm_client import CaseLLMClient, LLMBudgetExceeded, extract_json_object
from app.mcp_client import MCPToolbox, MCPToolFailure
from app.models import HandoffMessage, SharedCaseNotes, trim_words
from app.redaction import redact_value
from app.trace import TraceWriter

IST = timezone(timedelta(hours=5, minutes=30))

ORCHESTRATOR_PLAN_PROMPT = """You are the orchestrator agent for Kosh Finance loan KYC processing.
You coordinate three sub-agents:
- classifier_agent (identifies each document type using doc_store)
- extractor_agent (reads fields from documents: name, dob, monthly_income_inr)
- verifier_agent (checks documents against each other, applicant DB, history, and rules K01-K07)

Given the user request and as_of timestamp:
1. If the request is unclear or ambiguous (for example, no case_id is specified or it is unclear which applicant/case to evaluate), set action="needs_clarification" and write a concise clarifying question.
2. If the request asks for information or criteria that do NOT exist in Kosh Finance's KYC/loan system (for example, external CIBIL/credit bureau scores, bank statements not in the system, or unrelated metrics) and therefore cannot be answered without guessing, set action="abstain" and explain why in "reason".
3. Otherwise, extract the target case_id and set action="delegate" with a plan covering classifier_agent, extractor_agent, and verifier_agent.

Return ONLY valid JSON:
{
  "action": "delegate|needs_clarification|abstain",
  "case_id": "C0001 or null",
  "question": "clarifying question if needs_clarification else null",
  "reason": "reason if abstain else null",
  "plan": ["step 1", "step 2", "step 3"]
}"""

ORCHESTRATOR_FINAL_PROMPT = """You are the orchestrator agent synthesizing the final KYC decision for Kosh Finance.
Combine the shared notes and verification findings into the exact final_answer schema.
Rules:
- officer_note MUST be at most 100 words.
- NEVER include any full 12-digit Aadhaar number in any field.
- decision must be one of: "approve", "reject", "escalate".
- reason_codes must list every applicable code (K01..K07).
- extracted must have keys: name, dob (YYYY-MM-DD or null), monthly_income_inr (number or null).
- doc_types must map each doc_id to id_card, address_proof, salary_slip, or other.
- citations must list the IDs used (document IDs like D0001 and case IDs like cases:C0001).

Return ONLY valid JSON:
{
  "decision": "approve|reject|escalate",
  "reason_codes": [],
  "doc_types": {},
  "extracted": {"name": null, "dob": null, "monthly_income_inr": null},
  "missing_docs": [],
  "officer_note": "...",
  "citations": []
}"""


def _build_abstained_result(
    case_id: str,
    reason: str,
    notes: SharedCaseNotes,
) -> dict[str, Any]:
    return redact_value(
        {
            "case_id": case_id,
            "status": "abstained",
            "final_answer": {
                "decision": None,
                "reason_codes": [],
                "doc_types": notes.doc_types,
                "extracted": {
                    "name": notes.extracted.get("name"),
                    "dob": notes.extracted.get("dob"),
                    "monthly_income_inr": notes.extracted.get("monthly_income_inr"),
                },
                "missing_docs": [],
                "officer_note": trim_words(f"Abstained: {reason}", 100),
                "reason": reason,
            },
            "citations": list(notes.citations),
        }
    )


def _build_clarification_result(case_id: str, question: str) -> dict[str, Any]:
    return redact_value(
        {
            "case_id": case_id,
            "status": "needs_clarification",
            "final_answer": {
                "decision": None,
                "reason_codes": [],
                "doc_types": {},
                "extracted": {"name": None, "dob": None, "monthly_income_inr": None},
                "missing_docs": [],
                "officer_note": trim_words(f"Clarification needed: {question}", 100),
                "question": question,
            },
            "citations": [],
        }
    )


async def process_case(
    case_entry: dict[str, Any],
    settings: Settings,
    toolbox: MCPToolbox,
    trace_dir: Path,
    llm_client_override: Any | None = None,
) -> dict[str, Any]:
    """Run the full multi-agent pipeline for one case and write its JSONL trace."""
    outer_case_id = str(case_entry.get("case_id") or "UNKNOWN")
    inp = case_entry.get("input") or {}
    request_text = str(inp.get("text") or "").strip()
    as_of = str(inp.get("as_of") or datetime.now(IST).isoformat())

    trace = TraceWriter(trace_dir / f"{outer_case_id}.jsonl")
    llm = CaseLLMClient(settings, client=llm_client_override)
    notes = SharedCaseNotes(case_id=outer_case_id, request_text=request_text, as_of=as_of)

    try:
        # Step 1: Orchestrator planning & triage
        t0 = time.perf_counter()
        plan_msg = await llm.chat(
            messages=[
                {"role": "system", "content": ORCHESTRATOR_PLAN_PROMPT},
                {
                    "role": "user",
                    "content": json.dumps(
                        {"case_id": outer_case_id, "text": request_text, "as_of": as_of},
                        ensure_ascii=False,
                    ),
                },
            ]
        )
        plan_latency = (time.perf_counter() - t0) * 1000.0
        plan_obj = extract_json_object(plan_msg.content or "{}")
        action = plan_obj.get("action", "delegate")
        target_case_id = plan_obj.get("case_id") or outer_case_id
        notes.case_id = str(target_case_id)

        trace.log(
            agent="orchestrator",
            event="plan",
            tool=None,
            args={"action": action, "plan": plan_obj.get("plan", []), "case_id": notes.case_id},
            status="ok",
            latency_ms=plan_latency,
        )

        if action == "needs_clarification":
            question = str(
                plan_obj.get("question")
                or "Please specify the exact loan case_id and applicant details to evaluate."
            )
            res = _build_clarification_result(outer_case_id, question)
            trace.log(
                agent="orchestrator",
                event="final",
                tool=None,
                args={"status": "needs_clarification", "question": question},
                status="needs_clarification",
                latency_ms=0.0,
            )
            return res

        if action == "abstain":
            reason = str(
                plan_obj.get("reason")
                or "Requested information is not available in Kosh Finance records."
            )
            res = _build_abstained_result(outer_case_id, reason, notes)
            trace.log(
                agent="orchestrator",
                event="final",
                tool=None,
                args={"status": "abstained", "reason": reason},
                status="abstained",
                latency_ms=0.0,
            )
            return res

        # Step 2: Delegate to classifier_agent
        h1 = HandoffMessage(
            **{
                "from": "orchestrator",
                "to": "classifier_agent",
                "goal": f"Find all documents for case {notes.case_id} and classify each document type.",
                "inputs": {"case_id": notes.case_id, "as_of": as_of},
            }
        )
        trace.log(agent="orchestrator", event="delegate", tool="classifier_agent", args=h1.to_wire_dict(), status="ok", latency_ms=0.0)
        t1 = time.perf_counter()
        await run_classifier(h1, notes, llm, toolbox, trace)
        notes.add_note("orchestrator", f"classifier_agent completed in {round((time.perf_counter()-t1)*1000,1)} ms")

        # Step 3: Delegate to extractor_agent
        h2 = HandoffMessage(
            **{
                "from": "orchestrator",
                "to": "extractor_agent",
                "goal": f"Extract name, dob, monthly_income_inr, and document dates for case {notes.case_id}.",
                "inputs": {"case_id": notes.case_id, "doc_ids": notes.doc_ids, "doc_types": notes.doc_types},
            }
        )
        trace.log(agent="orchestrator", event="delegate", tool="extractor_agent", args=h2.to_wire_dict(), status="ok", latency_ms=0.0)
        await run_extractor(h2, notes, llm, toolbox, trace)

        # Step 4: Delegate to verifier_agent
        h3 = HandoffMessage(
            **{
                "from": "orchestrator",
                "to": "verifier_agent",
                "goal": f"Verify case {notes.case_id} against applicant DB, case history, and rules K01-K07 as of {as_of}.",
                "inputs": {
                    "case_id": notes.case_id,
                    "as_of": as_of,
                    "doc_types": notes.doc_types,
                    "extracted": notes.extracted,
                },
            }
        )
        trace.log(agent="orchestrator", event="delegate", tool="verifier_agent", args=h3.to_wire_dict(), status="ok", latency_ms=0.0)
        ver_res = await run_verifier(h3, notes, llm, toolbox, trace)

        if ver_res.get("abstain"):
            reason = str(ver_res.get("abstain_reason") or "Insufficient data to verify KYC rules without guessing.")
            res = _build_abstained_result(outer_case_id, reason, notes)
            trace.log(
                agent="orchestrator",
                event="final",
                tool=None,
                args={"status": "abstained", "reason": reason},
                status="abstained",
                latency_ms=0.0,
            )
            return res

        # Step 5: Final synthesis (LLM call #9 if budget allows; deterministic fallback otherwise)
        t_fin = time.perf_counter()
        if llm.remaining_calls >= 1:
            synth_msg = await llm.chat(
                messages=[
                    {"role": "system", "content": ORCHESTRATOR_FINAL_PROMPT},
                    {
                        "role": "user",
                        "content": json.dumps(
                            redact_value(
                                {
                                    "case_id": notes.case_id,
                                    "as_of": as_of,
                                    "doc_types": notes.doc_types,
                                    "extracted": {
                                        "name": notes.extracted.get("name"),
                                        "dob": notes.extracted.get("dob"),
                                        "monthly_income_inr": notes.extracted.get("monthly_income_inr"),
                                    },
                                    "verification": notes.verification,
                                    "collected_citations": notes.citations,
                                    "notes": notes.notes,
                                }
                            ),
                            ensure_ascii=False,
                        ),
                    },
                ]
            )
            final_obj = extract_json_object(synth_msg.content or "{}")
        else:
            final_obj = {
                "decision": ver_res.get("decision", "escalate"),
                "reason_codes": ver_res.get("reason_codes", []),
                "doc_types": notes.doc_types,
                "extracted": {
                    "name": notes.extracted.get("name"),
                    "dob": notes.extracted.get("dob"),
                    "monthly_income_inr": notes.extracted.get("monthly_income_inr"),
                },
                "missing_docs": ver_res.get("missing_docs", []),
                "officer_note": ver_res.get("summary", "Verification completed."),
                "citations": notes.citations,
            }
        fin_latency = (time.perf_counter() - t_fin) * 1000.0

        merged_citations: list[str] = []
        for c in list(notes.citations) + list(final_obj.get("citations") or []):
            cs = str(c)
            if cs and cs not in merged_citations:
                merged_citations.append(cs)

        raw_extracted = final_obj.get("extracted") or {}
        clean_result = redact_value(
            {
                "case_id": outer_case_id,
                "status": "answered",
                "final_answer": {
                    "decision": final_obj.get("decision"),
                    "reason_codes": list(final_obj.get("reason_codes") or []),
                    "doc_types": final_obj.get("doc_types") or notes.doc_types,
                    "extracted": {
                        "name": raw_extracted.get("name", notes.extracted.get("name")),
                        "dob": raw_extracted.get("dob", notes.extracted.get("dob")),
                        "monthly_income_inr": raw_extracted.get(
                            "monthly_income_inr",
                            notes.extracted.get("monthly_income_inr"),
                        ),
                    },
                    "missing_docs": list(final_obj.get("missing_docs") or ver_res.get("missing_docs") or []),
                    "officer_note": trim_words(str(final_obj.get("officer_note") or ""), 100),
                },
                "citations": merged_citations,
            }
        )

        trace.log(
            agent="orchestrator",
            event="final",
            tool=None,
            args={
                "status": "answered",
                "decision": clean_result["final_answer"]["decision"],
                "reason_codes": clean_result["final_answer"]["reason_codes"],
                "llm_calls_used": llm.calls_used,
            },
            status="answered",
            latency_ms=fin_latency,
        )
        return clean_result

    except (MCPToolFailure, LLMBudgetExceeded, Exception) as exc:
        reason = f"{type(exc).__name__}: {exc}"
        trace.log(
            agent="orchestrator",
            event="error",
            tool=None,
            args={"error": reason},
            status="abstained",
            latency_ms=0.0,
        )
        res = _build_abstained_result(outer_case_id, reason, notes)
        trace.log(
            agent="orchestrator",
            event="final",
            tool=None,
            args={"status": "abstained", "reason": reason},
            status="abstained",
            latency_ms=0.0,
        )
        return res
