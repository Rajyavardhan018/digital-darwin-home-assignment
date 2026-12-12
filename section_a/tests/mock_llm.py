"""Deterministic OpenAI-compatible mock client for offline end-to-end testing of real MCP tools and agents."""

from __future__ import annotations

import json
import re
from datetime import datetime
from types import SimpleNamespace
from typing import Any


def _make_tool_call(call_id: str, name: str, args: dict[str, Any]) -> Any:
    return SimpleNamespace(
        id=call_id,
        type="function",
        function=SimpleNamespace(name=name, arguments=json.dumps(args)),
    )


def _wrap_message(content: str | None = None, tool_calls: list[Any] | None = None) -> Any:
    msg = SimpleNamespace(content=content, tool_calls=tool_calls or [])
    return SimpleNamespace(choices=[SimpleNamespace(message=msg)])


class _MockCompletions:
    def __init__(self) -> None:
        self._seq = 0

    def _next_id(self) -> str:
        self._seq += 1
        return f"call_{self._seq}"

    async def create(self, **kwargs: Any) -> Any:
        messages = kwargs.get("messages") or []
        tools = kwargs.get("tools") or []
        sys_prompt = str(messages[0].get("content") or "")
        user_content = str(messages[1].get("content") or "")
        tool_msgs = [m for m in messages if m.get("role") == "tool"]

        # 1. Orchestrator planning
        if "orchestrator agent for Kosh Finance" in sys_prompt and "action" in sys_prompt:
            payload = json.loads(user_content)
            text = payload.get("text", "")
            low = text.lower()
            if "cibil" in low or "credit bureau" in low:
                return _wrap_message(
                    json.dumps(
                        {
                            "action": "abstain",
                            "case_id": None,
                            "question": None,
                            "reason": "External CIBIL credit bureau score is not available in Kosh Finance KYC records.",
                            "plan": [],
                        }
                    )
                )
            m = re.search(r"\b(C\d{4})\b", text)
            if not m:
                return _wrap_message(
                    json.dumps(
                        {
                            "action": "needs_clarification",
                            "case_id": None,
                            "question": "Which loan case_id (e.g., C0001) should I evaluate?",
                            "reason": None,
                            "plan": [],
                        }
                    )
                )
            cid = m.group(1)
            return _wrap_message(
                json.dumps(
                    {
                        "action": "delegate",
                        "case_id": cid,
                        "question": None,
                        "reason": None,
                        "plan": [
                            "Delegate to classifier_agent to fetch and classify documents",
                            "Delegate to extractor_agent to extract name, dob, income, and dates",
                            "Delegate to verifier_agent to check case_db and kyc_rules K01-K07",
                        ],
                    }
                )
            )

        # 2. classifier_agent
        if "You are classifier_agent" in sys_prompt:
            state = json.loads(user_content)["shared_notes_summary"]
            cid = state["case_id"]
            if not tool_msgs and tools:
                return _wrap_message(tool_calls=[_make_tool_call(self._next_id(), "case_docs", {"case_id": cid})])
            if len(tool_msgs) == 1 and tools:
                docs_res = json.loads(tool_msgs[0]["content"])
                doc_ids = docs_res.get("doc_ids") or []
                if doc_ids:
                    calls = [_make_tool_call(self._next_id(), "doc_get_text", {"doc_id": d}) for d in doc_ids]
                    return _wrap_message(tool_calls=calls)

            # Classify retrieved docs
            doc_types: dict[str, str] = {}
            for tm in tool_msgs[1:]:
                p = json.loads(tm["content"])
                did = p.get("doc_id")
                txt = (p.get("text") or "").lower()
                if not did:
                    continue
                if "salary slip" in txt or "payslip" in txt or "वेतन पर्ची" in txt:
                    doc_types[did] = "salary_slip"
                elif "address proof" in txt or "electricity bill" in txt or "utility statement" in txt or "rental agreement" in txt:
                    doc_types[did] = "address_proof"
                elif "identity card" in txt or "permanent account number" in txt or "aadhaar" in txt or "पहचान पत्र" in txt:
                    doc_types[did] = "id_card"
                else:
                    doc_types[did] = "other"
            return _wrap_message(json.dumps({"doc_types": doc_types, "summary": f"Classified {len(doc_types)} docs"}))

        # 3. extractor_agent
        if "You are extractor_agent" in sys_prompt:
            state = json.loads(user_content)["shared_notes_summary"]
            doc_texts: dict[str, str] = state.get("doc_texts") or {}
            doc_types: dict[str, str] = state.get("doc_types") or {}
            dobs_by_doc: dict[str, str] = {}
            names_by_doc: dict[str, str] = {}
            monthly_income: int | None = None
            addr_date: str | None = None
            primary_name: str | None = None
            primary_dob: str | None = None

            for did, txt in doc_texts.items():
                nm = re.search(r"(?:Employee Name|Consumer Name|Customer Name|Tenant Name|Name|Applicant)\s*:\s*(.+)", txt)
                if nm:
                    val = nm.group(1).strip()
                    names_by_doc[did] = val
                    if primary_name is None or doc_types.get(did) == "id_card":
                        primary_name = val
                dm = re.search(r"(?:Date of Birth|DOB)\s*:\s*(\d{4}-\d{2}-\d{2})", txt)
                if dm:
                    dobs_by_doc[did] = dm.group(1)
                    if primary_dob is None or doc_types.get(did) == "id_card":
                        primary_dob = dm.group(1)
                im = re.search(r"(?:Net Monthly Income|Net Monthly Salary Credited)\s*:\s*INR\s*([\d,]+)", txt)
                if im:
                    monthly_income = int(im.group(1).replace(",", ""))
                if doc_types.get(did) == "address_proof":
                    am = re.search(r"(?:Bill Date|Statement Date|Agreement Date)\s*:\s*(\d{4}-\d{2}-\d{2})", txt)
                    if am:
                        addr_date = am.group(1)

            return _wrap_message(
                json.dumps(
                    {
                        "extracted": {
                            "name": primary_name,
                            "dob": primary_dob,
                            "monthly_income_inr": monthly_income,
                        },
                        "dobs_by_doc": dobs_by_doc,
                        "names_by_doc": names_by_doc,
                        "address_proof_date": addr_date,
                        "summary": "Extracted fields from documents",
                    }
                )
            )

        # 4. verifier_agent
        if "You are verifier_agent" in sys_prompt:
            state = json.loads(user_content)["shared_notes_summary"]
            cid = state["case_id"]
            as_of = state["as_of"]
            doc_types: dict[str, str] = state.get("doc_types") or {}
            doc_texts: dict[str, str] = state.get("doc_texts") or {}
            extracted = state.get("extracted") or {}

            # Turn 1: call case_get
            if len(tool_msgs) == 0 and tools:
                return _wrap_message(tool_calls=[_make_tool_call(self._next_id(), "case_get", {"case_id": cid})])

            # Turn 2: call applicant_get, case_history, required_docs, validate_id_format
            if len(tool_msgs) == 1 and tools:
                case_rec = json.loads(tool_msgs[0]["content"])
                aid = case_rec["applicant_id"]
                pcode = case_rec["product_code"]
                calls = [
                    _make_tool_call(self._next_id(), "applicant_get", {"applicant_id": aid}),
                    _make_tool_call(self._next_id(), "case_history", {"applicant_id": aid, "as_of": as_of}),
                    _make_tool_call(
                        self._next_id(),
                        "required_docs",
                        {"product_code": pcode, "present_doc_types": list(doc_types.values())},
                    ),
                ]
                for did, txt in doc_texts.items():
                    if doc_types.get(did) == "id_card":
                        calls.append(_make_tool_call(self._next_id(), "validate_id_format", {"text": txt}))
                return _wrap_message(tool_calls=calls)

            # Turn 3 (if applicant_get returned, check name_match_score)
            has_name_score = any("score" in tm["content"] and "below_threshold" in tm["content"] for tm in tool_msgs)
            if not has_name_score and tools:
                applicant_rec = None
                for tm in tool_msgs:
                    d = json.loads(tm["content"])
                    if "applicant_id" in d and "name" in d and "dob" in d:
                        applicant_rec = d
                        break
                doc_name = extracted.get("name") or ""
                if applicant_rec and doc_name:
                    return _wrap_message(
                        tool_calls=[
                            _make_tool_call(
                                self._next_id(),
                                "name_match_score",
                                {"name_a": applicant_rec["name"], "name_b": doc_name},
                            )
                        ]
                    )

            # Final verification evaluation from tool results
            case_rec = json.loads(tool_msgs[0]["content"])
            applicant_rec = {}
            history_rec = {}
            req_rec = {}
            id_checks = []
            name_check = {}
            for tm in tool_msgs[1:]:
                d = json.loads(tm["content"])
                if "applicant_id" in d and "dob" in d and "name" in d:
                    applicant_rec = d
                elif "has_rejection_last_60_days" in d:
                    history_rec = d
                elif "missing_docs" in d:
                    req_rec = d
                elif "has_unmasked_aadhaar" in d:
                    id_checks.append(d)
                elif "below_threshold" in d:
                    name_check = d

            codes: list[str] = []
            missing_docs = req_rec.get("missing_docs") or []
            if missing_docs:
                codes.append("K01")
            if history_rec.get("has_rejection_last_60_days"):
                codes.append("K02")

            addr_date_str = extracted.get("address_proof_date")
            if addr_date_str:
                as_of_d = datetime.fromisoformat(as_of).date()
                addr_d = datetime.fromisoformat(addr_date_str).date()
                if (as_of_d - addr_d).days > 90:
                    codes.append("K03")

            dobs = set((extracted.get("dobs_by_doc") or {}).values())
            if applicant_rec.get("dob"):
                dobs.add(applicant_rec["dob"])
            if len(dobs) > 1:
                codes.append("K04")

            if case_rec.get("product_code") == "PL":
                inc = extracted.get("monthly_income_inr")
                emi = case_rec.get("emi_inr", 0)
                if inc is not None and inc < 3 * emi:
                    codes.append("K05")

            if name_check.get("below_threshold"):
                codes.append("K06")

            if any(ic.get("has_unmasked_aadhaar") for ic in id_checks):
                codes.append("K07")

            codes = sorted(set(codes))
            if any(c in {"K04", "K05", "K06", "K07"} for c in codes):
                decision = "reject"
            elif any(c in {"K01", "K02", "K03"} for c in codes):
                decision = "escalate"
            else:
                decision = "approve"

            cits = list(doc_types.keys()) + [f"cases:{cid}"]
            for rr in history_rec.get("recent_rejections") or []:
                if rr.get("case_id") and rr["case_id"] != cid:
                    cits.append(f"cases:{rr['case_id']}")

            return _wrap_message(
                json.dumps(
                    {
                        "abstain": False,
                        "abstain_reason": None,
                        "decision": decision,
                        "reason_codes": codes,
                        "missing_docs": missing_docs,
                        "citations": cits,
                        "summary": f"Decision={decision}, codes={codes}",
                    }
                )
            )

        # 5. Orchestrator final synthesis
        if "synthesizing the final KYC decision" in sys_prompt:
            data = json.loads(user_content)
            ver = data.get("verification") or {}
            decision = ver.get("decision", "escalate")
            codes = ver.get("reason_codes") or []
            note = (
                f"Case {data['case_id']} decision: {decision}. "
                f"Triggered codes: {', '.join(codes) if codes else 'none'}. "
                f"Missing docs: {', '.join(ver.get('missing_docs') or []) or 'none'}."
            )
            return _wrap_message(
                json.dumps(
                    {
                        "decision": decision,
                        "reason_codes": codes,
                        "doc_types": data.get("doc_types") or {},
                        "extracted": data.get("extracted") or {},
                        "missing_docs": ver.get("missing_docs") or [],
                        "officer_note": note,
                        "citations": data.get("collected_citations") or [],
                    }
                )
            )

        return _wrap_message("{}")


class ScriptedMockOpenAIClient:
    """Drop-in replacement for AsyncOpenAI in offline tests."""

    def __init__(self) -> None:
        self.chat = SimpleNamespace(completions=_MockCompletions())
