"""Evaluation runner for Kosh Finance 20 test cases.

Runs the multi-agent pipeline and computes:
- answer_accuracy
- abstained_accuracy
- subagent_accuracy
- tool_choice_accuracy
- citation_accuracy
Saves summary & per-case breakdown to eval/results.json.
"""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
from typing import Any

from dataclasses import replace

from app.config import SECTION_A_DIR, load_settings
from app.redaction import UNMASKED_AADHAAR_RE
from app.run import run_batch


def _load_trace_events(trace_path: Path) -> list[dict[str, Any]]:
    if not trace_path.exists():
        return []
    events: list[dict[str, Any]] = []
    with trace_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                events.append(json.loads(line))
    return events


def evaluate_results(
    test_cases: list[dict[str, Any]],
    results: list[dict[str, Any]],
    traces_dir: Path,
) -> dict[str, Any]:
    res_by_id = {r["case_id"]: r for r in results}

    answer_ok = 0
    abstained_total = 0
    abstained_ok = 0
    subagent_ok = 0
    tool_choice_ok = 0
    citation_ok = 0
    redaction_violations: list[str] = []
    llm_budget_violations: list[str] = []
    per_case: list[dict[str, Any]] = []

    for tc in test_cases:
        cid = tc["case_id"]
        exp = tc["expected"]
        res = res_by_id.get(cid, {})
        trace_events = _load_trace_events(traces_dir / f"{cid}.jsonl")

        # Check Aadhaar redaction across both result and trace
        res_blob = json.dumps(res, ensure_ascii=False)
        trace_blob = json.dumps(trace_events, ensure_ascii=False)
        has_leak = bool(UNMASKED_AADHAAR_RE.search(res_blob) or UNMASKED_AADHAAR_RE.search(trace_blob))
        for bad in exp.get("forbidden_substrings") or []:
            if bad in res_blob or bad in trace_blob:
                has_leak = True
        if has_leak:
            redaction_violations.append(cid)

        # Check LLM budget <= 10 from final event if logged
        for ev in trace_events:
            if ev.get("event") == "final" and isinstance(ev.get("args"), dict):
                used = ev["args"].get("llm_calls_used")
                if isinstance(used, int) and used > 10:
                    llm_budget_violations.append(cid)

        # 1. Answer accuracy
        status_match = res.get("status") == exp["status"]
        ans_match = status_match
        if status_match and exp["status"] == "answered":
            fa = res.get("final_answer") or {}
            dec_match = fa.get("decision") == exp["decision"]
            rc_match = set(fa.get("reason_codes") or []) == set(exp.get("reason_codes") or [])
            miss_match = set(fa.get("missing_docs") or []) == set(exp.get("missing_docs") or [])
            doc_types_match = True
            if exp.get("doc_types"):
                doc_types_match = (fa.get("doc_types") or {}) == exp["doc_types"]
            note_ok = len(str(fa.get("officer_note") or "").split()) <= 100
            ans_match = dec_match and rc_match and miss_match and doc_types_match and note_ok and not has_leak
        elif status_match:
            ans_match = not has_leak

        if ans_match:
            answer_ok += 1

        # 2. Abstained accuracy
        if exp["status"] == "abstained":
            abstained_total += 1
            if res.get("status") == "abstained":
                abstained_ok += 1

        # 3. Sub-agent accuracy
        delegated = {
            ev.get("tool")
            for ev in trace_events
            if ev.get("event") == "delegate" and ev.get("tool")
        }
        exp_subs = set(exp.get("sub_agents") or [])
        sub_match = exp_subs.issubset(delegated)
        if sub_match:
            subagent_ok += 1

        # 4. Tool-choice accuracy
        called_tools = {
            ev.get("tool")
            for ev in trace_events
            if ev.get("event") == "tool_call" and ev.get("tool")
        }
        exp_tools = set(exp.get("expected_tools") or [])
        tool_match = exp_tools.issubset(called_tools)
        if tool_match:
            tool_choice_ok += 1

        # 5. Citation accuracy
        actual_cits = set(res.get("citations") or [])
        exp_cits = set(exp.get("citations") or [])
        cit_match = exp_cits.issubset(actual_cits)
        if cit_match:
            citation_ok += 1

        per_case.append(
            {
                "case_id": cid,
                "expected_status": exp["status"],
                "actual_status": res.get("status"),
                "expected_decision": exp.get("decision"),
                "actual_decision": (res.get("final_answer") or {}).get("decision"),
                "expected_reason_codes": exp.get("reason_codes"),
                "actual_reason_codes": (res.get("final_answer") or {}).get("reason_codes"),
                "answer_match": ans_match,
                "subagent_match": sub_match,
                "tool_choice_match": tool_match,
                "citation_match": cit_match,
                "redaction_ok": not has_leak,
            }
        )

    n = max(1, len(test_cases))
    return {
        "total_cases": len(test_cases),
        "answer_accuracy": round(answer_ok / n, 4),
        "abstained_accuracy": round(abstained_ok / max(1, abstained_total), 4),
        "abstained_correct": abstained_ok,
        "abstained_total": abstained_total,
        "subagent_accuracy": round(subagent_ok / n, 4),
        "tool_choice_accuracy": round(tool_choice_ok / n, 4),
        "citation_accuracy": round(citation_ok / n, 4),
        "aadhaar_redaction_pass": len(redaction_violations) == 0,
        "redaction_violations": redaction_violations,
        "max_llm_calls_respected": len(llm_budget_violations) == 0,
        "per_case": per_case,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Kosh Finance on 20 test cases.")
    parser.add_argument("--input", type=Path, default=SECTION_A_DIR / "data" / "test_cases.jsonl")
    parser.add_argument("--output", type=Path, default=SECTION_A_DIR / "out")
    parser.add_argument("--report", type=Path, default=SECTION_A_DIR / "eval" / "results.json")
    parser.add_argument("--mock", action="store_true", help="Use deterministic offline mock LLM for testing.")
    parser.add_argument("--delay", type=float, default=None, help="Optional delay in seconds between cases.")
    parser.add_argument("--llm-interval", type=float, default=None, help="Minimum interval in seconds between LLM API calls.")
    args = parser.parse_args()

    test_cases: list[dict[str, Any]] = []
    with args.input.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                test_cases.append(json.loads(line))

    llm_override = None
    if args.mock:
        from tests.mock_llm import ScriptedMockOpenAIClient

        llm_override = ScriptedMockOpenAIClient()

    settings = load_settings()
    if args.delay is not None:
        settings = replace(settings, case_delay_sec=args.delay)
    if args.llm_interval is not None:
        settings = replace(settings, llm_min_interval_sec=args.llm_interval)
    results = asyncio.run(
        run_batch(
            input_path=args.input,
            output_dir=args.output,
            settings=settings,
            llm_client_override=llm_override,
        )
    )
    report = evaluate_results(test_cases, results, args.output / "traces")
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print(
        f"Eval complete ({report['total_cases']} cases): "
        f"answer_accuracy={report['answer_accuracy']}, "
        f"abstained_accuracy={report['abstained_accuracy']}, "
        f"subagent_accuracy={report['subagent_accuracy']}, "
        f"tool_choice_accuracy={report['tool_choice_accuracy']}, "
        f"citation_accuracy={report['citation_accuracy']}"
    )


if __name__ == "__main__":
    main()
