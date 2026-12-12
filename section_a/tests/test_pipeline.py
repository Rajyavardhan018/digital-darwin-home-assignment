"""End-to-end pipeline and evaluation tests using real MCP servers and ScriptedMockOpenAIClient."""

from __future__ import annotations

import json
from pathlib import Path

from app.config import SECTION_A_DIR, Settings
from app.redaction import UNMASKED_AADHAAR_RE
from app.run import run_batch
from eval.run import evaluate_results
from tests.mock_llm import ScriptedMockOpenAIClient


def test_full_20_case_evaluation(tmp_path: Path) -> None:
    import asyncio

    test_cases_path = SECTION_A_DIR / "data" / "test_cases.jsonl"
    test_cases = [json.loads(line) for line in test_cases_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(test_cases) == 20

    settings = Settings(
        data_db=SECTION_A_DIR / "data" / "kosh.db",
        docs_dir=SECTION_A_DIR / "data" / "docs",
        llm_base_url="http://mock.local/v1",
        llm_api_key="mock",
        llm_model="mock-model",
        max_llm_calls_per_case=10,
        mcp_tool_retries=1,
    )
    out_dir = tmp_path / "out"
    results = asyncio.run(
        run_batch(
            input_path=test_cases_path,
            output_dir=out_dir,
            settings=settings,
            llm_client_override=ScriptedMockOpenAIClient(),
        )
    )
    assert len(results) == 20
    assert (out_dir / "results.jsonl").exists()

    report = evaluate_results(test_cases, results, out_dir / "traces")
    assert report["answer_accuracy"] == 1.0
    assert report["abstained_accuracy"] == 1.0
    assert report["subagent_accuracy"] == 1.0
    assert report["tool_choice_accuracy"] == 1.0
    assert report["citation_accuracy"] == 1.0
    assert report["aadhaar_redaction_pass"] is True
    assert report["max_llm_calls_respected"] is True

    # Double-check zero unmasked Aadhaar in any trace or result file
    for p in (out_dir / "traces").glob("*.jsonl"):
        content = p.read_text(encoding="utf-8")
        assert not UNMASKED_AADHAAR_RE.search(content)
        for line in content.splitlines():
            obj = json.loads(line)
            assert set(obj.keys()) == {"step", "agent", "event", "tool", "args", "status", "latency_ms"}
            assert obj["event"] in {"plan", "delegate", "tool_call", "tool_result", "final", "error"}
