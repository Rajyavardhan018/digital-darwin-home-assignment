"""Tests for the three MCP stdio servers: doc_store, case_db, kyc_rules."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from app.config import SECTION_A_DIR, Settings
from app.mcp_client import MCPToolbox, MCPToolFailure
from app.trace import TraceWriter


def _settings() -> Settings:
    return Settings(
        data_db=SECTION_A_DIR / "data" / "kosh.db",
        docs_dir=SECTION_A_DIR / "data" / "docs",
        llm_base_url="http://localhost:11434/v1",
        llm_api_key="test",
        llm_model="test",
    )


def test_mcp_servers_tools_and_rules(tmp_path: Path) -> None:
    async def _run() -> None:
        trace = TraceWriter(tmp_path / "trace.jsonl")
        async with MCPToolbox(_settings()) as toolbox:
            # Verify all 9 required tools exist
            expected_tools = {
                "case_docs",
                "doc_get_text",
                "product_get",
                "applicant_get",
                "case_get",
                "case_history",
                "validate_id_format",
                "name_match_score",
                "required_docs",
            }
            assert expected_tools.issubset(set(toolbox.tools.keys()))

            # doc_store checks
            docs = await toolbox.call_tool("test", "case_docs", {"case_id": "C0601"}, trace)
            assert docs["doc_ids"] == ["D0601", "D0602", "D0603"]

            txt = await toolbox.call_tool("test", "doc_get_text", {"doc_id": "D0601"}, trace)
            assert "Rohan Kulkarni" in txt["text"]
            assert "पहचान पत्र" in txt["text"]

            prod = await toolbox.call_tool("test", "product_get", {"product_code": "PL"}, trace)
            assert prod["required_docs"] == ["id_card", "address_proof", "salary_slip"]

            # case_db checks
            case = await toolbox.call_tool("test", "case_get", {"case_id": "C0604"}, trace)
            assert case["applicant_id"] == "A0143"

            appl = await toolbox.call_tool("test", "applicant_get", {"applicant_id": "A0143"}, trace)
            assert appl["name"] == "Vikramaditya Nair"

            hist = await toolbox.call_tool(
                "test",
                "case_history",
                {"applicant_id": "A0143", "as_of": "2026-12-01T10:00:00+05:30"},
                trace,
            )
            assert hist["has_rejection_last_60_days"] is True

            # Outside 60-day window (95 days ago)
            hist_old = await toolbox.call_tool(
                "test",
                "case_history",
                {"applicant_id": "A0151", "as_of": "2026-12-01T10:00:00+05:30"},
                trace,
            )
            assert hist_old["has_rejection_last_60_days"] is False

            # kyc_rules checks: K07 unmasked Aadhaar without leaking digits
            id_bad = await toolbox.call_tool(
                "test",
                "validate_id_format",
                {"text": "Aadhaar No: 5482 9103 4321"},
                trace,
            )
            assert id_bad["has_unmasked_aadhaar"] is True
            assert id_bad["rule_triggered"] == "K07"
            assert "5482" not in str(id_bad)

            id_ok = await toolbox.call_tool(
                "test",
                "validate_id_format",
                {"text": "Aadhaar No: XXXX-XXXX-4321 PAN: AFZPK7190L"},
                trace,
            )
            assert id_ok["has_unmasked_aadhaar"] is False
            assert id_ok["valid_format"] is True

            # K06 name match
            nm_low = await toolbox.call_tool(
                "test",
                "name_match_score",
                {"name_a": "Neha Agarwal", "name_b": "Neha Sharma-Gupta"},
                trace,
            )
            assert nm_low["below_threshold"] is True
            assert nm_low["score"] < 0.85

            nm_ok = await toolbox.call_tool(
                "test",
                "name_match_score",
                {"name_a": "Mr. Rohan Kulkarni", "name_b": "Rohan Kulkarni"},
                trace,
            )
            assert nm_ok["below_threshold"] is False
            assert nm_ok["score"] >= 0.85

            # Missing doc retry -> MCPToolFailure
            with pytest.raises(MCPToolFailure):
                await toolbox.call_tool("test", "doc_get_text", {"doc_id": "D9999"}, trace)

    asyncio.run(_run())
